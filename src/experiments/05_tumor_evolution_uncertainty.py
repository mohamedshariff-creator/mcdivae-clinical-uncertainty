05_tumor_evolution_uncertainty.py — Treatment-conditioned tumor evolution and resistance drift uncertainty across irregular clinical follow-up intervals.
"""
Experiment 5: Treatment-Conditioned Tumor Evolution & Resistance Uncertainty
Models longitudinal tumor burden trajectories under therapy dosing across irregular
clinical follow-up intervals (delta_tau), quantifying epistemic uncertainty growth
when emerging treatment resistance induces covariate drift.
"""

import numpy as np
import torch
import torch.nn as nn

class TreatmentAwareTumorGRU(nn.Module):
    """Continuous-time-aware GRU conditioned on tumor covariates, mask, gap dt, and therapy dose."""

    def __init__(self, state_dim: int = 6, hidden_dim: int = 48, p_drop: float = 0.25):
        super().__init__()
        # Inputs: observed states + mask + elapsed gap (dt) + therapy dose (u_t)
        self.gru = nn.GRU(input_size=state_dim * 2 + 2, hidden_size=hidden_dim, batch_first=True)
        self.drop = nn.Dropout(p_drop)
        self.mean_head = nn.Linear(hidden_dim, state_dim)
        # Explicit dt-scaled log-variance head to prevent open-loop variance collapse
        self.aleatoric_head = nn.Linear(hidden_dim, state_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, dt: torch.Tensor, dose: torch.Tensor):
        inp = torch.cat([x, mask, dt, dose], dim=-1)
        h, _ = self.gru(inp)
        h_drop = self.drop(h)
        pred_mean = self.mean_head(h_drop)
        pred_logvar = self.aleatoric_head(h_drop) + torch.log(1.0 + dt)
        return pred_mean, pred_logvar

def simulate_evolving_tumor_cohort(n_patients: int = 240, visits: int = 6, state_dim: int = 6):
    """Simulate tumor burden & biomarker evolution with late-stage clonal resistance."""
    rng = np.random.default_rng(42)
    dt_weeks = np.array([1.0, 2.0, 2.0, 6.0, 8.0, 2.0], dtype=np.float32)
    trajectories = np.zeros((n_patients, visits, state_dim), dtype=np.float32)
    doses = np.ones((n_patients, visits, 1), dtype=np.float32)

    state = rng.normal(0.5, 0.25, size=(n_patients, state_dim)).astype(np.float32)
    for v in range(visits):
        # Visits 0-2: initial tumor shrinkage under therapy; Visits 3-5: resistance emergence
        resistance = 0.0 if v < 3 else 0.14 * (v - 2)
        net_growth = (-0.08 * doses[:, v, :] + resistance) * dt_weeks[v]
        noise = 0.03 * np.sqrt(dt_weeks[v]) * rng.normal(0, 1, size=state.shape).astype(np.float32)
        state = state + net_growth + noise
        trajectories[:, v, :] = state

    obs_mask = np.ones_like(trajectories, dtype=np.float32)
    obs_mask[:, 3, :] = 0.0  # Unmeasured prolonged follow-up gap
    obs_mask[:, 4, :] = 0.0

    dt_tensor = np.broadcast_to(dt_weeks[None, :, None], (n_patients, visits, 1)).copy()
    return trajectories, obs_mask, dt_tensor, doses, dt_weeks

def run_tumor_evolution_benchmark():
    np.random.seed(42)
    torch.manual_seed(42)

    traj, mask, dt, doses, dt_weeks = simulate_evolving_tumor_cohort()
    x_obs = traj * mask

    model = TreatmentAwareTumorGRU(state_dim=traj.shape[2], hidden_dim=48, p_drop=0.25)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    x_t = torch.tensor(x_obs)
    y_t = torch.tensor(traj)
    m_t = torch.tensor(mask)
    dt_t = torch.tensor(dt / 8.0)
    u_t = torch.tensor(doses)

    model.train()
    for _ in range(300):
        pred_mean, pred_logvar = model(x_t, m_t, dt_t, u_t)
        nll = 0.5 * (torch.exp(-pred_logvar) * (y_t - pred_mean) ** 2 + pred_logvar)
        loss = (nll * m_t).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.train()
    with torch.no_grad():
        mc_means, mc_logvars = [], []
        for _ in range(50):
            m_out, lv_out = model(x_t, m_t, dt_t, u_t)
            mc_means.append(m_out)
            mc_logvars.append(lv_out)
        mc_means = torch.stack(mc_means, dim=0).numpy()
        mc_logvars = torch.stack(mc_logvars, dim=0).numpy()

    mean_pred = mc_means.mean(axis=0)
    epistemic_var = mc_means.var(axis=0, ddof=1)
    total_var = epistemic_var + np.exp(mc_logvars).mean(axis=0)

    print("Treatment-Conditioned Tumor Evolution & Uncertainty Summary:")
    for v in range(6):
        rmse_v = float(np.sqrt(np.mean((traj[:, v, :] - mean_pred[:, v, :]) ** 2)))
        tot_v = float(np.mean(total_var[:, v, :]))
        status = "Gap (Resistance Drift)" if v in (3, 4) else "Observed Visit"
        print(f"  Visit {v+1} ({status:22s} | dt={int(dt_weeks[v])}w) -> RMSE: {rmse_v:.3f} | Total Calibrated Var: {tot_v:.4f}")

if __name__ == "__main__":
    run_tumor_evolution_benchmark()
