"""
Experiment 4: Irregular Longitudinal Oncology Follow-Up Trajectories
Evaluates time-aware GRU with MC Dropout (p_drop=0.25, T=50) across L=6 clinical visits
with prolonged follow-up gaps at Visits 4 (delta_tau = 6 weeks) and 5 (delta_tau = 12 weeks).
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler


class TimeAwareMCGRU(nn.Module):
    """Recurrent trajectory model ingesting covariates, observation mask, and elapsed gap delta_tau."""

    def __init__(self, feature_dim: int, hidden_dim: int = 48, p_drop: float = 0.25):
        super().__init__()
        self.gru = nn.GRU(input_size=feature_dim * 2 + 1, hidden_size=hidden_dim, batch_first=True)
        self.drop = nn.Dropout(p_drop)
        self.head = nn.Linear(hidden_dim, feature_dim)

    def forward(self, x_seq: torch.Tensor, mask_seq: torch.Tensor, dt_seq: torch.Tensor):
        inp = torch.cat([x_seq, mask_seq, dt_seq], dim=-1)
        out, _ = self.gru(inp)
        return self.head(self.drop(out))


def build_longitudinal_cohort(n_patients: int = 200, visits: int = 6):
    data = load_breast_cancer()
    scaler = StandardScaler()
    base = scaler.fit_transform(data.data[:n_patients, :10]).astype(np.float32)

    rng = np.random.default_rng(42)
    trajectories = np.zeros((n_patients, visits, base.shape[1]), dtype=np.float32)
    dt_weeks = np.array([1.0, 1.0, 1.0, 6.0, 12.0, 1.0], dtype=np.float32)

    current = base.copy()
    for v in range(visits):
        drift = 0.04 * dt_weeks[v] * rng.normal(0.2, 1.0, size=base.shape).astype(np.float32)
        current = current + drift
        trajectories[:, v, :] = current

    # Visits 4 and 5 (indices 3 and 4) are unmeasured prolonged gaps
    obs_mask = np.ones_like(trajectories, dtype=np.float32)
    obs_mask[:, 3, :] = 0.0
    obs_mask[:, 4, :] = 0.0

    dt_tensor = np.broadcast_to(dt_weeks[None, :, None], (n_patients, visits, 1)).copy()
    return trajectories, obs_mask, dt_tensor, dt_weeks


def run_longitudinal_experiment():
    np.random.seed(42)
    torch.manual_seed(42)

    traj, mask, dt, dt_weeks = build_longitudinal_cohort(n_patients=200, visits=6)
    x_obs = traj * mask

    model = TimeAwareMCGRU(feature_dim=traj.shape[2], hidden_dim=48, p_drop=0.25)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    x_t = torch.tensor(x_obs)
    y_t = torch.tensor(traj)
    m_t = torch.tensor(mask)
    dt_t = torch.tensor(dt / 12.0)

    model.train()
    for _ in range(300):
        pred = model(x_t, m_t, dt_t)
        loss = ((pred - y_t) ** 2 * m_t).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # T = 50 stochastic passes
    model.train()
    with torch.no_grad():
        preds = torch.stack([model(x_t, m_t, dt_t) for _ in range(50)], dim=0).numpy()

    mean_pred = preds.mean(axis=0)
    epistemic_var = preds.var(axis=0, ddof=1)

    print("Longitudinal Oncology Trajectory Error vs. Epistemic Variance:")
    for v in range(6):
        rmse_v = float(np.sqrt(np.mean((traj[:, v, :] - mean_pred[:, v, :]) ** 2)))
        var_v = float(np.mean(epistemic_var[:, v, :]))
        status = "Missing (Prolonged Gap)" if v in (3, 4) else "Observed"
        print(f"  Visit {v+1} ({status:23s} | dt={int(dt_weeks[v]):2d}w) -> RMSE: {rmse_v:.3f} | Mean Epistemic Var: {var_v:.4f}")


if __name__ == "__main__":
    run_longitudinal_experiment()

