"""
Experiment 1: Prior-Informed MCDI-VAE Clinical Tabular Calibration & Sparsification
Benchmark: UCI Cleveland Heart Disease (N=297 complete records, 5-fold CV, 25% MCAR, T=50 passes)
"""

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import norm, spearmanr
from sklearn.datasets import fetch_openml
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class MCDIVAE(nn.Module):
    """Variational Missing-Data Autoencoder with Monte Carlo Dropout."""

    def __init__(self, input_dim: int, hidden_dim: int = 64, latent_dim: int = 16, p_drop: float = 0.25):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p_drop),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p_drop),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p_drop),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p_drop),
            nn.Linear(hidden_dim, input_dim),
        )

    def encode(self, x_m: torch.Tensor):
        h = self.encoder(x_m)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def forward(self, x_m: torch.Tensor):
        mu, logvar = self.encode(x_m)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar


def masked_elbo_loss(recon, x_true, mask, mu, logvar, beta: float = 0.1):
    """Masked reconstruction loss strictly over observed entries + KL divergence."""
    recon_loss = ((recon - x_true) ** 2 * mask).sum(dim=1).mean()
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()
    return recon_loss + beta * kl_loss


def compute_ause(abs_errors: np.ndarray, uncertainties: np.ndarray) -> float:
    """Area Under the Sparsification Error curve (oracle-normalized)."""
    n = len(abs_errors)
    fractions = np.linspace(0, 0.9, 50)
    order_est = np.argsort(-uncertainties)
    order_orc = np.argsort(-abs_errors)

    brier_est, brier_orc = [], []
    base_err = np.mean(abs_errors)
    for f in fractions:
        k = int(f * n)
        brier_est.append(np.mean(abs_errors[order_est[k:]]) / base_err)
        brier_orc.append(np.mean(abs_errors[order_orc[k:]]) / base_err)
    return float(np.trapezoid(np.array(brier_est) - np.array(brier_orc), fractions))


def run_benchmark():
    set_seed(42)
    heart = fetch_openml(data_id=43612, as_frame=True, parser="auto")
    df = heart.data.select_dtypes(include=[np.number]).dropna().iloc[:297]
    X_raw = df.to_numpy(dtype=np.float32)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    metrics = {"rmse": [], "nll": [], "picp": [], "spearman": [], "ause": []}

    for fold, (train_idx, val_idx) in enumerate(kf.split(X_raw), 1):
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_raw[train_idx])
        X_val = scaler.transform(X_raw[val_idx])

        rng = np.random.default_rng(100 + fold)
        val_mask = (rng.random(X_val.shape) > 0.25).astype(np.float32)

        # Fold-safe empirical prior computed strictly on training fold
        p_r = X_train.mean(axis=0, keepdims=True)
        X_val_init = X_val * val_mask + p_r * (1.0 - val_mask)

        model = MCDIVAE(input_dim=X_train.shape[1])
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

        X_tr_tensor = torch.tensor(X_train, dtype=torch.float32)
        p_r_tensor = torch.tensor(p_r, dtype=torch.float32)

        model.train()
        for _ in range(250):
            dyn_mask = torch.bernoulli(torch.full_like(X_tr_tensor, 0.75))
            x_m = X_tr_tensor * dyn_mask + p_r_tensor * (1.0 - dyn_mask)
            recon, mu, logvar = model(x_m)
            loss = masked_elbo_loss(recon, X_tr_tensor, dyn_mask, mu, logvar, beta=0.1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # T = 50 stochastic MC Dropout forward passes (keep train() active for dropout)
        model.train()
        X_val_t = torch.tensor(X_val_init, dtype=torch.float32)
        with torch.no_grad():
            preds = torch.stack([model(X_val_t)[0] for _ in range(50)], dim=0).numpy()

        mean_pred = preds.mean(axis=0)
        epistemic_var = preds.var(axis=0, ddof=1) + 1e-6

        missing = val_mask == 0
        y_true = X_val[missing]
        y_hat = mean_pred[missing]
        var_hat = epistemic_var[missing]
        std_hat = np.sqrt(var_hat)

        rmse = float(np.sqrt(np.mean((y_true - y_hat) ** 2)))
        nll = float(-np.mean(norm.logpdf(y_true, loc=y_hat, scale=std_hat)))
        picp = float(np.mean(np.abs(y_true - y_hat) <= 1.96 * std_hat))
        rho, _ = spearmanr(var_hat, np.abs(y_true - y_hat))
        ause = compute_ause(np.abs(y_true - y_hat), var_hat)

        metrics["rmse"].append(rmse)
        metrics["nll"].append(nll)
        metrics["picp"].append(picp)
        metrics["spearman"].append(float(rho))
        metrics["ause"].append(ause)

    print("Prior-Informed MCDI-VAE (5-Fold CV Summary):")
    for k, vals in metrics.items():
        print(f"  {k.upper()}: {np.mean(vals):.3f} ± {np.std(vals):.3f}")


if __name__ == "__main__":
    run_benchmark()

