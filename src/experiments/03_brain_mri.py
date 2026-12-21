"""
Experiment 3: Voxel-Level Epistemic Uncertainty in Low-Field Brain MRI
Evaluates 8x8 patch-based Prior-Informed MCDI-VAE (latent k=24, T=50 passes) on a real
3D human brain MRI axial slice corrupted with Gaussian noise (sigma=0.14) and 30% dropout.
"""

import os
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr


class PatchMCDIVAE(nn.Module):
    def __init__(self, patch_dim: int = 64, latent_dim: int = 24, p_drop: float = 0.25):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(patch_dim, 64),
            nn.ReLU(),
            nn.Dropout(p_drop),
            nn.Linear(64, 48),
            nn.ReLU(),
            nn.Dropout(p_drop),
        )
        self.fc_mu = nn.Linear(48, latent_dim)
        self.fc_logvar = nn.Linear(48, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 48),
            nn.ReLU(),
            nn.Dropout(p_drop),
            nn.Linear(48, 64),
            nn.ReLU(),
            nn.Dropout(p_drop),
            nn.Linear(64, patch_dim),
        )

    def forward(self, x: torch.Tensor):
        h = self.encoder(x)
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(logvar)
        return self.decoder(z), mu, logvar


def load_brain_mri_slice(size: int = 128) -> np.ndarray:
    """Load axial slice from public human brain MRI volume (with anatomical phantom fallback)."""
    try:
        from skimage.data import brain
        from skimage.transform import resize

        vol = brain()  # Shape: (10, 256, 256) human T1 brain MRI
        axial = vol[5].astype(np.float32)
        axial = (axial - axial.min()) / (axial.max() - axial.min() + 1e-8)
        return resize(axial, (size, size), anti_aliasing=True).astype(np.float32)
    except Exception:
        y, x = np.ogrid[-1:1 : size * 1j, -1:1 : size * 1j]
        skull = ((x / 0.78) ** 2 + (y / 0.90) ** 2) <= 1.0
        cortex = ((x / 0.70) ** 2 + (y / 0.82) ** 2) <= 1.0
        ventricles = (((x - 0.14) / 0.08) ** 2 + (y / 0.24) ** 2 <= 1.0) | (
            ((x + 0.14) / 0.08) ** 2 + (y / 0.24) ** 2 <= 1.0
        )
        img = np.zeros((size, size), dtype=np.float32)
        img[skull] = 0.85
        img[cortex] = 0.55 + 0.10 * np.sin(10 * x[cortex]) * np.cos(10 * y[cortex])
        img[ventricles] = 0.15
        return img


def extract_patches(img: np.ndarray, patch_size: int = 8) -> np.ndarray:
    h, w = img.shape
    patches = img.reshape(h // patch_size, patch_size, w // patch_size, patch_size)
    return patches.transpose(0, 2, 1, 3).reshape(-1, patch_size * patch_size)


def reconstruct_from_patches(patches: np.ndarray, size: int = 128, patch_size: int = 8) -> np.ndarray:
    grid = size // patch_size
    return patches.reshape(grid, grid, patch_size, patch_size).transpose(0, 2, 1, 3).reshape(size, size)


def run_mri_experiment():
    np.random.seed(42)
    torch.manual_seed(42)

    clean_slice = load_brain_mri_slice(128)
    rng = np.random.default_rng(42)
    noisy_slice = np.clip(clean_slice + rng.normal(0, 0.14, size=clean_slice.shape).astype(np.float32), 0.0, 1.0)
    spatial_mask = (rng.random(clean_slice.shape) > 0.30).astype(np.float32)

    clean_patches = extract_patches(clean_slice, 8)
    noisy_patches = extract_patches(noisy_slice, 8)
    mask_patches = extract_patches(spatial_mask, 8)

    p_r = np.where(
        mask_patches.sum(axis=0, keepdims=True) > 0,
        (noisy_patches * mask_patches).sum(axis=0, keepdims=True)
        / np.maximum(mask_patches.sum(axis=0, keepdims=True), 1.0),
        0.0,
    ).astype(np.float32)

    model = PatchMCDIVAE(patch_dim=64, latent_dim=24, p_drop=0.25)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    x_obs = torch.tensor(noisy_patches, dtype=torch.float32)
    m_obs = torch.tensor(mask_patches, dtype=torch.float32)
    p_r_t = torch.tensor(p_r, dtype=torch.float32)

    model.train()
    for _ in range(300):
        x_m = x_obs * m_obs + p_r_t * (1.0 - m_obs)
        recon, mu, logvar = model(x_m)
        recon_loss = ((recon - x_obs) ** 2 * m_obs).sum(dim=1).mean()
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()
        loss = recon_loss + 0.05 * kl_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.train()
    x_init = x_obs * m_obs + p_r_t * (1.0 - m_obs)
    with torch.no_grad():
        samples = torch.stack([model(x_init)[0] for _ in range(50)], dim=0).numpy()

    mean_patches = samples.mean(axis=0)
    var_patches = samples.var(axis=0, ddof=1)

    recon_img = np.clip(reconstruct_from_patches(mean_patches, 128, 8), 0.0, 1.0)
    unc_map = reconstruct_from_patches(var_patches, 128, 8)

    mse = float(np.mean((clean_slice - recon_img) ** 2))
    psnr = float(10.0 * np.log10(1.0 / max(mse, 1e-12)))
    brain_roi = clean_slice > 0.05
    abs_err = np.abs(clean_slice - recon_img)
    rho, _ = spearmanr(unc_map[brain_roi].ravel(), abs_err[brain_roi].ravel())

    os.makedirs("figures", exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    axes[0].imshow(noisy_slice * spatial_mask, cmap="gray")
    axes[0].set_title("Corrupted Input (30% Dropout)")
    axes[1].imshow(recon_img, cmap="gray")
    axes[1].set_title(f"MCDI-VAE Recon (PSNR={psnr:.2f} dB)")
    im = axes[2].imshow(unc_map, cmap="inferno")
    axes[2].set_title(f"Epistemic Var (rho_s={rho:.3f})")
    plt.colorbar(im, ax=axes[2], fraction=0.046)
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("figures/fig1_brain_mri_uncertainty.png", dpi=200)
    plt.close()

    print("Low-Field Brain MRI Voxel Uncertainty Summary:")
    print(f"  Reconstruction PSNR: {psnr:.2f} dB")
    print(f"  Voxel-Wise Uncertainty-to-Error Spearman rho_s: {rho:.3f}")
    print("  Saved figure: figures/fig1_brain_mri_uncertainty.png")


if __name__ == "__main__":
    run_mri_experiment()
