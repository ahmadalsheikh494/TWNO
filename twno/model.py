"""Tilt-Wave Neural Operator (TWNO).

TWNO decomposes each normalized input free-surface field into:
  1) an affine tilt plane beta0 + beta_x*x + beta_y*y, and
  2) an orthogonal non-planar wave residual.

A small tilt branch predicts the next affine coefficients from the five recent
planes plus the six known (ax,ay) forcing states. A local-spectral neural
operator predicts only the wave residual. The residual output is explicitly
projected away from the affine subspace before reconstruction.

No extra physical information is used relative to the vanilla baselines: all
features are deterministic transforms of the same 20 input channels.
"""
from __future__ import annotations
from types import SimpleNamespace
import torch
import torch.nn as nn
import torch.nn.functional as F

class SpectralConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        scale = 1.0 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )
        self.weights2 = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )

    @staticmethod
    def compl_mul2d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bixy,ioxy->boxy", x, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute spectral products in full precision."""
        b, _, h, w = x.shape
        input_dtype = x.dtype

        # Explicitly disable autocast only for FFT and complex multiplication.
        # This works for CUDA and CPU and preserves gradients.
        with torch.autocast(device_type=x.device.type, enabled=False):
            x32 = x.float()
            x_ft = torch.fft.rfft2(x32)
            out_ft = torch.zeros(
                b, self.out_channels, h, w // 2 + 1,
                dtype=torch.cfloat, device=x.device,
            )
            m1 = min(self.modes1, h // 2)
            m2 = min(self.modes2, w // 2 + 1)
            out_ft[:, :, :m1, :m2] = self.compl_mul2d(
                x_ft[:, :, :m1, :m2], self.weights1[:, :, :m1, :m2]
            )
            out_ft[:, :, -m1:, :m2] = self.compl_mul2d(
                x_ft[:, :, -m1:, :m2], self.weights2[:, :, :m1, :m2]
            )
            y = torch.fft.irfft2(out_ft, s=(h, w))

        return y.to(dtype=input_dtype)



MODEL_NAME = "twno"
SCRIPT_VERSION = "1.0.0-tilt-wave-matched-capacity"
TARGET_PARAMS = 2_643_613
TOLERANCE = 0.05
WIDTH = 47
MODES = 12
LAYERS = 4
TILT_HIDDEN = 256


class LocalSpectralLayer(nn.Module):
    def __init__(self, width: int, modes: int, dropout: float) -> None:
        super().__init__()
        self.spectral = SpectralConv2d(width, width, modes, modes)
        self.pointwise = nn.Conv2d(width, width, 1)
        self.depthwise = nn.Conv2d(width, width, 5, padding=2, groups=width, padding_mode="reflect")
        self.local_mix = nn.Conv2d(width, width, 1)
        self.norm = nn.GroupNorm(1, width)
        self.dropout = nn.Dropout2d(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local = self.local_mix(self.depthwise(x))
        y = self.spectral(x) + self.pointwise(x) + local
        return self.dropout(F.gelu(self.norm(y)))


class TWNO2d(nn.Module):
    def __init__(self, dropout: float = 0.1) -> None:
        super().__init__()
        # Five affine states = 15 scalars, six forcing pairs = 12 scalars.
        self.tilt_net = nn.Sequential(
            nn.Linear(27, TILT_HIDDEN), nn.GELU(),
            nn.Linear(TILT_HIDDEN, TILT_HIDDEN), nn.GELU(),
            nn.Linear(TILT_HIDDEN, 3),
        )
        # Residual branch input: 5 residual fields + 12 motion + mask + x,y
        # + 15 broadcast affine-history coefficients = 35 channels.
        self.lift = nn.Conv2d(35, WIDTH, 1)
        self.blocks = nn.ModuleList([
            LocalSpectralLayer(WIDTH, MODES, dropout) for _ in range(LAYERS)
        ])
        self.project = nn.Sequential(
            nn.Conv2d(WIDTH, 2 * WIDTH, 1), nn.GELU(), nn.Conv2d(2 * WIDTH, 1, 1)
        )

    @staticmethod
    def fit_plane(fields: torch.Tensor, mask: torch.Tensor, xcoord: torch.Tensor, ycoord: torch.Tensor) -> torch.Tensor:
        """Masked least-squares affine fit. fields=(B,T,H,W), returns beta=(B,T,3)."""
        B, T, H, W = fields.shape
        ones = torch.ones_like(xcoord)
        phi = torch.stack([ones, xcoord, ycoord], dim=-1).reshape(B, H * W, 3)
        w = mask.reshape(B, H * W)
        f = fields.reshape(B, T, H * W)
        A = torch.einsum("bni,bn,bnj->bij", phi, w, phi)
        rhs = torch.einsum("bni,bn,btn->bti", phi, w, f)
        eye = torch.eye(3, dtype=fields.dtype, device=fields.device)[None]
        A = A + 1e-5 * eye
        A = A[:, None].expand(B, T, 3, 3)
        beta = torch.linalg.solve(A, rhs[..., None]).squeeze(-1)
        return beta

    @staticmethod
    def plane_from_beta(beta: torch.Tensor, xcoord: torch.Tensor, ycoord: torch.Tensor) -> torch.Tensor:
        return (
            beta[..., 0, None, None]
            + beta[..., 1, None, None] * xcoord[:, None]
            + beta[..., 2, None, None] * ycoord[:, None]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] != 20:
            raise ValueError(f"TWNO expects 20 channels, found {x.shape[1]}")
        # Standard channel order from build_model_input:
        # 0:5 heights, 5:17 forcing, 17 mask, 18 x, 19 y.
        heights = x[:, 0:5]
        motion = x[:, 5:17]
        mask = x[:, 17:18]
        xcoord = x[:, 18]
        ycoord = x[:, 19]

        beta_hist = self.fit_plane(heights, mask[:, 0], xcoord, ycoord)  # (B,5,3)
        planes = self.plane_from_beta(beta_hist, xcoord, ycoord)
        residual_hist = (heights - planes) * mask

        # Motion channels are spatially broadcast; averaging recovers the 12 scalars.
        motion_vec = motion.mean(dim=(-2, -1))
        tilt_in = torch.cat([beta_hist.reshape(x.shape[0], -1), motion_vec], dim=1)
        beta_next = self.tilt_net(tilt_in)
        tilt_next = self.plane_from_beta(beta_next[:, None, :], xcoord, ycoord)[:, 0:1]

        # Give the wave branch the recent plane state too, but no new information.
        beta_maps = beta_hist.reshape(x.shape[0], 15, 1, 1).expand(-1, -1, x.shape[-2], x.shape[-1])
        wave_in = torch.cat([residual_hist, motion, mask, x[:, 18:20], beta_maps], dim=1)
        z = self.lift(wave_in)
        for block in self.blocks:
            z = block(z)
        wave = self.project(z)

        # Hard orthogonalization: the wave branch may not carry a constant/x/y plane.
        wave_beta = self.fit_plane(wave, mask[:, 0], xcoord, ycoord)
        wave_plane = self.plane_from_beta(wave_beta, xcoord, ycoord)
        wave_orth = (wave - wave_plane) * mask

        return tilt_next + wave_orth


def build_model(cfg) -> nn.Module:
    in_channels = 3 * cfg.input_frames + 5
    if in_channels != 20 or not cfg.include_mask or not cfg.include_coordinates:
        raise ValueError("TWNO benchmark requires 5 heights + 12 motion + mask + x/y = 20 channels.")
    model = TWNO2d(dropout=cfg.dropout)
    n = sum(p.numel() for p in model.parameters())
    if abs(n - TARGET_PARAMS) / TARGET_PARAMS > TOLERANCE:
        raise RuntimeError(f"Parameter budget mismatch: {n:,} vs target {TARGET_PARAMS:,}")
    return model


def run_self_test() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = SimpleNamespace(input_frames=5, include_mask=True, include_coordinates=True, dropout=0.0)
    model = build_model(cfg).to(device)
    n = sum(p.numel() for p in model.parameters())
    x = torch.randn(1, 20, 64, 64, device=device)
    gy, gx = torch.meshgrid(torch.linspace(0,1,64,device=device), torch.linspace(0,1,64,device=device), indexing="ij")
    x[:,17] = 1.0; x[:,18] = gx; x[:,19] = gy
    y = model(x)
    if not torch.isfinite(y).all():
        raise RuntimeError("TWNO produced non-finite values")
    y.square().mean().backward()
    print(f"{MODEL_NAME} self-test passed | params={n:,} | output={tuple(y.shape)} | device={device}")
