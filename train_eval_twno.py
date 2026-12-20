"""Train and evaluate the Tilt-Wave Neural Operator on surface-height sequences."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


from twno.model import MODEL_NAME, SCRIPT_VERSION, build_model, run_self_test

NON_FLUID = -999.0
EPS = 1e-8
CHECKPOINT_FILENAME = "best_twno.pt"
HISTORY_FILENAME = "training_history_twno.csv"


@dataclass
class RunConfig:
    dataset: str
    output: str
    split_file: str
    lhs_csv: Optional[str]
    sim_pattern: str
    n_simulations: int
    frames_per_sim: int
    height_dt: float
    input_frames: int
    train_count: int
    val_count: int
    test_count: int
    split_seed: int
    seeds: List[int]
    epochs: int
    patience: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    grad_clip: float
    dropout: float
    num_workers: int
    device: str
    amp: bool
    include_mask: bool
    include_coordinates: bool
    mode: str


@dataclass
class Simulation:
    sim_idx: int
    heights: np.ndarray       # (T,H,W), float32, NON_FLUID outside fluid
    masks: np.ndarray         # (T,H,W), bool
    motion: np.ndarray        # (T,2), aligned ax, ay
    times: np.ndarray         # (T,)


@dataclass
class ScalarStats:
    mean: float
    std: float


@dataclass
class VectorStats:
    mean: np.ndarray
    std: np.ndarray


# -----------------------------------------------------------------------------
# Reproducibility and I/O
# -----------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x)



def resolve_output_dir(requested: str) -> Path:
    """Keep run outputs under a dedicated model directory."""
    p = Path(requested)
    return p if p.name.lower() == MODEL_NAME else p / MODEL_NAME


def atomic_torch_save(payload: object, path: Path) -> None:
    """Write a checkpoint atomically to avoid partial/cross-process reads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def safe_torch_load(path: Path, map_location: torch.device):
    return torch.load(path, map_location=map_location, weights_only=True)

def validate_checkpoint_identity(checkpoint: object, path: Path) -> dict:
    if not isinstance(checkpoint, dict):
        raise RuntimeError(f"Checkpoint {path} is not a dictionary.")
    actual = checkpoint.get("model_name")
    if actual != MODEL_NAME:
        raise RuntimeError(
            f"Wrong checkpoint type at {path}: expected '{MODEL_NAME}', found '{actual}'. "
        )
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict) or not state:
        raise RuntimeError(f"Checkpoint {path} has no valid model_state_dict.")
    return checkpoint


def load_trained_model(cfg: RunConfig, checkpoint_path: Path, device: torch.device):
    print(f"Loading {MODEL_NAME} checkpoint: {checkpoint_path}")
    checkpoint = validate_checkpoint_identity(
        safe_torch_load(checkpoint_path, device), checkpoint_path
    )
    model = build_model(cfg).to(device)
    try:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Checkpoint architecture mismatch for {checkpoint_path}. "
            f"Checkpoint model_name={checkpoint.get('model_name')}; expected {MODEL_NAME}.\n{exc}"
        ) from exc
    model.eval()
    return model, checkpoint


def simulation_dir(cfg: RunConfig, sim_idx: int) -> Path:
    return Path(cfg.dataset) / cfg.sim_pattern.format(sim_idx)


def discover_simulations(cfg: RunConfig) -> List[int]:
    found = [i for i in range(cfg.n_simulations) if simulation_dir(cfg, i).is_dir()]
    if len(found) != cfg.n_simulations:
        raise FileNotFoundError(
            f"Expected {cfg.n_simulations} simulation folders, found {len(found)}. "
            f"First missing indices: {[i for i in range(cfg.n_simulations) if i not in found][:10]}"
        )
    return found


def create_or_load_split(cfg: RunConfig, indices: Sequence[int]) -> Dict[str, List[int]]:
    path = Path(cfg.split_file)
    if path.exists():
        split = json.loads(path.read_text(encoding="utf-8"))
    else:
        if cfg.train_count + cfg.val_count + cfg.test_count != len(indices):
            raise ValueError("train_count + val_count + test_count must equal the number of simulations")
        rng = np.random.default_rng(cfg.split_seed)
        perm = rng.permutation(np.asarray(indices, dtype=int)).tolist()
        split = {
            "train": perm[: cfg.train_count],
            "validation": perm[cfg.train_count : cfg.train_count + cfg.val_count],
            "test": perm[cfg.train_count + cfg.val_count :],
            "split_seed": cfg.split_seed,
        }
        save_json(path, split)

    train = list(map(int, split["train"]))
    val = list(map(int, split["validation"]))
    test = list(map(int, split["test"]))
    if set(train) & set(val) or set(train) & set(test) or set(val) & set(test):
        raise ValueError("Split file contains overlapping simulation indices")
    if sorted(train + val + test) != sorted(indices):
        raise ValueError("Split file does not contain every discovered simulation exactly once")
    print(f"Fixed split: train={len(train)}, validation={len(val)}, untouched test={len(test)}")
    return {"train": train, "validation": val, "test": test}


# -----------------------------------------------------------------------------
# Correct data loading and motion alignment
# -----------------------------------------------------------------------------

def load_height_sequence(folder: Path, frames_per_sim: int) -> Tuple[np.ndarray, np.ndarray]:
    frames: List[np.ndarray] = []
    for k in range(frames_per_sim):
        path = folder / f"height_{k:04d}.npy"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}")
        arr = np.asarray(np.load(path), dtype=np.float32)
        if arr.shape != (64, 64):
            raise ValueError(f"Unexpected height shape {arr.shape} in {path}")
        arr = np.nan_to_num(arr, nan=NON_FLUID, posinf=NON_FLUID, neginf=NON_FLUID)
        frames.append(arr)
    heights = np.stack(frames, axis=0)
    masks = np.abs(heights - NON_FLUID) > 1e-6
    return heights, masks


def align_motion_to_height_times(
    motion_raw: np.ndarray,
    height_times: np.ndarray,
    source_name: str,
) -> np.ndarray:
    """Use col 0 as time and cols 1,2 as ax,ay; interpolate to height times."""
    motion_raw = np.asarray(motion_raw, dtype=np.float64)
    if motion_raw.ndim != 2 or motion_raw.shape[1] < 3:
        raise ValueError(f"{source_name}: motion.npy must have at least 3 columns [time, ax, ay]")
    t = motion_raw[:, 0]
    a = motion_raw[:, [1, 2]]
    finite = np.isfinite(t) & np.all(np.isfinite(a), axis=1)
    t, a = t[finite], a[finite]
    order = np.argsort(t)
    t, a = t[order], a[order]
    t_unique, unique_idx = np.unique(t, return_index=True)
    a = a[unique_idx]
    t = t_unique
    if len(t) < 2:
        raise ValueError(f"{source_name}: insufficient motion timestamps")
    if height_times[0] < t[0] - 1e-8 or height_times[-1] > t[-1] + 1e-8:
        raise ValueError(
            f"{source_name}: height times [{height_times[0]}, {height_times[-1]}] "
            f"fall outside motion times [{t[0]}, {t[-1]}]"
        )
    aligned = np.column_stack([
        np.interp(height_times, t, a[:, 0]),
        np.interp(height_times, t, a[:, 1]),
    ]).astype(np.float32)
    return aligned


def load_simulation(cfg: RunConfig, sim_idx: int) -> Simulation:
    folder = simulation_dir(cfg, sim_idx)
    heights, masks = load_height_sequence(folder, cfg.frames_per_sim)
    times = np.arange(cfg.frames_per_sim, dtype=np.float32) * cfg.height_dt
    motion_path = folder / "motion.npy"
    if not motion_path.exists():
        raise FileNotFoundError(f"Missing {motion_path}")
    raw_motion = np.load(motion_path)
    motion = align_motion_to_height_times(raw_motion, times, str(motion_path))
    return Simulation(sim_idx, heights, masks, motion, times)


def load_split_simulations(cfg: RunConfig, indices: Sequence[int], label: str) -> List[Simulation]:
    sims: List[Simulation] = []
    for n, idx in enumerate(indices, start=1):
        sims.append(load_simulation(cfg, idx))
        if n % 20 == 0 or n == len(indices):
            print(f"Loaded {label}: {n}/{len(indices)} simulations")
    return sims


# -----------------------------------------------------------------------------
# Training-only normalization
# -----------------------------------------------------------------------------

def compute_height_stats(train_sims: Sequence[Simulation]) -> ScalarStats:
    count = 0
    total = 0.0
    total_sq = 0.0
    for sim in train_sims:
        vals = sim.heights[sim.masks].astype(np.float64)
        count += vals.size
        total += vals.sum()
        total_sq += np.square(vals).sum()
    mean = total / max(count, 1)
    var = max(total_sq / max(count, 1) - mean * mean, EPS)
    return ScalarStats(float(mean), float(math.sqrt(var)))


def compute_motion_stats(train_sims: Sequence[Simulation]) -> VectorStats:
    all_motion = np.concatenate([s.motion for s in train_sims], axis=0).astype(np.float64)
    mean = all_motion.mean(axis=0)
    std = all_motion.std(axis=0)
    std = np.maximum(std, EPS)
    return VectorStats(mean.astype(np.float32), std.astype(np.float32))


def compute_mean_field(train_sims: Sequence[Simulation]) -> np.ndarray:
    h, w = train_sims[0].heights.shape[-2:]
    acc = np.zeros((h, w), dtype=np.float64)
    cnt = np.zeros((h, w), dtype=np.float64)
    for sim in train_sims:
        acc += np.where(sim.masks, sim.heights, 0.0).sum(axis=0)
        cnt += sim.masks.sum(axis=0)
    return np.divide(acc, np.maximum(cnt, 1.0)).astype(np.float32)


# -----------------------------------------------------------------------------
# Dataset and identical input encoding for TWNO
# -----------------------------------------------------------------------------

def coordinate_channels(h: int, w: int) -> np.ndarray:
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    return np.stack([xx, yy], axis=0)


def build_model_input(
    frames: np.ndarray,
    masks: np.ndarray,
    motion_window: np.ndarray,
    height_stats: ScalarStats,
    motion_stats: VectorStats,
    include_mask: bool,
    include_coordinates: bool,
) -> np.ndarray:
    """Stack 5 heights + 6*(ax,ay) broadcast channels + optional mask/coords."""
    z = (frames.astype(np.float32) - height_stats.mean) / height_stats.std
    z = np.where(masks, z, 0.0).astype(np.float32)
    channels: List[np.ndarray] = [z]
    m = (motion_window.astype(np.float32) - motion_stats.mean[None]) / motion_stats.std[None]
    h, w = frames.shape[-2:]
    m_channels = np.repeat(m.reshape(-1, 1, 1), h, axis=1)
    m_channels = np.repeat(m_channels, w, axis=2)
    channels.append(m_channels.astype(np.float32))
    if include_mask:
        channels.append(masks[-1:].astype(np.float32))
    if include_coordinates:
        channels.append(coordinate_channels(h, w))
    return np.concatenate(channels, axis=0)


class FiveToOneDataset(Dataset):
    def __init__(
        self,
        simulations: Sequence[Simulation],
        height_stats: ScalarStats,
        motion_stats: VectorStats,
        input_frames: int,
        include_mask: bool,
        include_coordinates: bool,
    ) -> None:
        self.sims = list(simulations)
        self.hstats = height_stats
        self.mstats = motion_stats
        self.input_frames = input_frames
        self.include_mask = include_mask
        self.include_coordinates = include_coordinates
        self.samples: List[Tuple[int, int]] = []
        for local_idx, sim in enumerate(self.sims):
            for start in range(0, len(sim.heights) - input_frames):
                self.samples.append((local_idx, start))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, item: int) -> Dict[str, torch.Tensor]:
        local_idx, start = self.samples[item]
        sim = self.sims[local_idx]
        end = start + self.input_frames
        x_np = build_model_input(
            sim.heights[start:end],
            sim.masks[start:end],
            sim.motion[start : end + 1],
            self.hstats,
            self.mstats,
            self.include_mask,
            self.include_coordinates,
        )
        target = sim.heights[end]
        mask = sim.masks[end]
        y = ((target - self.hstats.mean) / self.hstats.std).astype(np.float32)
        y = np.where(mask, y, 0.0)[None]
        return {
            "x": torch.from_numpy(x_np),
            "y": torch.from_numpy(y),
            "mask": torch.from_numpy(mask.astype(np.float32)[None]),
            "sim_idx": torch.tensor(sim.sim_idx, dtype=torch.long),
            "start": torch.tensor(start, dtype=torch.long),
        }


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    denom = mask.sum().clamp_min(1.0)
    return (((pred - target) ** 2) * mask).sum() / denom


def physical_prediction(pred_norm: torch.Tensor, stats: ScalarStats) -> torch.Tensor:
    return pred_norm * stats.std + stats.mean


def field_metrics(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    p = pred[mask].astype(np.float64)
    g = target[mask].astype(np.float64)
    if p.size == 0:
        return {"mae": np.nan, "rmse": np.nan, "corr": np.nan, "std_pred": np.nan, "std_gt": np.nan}
    diff = p - g
    sp, sg = np.std(p), np.std(g)
    corr = np.corrcoef(p, g)[0, 1] if sp > 1e-12 and sg > 1e-12 else np.nan
    return {
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "corr": float(corr),
        "std_pred": float(sp),
        "std_gt": float(sg),
    }


def aggregate_rows(df: pd.DataFrame, group_cols: Sequence[str]) -> pd.DataFrame:
    metrics = ["mae", "rmse", "corr", "std_pred", "std_gt"]
    return df.groupby(list(group_cols), as_index=False)[metrics].mean()


# -----------------------------------------------------------------------------
# Training and validation
# -----------------------------------------------------------------------------

def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, seed: int, cfg: RunConfig) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=cfg.num_workers > 0,
        generator=generator,
    )


def validate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    hstats: ScalarStats,
    amp: bool,
) -> Tuple[float, float]:
    model.eval()
    losses: List[float] = []
    maes: List[float] = []
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            # Full float32 is intentional for TWNO training/evaluation.
            # PyTorch GradScaler cannot unscale gradients of complex spectral
            # parameters on some CUDA builds. Keeping the complete TWNO in
            # float32 avoids both that failure and half-precision cuFFT limits.
            pred = model(x)
            loss = masked_mse(pred, y, mask)
            losses.append(float(loss.item()))
            pred_phys = physical_prediction(pred, hstats)
            target_phys = physical_prediction(y, hstats)
            mae = (torch.abs(pred_phys - target_phys) * mask).sum() / mask.sum().clamp_min(1.0)
            maes.append(float(mae.item()))
    return float(np.mean(losses)), float(np.mean(maes))


def train_seed(
    cfg: RunConfig,
    seed: int,
    train_ds: Dataset,
    val_ds: Dataset,
    hstats: ScalarStats,
    mstats: VectorStats,
    split: Dict[str, List[int]],
    device: torch.device,
) -> Path:
    set_seed(seed)
    seed_dir = Path(cfg.output) / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    best_path = seed_dir / CHECKPOINT_FILENAME

    model = build_model(cfg).to(device)
    print(f"Seed {seed}: {sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable parameters")
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=8)

    train_loader = make_loader(train_ds, cfg.batch_size, True, seed, cfg)
    val_loader = make_loader(val_ds, cfg.batch_size, False, seed, cfg)

    best_val = float("inf")
    stale = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        epoch_losses: List[float] = []
        started = time.perf_counter()
        for batch in train_loader:
            x = batch["x"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            # TWNO uses complex-valued spectral weights. Full float32 is used
            # deliberately because CUDA GradScaler does not support unscaling
            # ComplexFloat gradients on all supported PyTorch installations.
            pred = model(x)
            loss = masked_mse(pred, y, mask)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            epoch_losses.append(float(loss.item()))

        val_loss, val_mae = validate_model(model, val_loader, device, hstats, cfg.amp)
        scheduler.step(val_mae)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(epoch_losses)),
            "val_loss": val_loss,
            "val_mae": val_mae,
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": time.perf_counter() - started,
        }
        history.append(row)
        print(
            f"seed={seed} epoch={epoch:03d} train={row['train_loss']:.6f} "
            f"val={val_loss:.6f} val_MAE={val_mae:.7f} lr={row['lr']:.2e}"
        )

        if val_mae < best_val - 1e-8:
            best_val = val_mae
            stale = 0
            atomic_torch_save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_validation_mae": best_val,
                    "model_name": MODEL_NAME,
                    "config": asdict(cfg),
                    "height_stats": asdict(hstats),
                    "motion_stats": {"mean": mstats.mean.tolist(), "std": mstats.std.tolist()},
                    "split": split,
                    "parameter_count": sum(p.numel() for p in model.parameters()),
                },
                best_path,
            )
            print(f"Saved best {MODEL_NAME} checkpoint: {best_path} (epoch={epoch}, val_MAE={best_val:.7f})")
        else:
            stale += 1
            if stale >= cfg.patience:
                print(f"Early stopping seed {seed} at epoch {epoch}; best validation MAE={best_val:.7f}")
                break

    pd.DataFrame(history).to_csv(seed_dir / HISTORY_FILENAME, index=False)
    if not best_path.exists():
        raise RuntimeError(f"No best checkpoint saved for seed {seed}")
    return best_path


# -----------------------------------------------------------------------------
# True one-step evaluation and simple baselines
# -----------------------------------------------------------------------------

def evaluate_one_step(
    cfg: RunConfig,
    seed: int,
    checkpoint: Path,
    test_sims: Sequence[Simulation],
    hstats: ScalarStats,
    mstats: VectorStats,
    mean_field: np.ndarray,
    device: torch.device,
) -> pd.DataFrame:
    model, ckpt = load_trained_model(cfg, checkpoint, device)
    rows: List[Dict[str, float]] = []

    with torch.no_grad():
        for sim in test_sims:
            for start in range(len(sim.heights) - cfg.input_frames):
                end = start + cfg.input_frames
                x_np = build_model_input(
                    sim.heights[start:end], sim.masks[start:end], sim.motion[start : end + 1],
                    hstats, mstats, cfg.include_mask, cfg.include_coordinates,
                )
                x = torch.from_numpy(x_np[None]).to(device)
                pred_norm = model(x)
                pred = physical_prediction(pred_norm, hstats).squeeze().cpu().numpy()
                gt = sim.heights[end]
                mask = sim.masks[end]
                for method, field in [
                    (MODEL_NAME, pred),
                    ("persistence", sim.heights[end - 1]),
                    ("train_mean_field", mean_field),
                ]:
                    r = field_metrics(field, gt, mask)
                    rows.append({
                        "seed": seed,
                        "method": method,
                        "sim_idx": sim.sim_idx,
                        "target_frame": end,
                        "time_s": float(sim.times[end]),
                        **r,
                    })
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Autoregressive rollout evaluation
# -----------------------------------------------------------------------------

def evaluate_rollout(
    cfg: RunConfig,
    seed: int,
    checkpoint: Path,
    test_sims: Sequence[Simulation],
    hstats: ScalarStats,
    mstats: VectorStats,
    mean_field: np.ndarray,
    device: torch.device,
) -> pd.DataFrame:
    model, ckpt = load_trained_model(cfg, checkpoint, device)
    rows: List[Dict[str, float]] = []

    with torch.no_grad():
        for n, sim in enumerate(test_sims, start=1):
            current_frames = sim.heights[: cfg.input_frames].copy()
            current_masks = sim.masks[: cfg.input_frames].copy()
            frozen = sim.heights[cfg.input_frames - 1].copy()

            for step in range(len(sim.heights) - cfg.input_frames):
                target_idx = cfg.input_frames + step
                x_np = build_model_input(
                    current_frames,
                    current_masks,
                    sim.motion[step : target_idx + 1],
                    hstats,
                    mstats,
                    cfg.include_mask,
                    cfg.include_coordinates,
                )
                x = torch.from_numpy(x_np[None]).to(device)
                pred_norm = model(x)
                pred = physical_prediction(pred_norm, hstats).squeeze().cpu().numpy().astype(np.float32)
                mask = sim.masks[target_idx]
                pred_full = np.where(mask, pred, NON_FLUID).astype(np.float32)
                gt = sim.heights[target_idx]

                for method, field in [
                    (MODEL_NAME, pred_full),
                    ("frozen_frame", frozen),
                    ("train_mean_field", mean_field),
                ]:
                    r = field_metrics(field, gt, mask)
                    rows.append({
                        "seed": seed,
                        "method": method,
                        "sim_idx": sim.sim_idx,
                        "step": step + 1,
                        "target_frame": target_idx,
                        "time_s": float(sim.times[target_idx]),
                        **r,
                    })

                current_frames = np.concatenate([current_frames[1:], pred_full[None]], axis=0)
                current_masks = np.concatenate([current_masks[1:], mask[None]], axis=0)
            print(f"Rollout seed {seed}: {n}/{len(test_sims)} test simulations")
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Exact transition times from LHS design CSV (no unreliable signal detection)
# -----------------------------------------------------------------------------

def load_lhs_transition_times(path: Optional[str]) -> Optional[Dict[int, float]]:
    if not path:
        return None
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"LHS design CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    sim_aliases = ["sim_idx", "simulation", "simulation_id", "sim", "index", "id"]
    transition_aliases = [
        "transition_time_seconds", "transition_time", "transition", "t_transition", "transition_s"
    ]
    sim_col = next((c for c in sim_aliases if c in df.columns), None)
    transition_col = next((c for c in transition_aliases if c in df.columns), None)
    if sim_col is None or transition_col is None:
        raise ValueError(
            f"LHS CSV columns are {list(df.columns)}. Expected one of {sim_aliases} and one of {transition_aliases}."
        )
    mapping = {int(r[sim_col]): float(r[transition_col]) for _, r in df.iterrows()}
    return mapping


def transition_aligned_table(
    rollout_df: pd.DataFrame,
    transition_times: Optional[Dict[int, float]],
    cfg: RunConfig,
) -> Optional[pd.DataFrame]:
    if transition_times is None:
        print("No --lhs-csv supplied: transition analysis is skipped rather than estimated from motion.")
        return None
    df = rollout_df.copy()
    df["transition_time_s"] = df["sim_idx"].map(transition_times)
    missing = sorted(df.loc[df["transition_time_s"].isna(), "sim_idx"].unique().tolist())
    if missing:
        raise ValueError(f"LHS CSV has no transition time for test simulations: {missing}")
    df["tau_s"] = df["time_s"] - df["transition_time_s"]
    df["tau_step"] = np.rint(df["tau_s"] / cfg.height_dt).astype(int)
    aligned = (
        df.groupby(["method", "seed", "tau_step"], as_index=False)
        .agg(mae=("mae", "mean"), rmse=("rmse", "mean"), corr=("corr", "mean"), n=("sim_idx", "nunique"))
    )
    return aligned


# -----------------------------------------------------------------------------
# Reporting
# -----------------------------------------------------------------------------

def summarize_one_step(df: pd.DataFrame) -> pd.DataFrame:
    per_sim = aggregate_rows(df, ["seed", "method", "sim_idx"])
    per_seed = aggregate_rows(per_sim, ["seed", "method"])
    summary = (
        per_seed.groupby("method", as_index=False)
        .agg(
            mae_mean=("mae", "mean"), mae_seed_std=("mae", "std"),
            rmse_mean=("rmse", "mean"), rmse_seed_std=("rmse", "std"),
            corr_mean=("corr", "mean"), corr_seed_std=("corr", "std"),
        )
    )
    return summary


def summarize_rollout(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    per_sim = aggregate_rows(df, ["seed", "method", "sim_idx"])
    per_seed = aggregate_rows(per_sim, ["seed", "method"])
    average_summary = (
        per_seed.groupby("method", as_index=False)
        .agg(
            rollout_mae_mean=("mae", "mean"), rollout_mae_seed_std=("mae", "std"),
            rollout_rmse_mean=("rmse", "mean"), rollout_rmse_seed_std=("rmse", "std"),
            rollout_corr_mean=("corr", "mean"), rollout_corr_seed_std=("corr", "std"),
        )
    )
    final_step = df[df["step"] == df["step"].max()]
    final_per_seed = aggregate_rows(final_step, ["seed", "method"])
    final_summary = (
        final_per_seed.groupby("method", as_index=False)
        .agg(
            final_mae_mean=("mae", "mean"), final_mae_seed_std=("mae", "std"),
            final_rmse_mean=("rmse", "mean"), final_rmse_seed_std=("rmse", "std"),
            final_corr_mean=("corr", "mean"), final_corr_seed_std=("corr", "std"),
        )
    )
    return average_summary, final_summary


def make_plots(output: Path, rollout_df: pd.DataFrame, aligned: Optional[pd.DataFrame], height_dt: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curve = rollout_df.groupby(["method", "step"], as_index=False)["mae"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    for method, sub in curve.groupby("method"):
        x = sub["step"].to_numpy()
        y = sub["mean"].to_numpy()
        s = sub["std"].fillna(0).to_numpy()
        ax.plot(x, y, label=method)
        ax.fill_between(x, y - s, y + s, alpha=0.2)
    ax.set_xlabel("Autoregressive prediction step")
    ax.set_ylabel("MAE")
    ax.set_title("Rollout MAE on untouched test simulations")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output / "rollout_mae.png", dpi=180)
    plt.close(fig)

    if aligned is not None and not aligned.empty:
        curve = aligned.groupby(["method", "tau_step"], as_index=False)["mae"].agg(["mean", "std"]).reset_index()
        fig, ax = plt.subplots(figsize=(8, 5))
        for method, sub in curve.groupby("method"):
            x = sub["tau_step"].to_numpy() * height_dt
            y = sub["mean"].to_numpy()
            s = sub["std"].fillna(0).to_numpy()
            ax.plot(x, y, label=method)
            ax.fill_between(x, y - s, y + s, alpha=0.2)
        ax.axvline(0.0, linestyle="--", linewidth=1.2)
        ax.set_xlabel("Time relative to true LHS transition, τ (s)")
        ax.set_ylabel("MAE")
        ax.set_title("Transition-aligned rollout error")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(output / "transition_aligned_mae.png", dpi=180)
        plt.close(fig)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def parse_args() -> RunConfig:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--split-file", required=True, help="Path to a fixed trajectory split (created on first use)")
    p.add_argument("--lhs-csv", default=None, help="Real LHS table with sim index and transition time")
    p.add_argument("--sim-pattern", default="circular_motion_{:03d}")
    p.add_argument("--n-simulations", type=int, default=200)
    p.add_argument("--frames-per-sim", type=int, default=101)
    p.add_argument("--height-dt", type=float, default=0.05)
    p.add_argument("--input-frames", type=int, default=5)
    p.add_argument("--train-count", type=int, default=140)
    p.add_argument("--val-count", type=int, default=20)
    p.add_argument("--test-count", type=int, default=40)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--seeds", default="42")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--num-workers", type=int, default=0, help="Keep 0 on Windows unless tested")
    p.add_argument("--device", default="cuda")
    p.add_argument("--mode", choices=["train-eval", "train", "eval"], default="train-eval")
    a = p.parse_args()
    if a.input_frames != 5 or a.frames_per_sim <= 5:
        p.error("TWNO requires five input frames and at least six frames per sequence")
    if min(a.train_count, a.val_count, a.test_count, a.batch_size, a.epochs, a.patience, a.height_dt) <= 0:
        p.error("Split counts, batch size, epochs, patience and time increment must be positive")
    return RunConfig(
        dataset=a.dataset, output=a.output, split_file=a.split_file, lhs_csv=a.lhs_csv,
        sim_pattern=a.sim_pattern, n_simulations=a.n_simulations, frames_per_sim=a.frames_per_sim,
        height_dt=a.height_dt, input_frames=a.input_frames,
        train_count=a.train_count, val_count=a.val_count, test_count=a.test_count,
        split_seed=a.split_seed, seeds=[int(x) for x in a.seeds.split(",") if x.strip()],
        epochs=a.epochs, patience=a.patience, batch_size=a.batch_size,
        learning_rate=a.learning_rate, weight_decay=a.weight_decay, grad_clip=a.grad_clip,
        dropout=a.dropout, num_workers=a.num_workers, device=a.device, amp=False,
        include_mask=True, include_coordinates=True,
        mode=a.mode,
    )


def main() -> None:
    if "--self-test" in sys.argv:
        run_self_test()
        return
    cfg = parse_args()
    print(f"{MODEL_NAME} script version: {SCRIPT_VERSION}")
    print("Precision: full float32 (AMP disabled for complex TWNO spectral weights)")
    output = resolve_output_dir(cfg.output)
    cfg.output = str(output)
    output.mkdir(parents=True, exist_ok=True)
    print(f"Isolated output directory: {output}")
    save_json(output / ("evaluation_config.json" if cfg.mode == "eval" else "run_config.json"), asdict(cfg))

    indices = discover_simulations(cfg)
    split = create_or_load_split(cfg, indices)
    train_sims = load_split_simulations(cfg, split["train"], "train")
    val_sims = load_split_simulations(cfg, split["validation"], "validation")
    test_sims = load_split_simulations(cfg, split["test"], "test")

    hstats = compute_height_stats(train_sims)
    mstats = compute_motion_stats(train_sims)
    mean_field = compute_mean_field(train_sims)
    np.save(output / "train_mean_field.npy", mean_field)
    save_json(output / "normalization.json", {
        "height": asdict(hstats),
        "motion_ax_ay": {"mean": mstats.mean.tolist(), "std": mstats.std.tolist()},
        "motion_columns": [1, 2],
        "motion_alignment": "linear interpolation from motion[:,0] timestamps to height times",
    })
    print(f"Height mean/std: {hstats.mean:.8f} / {hstats.std:.8f}")
    print(f"Motion mean ax,ay: {mstats.mean}; std ax,ay: {mstats.std}")

    train_ds = FiveToOneDataset(train_sims, hstats, mstats, cfg.input_frames, cfg.include_mask, cfg.include_coordinates)
    val_ds = FiveToOneDataset(val_sims, hstats, mstats, cfg.input_frames, cfg.include_mask, cfg.include_coordinates)
    print(f"Samples: train={len(train_ds)}, validation={len(val_ds)}, test={len(test_sims)*(cfg.frames_per_sim-cfg.input_frames)}")

    requested_device = cfg.device
    device = torch.device(requested_device if requested_device == "cpu" or torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    checkpoints: Dict[int, Path] = {}
    if cfg.mode in {"train-eval", "train"}:
        for seed in cfg.seeds:
            checkpoints[seed] = train_seed(cfg, seed, train_ds, val_ds, hstats, mstats, split, device)
    else:
        for seed in cfg.seeds:
            path = output / f"seed_{seed}" / CHECKPOINT_FILENAME
            if not path.exists():
                raise FileNotFoundError(f"Missing checkpoint {path}")
            checkpoints[seed] = path

    if cfg.mode in {"train-eval", "eval"}:
        one_step_parts: List[pd.DataFrame] = []
        rollout_parts: List[pd.DataFrame] = []
        for seed, ckpt in checkpoints.items():
            one_step_parts.append(evaluate_one_step(cfg, seed, ckpt, test_sims, hstats, mstats, mean_field, device))
            rollout_parts.append(evaluate_rollout(cfg, seed, ckpt, test_sims, hstats, mstats, mean_field, device))

        one_step = pd.concat(one_step_parts, ignore_index=True)
        rollout = pd.concat(rollout_parts, ignore_index=True)
        one_step.to_csv(output / "one_step_per_frame.csv", index=False)
        rollout.to_csv(output / "rollout_per_step.csv", index=False)

        one_summary = summarize_one_step(one_step)
        rollout_summary, final_summary = summarize_rollout(rollout)
        one_summary.to_csv(output / "one_step_summary_across_seeds.csv", index=False)
        rollout_summary.to_csv(output / "rollout_average_summary_across_seeds.csv", index=False)
        final_summary.to_csv(output / "rollout_final_step_summary_across_seeds.csv", index=False)

        transition_times = load_lhs_transition_times(cfg.lhs_csv)
        aligned = transition_aligned_table(rollout, transition_times, cfg)
        if aligned is not None:
            aligned.to_csv(output / "transition_aligned.csv", index=False)
            window_steps = max(1, int(round(1.0 / cfg.height_dt)))
            pre = aligned[(aligned["tau_step"] >= -window_steps) & (aligned["tau_step"] < 0)]
            post = aligned[(aligned["tau_step"] > 0) & (aligned["tau_step"] <= window_steps)]
            pre_summary = pre.groupby(["method", "seed"], as_index=False)["mae"].mean().rename(columns={"mae": "mae_pre_1s"})
            post_summary = post.groupby(["method", "seed"], as_index=False)["mae"].mean().rename(columns={"mae": "mae_post_1s"})
            transition_summary = pre_summary.merge(post_summary, on=["method", "seed"], how="outer")
            transition_summary["post_pre_ratio"] = transition_summary["mae_post_1s"] / transition_summary["mae_pre_1s"]
            transition_summary.to_csv(output / "transition_pre_post_summary.csv", index=False)
        make_plots(output, rollout, aligned, cfg.height_dt)

        print("\nTRUE ONE-STEP RESULTS")
        print(one_summary.to_string(index=False))
        print("\nROLLOUT-AVERAGED RESULTS")
        print(rollout_summary.to_string(index=False))
        print("\nFINAL-STEP RESULTS")
        print(final_summary.to_string(index=False))

    print(f"\nDone. Results saved in {output}")


if __name__ == "__main__":
    main()
