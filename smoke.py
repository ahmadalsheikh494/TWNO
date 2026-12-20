"""Check the whole workflow using generated mathematical fields only."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd


def generate(root):
    y, x = np.mgrid[-1:1:64j, -1:1:64j]
    t = np.arange(8, dtype=np.float32) * 0.05
    for i in range(4):
        folder = root / f"circular_motion_{i:03d}"
        folder.mkdir(parents=True)
        ax, ay = np.sin(8*t+i), np.cos(7*t+i)
        np.save(folder / "motion.npy", np.column_stack([t,ax,ay]))
        for k in range(len(t)):
            field = ax[k]*x + ay[k]*y + 0.15*np.sin(6*x+3*y-12*t[k])
            height = np.where(x*x+y*y <= 0.91, field, -999).astype(np.float32)
            np.save(folder / f"height_{k:04d}.npy", height)


def main():
    os.environ.setdefault("OMP_NUM_THREADS","1")
    os.environ.setdefault("MPLBACKEND","Agg")
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        generate(root / "demo")
        args = [sys.executable, str(Path(__file__).with_name("train_eval_twno.py")),
                "--dataset", str(root/"demo"), "--output", str(root/"runs"),
                "--split-file", str(root/"split.json"), "--n-simulations", "4",
                "--train-count","2","--val-count","1","--test-count","1",
                "--frames-per-sim","8","--batch-size","2","--epochs","1","--device","cpu"]
        out = root/"runs"/"twno"
        def scores():
            result = []
            for file in ["one_step_per_frame.csv","rollout_per_step.csv"]:
                df = pd.read_csv(out/file)
                values = df.loc[df.method == "twno","mae"].to_numpy()
                assert len(values)==3 and np.isfinite(values).all()
                result.append(values)
            return np.array(result)
        subprocess.run(args, check=True)
        initial = scores()
        subprocess.run(args+["--mode","eval"], check=True)
        np.testing.assert_allclose(initial, scores(), rtol=1e-5, atol=1e-7)
        print("Synthetic training, checkpoint reload and both evaluations passed.")


if __name__ == "__main__":
    main()
