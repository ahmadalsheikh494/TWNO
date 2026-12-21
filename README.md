# TWNO · Tilt–Wave Neural Operator

PyTorch implementation of **A Tilt–Wave Neural Operator for Predicting Liquid Sloshing During Bottle Transport** by Ahmad Alsheikh, Andreas Fischer and Thomas Albrecht.

TWNO forecasts a liquid surface from five height fields and the prescribed horizontal acceleration. A tilted plane describes the large-scale motion. A second branch predicts the waves relative to this plane. The model removes the fitted plane from the wave prediction before combining the two outputs.

[![TWNO fits planes to five height fields and combines the predicted tilt with a wave residual to forecast the next surface.](assets/twno-architecture.png)](assets/twno-architecture.png)

**TWNO architecture.** The upper branch predicts the next tilt plane. The lower branch removes any remaining tilt from its wave prediction before the two outputs are added.

## Data availability

The industrial simulation dataset is proprietary. For data access requests, please contact **[Ahmad Alsheikh](mailto:ahmad.alsheikh@th-deg.de)** directly at **ahmad.alsheikh@th-deg.de**. Please include your affiliation and intended research use. Access is subject to approval by the data owner.

This repository contains code only. The original trajectories, fitted normalisation statistics, trained weights and experimental outputs are excluded. You can run the software checks below without requesting data.

## Quick start

Use Python 3.11 or 3.12 in a fresh virtual environment. For GPU training, install a compatible [PyTorch build](https://pytorch.org/get-started/locally/) first. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python train_eval_twno.py --self-test
python -m unittest discover -s tests
python smoke.py
```

The self-test runs a forward and backward pass. The unit tests check the masked plane fit and model dimensions. The smoke test creates four short mathematical sequences in a temporary directory, trains for one epoch on CPU, reloads the checkpoint and checks both prediction horizons. These examples test the software only. They do not reproduce the paper's physical experiments.

## Model

The model takes a float32 tensor of shape **[batch, 20, 64, 64]**. Its output is the next standardised height field of shape **[batch, 1, 64, 64]**. Apply the fluid mask when interpreting predictions.

| Zero-based channels | Contents |
| --- | --- |
| 0–4 | Five standardised surface heights in time order, zero outside the fluid |
| 5–16 | Six standardised acceleration pairs, including the known forcing at the prediction time, broadcast over the grid |
| 17 | Fluid mask from the latest input frame |
| 18–19 | Horizontal grid coordinates x and y scaled to [0, 1] |

The tilt network receives 15 plane coefficients and 12 acceleration values. The wave network uses four local spectral blocks with 47 channels and 12 Fourier modes per direction. The model has 2,648,110 trainable parameters. See [twno/model.py](twno/model.py) for the implementation.

## Prepare your own trajectories

Use a separate directory outside this repository. Each trajectory has its own folder, numbered consecutively from zero. The default first folder is `circular_motion_000`. Override the pattern with `--sim-pattern` if needed.

| File in each folder | Format |
| --- | --- |
| `height_0000.npy` through `height_0100.npy` | One 64 × 64 numeric array per frame. Use −999 outside the fluid. Nonfinite values are also masked. |
| `motion.npy` | Numeric array with columns time in seconds, horizontal acceleration ax and ay. Additional columns are ignored. |

Use a fixed fluid footprint, consistently scaled heights and a common acceleration convention. The default interval is 0.05 s starting at zero. Motion timestamps must span the height series. The loader interpolates the two acceleration components to the frame times. MAE and RMSE use the units of the supplied heights.

## Train and evaluate

After arranging authorised data, replace the example paths below with your local paths. The script creates a split file if one is absent. Keep that file for evaluation.

```sh
python train_eval_twno.py --dataset ../data --output runs --split-file runs/split.json --seeds 42
python train_eval_twno.py --dataset ../data --output runs --split-file runs/split.json --seeds 42 --mode eval
```

The first command trains and evaluates. The second reuses the checkpoint and requires the same dataset and split. Use `--mode train` for training alone. Use a fresh output directory and split file for a different experiment. Run `python train_eval_twno.py --help` for all options.

The paper uses 200 trajectories of 101 frames, split into 140 training, 20 validation and 40 test trajectories. Both the split and training use seed 42. Each trajectory supplies 96 windows. For a smaller dataset, set `--n-simulations`, `--train-count`, `--val-count`, `--test-count` and `--frames-per-sim` together. Each subset must be nonempty. Height and motion statistics are fitted on training trajectories only.

Training uses masked mean squared error, AdamW, an initial learning rate of 0.001, batch size 8 and up to 200 epochs. The lowest validation MAE determines the checkpoint. Early stopping uses a patience of 20 epochs.

## Evaluation and outputs

- **One step** uses the five preceding reference frames at every prediction.
- **Rollout** starts with five reference frames and feeds each prediction into the next input. The prescribed forcing and fluid footprint remain available.

Under `runs/twno/` the script writes the checkpoint, training history, normalisation statistics, per-frame scores, rollout summaries and plots. The evaluation also reports simple persistence and training-mean references. Across-seed standard deviations are undefined for a single seed. Keep outputs and local configurations private when using restricted data.

## Citation

Please cite the manuscript listed in [CITATION.cff](CITATION.cff).
