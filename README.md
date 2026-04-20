# BreakPoint

A physics-informed neural network (PINN) that predicts stress-strain curves for additively manufactured (FDM 3D printed) parts based on print configuration parameters.

**[Streamlit Application](https://breakpoint-ml.streamlit.app/)**

## Setup

### Prerequisites
- [uv](https://docs.astral.sh/uv/) - Fast Python package installer and resolver

### Installation with uv

1. **Install uv** (if not already installed):
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
   Or on macOS with Homebrew:
   ```bash
   brew install uv
   ```

2. **Clone and enter the project**:
   ```bash
   git clone https://github.com/fletxcher/breakpoint.git
   cd breakpoint
   ```

3. **Install dependencies**:
   ```bash
   uv sync
   ```
   This creates a virtual environment at `.venv` and installs all dependencies from `pyproject.toml`.

4. **Activate the virtual environment**:
   ```bash
   source .venv/bin/activate
   ```
   Then run commands directly: `python -m src.train`
   
   Or use `uv run` to automatically use the managed environment:
   ```bash
   uv run python -m src.train
   ```

### Why uv?
- **Fast**: 10-100x faster than pip for dependency resolution
- **Deterministic**: Manages and pins all dependencies for reproducible builds
- **Integrated**: Handles Python versions, virtual environments, and packages in one tool
- **Simple**: Single command (`uv sync`) sets everything up

## Overview

BreakPoint takes four print configuration parameters and a strain value as input and predicts the resulting stress (MPa). The model is trained on experimental tensile test data across five print configurations and enforces physical constraints during training:

- **Boundary condition** — stress is zero at zero strain
- **Monotonicity** — stress is non-decreasing with strain
- **Non-negativity** — stress is always ≥ 0

## Inputs

| Parameter | Range |
|---|---|
| Infill density | 0.0 – 1.0 |
| Layer height | 0.08 – 0.30 mm |
| Nozzle temperature | 180 – 260 °C |
| Print speed | 20 – 100 mm/s |

## Architecture

4-layer MLP (5 → 128 → 128 → 64 → 1) with SELU activations. Inputs are min-max normalized. Physics losses are added to the MSE data loss during training with configurable loss weights (`lambda_bc`, `lambda_mono`, `lambda_pos`).

## Project Structure

```
breakpoint/
├── src/
│   ├── architecture.py   # model definition
│   ├── train.py          # training loop and data loading
│   ├── inference.py      # cli for generating curve plots
│   └── app.py            # streamlit web app
├── data/
│   ├── raw/              # per-configuration tensile test CSVs (strain, stress)
│   └── processed/        # combined dataset
└── models/
    └── breakpoint_best.pt
```

## Usage

### Training

Train the model on the dataset:
```bash
uv run python -m src.train
```

This will:
- Load tensile test data from `data/raw/config##/` directories
- Split into train/validation sets (80/20)
- Train for 300 epochs with physics-informed losses
- Save the best model to `models/breakpoint_best.pt`
- Log metrics to `models/metrics.log`

**Training Details:**
- Data loss: MSE between predictions and experimental stress values
- Physics losses:
  - Boundary condition: `σ(ε=0) = 0`
  - Monotonicity: `dσ/dε ≥ 0`
  - Non-negativity: `σ ≥ 0`
- Loss weights: `lambda_bc=0.1, lambda_mono=0.1, lambda_pos=0.1`

### Inference (CLI)

Generate a stress-strain curve for a given print configuration:
```bash
uv run python src/inference.py \
  --infill 0.2 \
  --layer_height 0.20 \
  --nozzle_temp 200 \
  --print_speed 50
```

Options:
- `--max_strain` (default: 0.15) - Maximum strain for the curve
- `--n_points` (default: 500) - Number of points in the curve
- `--model_path` (default: models/breakpoint_best.pt) - Path to trained model
- `--save` (optional) - Path to save plot (e.g., `curve.png`); omit to display interactively

### Interactive App

Launch the Streamlit web app:
```bash
uv run streamlit run src/app.py
```

## Implementation Details

### Model Architecture (`src/architecture.py`)

The `BreakPoint` class is a PyTorch module with:

**Forward pass:**
- Takes 5 inputs: (infill, layer_height, nozzle_temp, print_speed, strain)
- Min-max normalizes inputs using training data statistics
- Passes through 4-layer MLP: `Linear(5) → SELU → Linear(128) → SELU → Linear(128) → SELU → Linear(64) → SELU → Linear(1)`
- Returns predicted stress (scalar)

**Key methods:**
- `forward(x)` - Standard PyTorch forward pass with normalization
- `predict_curve(config, strain_max, n_points)` - Generate full stress-strain curve for a given print configuration
- `physics_loss(x_bc, x_mono, lambda_bc, lambda_mono, lambda_pos)` - Compute physics-informed losses (boundary condition, monotonicity, non-negativity)
- `save(model_path, normalizer_path)` - Save model weights and normalization statistics
- `load(model_path, normalizer_path)` - Load pretrained model

### Training Loop (`src/train.py`)

The training function implements:

1. **Data loading**: Reads raw CSVs, filters negative stress values, combines across configurations
2. **Normalization**: Computes min/max statistics on training data
3. **Augmentation**: Adds Gaussian noise to print parameters during training (config augmentation)
4. **Optimization**: AdamW with ReduceLROnPlateau scheduler
5. **Physics constraints**: Adds physics losses to MSE data loss each epoch
6. **Validation**: Evaluates on held-out validation set
7. **Checkpointing**: Saves best model based on validation loss

### Inference (`src/inference.py`)

The inference script:
1. Loads the trained model and normalizer
2. Takes print configuration parameters as CLI arguments
3. Calls `predict_curve()` to generate stress-strain predictions
4. Plots the curve with peak stress annotation
5. Saves or displays the plot
