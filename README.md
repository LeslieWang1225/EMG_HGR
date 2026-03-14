# EMG Hand Gesture Recognition (NinaPro DB1/DB5)

This project focuses on EMG-based hand gesture recognition using the NinaPro DB1 and DB5 subsets. It provides data preprocessing, model training (CNN, TCN, and KAN variants), and visualization scripts. The core workflow includes signal filtering, windowing, label mapping, model training, and evaluation.

## Key Features
- End-to-end preprocessing for DB1/DB5 with windowing.
- CNN, TCN, and KAN-based training scripts.
- TensorBoard logging and confusion matrix visualization.
- Visualization scripts for raw, filtered, frequency-domain, and windowed signals.
- Simple CLI arguments for common workflows.

## Project Structure
```
.
|-- src/emg_hgr/                  # Core library code
|   |-- __init__.py
|   |-- shared.py                 # Global configuration
|   |-- process_utils.py          # Filtering/notch utilities
|   `-- train_utils.py            # Shared training helpers (datasets, confusion matrix)
|-- scripts/                      # Training / preprocessing / visualization
|-- data/
|   |-- raw/                      # Raw data (not committed)
|   |   |-- DB1/
|   |   `-- DB5/
|   `-- processed/                # Processed data (not committed)
|       |-- DB1/
|       `-- DB5/
|-- outputs/
|   |-- models/                   # Model outputs
|   |-- logs/                     # TensorBoard logs
|   `-- figures/                  # Plots / figures
|-- requirements.txt
|-- LICENSE
|-- CITATION.cff
`-- README.md
```

## Environment & Dependencies
Recommended: Python 3.9+

Main dependencies:
- `tensorflow`
- `numpy`
- `scipy`
- `pandas`
- `scikit-learn`
- `matplotlib`
- `tqdm`
- `tfkan` (for KAN models)

Note: The project depends on `nina_helper` (for loading NinaPro data and helper functions). It is not included here; please install or provide it separately.

## Data Setup
- Place DB1 data under `data/raw/DB1/`
- Place DB5 data under `data/raw/DB5/`

## Quick Start
Install dependencies:
```powershell
pip install -r requirements.txt
```

Preprocess data:
```powershell
python scripts/process_db1.py
python scripts/process_db5.py
```

Train models (examples):
```powershell
python scripts/train_cnn_db1.py
python scripts/train_tcn_db5.py
```

## CLI Arguments
### Preprocessing
```powershell
python scripts/process_db1.py --subjects 1-27 --db-path data/raw/DB1 --output-dir data/processed/DB1
python scripts/process_db5.py --subjects 1-10 --db-path data/raw/DB5 --output-dir data/processed/DB5
```

### Training
```powershell
python scripts/train_cnn_db1.py --subjects 1-27 --batch-size 16 --epochs 40 --data-path data/processed/DB1
python scripts/train_tcn_db5.py --subjects 1-10 --batch-size 32 --epochs 40 --data-path data/processed/DB5
```

Optional flags (all training scripts):
- `--load-existing-model` to load a saved model
- `--existing-model-path` to specify the model path

## Configuration
Global settings are in `src/emg_hgr/shared.py`:
- `window_len`, `window_stride`
- `desired_moves`, `class_names`
- `EMG_shape`
- default data/output paths

## Outputs
- Logs: `outputs/logs/` (TensorBoard)
- Models: `outputs/models/<timestamp>/`
- Processed data: `data/processed/DB1/` and `data/processed/DB5/`

## Visualizations
Visualization scripts are in `scripts/` (raw, filtered, spectrum, windowed, and result plots).

## License
MIT License. See `LICENSE`.

## Citation
If you use this project, please cite it using `CITATION.cff`.
