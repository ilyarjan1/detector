# Diffusion Deepfake Detector (Thesis Starter)

This repository now includes a runnable starter implementation of the proposed two-branch detector:
- Frequency Residual Branch
- Reconstruction Residual Branch
- Fusion classifier trained with PyTorch Lightning

## Can we connect directly to your Colab?
I cannot directly control your private Colab runtime from here.

Best workflow is:
1. Open Colab notebook.
2. Clone this repository in Colab.
3. Run training commands from notebook cells.
4. Save checkpoints/metrics to Google Drive and optionally W&B.


## Ready-to-run Colab notebook
Use `notebooks/colab_train.ipynb` for an end-to-end Colab workflow:
- mount Drive
- sync repo/branch
- install dependencies
- validate dataset CSVs
- train
- export checkpoints to Drive

## Colab setup snippet
```python
!git clone <your-repo-url>
%cd detector
!pip install -r requirements.txt
```

## Train command
```bash
python train.py \
  --train-csv data/train.csv \
  --val-csv data/val.csv \
  --root-dir data \
  --image-size 256 \
  --batch-size 16 \
  --max-epochs 10 \
  --precision 16-mixed
```

## Data format
Both train/val CSV files must include:
- `path` (image path)
- `label` (0 real, 1 fake)

## What is implemented now
- `src/data/dataset.py`: CSV-driven dataset and transforms.
- `src/models/frequency_branch.py`: high-pass residual + CNN encoder.
- `src/models/reconstruction_branch.py`: frozen reconstructor proxy + residual CNN encoder.
- `src/models/hybrid_detector.py`: fusion and binary classifier.
- `src/train/lightning_module.py`: Lightning training/validation with AUC logging.
- `train.py`: CLI trainer entrypoint.

## Next upgrade (planned)
Replace `FrozenReconstructor` with a true diffusion inversion/reconstruction pipeline (e.g., Diffusers), and add residual caching scripts for fast training.
