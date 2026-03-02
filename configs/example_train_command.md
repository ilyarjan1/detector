# Example training command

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

CSV schema:
- `path`: image path (relative to `--root-dir` or absolute)
- `label`: `0` for real, `1` for fake
