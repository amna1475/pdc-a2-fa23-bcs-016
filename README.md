# PDC Assignment 2 - Food-101 (FA23-BCS-016)
ResNet-50 fine-tuned on Kaggle (T4 x2), served by FastAPI in Docker, retrained by Jenkins on every pushed `data/batch_*.csv`.

- `split.py`, `config/FA23-BCS-016.json` - per-student split
- `kaggle/` - `train.py` + `kernel-metadata.json` (Kaggle notebook)
- `app/` - FastAPI service (`GET /accuracy`, `POST /predict`)
- `ci/build.sh` - Jenkins Execute-shell script
- `Dockerfile` - image `fa23-bcs-016-food101`
