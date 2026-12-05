# Digits API – from training to a Docker container

![CI](https://github.com/harisazam7/digits-api/actions/workflows/ci.yml/badge.svg)

A small end-to-end ML engineering project:
**train** a scikit-learn model → **track** it with MLflow → **serve** it with FastAPI →
**test** it with pytest → keep code clean with **ruff + pre-commit** → **ship** it with Docker.

## Run locally
```bash
conda activate ai
python train.py                      # trains the model, logs the run to MLflow
uvicorn app.main:app --reload        # API on http://127.0.0.1:8000
```
Open http://127.0.0.1:8000/docs for the interactive API documentation.

```bash
pytest -q                            # run the tests
mlflow ui                            # experiment tracking on http://127.0.0.1:5000
```

## Run with Docker
```bash
docker build -t digits-api .
docker run -p 8000:8000 digits-api
```

## API
| Method | Path | Description |
|---|---|---|
| GET | `/health` | service status |
| POST | `/predict` | `{"pixels": [64 values 0..16]}` → predicted digit + class probabilities |
