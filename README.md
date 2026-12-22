# AutoVision API

**Traffic and vehicle detection as a production-style ML service.**
A YOLOv8 model behind a FastAPI service that detects vehicles in images, videos and a live webcam stream. Fine-tuned on traffic data with every experiment tracked in MLflow, tested and built in CI, containerised, and deployed to AWS.

[![AutoVision CI](https://github.com/OT75/autovision-api/actions/workflows/ci.yml/badge.svg)](https://github.com/OT75/autovision-api/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-111F68)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)
![AWS](https://img.shields.io/badge/AWS-ECR%20%7C%20EC2-FF9900?logo=amazonwebservices&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

![Vehicles detected on a busy highway: the annotated image returned by POST /predict](docs/img/phase1_predict_result.jpg)

---

## Why I built it

Training a detector in a notebook is the easy part. This project covers what comes after it: tracking which experiment produced which model, choosing the best one by a metric, serving it behind an API, testing it, and running it in the cloud.

## Result: which experiment worked best

I fine-tuned YOLOv8n on a Roboflow traffic dataset with three classes (car, truck, bus). Each experiment follows a different idea:

| Experiment | Idea | mAP50 | Precision | Recall | Training time |
|---|---|---|---|---|---|
| `exp1-baseline` | 416 px, 20 epochs | 0.860 | **0.902** | 0.714 | 48 min |
| `exp2-high-res` | **640 px**, 20 epochs | **0.922** | 0.850 | 0.859 | 2.5 h |
| `exp3-heavy-aug` | 416 px, 30 epochs, stronger augmentation | 0.884 | 0.783 | **0.860** | 1.2 h |

- **Higher resolution helped most.** Distant vehicles are small, and they lose detail at 416 px.
- **The baseline was precise but missed vehicles**, about 3 in 10 of them.
- **The best model has a price.** It took about 3× longer to train, and larger images are also slower to process. That can be fine for a traffic camera, but not for a small device.

<details>
<summary><b>All settings and metrics</b></summary>

| Experiment | Setup | mAP50 | mAP50-95 | Precision | Recall | Training time |
|---|---|---|---|---|---|---|
| `exp1-baseline` | 416 px, 20 epochs, LR 0.01 | 0.860 | 0.632 | **0.902** | 0.714 | 48 min |
| `exp2-high-res` | **640 px**, 20 epochs, batch 4 | **0.922** | **0.702** | 0.850 | 0.859 | 2.5 h |
| `exp3-heavy-aug` | 416 px, 30 epochs, LR 0.005, mixup 0.15 | 0.884 | 0.652 | 0.783 | **0.860** | 1.2 h |

**What the numbers say**

- **Resolution mattered most.** Going from 416 to 640 px raised mAP50 from 0.860 to 0.922. Vehicles further away are small objects, and they lose detail at lower resolution.
- **The baseline was precise but missed vehicles.** Its precision was the highest (0.902), but recall was only 0.714: it missed about 3 in 10 vehicles.
- **Heavy augmentation traded precision for recall.** Mixup and stronger colour jitter found more vehicles (recall 0.860) but with more false positives (precision 0.783).
- **The best model costs more.** `exp2-high-res` took about 3× longer to train than the baseline, and 640 px input is also slower at inference. For a traffic camera that's a reasonable trade; for an edge device it might not be.

</details>

A script compares all runs by mAP50 and registers the winner in MLflow, so the choice can be repeated.

| The three runs in MLflow | Side-by-side comparison |
|---|---|
| ![Three runs in MLflow](docs/img/phase2_mlflow_runs.png) | ![Parameter and metric comparison](docs/img/phase2_mlflow_compare.png) |

![Training curves of exp2-high-res: mAP50-95, mAP50 and precision per epoch](docs/img/phase2_training_curves.png)

---

## How it works

### Serving

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/serving-architecture-dark.svg">
  <img alt="Clients call the FastAPI service, which uses a VehicleDetector backed by either pretrained YOLOv8n or the fine-tuned model from the MLflow registry" src="docs/diagrams/serving-architecture-light.svg">
</picture>

- **Images and videos** come back with boxes drawn on them, and the detections as JSON in a response header.
- **Live webcam:** the browser sends frames over a WebSocket and shows boxes, FPS and totals per class.
- **Two model sources:** pretrained YOLOv8n or the fine-tuned model from MLflow. Switching is one environment variable.

<details>
<summary><b>Serving in detail</b></summary>

- **One detector, two model sources.** `MODEL_SOURCE=local` loads pretrained YOLOv8n (COCO, filtered to 8 traffic-relevant classes); `MODEL_SOURCE=mlflow` loads the fine-tuned model (car, truck, bus) from the MLflow Model Registry. Switching is a configuration change, not a code change.
- **Annotated media plus structured data.** `/predict` returns the annotated JPEG and the detections as JSON in an `X-Detections` header; `/predict/video` returns an MP4 with an `X-Summary` header.
- **Real time over WebSocket.** The `/stream` page sends webcam frames to `/ws/detect` and shows boxes, FPS, inference time and running totals per class.
- **Hardened container:** multi-stage build, non-root user, health check, and upload limits (10 MB images, 100 MB videos).

</details>

![Live webcam detection in the browser](docs/img/phase1_stream.png)

### From training to deployment

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/model-lifecycle-dark.svg">
  <img alt="Train: Roboflow dataset, 3 experiments, MLflow tracking, register best. Ship: git push, GitHub Actions, GHCR and ECR, EC2" src="docs/diagrams/model-lifecycle-light.svg">
</picture>

- **Tests:** 32 tests on Python 3.10 and 3.11. The detector is replaced by a fake one, so they check the service in seconds without model weights.
- **CI/CD:** every push to `main` is linted, tested, built and published as a Docker image.
- **AWS:** a script pushes the image to ECR, and I ran it as a container on EC2.

<details>
<summary><b>CI stages and tests</b></summary>

**32 tests** in four groups: health, image prediction, video prediction and API structure. The detector is **mocked**, so the tests check the service's behaviour (validation, size limits, response formats, headers) without downloading model weights, and run in seconds.

GitHub Actions runs on every push to `main` and `develop`:

| Stage | What it does |
|---|---|
| Lint | `ruff check app/ tests/` |
| Tests | pytest on Python **3.10 and 3.11** (matrix), with coverage |
| Docker build | Proves the multi-stage Dockerfile builds |
| Publish | Pushes the image to GitHub Container Registry (on `main` only) |

</details>

![All four CI stages green](docs/img/phase3_ci_green.png)

| API running on EC2 | Container on the instance |
|---|---|
| ![Swagger UI served from the EC2 instance](docs/img/phase4_live_api.png) | ![docker ps on EC2](docs/img/phase4_docker_ps_ec2.png) |

---

## Getting started

You need [Docker Desktop](https://www.docker.com/products/docker-desktop/).

```bash
git clone https://github.com/OT75/autovision-api.git
cd autovision-api
docker compose up --build
```

| What | URL |
|---|---|
| API documentation (Swagger) | http://localhost:8000/docs |
| Live webcam detection | http://localhost:8000/stream |
| MLflow UI | http://localhost:5000 |

Try it with any traffic photo:

```bash
curl -X POST -F "file=@traffic.jpg" http://localhost:8000/predict -o result.jpg -D headers.txt
```

`result.jpg` is the annotated image; `headers.txt` contains the detections in `X-Detections`.

<details>
<summary><b>API and configuration</b></summary>

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check, including whether the model is loaded |
| `POST` | `/predict` | Upload an image (JPEG/PNG/WebP, max 10 MB) → annotated JPEG + `X-Detections` header |
| `POST` | `/predict/video` | Upload a video (MP4/AVI/WebM/MOV, max 100 MB) → annotated MP4 + `X-Summary` header |
| `GET` | `/stream` | Live webcam detection page |
| `WS` | `/ws/detect` | WebSocket for real-time frame detection |

**Configuration** (environment variables, set in `docker-compose.yml`)

| Variable | Default | Description |
|---|---|---|
| `MODEL_SOURCE` | `local` | `local` = pretrained YOLOv8n, `mlflow` = fine-tuned model from the registry |
| `MODEL_NAME` | `yolov8n.pt` | Weights file for local mode |
| `CONFIDENCE_THRESHOLD` | `0.25` | Minimum confidence for a detection |
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` | MLflow server (`http://mlflow:5000` inside Compose) |
| `MLFLOW_MODEL_NAME` | `autovision-traffic` | Registered model name |

</details>

<details>
<summary><b>Train your own model</b></summary>

```bash
pip install -r requirements-training.txt

# 1. Start the MLflow tracking server
docker compose up mlflow                     # UI at http://localhost:5000

# 2. Download the dataset (free Roboflow API key)
python training/download_dataset.py --api-key YOUR_ROBOFLOW_KEY

# 3. Run the experiments
python training/train.py --config training/configs/exp1_baseline.yaml
python training/train.py --config training/configs/exp2_high_res.yaml
python training/train.py --config training/configs/exp3_heavy_aug.yaml

# 4. Register the best run by mAP50
python training/register_best.py
```

Then set `MODEL_SOURCE=mlflow` in `docker-compose.yml` and run `docker compose up --build` to serve the fine-tuned model.

</details>

<details>
<summary><b>Tests and AWS deployment</b></summary>

```bash
pip install -r requirements-test.txt
pytest --cov=app -v
```

```bash
# Requires the AWS CLI and AWS_ACCOUNT_ID
export AWS_ACCOUNT_ID=your_account_id
./scripts/deploy.sh
```

The script builds the image and pushes it to **Amazon ECR** (eu-central-1). On an **EC2** instance:

```bash
docker pull <ECR_URI>/autovision-api:latest
docker run -d --name autovision -p 8000:8000 <ECR_URI>/autovision-api:latest
```

</details>

<details>
<summary><b>More screenshots</b></summary>

| Training: details of the best run | Training: model registry |
|---|---|
| ![Run details of exp2-high-res](docs/img/phase2_run_detail.png) | ![Registered model in MLflow](docs/img/phase2_model_registry.png) |

| Tests: all 32 passing | Publishing: image on GitHub |
|---|---|
| ![pytest output with 32 passed tests](docs/img/phase3_pytest_output.png) | ![Docker image in the GitHub Container Registry](docs/img/phase3_ghcr_package.png) |

| AWS: image in ECR | AWS: EC2 instance |
|---|---|
| ![Docker image in Amazon ECR](docs/img/phase4_ecr_repo.png) | ![Running EC2 instance](docs/img/phase4_ec2_instance.png) |

| AWS: pushing the image | Tests on Python 3.10 and 3.11 |
|---|---|
| ![Building and pushing the Docker image to ECR](docs/img/phase4_deploy_output.png) | ![Both test jobs green](docs/img/phase3_matrix_tests.png) |

| Local: Docker Compose | Local: API documentation |
|---|---|
| ![API and MLflow starting in Docker Compose](docs/img/phase1_docker_compose.png) | ![Swagger UI](docs/img/phase1_swagger.png) |

</details>

<details>
<summary><b>Repository layout</b></summary>

```
autovision-api/
├── app/
│   ├── main.py              # FastAPI: health, image and video endpoints
│   ├── model.py             # VehicleDetector: local or MLflow model loading
│   ├── schemas.py           # Pydantic response models
│   ├── stream.py            # WebSocket endpoint and /stream page
│   └── templates/stream.html
├── training/
│   ├── download_dataset.py  # pull the dataset from Roboflow
│   ├── train.py             # train YOLOv8 with MLflow tracking
│   ├── register_best.py     # compare runs, register the best
│   └── configs/             # one YAML per experiment
├── tests/test_api.py        # 32 tests, detector mocked
├── scripts/deploy.sh        # build and push to AWS ECR
├── .github/workflows/ci.yml # lint → test → build → publish
├── Dockerfile               # multi-stage, non-root, health check
├── docker-compose.yml       # api + mlflow
└── docs/                    # screenshots and diagrams
```

</details>

---

## Scope and next step

The project covers the full path from training to a running service. Three things would come next:

- **A harder test:** the results come from the dataset's own validation images. Images from other cameras would show how well the model really generalises.
- **Speed:** measuring inference time at 416 and 640 px would show whether the better accuracy is worth it.
- **Operation:** deployment is a manual script today. A real service would need automatic deployment, HTTPS and monitoring.

<details>
<summary><b>Full list of next steps</b></summary>

- **Evaluated on the dataset's validation split only;** a held-out test set from different cameras would show how well it generalises.
- **Three experiments** is a small search. Next: a larger model (YOLOv8s), longer training at 640 px, and combining high resolution with moderate augmentation.
- **Inference speed isn't benchmarked** per configuration yet; that matters for choosing between 416 and 640 px.
- **Deployment is manual** (script + `docker run`). Next: deploy automatically from CI, put HTTPS in front, and add monitoring (latency, errors, detections per class).
- **The model is loaded once at startup;** reloading a newly registered model would require a restart.

</details>

## License

[MIT](LICENSE)
