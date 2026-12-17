# Complaint Router

Predicts which bank department should handle a customer complaint, from its text.

- **Data:** [CFPB complaint narratives archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/), complaints from 2018 to 2026
- **Model:** TF-IDF + logistic regression
- **Evaluation:** train on older complaints, test on newer ones

## Setup (PowerShell)

    uv sync --all-extras

## Run

    .venv\Scripts\python -m complaint_router.download
    .venv\Scripts\python -m complaint_router.prepare --raw data/raw --out data/prepared
    .venv\Scripts\python -m complaint_router.train --data data/prepared --out outputs

## Start the API

    .venv\Scripts\python -m uvicorn complaint_router.api.main:app

Open http://localhost:8000 for the employee screen and http://localhost:8000/docs for the API documentation.

## Test

    .venv\Scripts\python -m pytest

## Train in Azure ML

[azure/pipeline.yml](azure/pipeline.yml) runs three steps: prepare, train and quality gate. The data comes from the data asset `complaints-raw`, which `python automation/pipeline.py data` downloads and registers. A new model is registered as `complaint-router` only if its macro F1 is at least 0.70 and it beats the latest registered model on the same test set. For the first run in an empty workspace, remove the `current_model` input and the `--current` option.

    az ml job create -f azure/pipeline.yml --subscription <subscription> -g <resource-group> -w <workspace>

After changing a package version, update the Azure environment too:

    uv export --extra train --extra azure --no-emit-project --no-hashes --no-annotate --no-header -o azure/environment/requirements.txt

## Run with Docker

Put a trained model in `outputs/model.joblib`: run the training above, or download a version from Azure ML with `az ml model download`. Copy `.env.example` to `.env` and set a password, then:

    docker compose up -d --build --wait

The employee screen is on http://localhost:8080. If Windows reports that the port is not available, set another one in `.env`, for example `PORT=9080`. `docker compose down` stops everything and keeps the stored complaints.

## Train and deploy automatically

[mlops.yml](.github/workflows/mlops.yml) runs after every change on `main`, or by hand in the Actions tab:

1. **Check** what changed, and skip the steps that are not needed
2. **Data:** download a new data version and register it in Azure ML
3. **Train** in Azure ML, and continue only if the model beats the current one
4. **Build** the API with a new version number, and test it on a temporary cluster
5. **Deploy** it to the local cluster, and go back if the update fails

To train with newer data, add a version to `DATA_VERSIONS` in [download.py](src/complaint_router/download.py), and change the version in [azure/pipeline.yml](azure/pipeline.yml). A version number can be used only once.

Versions:

| What | Example | Where |
|---|---|---|
| Data | `complaints-raw:2` | Azure ML data assets |
| Model | `complaint-router:3` | Azure ML models and GitHub release `model-v3` |
| API | `1.3.0`: major, model, patch | Git tag `v1.3.0` and the image tag in the GitHub registry |

Steps 1, 2, 3 and 5 run on a [self-hosted runner](https://docs.github.com/actions/hosting-your-own-runners) with the label `laptop`. It needs Python, Git, the GitHub CLI, the Azure CLI with the `ml` extension (signed in with `az login`) and Docker Desktop with Kubernetes.

## Run on Kubernetes

These steps use the cluster in Docker Desktop. Copy `k8s/database.env.example` to `k8s/database.env` and set a password. Build `complaint-router:local` and load it into the cluster:

    docker build --build-arg MODEL_VERSION=3 -t complaint-router:local .
    docker save complaint-router:local -o image.tar
    docker cp image.tar desktop-control-plane:/image.tar
    docker exec desktop-control-plane ctr -n k8s.io images import /image.tar

Autoscaling needs [metrics-server](https://github.com/kubernetes-sigs/metrics-server). On a local cluster it also needs the option `--kubelet-insecure-tls`; do not use that option in production.

    kubectl apply -k k8s
    kubectl port-forward -n complaint-router service/api 8081:80

Open http://localhost:8081. To test the load from inside the cluster (PowerShell):

    Get-Content k8s/load_test.py | kubectl run load -i --rm -n complaint-router --restart=Never --image=complaint-router:local -- python - 60 16
