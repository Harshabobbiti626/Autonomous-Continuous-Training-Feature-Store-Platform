# Profile B: Kubeflow Pipelines Standalone on KinD / Kubernetes

> Recommended RAM allocation for Docker Desktop / Kubernetes node: **12–16 GB RAM** (on a 32 GB+ host or cloud EKS/GKE/AKS cluster).

## 1. Create KinD Cluster & Load Platform Image

```bash
kind create cluster --config k8s/kind-config.yaml
docker build -f docker/platform.Dockerfile -t mlops-platform:latest .
kind load docker-image mlops-platform:latest --name mlops-kfp-local
```

## 2. Install Kubeflow Pipelines Standalone (v2)

```bash
export PIPELINE_VERSION=2.17.0
kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/cluster-scoped-resources?ref=$PIPELINE_VERSION"
kubectl wait --for condition=established --timeout=60s crd/applications.app.k8s.io
kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/env/dev?ref=$PIPELINE_VERSION"
```

## 3. Deploy Platform Services & Access KFP UI

```bash
kubectl apply -f k8s/platform/deployments.yaml
kubectl port-forward -n kubeflow svc/ml-pipeline-ui 8080:80
```

Set `EXECUTION_PROFILE=kfp_cluster` and `KFP_API_HOST=http://localhost:8080` so `retrain-controller` dispatches runs directly to KFP via `kfp.Client`.
