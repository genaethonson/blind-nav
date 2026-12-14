# Training on a cloud GPU (GCP example; Azure and AWS equivalents below)

Console screens and image names change, so check the current provider docs if a step does not match.

## 0. Do this first: request GPU quota
New accounts often have a GPU quota of 0. Request 1 NVIDIA T4 in one region right away (it can take hours to days).
Student credits or free trials may cover the cost; check your provider's current offer.

## 1. Create a GPU VM (GCP)
Use a Deep Learning VM image so CUDA and PyTorch are preinstalled. List current image families first:

```bash
gcloud compute images list --project deeplearning-platform-release --no-standard-images
```

Example (replace the image family with a current PyTorch GPU one):

```bash
gcloud compute instances create blindnav-train \
  --zone=us-central1-a --machine-type=n1-standard-8 \
  --accelerator=type=nvidia-tesla-t4,count=1 \
  --image-family=<pytorch-gpu-family> --image-project=deeplearning-platform-release \
  --maintenance-policy=TERMINATE --boot-disk-size=100GB \
  --metadata=install-nvidia-driver=True
```

## 2. Get code and data onto it
```bash
gcloud compute ssh blindnav-train --zone=us-central1-a
git clone <your-repo-url> && cd blind-nav
pip install ultralytics mlflow
gcloud storage cp -r gs://<your-bucket>/datasets ./datasets      # upload the dataset to a bucket first
nvidia-smi                                                       # confirm the GPU is visible
```

## 3. Train
```bash
python train/train.py --data data/indoor.yaml --model yolov8s.pt --epochs 100 --device 0 --dataset-version v1
```
MLflow writes to `mlruns/` in the repo folder. Copy it back with the weights so you can open `mlflow ui` locally.

## 4. Save results, then STOP the VM
```bash
gcloud storage cp runs/indoor/weights/best.pt gs://<your-bucket>/models/
gcloud storage cp -r mlruns gs://<your-bucket>/mlruns
exit
gcloud compute instances stop blindnav-train --zone=us-central1-a     # stops GPU charges
```
Delete the VM and disk when you are completely done.

## Equivalents
| | GCP | Azure | AWS |
|---|---|---|---|
| GPU machine | Compute Engine + T4, or Vertex AI Workbench | Azure ML compute instance with a T4 (NC T4 series) | EC2 g4dn.xlarge with a Deep Learning AMI, or SageMaker |
| Storage | Cloud Storage bucket | Blob Storage | S3 |
| Quota step | GPU quota request | vCPU quota for the NC family | Service quota for G instances |

Optional stretch goal: deploy the API container to a managed container service (for example Cloud Run) to show
cloud deployment as well as cloud training.
