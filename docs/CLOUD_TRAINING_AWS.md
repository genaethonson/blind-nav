# Training on AWS (EC2 GPU instance)

AWS console screens and AMI names change. If a step does not match, search the current AWS docs for the same task.
Prices below are approximate; check the EC2 pricing page for your region.

## 1. Account and budget
1. Create or sign in to an AWS account. Check whether your course provides AWS Academy or student credits, and ask
   your instructor. Some free-tier or credit accounts restrict GPU instance types.
2. Set a budget alert first: **Billing > Budgets > Create budget** (for example 20 USD with an email alert).

## 2. Request GPU quota (do this first, it can take hours to days)
New accounts often have a quota of 0 GPU vCPUs.
1. Use ONE region for everything. AWS "project" accounts are assigned a single region at sign-up (shown at
   settings.aws.com > Project > Overview > Additional Info, and in the console address as `region=...`).
   This project's region is **US East (Ohio), `us-east-2`**. Key pairs, quotas and instances are per region.
2. Open **Service Quotas > AWS services > Amazon EC2**.
3. Find **Running On-Demand G and VT instances** and request an increase to **8** vCPUs
   (a `g4dn.xlarge` needs 4; 8 leaves room).
4. State the reason briefly: university computer vision course project, short training runs.

## 3. Launch the instance (after quota is approved)
Make sure the console address still shows `region=us-east-2` before each step.
1. **EC2 > Launch instance.**
2. **AMI:** search for "Deep Learning" and choose a current *Deep Learning ... GPU PyTorch (Ubuntu)* AMI. It has the
   NVIDIA driver, CUDA and PyTorch preinstalled.
3. **Instance type:** `g4dn.xlarge` (one NVIDIA T4, about 0.5 USD per hour on demand).
4. **Key pair:** create one, download the `.pem` file, and keep it safe (for example `Documents\blindnav-key.pem`).
5. **Network:** allow SSH (port 22) from **My IP** only.
6. **Storage:** 100 GB gp3.
7. Launch, then copy the instance's **Public IPv4 address** from the console.

## 4. Connect from PowerShell
Windows needs the key file locked down first:

```powershell
cd $HOME\Documents
icacls .\blindnav-key.pem /inheritance:r
icacls .\blindnav-key.pem /grant:r "$($env:USERNAME):(R)"
ssh -i .\blindnav-key.pem ubuntu@<PUBLIC-IP>
```

Replace `<PUBLIC-IP>` with the real address (no angle brackets). Type `yes` when asked about the host.

## 5. Set up on the instance
```bash
nvidia-smi                      # confirm the T4 is visible
# the login message names the PyTorch environment to activate, for example:
source activate pytorch         # or: conda activate pytorch   (follow the message shown)
git clone https://github.com/genaethonson/blind-nav.git
cd blind-nav
pip install ultralytics mlflow
```
If the repo is private, use a GitHub personal access token as the password, or copy the code with `scp` instead.

## 6. Get the dataset onto the instance
From a **second** PowerShell window on your laptop (not the SSH window):

```powershell
cd $HOME\Documents\blind-nav-repo
Compress-Archive -Path datasets -DestinationPath datasets.zip -Force
scp -i $HOME\Documents\blindnav-key.pem datasets.zip ubuntu@<PUBLIC-IP>:~/blind-nav/
```

Back in the SSH window:

```bash
cd ~/blind-nav
sudo apt-get install -y unzip && unzip -q datasets.zip
```

For larger datasets, upload to an S3 bucket and use `aws s3 cp` on the instance (give the instance an IAM role with
read access to the bucket).

## 7. Train
```bash
python train/train.py --data data/indoor.yaml --model yolov8s.pt --epochs 100 --device 0 --dataset-version v1
```
Use `tmux` or `screen` so the run survives a dropped connection. Training should take on the order of an hour,
depending on dataset size.

## 8. Copy results back, then shut down
Ultralytics nests its output folders (for example `runs/detect/runs/indoor/weights/best.pt`), so do not guess the
path. When training finishes it prints `Done. Best weights: <path>`, and on the instance you can also run:

```bash
find ~/blind-nav/runs -name best.pt
```

Use the path it shows (relative to `~/blind-nav/`) in place of `<BEST-PT-PATH>` below.

From your laptop:

```powershell
cd $HOME\Documents\blind-nav-repo
mkdir models -ErrorAction SilentlyContinue
scp -i $HOME\Documents\blindnav-key.pem ubuntu@<PUBLIC-IP>:~/blind-nav/<BEST-PT-PATH> models\best.pt
scp -r -i $HOME\Documents\blindnav-key.pem ubuntu@<PUBLIC-IP>:~/blind-nav/mlruns .
```

Then in the EC2 console choose **Instance state > Stop** (or **Terminate** when you are completely finished).
A running GPU instance bills by the hour even when idle. Also delete unused volumes and snapshots afterwards.

## 9. Use the model
```powershell
$env:BLINDNAV_MODEL = "models/best.pt"
python live_pipeline.py
mlflow ui          # opens the experiment history from the copied mlruns folder
```

## Evidence to keep for your report
Screenshots of the quota approval, the running instance, `nvidia-smi`, the training log, and the MLflow run.
