# PDC Assignment 2 - Food-101 Auto-Retrain Pipeline (FA23-BCS-016)

A ResNet-50 food classifier fine-tuned on Kaggle (GPU T4 x2), served by
FastAPI in a Docker container on a cloud VM, and retrained + redeployed
automatically by Jenkins whenever a new `data/batch_*.csv` is pushed.

- App: `http://13.51.110.107:8000` (`GET /accuracy`, `POST /predict`)
- Jenkins job: `http://13.51.110.107:8080/job/Food101-CI-CD-Pipeline/`
- Docker Hub: `amnasparish/fa23-bcs-016-food101` (tags `latest`, `build-N`)

## Project structure

```
pdc-a2-fa23-bcs-016/
├── config/FA23-BCS-016.json   # per-student seed and split fractions
├── split.py                   # builds train.txt / test.txt (instructor's script, unchanged)
├── train.txt, test.txt        # 70% / 20% split, lines like apple_pie/1005649
├── data/                      # batch_NN.csv files (image_id,label) that trigger retraining
├── kaggle/
│   ├── train.py               # Kaggle script: first run or retrain (the "brain")
│   └── kernel-metadata.json   # GPU, internet and dataset sources for the kernel
├── app/
│   ├── app.py                 # FastAPI service
│   ├── metrics.json, model.pt # packaged into the image (written by training)
│   └── requirements.txt
├── ci/build.sh                # Jenkins "Execute shell" body
├── training_artifacts/        # 1-GPU vs 2-GPU benchmark, per-epoch history
├── Dockerfile
└── README.md
```

Food-101 images are never stored in this repo, the VM or the image. Files only
list image IDs, which point to the Kaggle dataset `dansbecker/food-101`.

## Setup

Kaggle (once):
- Phone-verified account with GPU and internet enabled.
- Private datasets: `food101-training-data` (holds `train.txt`, `test.txt`),
  `food101-batch-data`, `food101-checkpoint` (holds `model.pt`, `metrics.json`).

Jenkins VM (once):
- Docker, Python 3 with pip, and the Kaggle CLI for the `jenkins` user
  (`python3 -m pip install --user kaggle`); `jenkins` must be in the `docker` group.
- Credentials bound to the job: `KAGGLE_API_TOKEN`, `DOCKERHUB_USER`, `DOCKERHUB_TOKEN`.
- Freestyle job: SCM = this repo, trigger = "GitHub hook trigger for GITScm polling",
  GitHub webhook `http://<jenkins-ip>:8080/github-webhook/`, build step = `bash ci/build.sh`.
- Authorization: "Logged-in users can do anything" + "Allow anonymous read access".

## Recommended order to run things

### 1. Rebuild the split (no GPU, no cost)
```bash
python split.py config/FA23-BCS-016.json <food-101 folder containing meta/ and images/>
```
Gives `train.txt` (70,700 lines) and `test.txt` (20,200 lines). The other 10% is
reserved for grading and is never used.

### 2. First training (Part-I)
Run `kaggle/train.py` as a Kaggle kernel with GPU T4 x2 and no checkpoint dataset
attached. It fine-tunes an ImageNet ResNet-50 on `train.txt`, evaluates on
`test.txt` only, and writes `model.pt` and `metrics.json`. Upload both as the
`food101-checkpoint` dataset and copy them into `app/`.

### 3. Run the app locally or in Docker
```bash
docker build -t fa23-bcs-016-food101 .
docker run -d --restart always -p 8000:8000 fa23-bcs-016-food101
curl http://localhost:8000/accuracy
curl -X POST -F "image=@pizza.jpg" http://localhost:8000/predict
```
`/accuracy` reads `metrics.json`, so it always describes the model being served:
```json
{"accuracy": 0.8463, "model_version": "build-6", "trained_on_batch": "batch_03",
 "gpus": 2, "train_minutes": 96.39, "student_id": "FA23-BCS-016"}
```

### 4. Trigger a retrain (Part-II)
Add a file `data/batch_NN.csv` with the header `image_id,label` (IDs from `train.txt`),
then:
```bash
git add data/batch_NN.csv && git commit -m "batch NN" && git push
```
Watch the Jenkins console. Every stage prints to the log (upload, kernel status
every 30 s, accuracy comparison), which is the quickest way to see where a build stops.

## How the pipeline works (ci/build.sh)

1. Find the batch CSV added or changed by the latest commit; stop with success if none.
2. Upload it as a new version of `food101-batch-data` and wait until it is ready.
3. `kaggle kernels push` starts `train.py` on GPU T4 x2; poll status every 30 s
   (fail on error, cancel or a 40-minute timeout).
4. Download `model.pt` and `metrics.json` from the kernel output.
5. Gate: compare the new accuracy with `GET /accuracy` of the running app
   (an app that is down counts as 0).
   - **Better:** upload `model.pt` to the checkpoint dataset, build the image,
     push `:latest` and `:build-$BUILD_NUMBER`, replace the container, check
     `/accuracy` answers (roll back to the previous image if it does not), then
     print `model deployed`.
   - **Not better:** print `model rejected`, deploy nothing, finish successfully.

`train.py` has two modes. With no `model.pt` under `/kaggle/input` it does the
first run (ImageNet start, all of `train.txt`). Otherwise it loads `model.pt` and
trains 5 more epochs on the batch rows plus 30,000 random `train.txt` images, so the
model does not forget classes missing from the batch. `gpus` and `train_minutes` in
`metrics.json` always describe the first run and are kept on retrains.

## Notes and limits

- Close any open Kaggle notebook session before a run. An open GPU session can keep
  the pipeline's kernel queued until the 40-minute timeout fails the build.
- The weekly Kaggle GPU quota is about 30 hours.
- Keep secrets in Jenkins Credentials only, never in the repo.
