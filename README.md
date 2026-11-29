# OmniBarta Support: the TinyTech assistant

A deep-learning customer-support chatbot for [TinyTech](https://tinytechbd.com), a computer
accessory shop in Bangladesh. Customers type in **Bangla, English or Banglish**, speak, or upload a
**product photo**. The assistant answers about products, prices, stock, delivery, warranty, returns
and orders, suggests PC setups from products in stock, and passes complaints to a human.

University capstone project. Orders are sample data.

![The assistant answering in three languages](screenshots/app_docker_text.png)

## Contents

[Requirements](#requirements) · [Setup](#setup-from-a-fresh-clone) · [Run](#run-the-app) ·
[Inference](#inference-from-the-command-line-or-api) · [Docker](#docker) · [Training](#training-and-evaluation) ·
[MLflow](#mlflow-experiment-tracking) · [Results](#results) · [Course techniques](#course-techniques-used) ·
[Structure](#repository-structure) · [Data](#data) · [Limitations](#limitations-and-possible-improvements)

Full report: [final_report.md](final_report.md) ([Word version](final_report.docx)).
Model details: [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## Requirements

| need | used here |
|---|---|
| Operating system | Windows 11 (commands below are PowerShell) |
| GPU | NVIDIA RTX 3060, 12 GB. Training needs a CUDA GPU |
| Python | 3.11 |
| FFmpeg | on `PATH` (`winget install Gyan.FFmpeg`) or in `.tools/ffmpeg/bin/` |
| Docker Desktop | for MLflow and for the containerised app |
| Disk and internet | about 40 GB free including the Docker image; downloads are large (several GB) |

## Setup from a fresh clone

```powershell
git clone -c core.longpaths=true https://github.com/Nabilthahamid/omnibarta-tinytech-assistant.git omnibarta-project
cd omnibarta-project

py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install uv==0.13.10
& $py -m uv pip install --python $py -r requirements.lock `
    --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match

docker compose up -d mlflow        # training is recorded here: http://127.0.0.1:5000
& $py scripts\setup.py             # downloads data and models, collects products, trains
```

The trained models are in the repository, stored with [Git LFS](https://git-lfs.com). With Git LFS
installed, `git clone` also downloads them (about 3.6 GB). GitHub's free allowance for these
downloads is limited each month, so clone without them if you do not need them
(see [Trained models](models/README.md)). `setup.py` trains the app's models again and replaces the
downloaded ones. To run the downloaded models instead, replace the `setup.py` line with:

```powershell
& $py scripts\prepare\download.py --app
& $py scripts\prepare\get_products.py --url https://tinytechbd.com
```

`scripts/setup.py` downloads everything into `data/` and `.hf/` (both ignored by Git), reads the
product list and photos from the shop website, and trains the four models the app needs: text
understanding, urgent messages, shop answers and photo search. Speech uses Whisper large-v3 as
downloaded. Add `--no-mlflow` to train without recording.

## Run the app

```powershell
.\.venv\Scripts\python.exe app\run.py --open
```

The page opens at http://127.0.0.1:8765. Type a message, press **Photo** to upload a product photo,
or press **Talk** to speak. Press `Ctrl+C` to stop. After setup the app works without internet
(spoken replies and the public link need it).

With **Auto language**, speech is read as English only when Whisper is at least 60% sure, otherwise as
Bangla (`auto_english_min` in [configs/base.yaml](configs/base.yaml)). Choosing a language in the list
skips this detection.

| option | effect |
|---|---|
| `--no-voice` | start faster without the speech model |
| `--reply-model` | reword simple replies with the fine-tuned language model (slower, fact checked) |
| `--port 8800` | use another port |
| `--share` | also give a temporary public link (needs `cloudflared.exe` in `.tools/cloudflared/`) |

Product, delivery and warranty questions need no account. For order questions, create an account on
the page; it receives two sample orders. Only a salted hash of the password is stored.

## Inference from the command line or API

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py scripts\predict.py "Switch lagbe"
& $py scripts\predict.py --photo path\to\product.jpg
& $py scripts\predict.py --audio path\to\question.wav
& $py scripts\predict.py "amar order kothay" --customer demo
```

Each prints the intent, confidence, language, reply and matching products as JSON.

With the app running, the same through the API (`session_id` is any 8 to 64 letters or digits):

```powershell
curl.exe -F session_id=demo-0001 -F "text=How much is delivery outside Dhaka?" http://127.0.0.1:8765/api/chat
curl.exe -F session_id=demo-0001 -F image=@product.jpg  http://127.0.0.1:8765/api/chat
curl.exe -F session_id=demo-0001 -F audio=@question.wav http://127.0.0.1:8765/api/chat
```

| upload | output |
|---|---|
| ![A photo attached](screenshots/app_docker_upload.png) | ![Matching products](screenshots/app_docker_photo_result.png) |

Voice input (a spoken English question; the page shows what was heard):

![Voice question and answer](screenshots/app_docker_voice.png)

## Docker

The image holds the code and packages. Data and models are mounted from this folder, so complete the
setup above first. Stop any app already using port 8765.

```powershell
docker build -t tinytech-assistant .

docker run --rm --gpus all -p 127.0.0.1:8765:8765 `
    -v "${PWD}/data:/app/data" -v "${PWD}/models:/app/models" -v "${PWD}/.hf:/app/.hf" `
    tinytech-assistant
```

Open http://127.0.0.1:8765. The first start loads the models and takes under a minute here;
`http://127.0.0.1:8765/healthz` answers when it is ready. The screenshots in this README were taken
from this container.

![Health check of the container](screenshots/app_docker_health.png)

The running container and image, as listed by Docker ([screenshots/docker_run.txt](screenshots/docker_run.txt)):

```text
NAMES           IMAGE                STATUS          PORTS
tinytech-test   tinytech-assistant   Up (healthy)    127.0.0.1:8765->8765/tcp
```

## Training and evaluation

Each training script **replaces** that model in `models/` and its report in `reports/`, and records
a run in MLflow. Add `--output models/experiments/<name>` to try settings without replacing anything.
The defaults are the settings of the final runs. Times are from an RTX 3060.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py scripts\prepare\download.py                 # all models, training data, speech test clips
& $py scripts\prepare\download.py --test-data     # public data used only for testing
& $py scripts\prepare\study_data.py               # data study and leak check

& $py scripts\train\text_model.py                 # intent and details, about 6 min
& $py scripts\train\urgent_detector.py            # urgent messages, under 1 min
& $py scripts\train\faq_search.py                 # shop answer search, under 1 min
& $py scripts\train\photo_search.py               # photo search, about 3 min
& $py scripts\train\speech_model.py               # Bangla speech experiment, about 100 min
& $py scripts\train\reply_model.py                # optional reply model, about 35 min

& $py scripts\evaluate\compare_text_models.py     # five other text models, about 16 min
& $py scripts\evaluate\public_tests.py            # public test data and your own sheets
& $py scripts\evaluate\detail_reading.py          # detail extraction: rules and model
& $py scripts\evaluate\final_report.py            # whole assistant against the pass marks
```

Another run with different settings, for comparison:

```powershell
& $py scripts\train\text_model.py --epochs 4 --lr 1e-5 --run-name "4 epochs lr 1e-5" --output models/experiments/text-lr1e-5
```

New products on the website: run `scripts\prepare\get_products.py --url https://tinytechbd.com`,
then `scripts\train\photo_search.py --index-only`, then restart the app. Before running
`final_report.py` or `detail_reading.py` after that, train the text model again: their unseen test
sentences are worked out from the product list used in training.

Tests: `.\.venv\Scripts\python.exe -m pytest tests -q`

## MLflow experiment tracking

To only **look at the training runs**, no Python, GPU, data or training is needed: clone the
repository, start Docker Desktop and run the first command below. The first line skips the large model
files, which are not needed for this.

```powershell
$env:GIT_LFS_SKIP_SMUDGE = "1"
git clone -c core.longpaths=true https://github.com/Nabilthahamid/omnibarta-tinytech-assistant.git omnibarta-project
cd omnibarta-project

docker compose up -d mlflow     # then open http://127.0.0.1:5000
docker compose down             # stop; the runs stay in mlruns/
```

`mlruns/` is in the repository. Every run has its settings, scores (per step where training has
steps), reports, plots and model files. The run whose name starts with **FINAL** made the model in
use. Large weight files (`model.pt`, `*.safetensors`) are stored with Git LFS because GitHub refuses
normal files over 100 MB. After a clone that skipped them, `git lfs pull --include="mlruns"` downloads
those of the runs.

| experiment | runs | what differs |
|---|---|---|
| text-model | 3 | epochs and learning rate (8, 3e-5 against 4, 1e-5) |
| urgent-detector | 3 | regularisation C = 4 and C = 0.5 |
| faq-search | 3 | epochs and learning rate (12, 2e-5 against 6, 5e-5) |
| photo-search | 3 | steps and learning rate (600, 3e-4 against 200, 1e-3) |
| text-model-comparison | 5 | BiLSTM, MuRIL, BanglaBERT, XLM-RoBERTa with two other seeds |
| speech-model | 1 | Whisper small on Bangla speech, 2500 steps |
| reply-model | 1 | Qwen2.5-1.5B with QLoRA, 700 steps |
| final-evaluation | 3 | the whole assistant; only the FINAL run tests it on sentences never used in training |

In each training experiment with three runs, one earlier run has the same settings as the FINAL run
and got the same scores, which shows the result can be repeated. The speech and reply runs were saved after training, so their
*Duration* column shows only the saving time; the measured training time is in the run's
description and in the metric `training_minutes`.

![All training runs](screenshots/mlflow_runs.png)

![Experiments](screenshots/mlflow_experiments.png)

![Text model runs compared](screenshots/mlflow_text_runs.png)

![Photo search runs compared](screenshots/mlflow_photo_runs.png)

![Other text models compared](screenshots/mlflow_comparison_runs.png)

![A final run: metrics and settings](screenshots/mlflow_text_final_run.png)

![Training curves of the text model](screenshots/mlflow_text_curves.png)

![Training curves of the speech model](screenshots/mlflow_speech_curves.png)

More: [shop answer runs](screenshots/mlflow_faq_runs.png),
[urgent detector runs](screenshots/mlflow_urgent_runs.png),
[speech run overview](screenshots/mlflow_speech_final_run.png).

## Results

Measured on data not used for training. Details in `reports/`.

| part | test | result | compared with |
|---|---|---|---|
| Intent (XLM-RoBERTa) | 639 public Bangla e-commerce messages | 84.2% correct (Bangla 91.5, English 89.9, Banglish 70.0) | TF-IDF 79.2% |
| Intent | 56 shop messages written by the developer | 96.4% correct | TF-IDF 83.9% |
| Details (product, budget...) | 197 details in new template sentences | F1 0.995 | |
| Shop answers (e5) | 34 answerable test questions | right answer first 76.5% | untrained 50.0%, keyword search 35.3% |
| Photo search (SigLIP 2) | 160 held-out shop photos | first 66.9%, top five 88.7% | untrained 55.0%, 80.0% |
| Photo search | 299 Amazon photos of products not sold | 0% wrongly accepted | |
| Urgent messages | 19 urgent and 19 ordinary developer messages | 84.2% found, no false alarm | rules only 47.4% |
| Urgent messages | 12 urgent among 1,745 held-out sentences | 66.7% found; 14.5% of alarms right | rules only 50.0% found |
| Bangla speech | 200 FLEURS clips, word error rate | Whisper large-v3 76.9% (used) | fine-tuned small 78.3%, untrained small 113.0% |
| Reply model (QLoRA) | 240 products not seen in training | adds unsupported facts 0% | untrained 23.3% |
| Whole assistant | 144 scripted conversations, sentences not used in training | 97.2% task success, no other customer's data shown | |

Speed and memory: text replies in 0.02 s, photo in 0.04 s, voice in 4.0 s (95th percentile), 4.6 GB
of GPU memory. Pass marks: **17 met, 3 missed** (urgent recall, "no answer" precision, Bangla
speech) and **5 not measured** because they need real customers.

Read these with care:

- BanglaBERT scores higher than the used model on the public Bangla test (87.8% against 84.2%), and
  TF-IDF is better on its Banglish part (macro-F1 0.80 against 0.69). XLM-RoBERTa was kept because
  it is made for many languages (BanglaBERT is a Bangla model), tags details better (F1 0.995
  against 0.957) and scored highest on the shop messages.
- The photo and urgent settings were chosen by their scores on the test sets above (there is no
  separate validation set for them), so those two results are optimistic.
- Shop and urgent test messages were written by the developer.

## Course techniques used

| technique | where |
|---|---|
| Text preprocessing: Unicode and Bangla cleaning, language detection, duplicate and leak removal | `src/omnibarta/language.py`, `src/omnibarta/text/dataset.py`, `scripts/prepare/study_data.py` |
| Image preprocessing and augmentation (angle, crop, light, blur) | `src/omnibarta/vision/finetune.py` |
| Audio preprocessing (FFmpeg, 16 kHz, voice-activity filter, SpecAugment) | `src/omnibarta/media.py`, `src/omnibarta/voice/` |
| Transformers | XLM-RoBERTa, multilingual-e5, Whisper, SigLIP 2, Qwen2.5 |
| Transfer learning and fine-tuning | `scripts/train/` |
| LoRA with 4-bit quantisation (QLoRA) | `scripts/train/reply_model.py`, `src/omnibarta/chat/llm.py` |
| Multi-task learning: intent and slot tags in one model | `src/omnibarta/text/model.py` |
| Contrastive learning and embedding retrieval | `src/omnibarta/vision/`, `src/omnibarta/text/faq.py` |
| Recurrent network (BiLSTM) and classical baselines (TF-IDF, BM25) | `scripts/evaluate/compare_text_models.py`, `src/omnibarta/text/` |
| Optimisation: AdamW, one-cycle and cosine schedules, gradient clipping, mixed precision, checkpointing | the training code above |
| Hyperparameter tuning | runs with different epochs, steps, learning rates and C in MLflow |
| Evaluation: accuracy, macro-F1, bootstrap intervals, Recall@k, MRR, WER/CER, ROUGE-L, calibrated thresholds | `src/omnibarta/metrics.py`, `scripts/evaluate/` |
| Experiment tracking with MLflow | `src/omnibarta/tracking.py`, `docker-compose.yml`, `mlruns/` |
| API and user interface (FastAPI, HTML) | `app/` |
| Docker | `Dockerfile`, `docker-compose.yml` |
| Reproducibility: pinned packages, settings files, fixed seed 42, tests | `requirements.lock`, `configs/`, `tests/` |

## Repository structure

```text
app/              web app: run.py (start), server, accounts, public-link limits, page
src/omnibarta/    the program
  chat/           one conversation turn: dialogue rules, setup advisor, orders, replies
  text/           training data, intent model, urgent messages, shop answers
  voice/          speech to text, speech training, spoken replies
  vision/         product photo search
scripts/          setup.py, predict.py, prepare/, train/, evaluate/
configs/          settings, intents, shop answers and rules, pass marks, small test sets
tests/            automatic tests
mlruns/           MLflow runs
reports/          measured results
screenshots/      app, Docker and MLflow
docs/             model card, workflow diagrams and sheets for collecting real test data
models/           trained models; large files are stored with Git LFS
data/             created by the scripts; not in Git
```

## Data

No dataset is stored in this repository. The scripts download them into `data/` and `.hf/`.

| data | use | licence |
|---|---|---|
| [Bangla e-commerce intents](https://huggingface.co/datasets/nafiullah/bangla-ecom-voice-decisions) | text training (4,302) and test (639) | non-commercial |
| [Bitext customer support](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) | text training (1,263) | CDLA-Sharing 1.0 |
| [Amazon MASSIVE, Bangla](https://huggingface.co/datasets/AmazonScience/massive) | off-topic training (599) and test (148) | CC BY 4.0 |
| [OpenSLR 53](https://www.openslr.org/53/) | speech training (13,458 clips, one of 16 parts) | CC BY-SA 4.0 |
| [TinyTech](https://tinytechbd.com) | 237 products and 844 photos | the shop's own data |
| [FLEURS](https://huggingface.co/datasets/google/fleurs) | speech test only | CC BY 4.0 |
| [CLINC150](https://huggingface.co/datasets/clinc/clinc_oos) | English test only (290) | CC BY 3.0 |
| [Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) | 299 photos, test only | CC BY 4.0 |

Written for this project: sentence templates (`configs/intents.yaml`, 2,578 training sentences),
shop answers, rules and small test sets in `configs/`. Model licences: XLM-RoBERTa and e5 MIT,
SigLIP 2 and Qwen2.5-1.5B Apache-2.0, BanglaBERT non-commercial. Check all licences before any
commercial use.

## Limitations and possible improvements

| limitation | possible improvement |
|---|---|
| Bangla speech is often written down wrongly (77% word errors on read news text) | train on all 16 OpenSLR parts and record shop questions |
| Banglish is understood less well than Bangla or English | collect and label real Banglish messages |
| About half of unrelated English requests are treated as shop questions | more off-topic examples and a better rejection threshold |
| Some urgent complaints are missed | more real complaint examples |
| Photo search is untested on customers' phone photos | collect them (`docs/collection/`) and add a validation set |
| No test with real customers or human ratings | a small user study |
| Orders are samples; prices are a snapshot | connect the shop's order and product system |
| Runs on one computer; public links are temporary | host on a GPU server with real accounts |

Spoken replies use an online Microsoft service (edge-tts) and are off by default.
