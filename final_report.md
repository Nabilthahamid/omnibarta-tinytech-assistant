---
institute: Advanced Training on Semiconductor and ICT Technology, BRAC University
kind: Final Capstone Project
title: "OmniBarta Support: a Bangla, English and Banglish customer-support assistant with voice and photo input"
author: "Md. Nabil Thahamid Chowdhury"
trainee: "1000127525"
date: "28 November 2026"
batch: SICIP Batch 2
---

# 1 Introduction

## 1.1 Brief Introduction

**Domain:** natural language processing for e-commerce customer support, with speech and image input.

**System type:** a task-oriented chatbot that combines fine-tuned deep-learning models with shop
data and dialogue rules.

**Purpose:** answer the routine questions of customers of TinyTech (tinytechbd.com), a computer
accessory shop in Bangladesh, and pass difficult cases to a person.

**Summary:** a customer types in Bangla, English or Banglish (Bangla written in English letters),
speaks, or uploads a product photo. The system finds what the customer wants and the details in the
message, looks up products, rules and orders, and replies in the same language. It is served as a web
page and an API, in Docker. All training runs are recorded in MLflow.

## 1.2 Problem Statement

**Input:** a text message, a voice recording, or a product photo.

**Output:** a reply in the customer's language, with product cards when useful, or a handover to a
person.

**Users:** customers of a small online shop, and the shop staff who receive the handovers.

**Why it matters:** customers ask the same questions about price, stock, delivery and warranty at any
hour, often mixing two languages. A small shop cannot answer all of them quickly by hand, and a
general chatbot does not know the shop's products or rules.

## 1.3 Objectives

1. Train deep-learning models that understand Bangla, English and Banglish messages, and compare them
   with simpler baselines.
2. Add shop-answer retrieval, product photo search and speech input, using transfer learning.
3. Track every training run in MLflow with its settings, scores and model files.
4. Provide a web interface and API where a user can send sample input and see the output.
5. Package the application in Docker and make the project reproducible from a fresh copy.

# 2 Dataset and Preparation

## 2.1 Datasets

| Dataset | Samples used | Input | Target | Licence |
|---|---|---|---|---|
| Bangla e-commerce voice decisions (Hugging Face) | 4,302 train, 639 test | text | intent | non-commercial |
| Bitext customer support (Hugging Face) | 1,263 train | text | intent | CDLA-Sharing 1.0 |
| Amazon MASSIVE, Bangla | 599 train, 148 test | text | off-topic requests | CC BY 4.0 |
| Sentence templates written for this project | 2,578 train, 249 test | text | intent and details | project |
| OpenSLR 53 Bengali speech, one of 16 parts | 13,458 train, 300 validation | audio | transcript | CC BY-SA 4.0 |
| TinyTech shop website | 237 products, 844 photos | image, text | product | shop's own |
| FLEURS (test only) | 200 Bangla clips | audio | transcript | CC BY 4.0 |
| CLINC150 (test only) | 290 | English text | intent | CC BY 3.0 |
| Amazon Berkeley Objects (test only) | 299 photos | image | "not our product" | CC BY 4.0 |

**Text task.** In total there are 8,742 training and 1,040 validation sentences. There are 16 intent
classes: greet, thanks, product search, product details, price, stock, return policy, warranty,
delivery, discount, order status, cancel order, contact human, complaint, payment and out of scope.
Four kinds of detail are tagged in the words: product, category, order number and price.

| Split | Rows | Bangla | English | Banglish | Mixed |
|---|---|---|---|---|---|
| Train | 8,742 | 2,868 | 3,444 | 2,061 | 369 |
| Validation | 1,040 | 405 | 265 | 311 | 59 |

![Training sentences for each intent](reports/figures/support_intents.png)

**Photo task.** 237 products with 844 photos, mainly keyboards, mice, keycaps, gamepads and
headphones. One photo of every product with three or more photos (160 photos) is never used for
training and serves as a test query.

**Shop answers.** 10 answers with developer-written questions: 142 train, 46 validation, 46 test.

## 2.2 Data Access

No dataset is stored in the repository, and `data/` is listed in `.gitignore`. The script
`scripts/prepare/download.py` downloads the public datasets and pretrained models, and
`scripts/prepare/get_products.py` collects the products and photos from the shop website into
`data/`. `scripts/setup.py` runs what the application needs in one command.

## 2.3 Preprocessing

- **Text:** Unicode cleaning, language labelling, mapping each source's labels to the 16 intents.
- **Quality checks:** 1,800 duplicate training rows and 12 sentences with two different intents were
  removed. No sentence is shared between training and any other split.
- **Details:** character positions are converted to one begin/inside/outside tag per token.
- **Photos:** resizing for the image encoder; six extra "phone-like" versions of every photo with a
  new background, angle, crop, light and blur.
- **Audio:** file checks and conversion to 16 kHz mono with FFmpeg, removal of silence, and masking
  parts of the spectrogram (SpecAugment) during speech training. Training and validation use
  different speakers.

# 3 Methodology

## 3.1 Course Techniques

| Technique | Where used |
|---|---|
| Text, image and audio preprocessing | `src/omnibarta/language.py`, `text/dataset.py`, `vision/finetune.py`, `media.py` |
| Data augmentation | phone-like photos; SpecAugment for speech |
| Transformers | XLM-RoBERTa, multilingual-e5, SigLIP 2, Whisper, Qwen2.5 |
| Transfer learning and fine-tuning | all trained models |
| LoRA and 4-bit quantisation (QLoRA) | reply model |
| Multi-task learning | one model for intent and detail tags |
| Contrastive learning and retrieval | photo search and shop-answer search |
| Recurrent network and classical baselines | BiLSTM, TF-IDF with logistic regression, BM25 |
| Optimisation | AdamW, one-cycle and cosine schedules, gradient clipping, mixed precision |
| Hyperparameter tuning | runs with different epochs, steps, learning rates and C |
| Evaluation | accuracy, macro-F1, bootstrap intervals, Recall@k, MRR, WER, ROUGE-L, calibration |
| MLflow | `src/omnibarta/tracking.py`; runs in `mlruns/` |
| API and user interface | FastAPI and an HTML page in `app/` |
| Docker | `Dockerfile` for the app; `docker-compose.yml` for MLflow |
| Reproducibility | pinned packages, settings files, seed 42, automatic tests |

## 3.2 Model Architecture

| Part | Backbone (pretrained weights) | Head and loss | Optimiser and settings (final run) |
|---|---|---|---|
| Intent and details | XLM-RoBERTa base | intent head on the first token and a tag head on every token; sum of two cross-entropy losses; dropout 0.1 | AdamW, learning rate 3e-5, weight decay 0.01, one-cycle schedule, batch 32, 8 epochs, 64 tokens |
| Urgent messages | none | character 2 to 5 n-gram TF-IDF with class-weighted logistic regression, combined with rules | C = 4 |
| Shop answers | multilingual-e5-small | mean-pooled sentence vectors; cross-entropy over answers plus a penalty that keeps unanswerable questions away | AdamW, 5e-5, batch 32, 6 epochs |
| Photo search | SigLIP 2 base, frozen | residual projection head (hidden size 512); supervised contrastive loss, temperature 0.07 | AdamW, 1e-3, weight decay 0.05, cosine schedule, 200 steps of 64 products with 4 views |
| Speech (experiment) | Whisper small | sequence-to-sequence cross-entropy | AdamW, 1e-5, one-cycle, batch 16, 2,500 steps |
| Reply rewording (optional) | Qwen2.5-1.5B-Instruct, 4-bit | LoRA, rank 16; language-model loss on the reply only | AdamW, 2e-4, one-cycle, batch 8, 700 steps |

For speech input the application uses Whisper large-v3 without further training, because it made
fewer errors than the fine-tuned small model (Section 4.2).

**How a message is answered.** The text model reads the intent and details. Rules support it for
budgets and order numbers, and a separate detector looks for urgent cases. A dialogue manager then
reads the shop database or the shop-answer search and fills a reply template. A photo is encoded and
compared with all shop photos; thresholds decide between "this product", "is it one of these?" and
"not found". Replies state only facts from the database and the shop rules.

## 3.3 Training Strategy

**Setup.** One computer with an NVIDIA RTX 3060 (12 GB), PyTorch with CUDA 12.6, seed 42. The final
training took about three hours: text model 6 minutes, photo search 3, reply model 34, model
comparison 16 and speech 101; the other two take under a minute.

**Validation and selection of the best model.**

| Model | Kept during training | Chosen between runs by |
|---|---|---|
| Intent and details | epoch with the best validation macro-F1 | validation macro-F1 |
| Shop answers | epoch with the most validation questions answered correctly or correctly refused | the same validation score |
| Speech | checkpoint with the lowest validation word error rate | one run |
| Photo search | last step | scores on held-out and altered photos (no separate validation set) |
| Urgent detector | threshold allowing at most 2% false alarms on validation | recall on the developer's test messages |

The confidence of the text model is calibrated on validation data (temperature scaling), and the
photo thresholds are set so that at most 5% of unknown products are accepted.

# 4 Experiments and Results

## 4.1 MLflow Experiments

Training scripts send each run to an MLflow server started with Docker Compose. A run holds its
**parameters** (base model, epochs or steps, learning rate, batch size, seed, data sizes),
**metrics** (loss and validation scores per step, final test scores), and **artifacts** (model files,
reports and training-curve plots). The `mlruns/` folder is part of the repository; its large weight
files are stored with Git LFS.

There are 22 runs in eight experiments: 19 training runs and 3 evaluations of the whole assistant.
A review found that the first two evaluations used some test sentences that had also been used in
training. The third, final evaluation uses only unseen sentences; task success stayed at 97.2%.

![All training runs in MLflow](screenshots/mlflow_runs.png)

| Experiment | Run | Main score | Kept |
|---|---|---|---|
| Text model | 8 epochs, 3e-5 | best validation macro-F1 0.858 (epoch 6) | yes |
| Text model | 4 epochs, 1e-5 | best validation macro-F1 0.757 (epoch 3) | |
| Shop answers | 6 epochs, 5e-5 | best epoch (3), validation: 0.647 answered correctly, 1.000 refused correctly | yes |
| Shop answers | 12 epochs, 2e-5 | best epoch (8), validation: 0.618 answered correctly, 1.000 refused correctly | |
| Photo search | 200 steps, 1e-3 | held-out Recall@1 0.669 | yes |
| Photo search | 600 steps, 3e-4 | held-out Recall@1 0.644 | |
| Urgent detector | C = 4 | recall 0.842 | yes |
| Urgent detector | C = 0.5 | recall 0.684 | |

In each of these four experiments one earlier run repeats the settings of the kept run and gave the
same scores.

![Text model runs](screenshots/mlflow_text_runs.png)

![Photo search runs](screenshots/mlflow_photo_runs.png)

**Best run of the main model and why.** For the text model, 8 epochs at 3e-5 is clearly better than 4
epochs at 1e-5 on validation (best macro-F1 0.858 against 0.757) and on the public test (84.2% against
67.1% correct). The shorter, slower run had not finished learning.

![Training curves of the text model](screenshots/mlflow_text_curves.png)

## 4.2 Results

| Metric | Test data | Value | Baseline |
|---|---|---|---|
| Intent accuracy | 639 public Bangla e-commerce messages | 84.2% | TF-IDF 79.2% |
| Intent accuracy, Bangla / English / Banglish | same | 91.5% / 89.9% / 70.0% | |
| Intent accuracy | 56 shop messages by the developer | 96.4% | TF-IDF 83.9% |
| Intent accuracy | 290 CLINC150 English messages | 61.4% | |
| Detail F1 | 197 details in new template sentences | 0.995 | |
| Shop answers, Recall@1 | 34 answerable questions | 76.5% | untrained 50.0%, BM25 35.3% |
| Photo Recall@1 / Recall@5 | 160 held-out photos | 66.9% / 88.7% | untrained 55.0% / 80.0% |
| Photo Recall@1 | 684 altered photos | 85.1% | untrained 67.8% |
| Unknown product wrongly accepted | 299 Amazon photos | 0% | |
| Urgent recall / precision | 38 developer messages | 84.2% / 100% | rules only recall 47.4% |
| Urgent recall / precision | 1,745 held-out sentences, 12 urgent | 66.7% / 14.5% | rules only 50.0% / 35.3% |
| Bangla word error rate | 200 FLEURS clips | large-v3 76.9%, fine-tuned small 78.3% | untrained small 113.0% |
| Reply adds unsupported facts | 240 unseen products | 0% | untrained 23.3% |
| Task success, whole assistant | 144 scripted conversations, unseen sentences | 97.2% | |
| Reply time, 95th percentile | text / photo / voice | 0.02 / 0.04 / 4.0 s | |

**Comparison of text models** on the public Bangla e-commerce test:

| Model | Accuracy | Macro-F1 |
|---|---|---|
| BanglaBERT | 87.8% | 0.869 |
| XLM-RoBERTa, seed 123 | 84.4% | 0.835 |
| XLM-RoBERTa, seed 42 (used) | 84.2% | 0.837 |
| XLM-RoBERTa, seed 7 | 83.7% | 0.833 |
| TF-IDF with logistic regression | 79.2% | 0.794 |
| MuRIL | 76.8% | 0.731 |
| BiLSTM | 69.5% | 0.691 |

![Confusion of intents](reports/figures/nlu_confusion.png)

![Training curves of the speech model](screenshots/mlflow_speech_curves.png)

**Interpretation.**

- Fine-tuning helps clearly: shop-answer search and photo search both improve over the same models
  without training.
- BanglaBERT scores higher than XLM-RoBERTa on the public Bangla test, and TF-IDF is better than
  XLM-RoBERTa on its Banglish part (macro-F1 0.80 against 0.69). XLM-RoBERTa was kept because it is
  made for many languages, tags details better (F1 0.995 against 0.957 for BanglaBERT) and scored
  highest on the shop messages. The comparison models trained for 6 epochs and the used model for 8.
- The fine-tuned speech model improved greatly over untrained Whisper small but stayed slightly
  behind Whisper large-v3, so large-v3 is used.
- Of 25 pass marks set for the project, 17 are met, 3 are missed (urgent recall, "no answer"
  precision, Bangla speech) and 5 are not measured because they need real customers.
- Photo and urgent settings were chosen on test data, and several test sets were written by the
  developer, so those scores are optimistic.

# 5 Prediction App and Docker

## 5.1 Prediction Pipeline

1. The browser or an API client sends text, a photo or a recording to `/api/chat`.
2. The server checks the size and type of an upload.
3. Speech is converted to text; a photo is searched among the shop photos.
4. The text model, detail rules and urgent detector read the message.
5. The dialogue manager looks up products, rules or orders and writes the reply.
6. The reply, product cards and detected intent are returned.

The same pipeline can be used from the command line with `scripts/predict.py`.

## 5.2 User Interface

The interface is one HTML page served by FastAPI, with a message box, a photo button and a
microphone button.

![Questions in English, Bangla and Banglish](screenshots/app_docker_text.png)

![A sample photo attached](screenshots/app_docker_upload.png)

![Products found for the photo](screenshots/app_docker_photo_result.png)

The photo above is a shop product photo that was rotated, cropped and darkened for the
demonstration. The assistant lists the correct mouse first and asks the customer to confirm, because
several models look alike.

![A spoken question](screenshots/app_docker_voice.png)

The voice example uses a computer-generated English recording.

## 5.3 Docker Serving

The `Dockerfile` builds an image with Python 3.11, FFmpeg and the pinned packages. The trained
models, data and downloaded weights are mounted into the container, so they are not part of the
image. The container uses the GPU, listens on port 8765 and has a health check. The screenshots in
Section 5.2 were taken from the running container; text, photo and voice requests and the rejection
of a wrong file type were tested against it.

![Health check of the container](screenshots/app_docker_health.png)

| Container | Image | State | Port |
|---|---|---|---|
| tinytech-test | tinytech-assistant (12.2 GB) | running, healthy | 127.0.0.1:8765 |

# 6 Repository and Reproducibility

**Repository:** https://github.com/Nabilthahamid/omnibarta-tinytech-assistant

## 6.1 Contents

| Item | Content |
|---|---|
| `README.md` | setup, commands, screenshots |
| `final_report.md` | this report |
| `requirements.txt`, `requirements.lock` | packages |
| `.gitignore` | excluded files |
| `Dockerfile`, `docker-compose.yml` | containers |
| `src/` | models and chatbot logic |
| `app/` | server and web page |
| `scripts/` | data preparation, training, evaluation, inference |
| `configs/` | settings, intents, shop answers and rules |
| `tests/` | automatic tests |
| `screenshots/` | application, Docker and MLflow |
| `mlruns/` | MLflow runs |
| `models/`, `data/` | trained models are committed, large weight files with Git LFS; data is not committed |

## 6.2 What Is Not Committed

Raw and downloaded data, virtual environments, model caches, credentials and accounts are excluded by
`.gitignore`. `mlruns/` and `models/` are not ignored.

## 6.3 Order of Reproduction

Install the pinned packages in a Python 3.11 environment; start the MLflow server; run the setup
script, which downloads the data and models and trains the four models the application needs; review
the runs in MLflow; run the evaluation scripts; then build and start the Docker image. The exact
commands are in `README.md`. Scores may differ slightly on another GPU, and the shop's products
change over time.

# 7 Limitations and Future Work

## 7.1 Limitations

- Bangla speech is often transcribed wrongly.
- Banglish is understood less well than Bangla or English.
- About half of unrelated English requests are treated as shop questions.
- Some urgent complaints are missed, and on held-out ordinary sentences most urgent alarms are
  false (2.7% of ordinary sentences raise one).
- There is no test with real customers, their phone photos or recordings, or human ratings of replies.
- Several test sets were written by the developer, and the public Bangla test is mostly
  machine-generated.
- Orders are sample data, and prices are a snapshot of the website.
- The application runs on one computer; a public link is only temporary.

## 7.2 Future Work

- Collect and label real customer messages, photos and voice queries, with consent.
- Train the speech model on all parts of OpenSLR 53 and on shop vocabulary.
- Try BanglaBERT together with XLM-RoBERTa, and improve Banglish training data.
- Add a validation set for photo search and urgent detection.
- Connect the shop's order system and host the application permanently.

# 8 Conclusion

The project addresses the repeated support questions of a Bangladeshi computer accessory shop in
three languages. The system fine-tunes several deep-learning models and combines them with the
shop's own data behind a web page and API that run in Docker. On scripted conversations it completes
97.2% of tasks; intent accuracy is 84.2% on a public Bangla e-commerce test. The application shows
this by answering typed and spoken questions and finding products from a photo.

The main lessons were that a simple baseline can be strong and must be compared, that a fine-tuned
small model does not always beat a large pretrained one, that thresholds for "I do not know" matter
as much as accuracy, and that test data from real users is still the largest missing part.

# Appendix A: Checklist

| Requirement | Status |
|---|---|
| Approved domain | yes |
| Public GitHub repository | yes |
| No dataset in the repository | yes |
| Data downloadable by script | yes |
| MLflow tracking used | yes |
| `mlruns/` included | yes |
| At least two runs with different settings | yes |
| MLflow screenshot | yes |
| Sample input upload in the app | yes |
| Application served with Docker | yes |
| Docker screenshot | yes |
| Course techniques stated | yes |
| Deadline respected | yes |

# Appendix B: Final Notes

The final project is required for certification. During a review, the trainee should be able to
explain the code, training, MLflow runs, Docker setup, application, screenshots and results.
