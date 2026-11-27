# OmniBarta Support: the TinyTech assistant

A university project: a deep-learning customer support assistant for
[TinyTech](https://tinytechbd.com). Customers type or speak in Bangla, English or Banglish,
or upload a product photo.

## Run it

From this folder, in PowerShell:

```powershell
.\.venv\Scripts\python.exe run.py --open
```

Then use the page at http://127.0.0.1:8765. Press `Ctrl+C` in the terminal to stop.

| option | effect |
|---|---|
| `--share` | also give a temporary public link |
| `--no-voice` | start faster without the speech model |
| `--reply-model` | reword simple replies with the fine-tuned language model (slower) |
| `--port 8800` | use another port |

**Accounts:** product, price, stock, delivery and warranty questions need no account. For order
questions, create an account on the page with an email and password; it gets two sample orders.
Passwords are stored only as salted hashes. Emails are not checked and there is no password reset.

### Share a temporary public link

Stop the local chatbot, then run `.\.venv\Scripts\python.exe run.py --share`.

It prints a `trycloudflare.com` link that works only while that window is open and the computer is
awake, and changes at every start. Anyone with the link can use the assistant, so share it only for
a demonstration and ask visitors not to use real passwords. Public accounts and orders are stored
apart, in `data/shop_public/`. It needs Cloudflare's `cloudflared.exe` in `.tools/cloudflared/`.

## See the training results in MLflow

With Docker Desktop open:

```powershell
docker compose up -d mlflow             # start the page: http://127.0.0.1:5000
docker compose run --rm mlflow-import   # load the saved results
docker compose down                     # stop; the loaded results are kept
```

The results are copied from the files that training wrote (`scripts/evaluate/log_mlflow.py`), not
logged while training. Training graphs exist for the text model (8 epochs) and the Bangla speech
model (5 points); the other runs hold final scores. Run the import again after new training. The
training graphs are in a run's **Model metrics** tab, in the group `0_training`.

## Folders

```text
run.py              start the chatbot
omnibarta/          the program
  chat/             one conversation turn: engine, dialogue rules, PC-setup advisor, orders, replies
  text/             understanding messages: training data, intent model, urgent messages, shop answers
  voice/            speech to text, product-word repair, speech training, spoken replies
  vision/           product photo search
  web/              web page, server, accounts, public-link limits
  catalog.py        products from the shop website
  language.py       language detection and text cleaning
  media.py          checking and reading uploaded photos and recordings
  config.py, metrics.py
scripts/
  prepare/          get products, download models and data, study the data
  train/            one script for each trained part
  evaluate/         tests, comparisons, final report, MLflow import
configs/            settings, intents, shop answers, pass marks
tests/              automatic tests
reports/            measured results
docs/               model card
data/               products, orders, datasets (not in Git)
checkpoints/        trained models (not in Git)
```

## Models

| part | method | code |
|---|---|---|
| What the customer wants, and details | XLM-RoBERTa fine-tuned for intent and slot tags | `omnibarta/text` |
| Urgent messages | rules and a small classifier | `omnibarta/text/escalation.py` |
| Shop questions | fine-tuned multilingual-e5-small | `omnibarta/text/faq.py` |
| Product photo search | SigLIP 2 features, contrastive projection head | `omnibarta/vision` |
| Voice input | faster-whisper large-v3, product-word repair | `omnibarta/voice` |
| Product, type, budget, order number | the model's detail tags, with rules as backup | `omnibarta/chat/details.py` |
| Conversation, orders, handover | state machine over shop facts | `omnibarta/chat` |
| Setups and several products at once | asks budget, use and wired/wireless, then picks in-stock items | `omnibarta/chat/advisor.py` |
| Replies | templates; optional QLoRA rewording with a fact check | `omnibarta/chat/responder.py`, `llm.py` |
| Web app | FastAPI and one HTML page | `omnibarta/web` |

## Rebuild the data and models

You do not need this to run the chatbot. Training **replaces** the saved models in `checkpoints/`
and the reports. Run in this order:

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py scripts\prepare\get_products.py                # prices, stock and photos from the shop
& $py scripts\prepare\download.py                    # models and training data
& $py scripts\prepare\study_data.py                  # data study and clean splits

& $py scripts\train\text_model.py --epochs 8         # intent and detail model
& $py scripts\train\urgent_detector.py               # urgent-message detector
& $py scripts\train\faq_search.py                    # shop answer search
& $py scripts\train\photo_search.py                  # photo search
& $py scripts\train\speech_model.py --steps 2500     # Bangla speech experiment (about 2 hours)
& $py scripts\train\reply_model.py                   # reply model

& $py scripts\prepare\download.py --test-data        # public test data
& $py scripts\evaluate\compare_text_models.py        # compare five kinds of model
& $py scripts\evaluate\public_tests.py               # accuracy on public and your own data
& $py scripts\evaluate\detail_reading.py             # details: rules compared with the model
& $py scripts\evaluate\final_report.py               # pass marks
```

The speech scripts also need the FLEURS test clips in `data/raw/fleurs/`, which are not downloaded
by these scripts.

**New products on the website:** run `get_products.py`, then
`scripts\train\photo_search.py --index-only`, then restart the chatbot.

## Test the code

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

## Results

See [docs/MODEL_CARD.md](docs/MODEL_CARD.md) and `reports/final.md`: 17 pass marks met, 3 missed,
5 not measured.

## Your own test data

Fill the sheets in `data/collection/` (see its README), then run `public_tests.py` and
`final_report.py` from `scripts/evaluate/`.

## Limits

- Orders are **sample data**. No real order system is connected.
- Prices and stock are a snapshot; refresh the catalog before relying on them.
- Bangla speech recognition is weak (77% word errors on the FLEURS test).
- Not ready for permanent public use: use the temporary link for demonstrations only.
- Spoken replies use an online Microsoft service (edge-tts) and are off by default.

## Data licences

Bangla e-commerce intents and BanglaBERT are non-commercial; Bitext is CDLA-Sharing 1.0; MASSIVE and
Amazon Berkeley Objects are CC BY 4.0; CLINC150 is CC BY 3.0; OpenSLR 53 is CC BY-SA 4.0; FLEURS is
CC BY 4.0; XLM-RoBERTa and e5 are MIT; SigLIP 2 and Qwen2.5-1.5B are Apache-2.0. Shop data belongs to
TinyTech. Review these before any commercial use.
