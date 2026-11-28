# Model card: TinyTech support assistant

A university project. Trained and measured on 2026-11-27 and 28 on one RTX 3060 (12 GB). The runs
are in MLflow (`mlruns/`); each model in use comes from the run whose name starts with FINAL.

## Intended use

Answering product, price, stock, delivery, warranty, return and order questions for TinyTech in
Bangla, English and Banglish, from text, voice or a product photo. It is a demonstration: orders are
sample data. The server runs on one computer and can be shared for a demonstration through a
temporary public link.

Not for: public or commercial use, payments, or decisions about a real customer's order.

## Models

| task | model | trained here | licence of base or data |
|---|---|---|---|
| Intent and details | XLM-RoBERTa base, 8 epochs, learning rate 3e-5 | yes | MIT; training data includes non-commercial data |
| Urgent messages | rules and character n-gram classifier, C = 4 | yes | developer-written data |
| Shop answers | multilingual-e5-small, 6 epochs, 5e-5 | yes | MIT |
| Product photos | SigLIP 2 base with projection head, 200 steps, 1e-3 | head only | Apache-2.0 |
| Speech to text | Whisper large-v3 (faster-whisper) | no | MIT |
| Speech experiment, not used | Whisper small, 2500 steps, 1e-5 | yes | Apache-2.0; OpenSLR 53 CC BY-SA 4.0 |
| Reply rewording (optional, off) | Qwen2.5-1.5B-Instruct, QLoRA, 700 steps | adapter | Apache-2.0 |
| Speech output (optional, off) | edge-tts online service | no | Microsoft service |

## Results on data not used for training

| what | data | result |
|---|---|---|
| Intent, overall | 639 public Bangla e-commerce messages (mostly machine-generated) | 84.2% correct |
| Intent, Bangla / English / Banglish | same | 91.5% / 89.9% / 70.0% |
| Unrelated English requests and greetings | 290 CLINC150 messages | 61.4% correct |
| Details (product, type, budget, order) | 57 harder developer-written messages | model with rules backup 61, rules only 52, model only 52, of 67 correct |
| Shop answers, right answer first | 34 developer-written questions | 76.5% |
| Right product first / in top 5 | 160 held-out shop website photos | 66.9% / 88.7% |
| Products the shop does not sell | 299 Amazon catalog photos | 97.3% "not found", 0% wrong match |
| Bangla speech, large-v3 (used) | 200 FLEURS clips | 76.9% word errors |
| Bangla speech, fine-tuned small (not used) | same | 78.3% word errors |
| Urgent messages | 19 urgent and 19 ordinary developer messages | 84.2% found, no false alarm |
| Urgent messages | 1,745 held-out sentences, 12 urgent | 66.7% found, 14.5% of alarms right |
| Whole assistant | 144 developer-written scripted conversations, sentences not used in training | 97.2% task success |

All pass marks and their status are in `reports/final.md`.

## Known weaknesses

- Bangla speech is often written down wrongly.
- Banglish messages are understood less well than Bangla or English ones.
- About half of unrelated English requests in CLINC150 were treated as shop questions.
- BanglaBERT scored higher than the used text model on the public Bangla test.
- Photo search can fail on angles or backgrounds unlike the shop's pictures.
- Photo and urgent settings were chosen on their test sets, so those scores are optimistic.
- Urgent complaints can be missed (84% found on a small developer list, 67% on 12 held-out ones), and
  most urgent alarms on held-out sentences were false.
- No evaluation with real customers, phone photos, shop voice recordings or human ratings.

## Safety and privacy

Anyone using the page can create an account with an email and password; only a salted hash of the
password is stored, emails are not verified, and each new account receives two sample orders. Orders
are shown only to their own signed-in account, and cancelling needs a yes. Replies use
catalog and shop-rule facts. Phone and ID numbers are masked in logs. Turning on spoken replies sends
the reply text to an online Microsoft service.
