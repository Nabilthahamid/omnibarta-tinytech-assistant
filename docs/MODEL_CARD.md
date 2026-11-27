# Model card: TinyTech support assistant

A university project. Measured on 2026-11-26 on one RTX 3060 (12 GB).

## Intended use

Answering product, price, stock, delivery, warranty, return and order questions for TinyTech in
Bangla, English and Banglish, from text, voice or a product photo. It is a demonstration: orders are
sample data. The server runs on one computer and can be shared for a demonstration through a
temporary public link.

Not for: public or commercial use, payments, or decisions about a real customer's order.

## Models

| task | model | trained here | licence of base or data |
|---|---|---|---|
| Intent and details | XLM-RoBERTa base | yes | MIT; training data includes CC BY-NC-SA 4.0 |
| Urgent messages | rules and character n-gram classifier | yes | developer-written data |
| Shop answers | multilingual-e5-small | yes | MIT |
| Product photos | SigLIP 2 base with projection head | head only | Apache-2.0 |
| Speech to text | Whisper large-v3 (faster-whisper) | no | MIT |
| Reply rewording (optional) | Qwen2.5-1.5B-Instruct, QLoRA | adapter | Apache-2.0 |
| Speech output (optional) | edge-tts online service | no | Microsoft service |

## Results on data not used for training

| what | data | result |
|---|---|---|
| Intent, overall | 639 public Bangla e-commerce messages (mostly machine-generated) | 84.2% correct |
| Intent, Bangla / English / Banglish | same | 91.5% / 89.9% / 70.0% |
| Unrelated English requests and greetings | 290 CLINC150 messages | 61.4% correct |
| Details (product, type, budget, order) | 57 harder developer-written messages | model with rules backup 61, rules only 52, model only 52, of 67 correct |
| Right product first / in top 5 | 160 held-out shop website photos | 64.4% / 89.4% |
| Products the shop does not sell | 299 Amazon catalog photos | 97.3% "not found", 0% wrong match |
| English speech | 200 FLEURS clips | 4.6% word errors |
| Bangla speech | 200 FLEURS clips | 76.9% word errors |
| Whole assistant | 144 developer-written scripted conversations | 97.2% task success |

All plan gates and their status are in `reports/final.md`.

## Known weaknesses

- Bangla speech is often written down wrongly.
- Banglish messages are understood less well than Bangla or English ones.
- About half of unrelated English requests in CLINC150 were treated as shop questions.
- Photo search can fail on angles or backgrounds unlike the shop's pictures.
- Urgent complaints can be missed (84% found on a small developer list).
- No evaluation with real customers, phone photos, shop voice recordings or human ratings.

## Safety and privacy

Anyone using the page can create an account with an email and password; only a salted hash of the
password is stored, emails are not verified, and each new account receives two sample orders. Orders
are shown only to their own signed-in account, and cancelling needs a yes. Replies use
catalog and shop-rule facts. Phone and ID numbers are masked in logs. Turning on spoken replies sends
the reply text to an online Microsoft service.
