# Trained models

The training scripts save the models here. They are not in Git because they are large (the text
model is about 530 MB). `python scripts/setup.py` creates the ones the app needs.

| folder or file | model | made by |
|---|---|---|
| `nlu/` | intent and detail model (XLM-RoBERTa) | `scripts/train/text_model.py` |
| `escalation.joblib` | urgent-message detector | `scripts/train/urgent_detector.py` |
| `faq/` | shop answer search (multilingual-e5-small) | `scripts/train/faq_search.py` |
| `vision/` | photo search head and index (SigLIP 2) | `scripts/train/photo_search.py` |
| `asr/` | Bangla speech experiment, not used by the app | `scripts/train/speech_model.py` |
| `reply/` | optional reply model adapter | `scripts/train/reply_model.py` |
| `experiments/` | extra training runs with other settings | any training script with `--output` |
