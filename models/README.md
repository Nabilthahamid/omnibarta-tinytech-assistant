# Trained models

The training scripts save the models here. The trained models are in the repository; the large weight
files are stored with Git LFS. `python scripts/setup.py` trains the ones the app needs again.

| folder or file | model | made by |
|---|---|---|
| `nlu/` | intent and detail model (XLM-RoBERTa) | `scripts/train/text_model.py` |
| `escalation.joblib` | urgent-message detector | `scripts/train/urgent_detector.py` |
| `faq/` | shop answer search (multilingual-e5-small) | `scripts/train/faq_search.py` |
| `vision/` | photo search head and index (SigLIP 2) | `scripts/train/photo_search.py` |
| `asr/` | Bangla speech experiment, not used by the app | `scripts/train/speech_model.py` |
| `reply/` | optional reply model adapter | `scripts/train/reply_model.py` |
| `experiments/` | extra training runs with other settings | any training script with `--output` |

## Downloading

A `git clone` with Git LFS installed downloads every large file (about 3.6 GB). GitHub limits these
downloads each month. To clone without them and then fetch only what the app needs (about 1.1 GB):

```powershell
$env:GIT_LFS_SKIP_SMUDGE = "1"
git clone -c core.longpaths=true https://github.com/Nabilthahamid/omnibarta-tinytech-assistant.git omnibarta-project
cd omnibarta-project
git lfs pull --include="models/nlu,models/faq,models/reply"
```

The photo search and urgent-message models are small normal files and always come with the clone.

## Licence

Some training data allows non-commercial use only. Read [the model card](../docs/MODEL_CARD.md) before
using these models.
