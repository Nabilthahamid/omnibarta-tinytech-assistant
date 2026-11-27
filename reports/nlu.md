# Understanding model

Encoder: xlm-roberta-base. Training sentences: 8742.

| test set | model | language | n | accuracy | macro-F1 |
|---|---|---|---|---|---|
| new phrasings (templates) | TF-IDF baseline | all | 249 | 0.883 | 0.783 |
| new phrasings (templates) | TF-IDF baseline | banglish | 92 | 0.880 | 0.849 |
| new phrasings (templates) | TF-IDF baseline | bn | 61 | 0.820 | 0.619 |
| new phrasings (templates) | TF-IDF baseline | en | 96 | 0.927 | 0.826 |
| new phrasings (templates) | XLM-RoBERTa (trained) | all | 249 | 0.952 | 0.879 |
| new phrasings (templates) | XLM-RoBERTa (trained) | banglish | 92 | 0.967 | 0.923 |
| new phrasings (templates) | XLM-RoBERTa (trained) | bn | 61 | 0.885 | 0.772 |
| new phrasings (templates) | XLM-RoBERTa (trained) | en | 96 | 0.979 | 0.864 |
| public Bangla e-commerce test | TF-IDF baseline | all | 639 | 0.792 | 0.794 |
| public Bangla e-commerce test | TF-IDF baseline | banglish | 193 | 0.814 | 0.803 |
| public Bangla e-commerce test | TF-IDF baseline | bn | 223 | 0.735 | 0.738 |
| public Bangla e-commerce test | TF-IDF baseline | en | 188 | 0.814 | 0.805 |
| public Bangla e-commerce test | TF-IDF baseline | mixed | 35 | 0.914 | 0.901 |
| public Bangla e-commerce test | XLM-RoBERTa (trained) | all | 639 | 0.842 | 0.837 |
| public Bangla e-commerce test | XLM-RoBERTa (trained) | banglish | 193 | 0.700 | 0.686 |
| public Bangla e-commerce test | XLM-RoBERTa (trained) | bn | 223 | 0.915 | 0.890 |
| public Bangla e-commerce test | XLM-RoBERTa (trained) | en | 188 | 0.899 | 0.891 |
| public Bangla e-commerce test | XLM-RoBERTa (trained) | mixed | 35 | 0.857 | 0.842 |
| other-topic Bangla requests (MASSIVE) | TF-IDF baseline | all | 148 | 0.973 | 0.986 |
| other-topic Bangla requests (MASSIVE) | TF-IDF baseline | bn | 148 | 0.973 | 0.986 |
| other-topic Bangla requests (MASSIVE) | XLM-RoBERTa (trained) | all | 148 | 0.980 | 0.990 |
| other-topic Bangla requests (MASSIVE) | XLM-RoBERTa (trained) | bn | 148 | 0.980 | 0.990 |
| shop probe (written by the developer) | TF-IDF baseline | all | 56 | 0.839 | 0.833 |
| shop probe (written by the developer) | TF-IDF baseline | banglish | 19 | 0.947 | 0.958 |
| shop probe (written by the developer) | TF-IDF baseline | bn | 17 | 0.882 | 0.833 |
| shop probe (written by the developer) | TF-IDF baseline | en | 20 | 0.700 | 0.631 |
| shop probe (written by the developer) | XLM-RoBERTa (trained) | all | 56 | 0.964 | 0.963 |
| shop probe (written by the developer) | XLM-RoBERTa (trained) | banglish | 19 | 0.947 | 0.958 |
| shop probe (written by the developer) | XLM-RoBERTa (trained) | bn | 17 | 0.941 | 0.917 |
| shop probe (written by the developer) | XLM-RoBERTa (trained) | en | 20 | 1.000 | 1.000 |

## Detail extraction (exact match)

| test set | details | precision | recall | F1 |
|---|---|---|---|---|
| new phrasings (templates) | 197 | 0.995 | 0.995 | 0.995 |

## Mistakes on the shop probe

- ভাইয়া সালাম নিবেন | expected greet, got thanks
- order dile koy din e hate pabo | expected delivery, got cancel_order

## How to read this

- Template sentences share their style with the training data, so that score is optimistic.
- The public test set is mostly machine-generated and not about computer accessories.
- The shop probe is small and was written by the developer. Real customer messages are still needed.
