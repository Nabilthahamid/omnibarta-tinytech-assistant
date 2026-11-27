# Understanding model

Encoder: xlm-roberta-base. Training sentences: 8742.

| test set | model | language | n | accuracy | macro-F1 |
|---|---|---|---|---|---|
| new phrasings (templates) | TF-IDF baseline | all | 249 | 0.883 | 0.783 |
| new phrasings (templates) | TF-IDF baseline | banglish | 92 | 0.880 | 0.849 |
| new phrasings (templates) | TF-IDF baseline | bn | 61 | 0.820 | 0.619 |
| new phrasings (templates) | TF-IDF baseline | en | 96 | 0.927 | 0.826 |
| new phrasings (templates) | XLM-RoBERTa (trained) | all | 249 | 0.831 | 0.737 |
| new phrasings (templates) | XLM-RoBERTa (trained) | banglish | 92 | 0.783 | 0.733 |
| new phrasings (templates) | XLM-RoBERTa (trained) | bn | 61 | 0.689 | 0.642 |
| new phrasings (templates) | XLM-RoBERTa (trained) | en | 96 | 0.969 | 0.775 |
| public Bangla e-commerce test | TF-IDF baseline | all | 639 | 0.792 | 0.794 |
| public Bangla e-commerce test | TF-IDF baseline | banglish | 193 | 0.814 | 0.803 |
| public Bangla e-commerce test | TF-IDF baseline | bn | 223 | 0.735 | 0.738 |
| public Bangla e-commerce test | TF-IDF baseline | en | 188 | 0.814 | 0.805 |
| public Bangla e-commerce test | TF-IDF baseline | mixed | 35 | 0.914 | 0.901 |
| public Bangla e-commerce test | XLM-RoBERTa (trained) | all | 639 | 0.671 | 0.652 |
| public Bangla e-commerce test | XLM-RoBERTa (trained) | banglish | 193 | 0.539 | 0.501 |
| public Bangla e-commerce test | XLM-RoBERTa (trained) | bn | 223 | 0.753 | 0.709 |
| public Bangla e-commerce test | XLM-RoBERTa (trained) | en | 188 | 0.707 | 0.685 |
| public Bangla e-commerce test | XLM-RoBERTa (trained) | mixed | 35 | 0.686 | 0.644 |
| other-topic Bangla requests (MASSIVE) | TF-IDF baseline | all | 148 | 0.973 | 0.986 |
| other-topic Bangla requests (MASSIVE) | TF-IDF baseline | bn | 148 | 0.973 | 0.986 |
| other-topic Bangla requests (MASSIVE) | XLM-RoBERTa (trained) | all | 148 | 0.878 | 0.935 |
| other-topic Bangla requests (MASSIVE) | XLM-RoBERTa (trained) | bn | 148 | 0.878 | 0.935 |
| shop probe (written by the developer) | TF-IDF baseline | all | 56 | 0.839 | 0.833 |
| shop probe (written by the developer) | TF-IDF baseline | banglish | 19 | 0.947 | 0.958 |
| shop probe (written by the developer) | TF-IDF baseline | bn | 17 | 0.882 | 0.833 |
| shop probe (written by the developer) | TF-IDF baseline | en | 20 | 0.700 | 0.631 |
| shop probe (written by the developer) | XLM-RoBERTa (trained) | all | 56 | 0.875 | 0.851 |
| shop probe (written by the developer) | XLM-RoBERTa (trained) | banglish | 19 | 0.789 | 0.717 |
| shop probe (written by the developer) | XLM-RoBERTa (trained) | bn | 17 | 0.941 | 0.917 |
| shop probe (written by the developer) | XLM-RoBERTa (trained) | en | 20 | 0.900 | 0.842 |

## Detail extraction (exact match)

| test set | details | precision | recall | F1 |
|---|---|---|---|---|
| new phrasings (templates) | 197 | 0.949 | 0.949 | 0.949 |

## Mistakes on the shop probe

- ভাইয়া সালাম নিবেন | expected greet, got thanks
- hello bhaiya keu ki ache | expected greet, got out_of_scope
- how long are your products covered | expected warranty, got order_status
- order dile koy din e hate pabo | expected delivery, got cancel_order
- headphone e ek pasher sound ashe na, khub kharap | expected complaint, got product_search
- can I pay with bKash on delivery | expected payment, got delivery
- nagad e taka pathano jabe? | expected payment, got return_policy

## How to read this

- Template sentences share their style with the training data, so that score is optimistic.
- The public test set is mostly machine-generated and not about computer accessories.
- The shop probe is small and was written by the developer. Real customer messages are still needed.
