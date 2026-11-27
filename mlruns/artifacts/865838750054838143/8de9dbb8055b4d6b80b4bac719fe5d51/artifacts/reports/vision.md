# Product image search

Encoder: google/siglip2-base-patch16-224 (frozen). Photos: 844, products: 237.

| test | model | queries | Recall@1 | Recall@5 |
|---|---|---|---|---|
| held out | zero-shot | 160 | 0.550 | 0.800 |
| augmented | zero-shot | 684 | 0.678 | 0.841 |
| held out | trained head | 160 | 0.644 | 0.894 |
| augmented | trained head | 684 | 0.839 | 0.972 |

Chosen: **trained head**.

## Answering behaviour

Thresholds: match score 0.830, margin 0.080, floor 0.760.

- confident answers: 0.4372
- confident answers correct: 0.9837
- unknown products wrongly confident: 0.0474
- unknown products rejected outright: 0.2879

## How to read this

- Held-out queries are real shop photos never used for training; many are close variants of the gallery photos.
- Augmented queries are synthetic. Neither test uses real customer phone photos, which are still needed.
- Thresholds were chosen on these same queries, so the answering figures are optimistic.
