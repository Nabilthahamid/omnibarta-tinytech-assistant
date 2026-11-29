# Shop answer search

10 answers; questions: train 142, validation 46, test 46. Threshold chosen on validation: 0.355.

| model | language | known | Recall@1 | MRR | no-answer precision | no-answer recall | right and answered |
|---|---|---|---|---|---|---|---|
| keyword search (BM25) | all | 34 | 0.353 | 0.514 | - | - | - |
| keyword search (BM25) | bn | 10 | 0.400 | 0.563 | - | - | - |
| keyword search (BM25) | en | 14 | 0.286 | 0.470 | - | - | - |
| keyword search (BM25) | banglish | 10 | 0.400 | 0.525 | - | - | - |
| multilingual-e5-small, untrained | all | 34 | 0.500 | 0.687 | 0.5238 | 0.9167 | 0.3824 |
| multilingual-e5-small, untrained | bn | 10 | 0.400 | 0.642 | 0.6 | 0.75 | 0.3 |
| multilingual-e5-small, untrained | en | 14 | 0.643 | 0.760 | 0.4545 | 1.0 | 0.4286 |
| multilingual-e5-small, untrained | banglish | 10 | 0.400 | 0.631 | 0.6 | 1.0 | 0.4 |
| multilingual-e5-small, fine-tuned | all | 34 | 0.735 | 0.841 | 0.7059 | 1.0 | 0.7059 |
| multilingual-e5-small, fine-tuned | bn | 10 | 0.800 | 0.900 | 1.0 | 1.0 | 0.8 |
| multilingual-e5-small, fine-tuned | en | 14 | 0.786 | 0.875 | 0.7143 | 1.0 | 0.7143 |
| multilingual-e5-small, fine-tuned | banglish | 10 | 0.600 | 0.733 | 0.5 | 1.0 | 0.6 |

## How to read this

- All questions were written by the developer, and test questions are new sentences on known topics.
- With only 10 answers, Recall@5 is not informative; Recall@1 is the useful number.
- BGE-M3 was not compared. Real customer questions are still needed.
