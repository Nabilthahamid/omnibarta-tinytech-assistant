# Bangla speech recognition

Test: 200 FLEURS bn_in clips, never used for training. Training: 13458 clips of OpenSLR 53 (part 0), validation 300 clips from other speakers.

| model | word error rate | character error rate | seconds per clip |
|---|---|---|---|
| whisper-small, untrained | 1.130 | 1.017 | - |
| whisper-small, fine-tuned | 0.778 | 0.488 | - |
| fine-tuned, as used by the assistant (faster-whisper) | 0.771 | 0.431 | 1.78 |
| large-v3, as used before (faster-whisper) | 0.769 | 0.367 | 3.92 |

The assistant uses the large-v3 model for Bangla speech.

## Training

| step | loss | validation WER |
|---|---|---|
| 500 | 0.906 | 0.992 |
| 1000 | 0.237 | 0.745 |
| 1500 | 0.176 | 0.699 |
| 2000 | 0.134 | 0.684 |
| 2500 | 0.112 | 0.683 |

Peak GPU memory in training: 5.7 GB.

## How to read this

- FLEURS is read news-style text, not shop requests. Own shop voice queries were not recorded.
- Only one of sixteen OpenSLR 53 parts was used; more data should lower the error further.
