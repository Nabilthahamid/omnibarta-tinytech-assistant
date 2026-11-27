# Bangla speech recognition

Test: 200 FLEURS bn_in clips, never used for training. Training: 13458 clips of OpenSLR 53 (part 0), validation 300 clips from other speakers.

| model | word error rate | character error rate | seconds per clip |
|---|---|---|---|
| whisper-small, untrained | 1.130 | 1.017 | - |
| whisper-small, fine-tuned | 0.779 | 0.494 | - |
| fine-tuned, as used by the assistant (faster-whisper) | 0.783 | 0.432 | 1.65 |
| large-v3, as used before (faster-whisper) | 0.769 | 0.367 | 3.73 |

The assistant uses the large-v3 model for Bangla speech.

## Training

| step | loss | validation WER |
|---|---|---|
| 500 | 0.908 | 1.077 |
| 1000 | 0.238 | 0.751 |
| 1500 | 0.176 | 0.695 |
| 2000 | 0.135 | 0.701 |
| 2500 | 0.114 | 0.692 |

Peak GPU memory in training: 5.7 GB.

## How to read this

- FLEURS is read news-style text, not shop requests. Own shop voice queries were not recorded.
- Only one of sixteen OpenSLR 53 parts was used; more data should lower the error further.
