# Urgent-case detector

Classifier threshold (validation): 0.378.

| test set | method | urgent | other | recall | precision | false alarms |
|---|---|---|---|---|---|---|
| held-out sentences | rules | 12 | 1733 | 0.500 | 0.353 | 0.006 |
| held-out sentences | classifier | 12 | 1733 | 0.500 | 0.133 | 0.022 |
| held-out sentences | rules or classifier | 12 | 1733 | 0.667 | 0.145 | 0.027 |
| developer probe | rules | 19 | 19 | 0.474 | 1.000 | 0.000 |
| developer probe | classifier | 19 | 19 | 0.632 | 1.000 | 0.000 |
| developer probe | rules or classifier | 19 | 19 | 0.842 | 1.000 | 0.000 |

## How to read this

- The urgent sentences and the probe were written by the developer; the rules were written knowing the same topics.
- Treat these numbers as optimistic until real customer messages are tested.
