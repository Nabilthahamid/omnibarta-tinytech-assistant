# Understanding models compared

Same 8742 training and 1040 validation sentences for every model; transformers 6 epochs, best epoch by validation macro-F1.

## new phrasings (templates) (n = 249)

| model | accuracy | macro-F1 | 95% interval | F1 banglish | F1 bn | F1 en | slot F1 |
|---|---|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.883 | 0.783 | 0.649–0.850 | 0.849 | 0.619 | 0.826 | - |
| BiLSTM | 0.815 | 0.722 | 0.615–0.783 | 0.807 | 0.577 | 0.698 | 0.599 |
| MuRIL | 0.960 | 0.817 | 0.713–0.881 | 0.994 | 0.748 | 0.709 | 0.930 |
| BanglaBERT | 0.968 | 0.903 | 0.794–0.949 | 0.903 | 0.842 | 0.864 | 0.957 |
| XLM-RoBERTa seed 7 | 0.912 | 0.881 | 0.767–0.930 | 0.894 | 0.781 | 0.864 | 0.987 |
| XLM-RoBERTa seed 123 | 0.936 | 0.874 | 0.744–0.933 | 0.923 | 0.746 | 0.864 | 0.990 |
| XLM-RoBERTa seed 42 (used by the assistant) | 0.952 | 0.879 | 0.749–0.938 | 0.923 | 0.772 | 0.864 | 0.995 |

## public Bangla e-commerce test (n = 639)

| model | accuracy | macro-F1 | 95% interval | F1 banglish | F1 bn | F1 en | F1 mixed | slot F1 |
|---|---|---|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.792 | 0.794 | 0.761–0.823 | 0.803 | 0.738 | 0.805 | 0.901 | - |
| BiLSTM | 0.695 | 0.691 | 0.655–0.722 | 0.597 | 0.734 | 0.673 | 0.906 | - |
| MuRIL | 0.768 | 0.731 | 0.701–0.759 | 0.640 | 0.758 | 0.721 | 0.894 | - |
| BanglaBERT | 0.878 | 0.869 | 0.841–0.895 | 0.858 | 0.942 | 0.801 | 0.939 | - |
| XLM-RoBERTa seed 7 | 0.837 | 0.833 | 0.799–0.861 | 0.736 | 0.852 | 0.854 | 0.939 | - |
| XLM-RoBERTa seed 123 | 0.844 | 0.835 | 0.803–0.864 | 0.698 | 0.890 | 0.859 | 0.977 | - |
| XLM-RoBERTa seed 42 (used by the assistant) | 0.842 | 0.837 | 0.805–0.864 | 0.686 | 0.890 | 0.891 | 0.842 | - |

## other-topic Bangla requests (MASSIVE) (n = 148)

| model | accuracy | macro-F1 | 95% interval | F1 bn | slot F1 |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.973 | 0.986 | 0.972–0.997 | 0.986 | - |
| BiLSTM | 0.932 | 0.965 | 0.943–0.986 | 0.965 | - |
| MuRIL | 0.980 | 0.990 | 0.976–1.000 | 0.990 | - |
| BanglaBERT | 0.953 | 0.976 | 0.958–0.993 | 0.976 | - |
| XLM-RoBERTa seed 7 | 0.966 | 0.983 | 0.965–0.997 | 0.983 | - |
| XLM-RoBERTa seed 123 | 0.960 | 0.979 | 0.965–0.993 | 0.979 | - |
| XLM-RoBERTa seed 42 (used by the assistant) | 0.980 | 0.990 | 0.976–1.000 | 0.990 | - |

## shop probe (written by the developer) (n = 56)

| model | accuracy | macro-F1 | 95% interval | F1 banglish | F1 bn | F1 en | slot F1 |
|---|---|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.839 | 0.833 | 0.651–0.907 | 0.958 | 0.833 | 0.631 | - |
| BiLSTM | 0.768 | 0.757 | 0.580–0.841 | 0.854 | 0.615 | 0.656 | - |
| MuRIL | 0.839 | 0.806 | 0.638–0.863 | 0.810 | 0.917 | 0.665 | - |
| BanglaBERT | 0.929 | 0.929 | 0.761–0.977 | 0.917 | 1.000 | 0.810 | - |
| XLM-RoBERTa seed 7 | 0.964 | 0.967 | 0.822–1.000 | 0.883 | 1.000 | 1.000 | - |
| XLM-RoBERTa seed 123 | 0.946 | 0.945 | 0.783–0.986 | 0.875 | 1.000 | 0.925 | - |
| XLM-RoBERTa seed 42 (used by the assistant) | 0.964 | 0.963 | 0.812–1.000 | 0.958 | 0.917 | 1.000 | - |

## How to read this

- Overlapping intervals mean the test cannot tell two models apart.
- Template sentences share their style with training; the other sets are small or machine-generated.
- BanglaBERT was used without its extra text normaliser. Real customer messages are still needed.
