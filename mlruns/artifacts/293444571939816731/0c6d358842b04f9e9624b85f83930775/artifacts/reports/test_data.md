# Results on test data never used for training

## Public data (not TinyTech customers)

### Messages: public Bangla e-commerce test (n = 639)

| language | n | accuracy | macro-F1 |
|---|---|---|---|
| all | 639 | 0.842 | 0.837 |
| banglish | 193 | 0.700 | 0.686 |
| bn | 223 | 0.915 | 0.890 |
| en | 188 | 0.899 | 0.891 |
| mixed | 35 | 0.857 | 0.842 |

### Messages: other-topic Bangla requests (MASSIVE) (n = 148)

| language | n | accuracy | macro-F1 |
|---|---|---|---|
| all | 148 | 0.980 | 0.990 |
| bn | 148 | 0.980 | 0.990 |

### Messages (CLINC150, English, n = 290)

Accuracy 0.614, macro-F1 0.836.

| true intent | correct | of |
|---|---|---|
| greet | 23 | 30 |
| order_status | 27 | 30 |
| out_of_scope | 99 | 200 |
| thanks | 29 | 30 |

### Photos of products the shop does not sell (Amazon Berkeley Objects, n = 299)

| group | photos | wrongly sure (bad) | asked 'is it one of these?' | said not found (best) |
|---|---|---|---|---|
| other | 150 | 0.0% | 0.0% | 100.0% |
| similar | 149 | 0.0% | 5.4% | 94.6% |
| all | 299 | 0.0% | 2.7% | 97.3% |

## Your own collected data

Nothing yet: fill the sheets with consent marked 'yes', then run this script again.

## How to read this

- CLINC150 messages are about banking and general assistants, so only four intents can be compared.
- Amazon catalog photos are clean studio images, not customers' phone photos.
- Neither public set measures Bangla or Banglish.
