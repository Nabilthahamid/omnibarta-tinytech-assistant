# Support data: study and preparation

## Splits

| split | rows | bn | en | banglish | mixed |
|---|---|---|---|---|---|
| train | 8742 | 2868 | 3444 | 2061 | 369 |
| validation | 1040 | 405 | 265 | 311 | 59 |
| test: new phrasings (templates) | 249 | 61 | 96 | 92 | 0 |
| test: public Bangla e-commerce test | 639 | 223 | 188 | 193 | 35 |
| test: other-topic Bangla requests (MASSIVE) | 148 | 148 | 0 | 0 | 0 |
| test: shop probe (written by the developer) | 56 | 17 | 20 | 19 | 0 |

Sources in training: bangla_ecom 4302, bitext 1263, massive 599, template 2578

## Training sentences per intent

![intents](figures/support_intents.png)

| intent | bn | en | banglish | mixed |
|---|---|---|---|---|
| cancel_order | 146 | 249 | 123 | 27 |
| complaint | 119 | 227 | 108 | 26 |
| contact_human | 97 | 323 | 92 | 27 |
| delivery | 125 | 330 | 127 | 19 |
| discount | 133 | 134 | 114 | 25 |
| greet | 102 | 74 | 86 | 8 |
| order_status | 136 | 281 | 129 | 31 |
| out_of_scope | 705 | 89 | 84 | 10 |
| payment | 111 | 335 | 98 | 24 |
| price | 172 | 186 | 162 | 31 |
| product_details | 138 | 135 | 139 | 0 |
| product_search | 296 | 294 | 261 | 54 |
| return_policy | 93 | 327 | 94 | 29 |
| stock | 204 | 211 | 181 | 29 |
| thanks | 165 | 140 | 143 | 29 |
| warranty | 126 | 109 | 120 | 0 |

Below 100 examples (bn, en, banglish): contact_human/bn (97), contact_human/banglish (92), greet/en (74), greet/banglish (86), out_of_scope/en (89), out_of_scope/banglish (84), payment/banglish (98), return_policy/bn (93), return_policy/banglish (94)

## Quality checks

![lengths](figures/support_lengths_photos.png)

- Median length in characters: bn 27, en 32, banglish 25, mixed 24
- Sentences whose script does not fit their language label: 61
- Invalid detail spans: 0
- Sentences shared between training and another split: 0
- Near-duplicates (similarity 90 or more) in a sample of 1500 training sentences: 71

## Rejected rows

| split | reason | rows |
|---|---|---|
| new phrasings (templates) | also_in_an_earlier_split | 13 |
| new phrasings (templates) | duplicate | 74 |
| other-topic Bangla requests (MASSIVE) | also_in_an_earlier_split | 2 |
| public Bangla e-commerce test | also_in_an_earlier_split | 17 |
| public Bangla e-commerce test | duplicate | 150 |
| train | duplicate | 1800 |
| train | same_text_two_intents | 12 |
| validation | also_in_an_earlier_split | 22 |
| validation | duplicate | 212 |

## Product photos

- 237 products, 844 photos; 0 products without a photo, 41 with one, 175 with fewer than five.
- Near-identical photo pairs: 104; product pairs sharing a near-identical photo: 59.

## Not done

- A person has not reviewed 100 random rows per source.
- There are no real customer messages, phone photos or voice queries yet (see data/collection/).
