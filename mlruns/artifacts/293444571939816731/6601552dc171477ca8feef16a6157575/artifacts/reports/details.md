# Reading details: rules compared with the model

'Correct' for a product means it is the one found or among the first three offered.

## harder messages (developer-written) (n = 57)

| method | detail | correct | of | exact single product | wrongly found |
|---|---|---|---|---|---|
| rules only | product | 17 | 17 | 11 | 0 of 40 |
| rules only | category | 24 | 28 | - | 0 of 29 |
| rules only | budget | 5 | 14 | - | 0 of 43 |
| rules only | order | 6 | 8 | - | 0 of 49 |
| **rules only** | **all** | **52** | **67** | | **0** |
| model + rules backup | product | 17 | 17 | 11 | 0 of 40 |
| model + rules backup | category | 24 | 28 | - | 0 of 29 |
| model + rules backup | budget | 12 | 14 | - | 0 of 43 |
| model + rules backup | order | 8 | 8 | - | 0 of 49 |
| **model + rules backup** | **all** | **61** | **67** | | **0** |
| model only | product | 17 | 17 | 11 | 0 of 40 |
| model only | category | 18 | 28 | - | 0 of 29 |
| model only | budget | 10 | 14 | - | 0 of 43 |
| model only | order | 7 | 8 | - | 0 of 49 |
| **model only** | **all** | **52** | **67** | | **0** |

Mistakes of the model with rules backup:

- 'ekta valo kibord dekhao': category -> None
- 'amar mous lagbe': category -> None
- 'gaming er jonno hedphone ache?': category -> None
- 'any controler for pc': category -> None
- 'gamepad 2500 er beshi na': budget -> None
- '৫ হাজার টাকার মধ্যে কিবোর্ড': budget -> None

## new template phrasings (n = 210)

| method | detail | correct | of | exact single product | wrongly found |
|---|---|---|---|---|---|
| rules only | product | 109 | 112 | 85 | 9 of 98 |
| rules only | category | 56 | 56 | - | 11 of 154 |
| rules only | budget | 0 | 0 | - | 0 of 210 |
| rules only | order | 35 | 42 | - | 0 of 168 |
| **rules only** | **all** | **200** | **210** | | **20** |
| model + rules backup | product | 109 | 112 | 85 | 9 of 98 |
| model + rules backup | category | 56 | 56 | - | 11 of 154 |
| model + rules backup | budget | 0 | 0 | - | 0 of 210 |
| model + rules backup | order | 42 | 42 | - | 0 of 168 |
| **model + rules backup** | **all** | **207** | **210** | | **20** |
| model only | product | 108 | 112 | 84 | 0 of 98 |
| model only | category | 56 | 56 | - | 0 of 154 |
| model only | budget | 0 | 0 | - | 0 of 210 |
| model only | order | 42 | 42 | - | 0 of 168 |
| **model only** | **all** | **206** | **210** | | **0** |

## How to read this

- All messages were written by the developer; none is from a customer.
- After the first run, five missing product-type labels were added to the harder messages, and one bug it showed was fixed ('1,500' read as 500). The harder-message score is therefore slightly optimistic.
- Template phrasings use the same word list for product types as the rules, which favours the rules.
