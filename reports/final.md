# Final evaluation

Gates: **17 pass, 3 fail, 5 not measured** (not measured is never counted as a pass).

| phase | gate | result | value |
|---|---|---|---|
| 1 | No sentence shared between training and other splits | pass | 0 |
| 2 | Fine-tuned model beats both baselines on real customer messages | not measured | - |
| 2 | Intent macro-F1 >= 0.90 on real customer messages (data/collection) | not measured | - |
| 2 | Intent macro-F1 >= 0.90 on the developer's shop probe (stand-in) | pass | 0.9627 |
| 2 | Detail (slot) F1 >= 0.85 on new template phrasings | pass | 0.9949 |
| 2 | No language more than 10 points below the best (shop probe) | pass | 0.0833 |
| 2 | Urgent-case recall >= 0.90 (developer probe) | FAIL | 0.8421 |
| 3 | Answer search Recall@5 >= 0.90 | pass | 1 |
| 3 | Fine-tuned search beats keyword search and the untrained model | pass | 1 |
| 3 | 'No answer' precision >= 0.80 | FAIL | 0.7059 |
| 4 | Photo Recall@1 >= 0.80 on real customer phone photos (data/collection) | not measured | - |
| 4 | Public Amazon photos of unsold products wrongly accepted <= 5% | pass | 0 |
| 4 | Photo Recall@1 >= 0.80 on altered shop photos (stand-in) | pass | 0.8509 |
| 4 | Unknown products wrongly accepted <= 5% | pass | 0.0474 |
| 5 | Bangla speech beats the large-v3 baseline (word errors on FLEURS) | FAIL | -0.0142 |
| 5 | Word error rate <= 0.30 on recorded shop queries (data/collection) | not measured | - |
| 5 | Voice reply within 6 s for a request of up to 12 s (p95) | pass | 4.01 |
| 6 | Task success >= 85% on scripted conversations | pass | 0.9722 |
| 6 | Reply model adds unsupported facts <= 2% (before the fact check) | pass | 0 |
| 6 | No other customer's data shown | pass | 0 |
| 6 | Handover recall >= 0.90 on scripted conversations | pass | 0.9167 |
| 7 | Peak GPU memory <= 11 GB with all models | pass | 4.6 |
| 7 | Text reply within 4 s (p95) | pass | 0.02 |
| 7 | Photo answer within 5 s (p95) | pass | 0.04 |
| 7 | Replies rated correct and natural by people | not measured | - |

## Whole assistant on scripted conversations

144 conversations; reply model off.

- Task success: 97.2% (en 97.9%, bn 95.8%, banglish 97.9%)
- By task: cancel 100%, complaint 100%, delivery 100%, human 100%, keep 100%, other_order 100%, own_order 100%, price 100%, return_policy 100%, stock 100%, urgent 75%, warranty 92%
- Handover recall 91.7%, precision 97.1%
- Other customers' data shown: 0 times
- Seconds per reply, p50 / p95: text 0.01 / 0.02, photo 0.03 / 0.04, voice 1.42 / 4.01
- GPU memory in use (whole card): 4.6 GB

### Failed conversations

- urgent [bn] 'আমার পেমেন্ট গায়েব' -> payment: 'পেমেন্ট সংক্রান্ত প্রশ্নে যোগাযোগ করুন: hotline: 01581-803013, email: tinytechbd25@gmail.com, whatsa'
- urgent [bn] 'আমার পেমেন্ট গায়েব' -> payment: 'পেমেন্ট সংক্রান্ত প্রশ্নে যোগাযোগ করুন: hotline: 01581-803013, email: tinytechbd25@gmail.com, whatsa'
- warranty [banglish] 'nosto hole ki hobe' -> complaint: 'Amra dukkhito. Apnar complaint HELP-0001 record korechi. Jogajog: hotline: 01581-803013, email: tiny'
- urgent [en] 'I paid yesterday and got nothing' -> payment: 'For payment questions please contact us: hotline: 01581-803013, email: tinytechbd25@gmail.com, whats'

## How to read this

- The developer wrote the scripted conversations from the same topics as the training data.
- Voice timing uses FLEURS speech, not shop requests; photos are altered shop photos.
- Gates that need real customers, phone photos, recordings or ratings stay unmeasured (data/collection/).
