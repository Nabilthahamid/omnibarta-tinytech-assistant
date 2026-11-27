# Test data to collect

These are blank sheets. `scripts/setup.py` copies them to `data/collection/`; fill in that copy.
Filled sheets hold other people's data, so they stay in `data/` and are never put in Git.

These sheets are empty. The project's pass marks that need real people stay "not measured" until they are filled.

| sheet | target | rules |
|---|---|---|
| messages.csv | 500 messages | at least 3 writers; Bangla, English and Banglish; intents from configs/intents.yaml |
| product_photos.csv | 200 phone photos of shop products and 50 of other things | product_id from the catalog, or `unknown` |
| voice_queries.csv | 100 recordings | several speakers; type exactly what was said |
| reply_ratings.csv | 100 replies | rate correctness and how natural the language is |

Ask each person for consent. Do not record phone numbers, addresses or real order numbers.
Never train on these files: they are only for testing.

## Where to put files and how to score

- Photos go in `data/collection/photos/`, recordings (WAV or FLAC) in `data/collection/voice/`.
- `product_id_or_unknown`: the product's id, exact name or web link, or `unknown`.
- Only rows with `consent_yes_no` = yes are scored.
- Then run `python scripts/evaluate/public_tests.py` and `python scripts/evaluate/final_report.py`.
