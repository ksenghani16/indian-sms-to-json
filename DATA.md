# Data: what was used, what was considered, and why

## What the model was trained on

**3,000 synthetic documents** made by this repo's `generate_data.py` (seeded, reproducible): UPI/bank SMS, GST invoices, addresses, job postings, and non-transaction messages
(OTPs, promotions, delivery codes, spam, reminders, autopay and KYC notices). Fields are randomly left out so the correct answer is `null`, noise (typos, OCR-style errors) is added,
and the correct JSON is known by construction. About a third of all training fields are null. No real personal data is used; GSTINs, names and numbers are fake.
Labeling rules: [LABELING.md](LABELING.md).

## What it was tested on (never trained on)

- 70 hand-written and real messages (33 starter messages and 8 built-in probes I wrote; 28 real OTP/promo/notice SMS, sanitized, and one real bank debit).
- 68 messages from a third-party synthetic SMS dataset, filtered for reliable labels (not redistributed here).
- 200 synthetic documents each from the generator: same schemas, missing fields, non-transaction messages, and two schemas never trained on (electricity bills, train tickets).

## Public data I looked at (searched December 2026; I did not download or audit these)

| Area | What exists | Why it was not used for training |
|---|---|---|
| Indian bank and UPI SMS | A synthetic bank-SMS-to-JSON dataset on Hugging Face (`4-alokk/flashflow-bank-sms`), no dataset card or license | Unclear license; different fields; some labels cannot be derived from the text (relative dates, doubled decimals). Used only as an outside test, after filtering. |
| Addresses | Several Indian address parsers and datasets, including a large Apache-2.0 address dataset and a synthetic one used to fine-tune a Qwen2.5-1.5B LoRA | Different label scheme; this project's focus was SMS and schema-conditioned extraction, not address parsing alone. |
| Job postings | Scraped Naukri-style data, mostly sold through scraper tools | Scraping likely breaks the site's terms; no clear license. |
| GST invoices | Few public labeled Indian invoices; one research dataset of 630 invoices (CC-BY-4.0) that is not specifically Indian | Not Indian GST format; mostly image-based. |
| General "text + schema to JSON" | Small open datasets such as `suneeldk/text-json` (2,000 examples, 53 schemas, Apache-2.0), `paraloq/json_data_extraction` (research use), others | English general-purpose domains, not Indian messages. Possible future use for more schema variety (untested). |

## Why synthetic data

No public dataset covers Indian bank SMS, invoices, addresses and job posts in one schema-conditioned format with missing fields and non-transaction messages. A generator gave me
full control over the labels, the missing-field rate and the negative examples, and avoided privacy and license problems. The cost is realism: synthetic messages share templates with each other,
so scores on synthetic test sets are optimistic. That is why the headline numbers come from hand-written, real and third-party messages, and why the limitations are listed in [SUPPORTED.md](SUPPORTED.md).

## Not done (honest gaps)

- Only one real bank transaction message in the real-message test; no real GST invoices, addresses or job posts at scale.
- v1 to v4 used no external data. v5 is an experiment that adds up to 1,500 examples from `suneeldk/text-json` (Apache-2.0, English). Schemas about the held-out test types (bills, tickets) and about types already in the synthetic data (bank/UPI, invoices, addresses, job posts) are removed first, so the unseen-type test stays unseen. Outcome: no clear improvement, so the final model (v4) uses no external data; see the README.
