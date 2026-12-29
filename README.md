# Indian Document Extractor

![Status](https://img.shields.io/badge/status-in%20progress-orange)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USERNAME/YOUR-REPO/blob/main/notebooks/train_on_colab.ipynb)

Fine-tune a small open language model (Qwen2.5-1.5B-Instruct, LoRA) to turn messy Indian documents
(UPI SMS, GST invoices, addresses, job posts) into clean JSON, and measure honestly how it compares
with the untuned model.

    schema (the fields you want) + messy text   ->   model   ->   JSON

The schema is part of the prompt, so one model can handle document types it never saw in training.
Every field can be `null`, so the model should say "not in the document" instead of guessing.

> **Status: work in progress.** v4 is the current best model (97.1% of third-party public SMS fully correct, up from 76.5% for v3 and 10.3% for the base model),
> with a known weakness on unseen document types. Next: API-model comparison, publishing. See the [Roadmap](#roadmap).

## Results

Qwen2.5-1.5B-Instruct, LoRA rank 16, 3,000 synthetic training documents, trained on a free Colab GPU (about 2.3 s per message on that GPU).
Versions: v2 adds missing fields; v3 adds non-transaction messages (OTPs, promos, delivery codes, spam) with all-null answers, more direction wording,
informal payees; v4 adds year-less dates (answer null), bare reference IDs, ATM withdrawals, loan EMIs, "M/S" payees and more non-transaction
notices (reminders, autopay, KYC). The labeling rules are in [LABELING.md](LABELING.md).

### Third-party public SMS test (68 messages: 40 transactions, 28 non-transactions)

Synthetic bank SMS from a different generator (Hugging Face `4-alokk/flashflow-bank-sms`, filtered; no license stated, so the file is not in this repo).

| | Base | v3 | v4 |
|---|---|---|---|
| Messages fully correct | 7 of 68 (10.3%) | 52 of 68 (76.5%) | **66 of 68 (97.1%)** |
| Field F1 | 0.623 | 0.933 | 0.987 |
| Null accuracy | 71.1% | 94.8% | 98.4% |
| Hallucination rate | 18.8% | 1.5% | 0.0% |

v4 fixed 15 messages that v3 got wrong and broke 1. How much to trust this: I wrote the v4 training data after reading v3's mistakes on this very set, so
it is a development set for v4, and the gain is partly "fixing known failure types". I did not copy its wording, brand names or ATM names, and I checked that
no test message has a near-duplicate in the training data, but the message types were targeted. It is also synthetic, not real bank SMS. The two v4 misses:
a payment where the counterparty came back as the bank name, and an autopay mandate notice (labeled all null) where fields were extracted.

### 70 hand-written and real messages

| | Base | v2 | v3 | v4 |
|---|---|---|---|---|
| Messages fully correct | 14 (20.0%) | 39 (55.7%) | 66 (94.3%) | 65 (92.9%) |
| Field F1 | 0.729 | 0.902 | 0.979 | 0.979 |
| Null accuracy | 70.9% | 87.0% | 99.3% | 98.9% |
| Hallucination rate | 18.3% | 0.4% | 0.0% | 0.0% |

v3 and v4 differ by one message. The 8 OTP/promo messages and the 33 starter messages informed the data design (development set). The 20 real SMS were
collected after the v3 data was written, but 19 of them are non-transactions, so they test rejecting junk much more than extracting real bank messages.
Remaining misses: an NEFT payment (counterparty came back as "NEFT"), two direction phrasings that v4 got wrong ("bheje", "payment ... was successful"),
and two debatable labels (a booking date in an India Post message, a masked bank reference).

### Held-out schemas (electricity bills, train tickets; never trained on; 200 documents, identical for every version)

| | Base | v2 | v3 | v4 |
|---|---|---|---|---|
| Exact match | 77.0% | 90.0% | 83.0% | 84.5% |
| Field F1 | 0.956 | 0.978 | 0.969 | 0.976 |

Adding non-transaction examples (v3, v4) made the model more willing to answer `null` on unfamiliar schemas: train tickets lose the passenger name
(15 of 200 documents for v4) and bills lose the provider (8 of 200). v4 is within noise of v3, and both are below v2. The trade-off is real: much better on
junk messages and real bank wording, weaker on unseen document types.

### Synthetic test sets from this repo's generator (v4 only; optimistic, same templates as training)

| Test set (200 each) | Base exact match | v4 exact match |
|---|---|---|
| Same schemas as training | 32.5% | 98.5% |
| 2+ missing fields | 29.5% | 98.5% |
| Non-transaction messages | 39.5% | 100% |

### v5 experiment: add public schema-to-JSON data (not adopted)

Tested whether mixing up to 1,500 public examples from `suneeldk/text-json` (Apache-2.0, English, many schemas) into the training data helps on unseen document types. Schemas about the held-out
types (bills, tickets) and about types already in the synthetic data (bank/UPI, invoices, addresses, job posts) were removed first. Everything else was identical to v4 (same test files).

| Test | v4 | v5 (with public data) |
|---|---|---|
| Held-out schemas, exact match (200 documents) | 84.5% | 87.5% |
| Held-out schemas, field F1 | 0.976 | 0.979 |
| 70 hand-written and real messages, fully correct | 92.9% (65) | 94.3% (66) |
| 68 public third-party SMS, fully correct | 97.1% (66) | 94.1% (64) |
| Synthetic same-schema / missing-field / non-transaction (200 each) | 98.5% / 98.5% / 100% | 98.0% / 98.0% / 99.5% |

Result: no clear improvement. The held-out gain (+3 points) is within noise (about 82% to 91% for v5 and 79% to 89% for v4, 95% intervals), and it is mostly bill providers; the train-ticket passenger name is still missed in 16 of 200 documents (15 for v4).
On real-style messages v5 fixed 2 messages and broke 1 on the 70-message set, and lost 2 on the public set (it again extracted an amount from a promotion and from an EMI reminder, and returned the bank's name as a payee).
**v4 stays the final model**: simpler (no external data) and best on the public set. Reported here because a negative result is still a result.

## Version history (what was changed and what the evidence was)

| Version | What changed | Evidence |
|---|---|---|
| Base | no fine-tuning (Qwen2.5-1.5B-Instruct) | 20.0% of 70 hand-written messages fully correct, 10.3% of 68 public messages |
| v1 | first LoRA fine-tune on 4 synthetic document types | synthetic tests looked excellent (held-out 94.5% exact), but manual probes found invented dates and a balance copied into the account field |
| v2 | every field nullable, missing fields in the data, date-aware scoring | 55.7% of 70 messages; held-out 90.0% |
| v3 | non-transaction messages (OTPs, promos) with all-null answers, direction wording, informal payees | 94.3% of 70 messages; 76.5% of 68 public; held-out 83.0% |
| **v4 (final, published)** | year-less dates are null, bare reference IDs, ATM and EMI debits, "M/S" payees, more notices | 92.9% of 70 messages; **97.1% of 68 public**; held-out 84.5% |
| v5 (experiment, not adopted) | v4 data plus up to 1,500 public schema-to-JSON examples | 94.3% of 70; 94.1% of 68 public; held-out 87.5%: no clear improvement |

Each version was scored on the same fixed test files (the held-out and synthetic sets are identical across versions; the hand-written and public message sets are fixed).
The 8 OTP/promo messages, the starter messages and the public set informed later versions' data design, so they are development sets; see the caveats above.

## What I found by testing it by hand (v1)

After the first training run, I tried messages that did not match my templates:

- A UPI alert with **no date** came back with an **invented date**.
- A message with **no account number** came back with the **balance copied into `account_last4`**.

**Cause:** in v1 training data most fields were always present, so the model never learned that `null` is a
valid answer. My scorer also skipped dates, so it did not catch this.

**Fix (v2):** every field can be missing (about 26% of training fields are null), a `test_missing` set measures
it, more UPI wording variety was added, and the scorer now checks that a predicted date's day, month and
year appear in the document. Both failures are gone in the hand-written check above.

## Metrics

Valid-JSON rate, field-level precision/recall/F1, exact match, null accuracy (says `null` when the value is
missing) and hallucination rate (predicted values not supported by the document). Reported per schema and
per noise level (clean, light, heavy typos/OCR-style errors). Punctuation-only differences (`Pune Jn.` vs
`Pune Jn`) are not counted as errors.

## Project structure

    schemas.py            document types and the exact prompt format
    generate_data.py      synthetic documents + correct JSON, random missing fields
    noise.py              typos, OCR-style errors, odd line breaks
    train_lora.py         LoRA fine-tuning
    evaluate.py           scores a model on a test file
    metrics.py            scoring maths
    modeling.py           model loading (Intel XPU / NVIDIA / CPU)
    extract.py            run the model on one document
    compare_report.py     accuracy, speed and estimated cost: your model vs an API model
    probe.py              test your own messages; save them as a hand-written test set
    rescore.py            re-score saved results after changing metrics.py
    results_summary/      the two API-comparison tables (small markdown files)
    MODEL_CARD.md         model card for the Hugging Face adapter repo
    upload_to_hf.py       upload the adapter and model card to Hugging Face
    import_text_json.py   mix a public schema-to-JSON dataset (suneeldk/text-json, Apache-2.0) into the training data (v5 experiment)
    make_space.py         package the web UI as a free Hugging Face Space (public demo link)
    DATA.md               what data was used, what public data exists, and why synthetic
    LABELING.md           the labeling rules for training data and test messages
    import_public_sms.py  build an outside test set from a third-party synthetic SMS dataset (do not commit its output)
    my_probes_starter.jsonl   33 hand-written test messages (never used for training)
    nontransaction_probes.jsonl   8 real OTP/promo messages, sanitised (test only)
    real_sms_probes.jsonl     20 more real messages, sanitised (test only)
    app.py                web UI (Gradio): extract, check values, and a tab listing what it works on
    grounding.py          removes any value that is not written in the message
    SUPPORTED.md          exactly which messages it works on, with numbers, and what is not supported
    notebooks/            Colab notebooks: training, and testing an adapter on your messages

## Quick start

    pip install -r requirements.txt            # install PyTorch for your hardware first
    python generate_data.py --n_train 3000
    python evaluate.py --test data/test_heldout.jsonl --backend hf     # base model scores
    python train_lora.py --epochs 2            # use a GPU; see the Colab notebook
    python evaluate.py --test data/test_heldout.jsonl --backend hf --adapter outputs/adapter
    python probe.py                            # PASS/FAIL on hand-written messages
    python extract.py --schema upi_sms --text "Rs.499.00 debited from A/c XX1234 on 03-Nov-26 to SWIGGY."

Detailed beginner instructions and troubleshooting: [SETUP.md](SETUP.md).
To train for free, open the training notebook with the Colab badge above (runtime type: GPU).

## Demo UI

    python app.py --fake      # preview the interface only, no model (answers are not real)
    python app.py             # real model (needs outputs/adapter); on Colab use notebooks/demo_on_colab.ipynb, which runs python app.py --share

**Public demo link (free):** after uploading the adapter, `python make_space.py --adapter USERNAME/REPO --space USERNAME/NAME --upload` creates a Hugging Face Space (CPU: slow but free).

The app has two tabs: **Extract** (pick a document type, paste a message, see the JSON and a per-field check against the message) and
**What it works on** ([SUPPORTED.md](SUPPORTED.md)). Document types are labeled by how well they were tested; unsupported input
(Indian-language scripts, very long text) shows a warning. The "check against the message" option removes any value that is not written in the
text (invented dates, wrong numbers); on all saved results it removed only wrong values, never a correct one.

## API comparison

Fine-tuned v4 against GPT OSS 120B (`openai/gpt-oss-120b`, Groq's free tier, December 2026). The API model was prompted fairly: the labeling rules
([LABELING.md](LABELING.md)) as instructions plus 3 worked examples of the same document type from the training data. Same messages, same scorer.
Reproduce with `notebooks/api_compare_on_colab.ipynb` (`compare_report.py` builds the table).

### 70 hand-written and real messages

| | Base 1.5B | Fine-tuned v4 (1.5B) | GPT OSS 120B (rules + 3 examples) |
|---|---|---|---|
| Messages fully correct | 14 (20.0%) | 65 (92.9%) | 67 (95.7%) |
| Field F1 | 0.729 | 0.979 | 0.991 |
| Null accuracy | 70.9% | 98.9% | 100% |
| Input tokens per message | - | short (message only) | about 1,477 (rules and examples every time) |
| Seconds per message | 2.8 | 2.2 (Colab T4) | 0.3 (Groq, over the network) |
| Estimated cost per 1,000 messages | - | $0.25 | $0.28 |

The 2-message gap between v4 and the 120B model is within noise: they disagree on 8 messages (the API alone was right on 5, v4 alone on 3).
The API model missed two 2-digit-year dates ("14-11-26") and one house number; v4 missed the NEFT counterparty, two direction phrasings and two debatable labels.
Costs are estimates: the API cost uses Groq's list price ($0.15 / $0.60 per million input / output tokens, as reported by price trackers; confirm on groq.com/pricing)
and the local cost assumes a rented GPU at $0.40 per hour processing one message at a time. Speed is not comparable (different hardware).

What this supports (across both sets): a 1.5B model fine-tuned on synthetic data reaches about the accuracy of a 120B model that is given the rules and examples on every call, with a much shorter prompt, and it can run locally and offline.
It does not show the model is cheaper or faster.

### 68 public third-party SMS

| | Base 1.5B | Fine-tuned v4 (1.5B) | GPT OSS 120B (rules + 3 examples) |
|---|---|---|---|
| Messages fully correct | 7 (10.3%) | 66 (97.1%) | 62 (91.2%) |
| Field F1 | 0.623 | 0.987 | 0.987 |
| Null accuracy | 71.1% | 98.4% | 99.6% |
| Input tokens per message | - | short (message only) | about 1,410 |
| Seconds per message | 2.9 | 2.3 (Colab T4) | 0.4 (Groq, over the network) |
| Estimated cost per 1,000 messages | - | $0.26 | $0.28 |

v4 was right on 6 messages the API got wrong; the API was right on 2 that v4 got wrong. Five of the API's six misses are one convention: it returned `null` for a reference number labeled
`TID`, `RRN` or `ref: Ref ...`, reading the field name `upi_ref` literally. The fine-tuned model learned from its training data that any transaction reference counts, and the written rules did not say so
(I added this rule to LABELING.md after the run, so the API result above used the earlier rules and would probably be higher with the clarified rule). v4 missed a payee (it returned the bank's name for "Vi Recharge") and extracted fields from a "Mandate Set" notice.
Caveat: this set was a development set for v4 (I read v3's mistakes on it before writing the v4 data), which favors v4.

### Both sets together (138 messages)

Fine-tuned v4: 131 fully correct (94.9%, 95% interval about 90% to 97.5%). GPT OSS 120B: 129 (93.5%, about 88% to 96.5%). The difference is not significant.
Tables for each set are in `results_summary/`. The free-tier API runs were cut off once by rate limits and finished with the resume option; the first, incomplete public run is not reported.

## Roadmap

- [x] Synthetic data generator with noise (4 training + 2 held-out document types)
- [x] LoRA training and evaluation pipeline
- [x] v1 results and failure analysis from manual testing
- [x] v2: missing fields, more wording variety, date-aware scoring; retrained and evaluated
- [x] v3: non-transaction messages (OTPs, promos) with all-null answers, more direction wording, informal payees; retrained and evaluated
- [x] Hand-written and real-message test set (70 messages), scored for base, v2 and v3
- [x] v4: year-less dates are null, bare reference IDs, ATM and loan-EMI debits, more non-transaction notices (see LABELING.md); retrained and evaluated
- [x] Third-party public SMS test (68 messages), scored for base, v3 and v4
- [x] v5 experiment: add public schema-to-JSON examples (suneeldk/text-json) to improve unseen document types: no clear improvement, v4 kept (`notebooks/train_v5_mixed_on_colab.ipynb`)
- [ ] Ablation: share of non-transaction training messages (0%, 6%, 12%) and the held-out bill regression
- [x] Compare against an API model (accuracy, cost, speed): GPT OSS 120B on the free Groq tier, both test sets
- [ ] Ablations: training-set size, LoRA rank
- [ ] Publish adapter and dataset on Hugging Face

## Limitations

- All training data is **synthetic**. GSTINs and pincodes are well-formed but fake. No real personal documents are used.
- Dates are read **day first** (12/11/2026 means 12 November), following the generator's convention.
- Synthetic test sets share templates with the training data, so their scores are optimistic.
- The public SMS test became a development set for v4 (I read v3's errors on it before writing the v4 data), so its 97.1% is optimistic.
- The hand-written test is small (70 messages), and only 1 of the 20 real SMS is a transaction.
- Held-out schemas are a weak spot: train tickets (passenger names) and, since v3, electricity bills (provider).
- Not for legal, tax or financial decisions without human review.

## Notes

- Training was done on a free Colab GPU. Integrated Intel Arc graphics could run models, but training on it failed,
  and for a 0.5B model on 5 test documents the CPU was faster than the GPU (7.7 s vs 17.9 s per document). That is a
  very small sample, so treat it as a rough observation.
- Base model: [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct). Check its license before reusing the fine-tuned weights.

## License

To be added.
