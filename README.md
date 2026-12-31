# Indian SMS to JSON

[![Try it in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ksenghani16/indian-sms-to-json/blob/main/try_it_in_colab.ipynb)
[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Hugging%20Face-yellow)](https://huggingface.co/KhushiSenghani/indian-sms-extractor-lora)
![License](https://img.shields.io/badge/code%20license-MIT-blue)

A small language model (Qwen2.5-1.5B-Instruct with a LoRA adapter) that turns **Indian bank and UPI SMS** into clean JSON, and says `null` when something is not in the message.
It also handles a few other document types (GST invoices, addresses, job posts), but those are only lightly tested. See [SUPPORTED.md](SUPPORTED.md) for exactly what works and what does not.

```
Input : Rs.499.00 debited from A/c XX1234 on 03-Nov-26 to SWIGGY. UPI Ref 409381772211.
Output: {"amount_inr": 499.0, "direction": "debited", "account_last4": "1234", "counterparty": "SWIGGY",
         "date": "2026-11-03", "upi_ref": "409381772211", "balance_inr": null}

Input : 698141 is OTP for your Myntra login. Valid for 10 mins. Do not share it with anyone.
Output: every field null (not a transaction)
```

The list of fields (the "schema") is part of the prompt, so the same model can be asked for other fields too. Training data is entirely synthetic; the model was tested on hand-written, real and third-party messages.

## Try it

**In your browser, free, nothing to install:** click the "Try it in Colab" badge above, set the runtime to a **T4 GPU**, run the three cells, and open the `gradio.live` link that the last cell prints.
You can paste a message, pick a document type and see the JSON with a per-field check against the message. The link works while that cell is running, so it is temporary; anyone can run their own copy this way.
Please type only invented or sanitized messages.

**On your own computer:**

```
pip install -r requirements.txt            # install PyTorch for your hardware first
python app.py --adapter KhushiSenghani/indian-sms-extractor-lora           # local page at http://127.0.0.1:7860 (slow on CPU)
python app.py --adapter KhushiSenghani/indian-sms-extractor-lora --share   # also a temporary public link while it runs
python extract.py --adapter KhushiSenghani/indian-sms-extractor-lora --schema upi_sms --text "Rs.80 paid to chai wala on 14-11-26"
```

(On Windows PowerShell, `$env:DEVICE="cpu"` forces the CPU if your GPU gives trouble.) The adapter is downloaded from
[Hugging Face](https://huggingface.co/KhushiSenghani/indian-sms-extractor-lora); a local copy in `outputs/adapter` also works.

## Results at a glance

"Fully correct" means every field of a message is right. The same messages and scorer were used for every row.

| Test set | Base model (no fine-tuning) | **This model (v4)** | GPT OSS 120B (given the labeling rules and 3 examples on every call, free API) |
|---|---|---|---|
| 70 hand-written and real messages | 20.0% | **92.9%** | 95.7% |
| 68 public third-party SMS | 10.3% | **97.1%** | 91.2% |
| Both sets (138 messages) | 15.2% | **94.9%** | 93.5% |
| Unseen document types (200 synthetic bills and tickets) | 77.0% | **84.5%** | not run |

What this shows: a 1.5B model fine-tuned on synthetic data reaches about the accuracy of a 120B model that needs the rules and examples in every prompt (the 1.4-point gap on 138 messages is not statistically significant).
What it does **not** show: that it is cheaper or faster (estimated cost per 1,000 messages is about the same, and the API answered faster), or that it works on real bank messages at scale.

Read the numbers with these caveats:
- The 97.1% public result is optimistic: that set became a development set for v4 (I read v3's mistakes on it before writing the v4 training data). It is also synthetic, made by someone else's generator.
- Only 1 of the 20 real SMS in the hand-written set is an actual bank transaction; the rest are OTPs, promotions and notices.
- The test sets are small (see the intervals in the detailed results).
- On unseen document types the model is weaker (84.5%; an earlier version scored 90.0%), mainly missing passenger names on tickets and provider names on bills.

## How it works

1. **Data.** [`generate_data.py`](generate_data.py) writes about 3,000 fake documents (UPI/bank SMS, GST invoices, addresses, job posts, and non-transaction messages such as OTPs and promotions), with typos and OCR-style noise, and
   with fields randomly left out so that `null` is the right answer. The correct JSON is known by construction. See [DATA.md](DATA.md) and the labeling rules in [LABELING.md](LABELING.md).
2. **Training.** LoRA (rank 16) on Qwen2.5-1.5B-Instruct, loss only on the JSON answer, about 30 to 40 minutes on a free Colab T4 GPU.
3. **Testing.** [`evaluate.py`](evaluate.py) scores valid-JSON rate, field F1, exact match, null accuracy (says `null` when the value is missing) and hallucination rate (predicted values that are not written in the message), per schema and per noise level.
   Electricity bills and train tickets are never trained on, to test unseen document types.
4. **Safety net.** [`grounding.py`](grounding.py) can remove any value that is not written in the message (invented dates, wrong numbers). On all saved results it removed only wrong values.

## How to run the project

You do not need to retrain anything to use the model. These steps reproduce the work. Beginner-level instructions with troubleshooting are in [SETUP.md](SETUP.md).

**1. Set up**

```
python -m venv venv
venv\Scripts\activate                       # Windows (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt             # install PyTorch for your hardware first (CPU, NVIDIA or Intel GPU)
```

**2. Generate the data** (seconds): `python generate_data.py --n_train 3000` creates the `data/` folder: training file and the test files (same schemas, missing fields, non-transaction messages, held-out document types).

**3. Train** (needs a GPU; free on Colab): open `train_on_colab_or_kaggle.ipynb` in Colab with a T4 runtime, upload the repository as a zip when asked, and run the cells in order (smoke test first). Or locally: `python train_lora.py --epochs 2`. The result is a small adapter folder, `outputs/adapter`.

**4. Evaluate**

```
python evaluate.py --test data/test_heldout.jsonl --backend hf --adapter outputs/adapter      # unseen document types
python probe.py                                                                               # PASS/FAIL on hand-written messages
```

Other notebooks: `probe_on_colab.ipynb` (test an adapter on the hand-written and real messages), `public_sms_on_colab.ipynb` (build and score the third-party public set with `import_public_sms.py`),
`api_compare_on_colab.ipynb` (compare with an API model; needs a free Groq key stored as a Colab secret), `train_v5_mixed_on_colab.ipynb` (the experiment with extra public data).
Re-score saved results after changing the scorer with `python rescore.py`.

**5. Use it:** the commands under "Try it" above. **6. Publish (optional):** `python upload_to_hf.py --repo USERNAME/NAME` uploads the adapter and [MODEL_CARD.md](MODEL_CARD.md) to Hugging Face
(needs a write token in `HF_TOKEN`). Note that free Hugging Face accounts cannot host Gradio Spaces, so `make_space.py` needs a PRO subscription.

## What it works on, in short

- **Strong:** Indian bank and UPI SMS (debits, credits, card spends, ATM withdrawals, loan EMIs, English and Hinglish) and non-transaction messages that must return nothing (OTPs, promotions, delivery codes, spam, reminders).
- **Lightly tested:** GST invoices, addresses, job posts (4 to 5 hand-written examples each).
- **Experimental:** electricity bills and train tickets (never trained on).
- **Not supported:** images, scans and PDFs; Indian-language scripts; several transactions in one message; invoice line items; refunds and wallet messages; dates without a year (returned as `null` on purpose).

Details, numbers and known mistakes: [SUPPORTED.md](SUPPORTED.md).

## Detailed results

<details>
<summary>68 public third-party SMS (40 transactions, 28 non-transactions)</summary>

Synthetic bank SMS from a different generator (Hugging Face `4-alokk/flashflow-bank-sms`, filtered; no license stated, so the file is not in this repository; rebuild it with `import_public_sms.py`).

| | Base | v3 | v4 | GPT OSS 120B |
|---|---|---|---|---|
| Messages fully correct | 7 (10.3%) | 52 (76.5%) | **66 (97.1%)** | 62 (91.2%) |
| Field F1 | 0.623 | 0.933 | 0.987 | 0.987 |
| Null accuracy | 71.1% | 94.8% | 98.4% | 99.6% |
| Hallucination rate | 18.8% | 1.5% | 0.0% | n/a |

Five of the API's six misses are one convention: it returned `null` for a reference labeled `TID`, `RRN` or `ref: Ref ...` (reading `upi_ref` literally). I clarified the rule in LABELING.md after the run.
v4's two misses: the bank's name returned for the payee "Vi Recharge", and fields extracted from an autopay "Mandate Set" notice.
</details>

<details>
<summary>70 hand-written and real messages</summary>

| | Base | v2 | v3 | v4 | GPT OSS 120B |
|---|---|---|---|---|---|
| Messages fully correct | 14 (20.0%) | 39 (55.7%) | 66 (94.3%) | 65 (92.9%) | 67 (95.7%) |
| Field F1 | 0.729 | 0.902 | 0.979 | 0.979 | 0.991 |
| Null accuracy | 70.9% | 87.0% | 99.3% | 98.9% | 100% |
| Hallucination rate | 18.3% | 0.4% | 0.0% | 0.0% | n/a |

The 8 OTP/promo messages and the 33 starter messages informed the data design (development set). The 20 real SMS were collected after the v3 data was written.
v4 and the 120B model disagree on 8 messages (the API alone right on 5, v4 alone on 3). v4 misses: an NEFT payee, two direction phrasings, and two debatable labels.
</details>

<details>
<summary>Unseen document types (200 synthetic bills and tickets, identical for every version)</summary>

| | Base | v2 | v3 | v4 | v5 (not adopted) |
|---|---|---|---|---|---|
| Exact match | 77.0% | 90.0% | 83.0% | 84.5% | 87.5% |
| Field F1 | 0.956 | 0.978 | 0.969 | 0.976 | 0.979 |

Adding non-transaction examples (v3, v4) made the model more willing to answer `null` on unfamiliar schemas, so passenger names on tickets (16 of 200 missing for v5) and bill providers are lost more often.
</details>

<details>
<summary>Synthetic sets from this repository's generator (optimistic: same templates as training)</summary>

| Test set (200 each) | Base | v4 |
|---|---|---|
| Same schemas as training | 32.5% | 98.5% |
| 2+ missing fields | 29.5% | 98.5% |
| Non-transaction messages | 39.5% | 100% |
</details>

<details>
<summary>API comparison: accuracy, speed and estimated cost</summary>

GPT OSS 120B (`openai/gpt-oss-120b`, Groq free tier, December 2026) was prompted fairly: the labeling rules plus 3 worked examples of the same document type, on every call (about 1,400 to 1,500 input tokens per message; the fine-tuned model needs only the message).

| | Fine-tuned v4 | GPT OSS 120B |
|---|---|---|
| Seconds per message | 2.2 to 2.3 (Colab T4, one at a time) | 0.3 to 0.4 (Groq, over the network) |
| Estimated cost per 1,000 messages | $0.25 to $0.26 | $0.28 |

The API cost uses Groq's list price ($0.15 / $0.60 per million input / output tokens as reported by price trackers; confirm on groq.com/pricing); the local cost assumes a rented GPU at $0.40 per hour handling one message at a time. Speed is not comparable (different hardware).
Tables: [results_summary/](results_summary/). Run it with `api_compare_on_colab.ipynb`.
</details>

<details>
<summary>v5 experiment: public schema-to-JSON data mixed into training (not adopted)</summary>

Added up to 1,500 filtered examples from `suneeldk/text-json` (Apache-2.0) to see if unseen document types improve. Schemas about the held-out types and about types already in the data were removed first.

| Test | v4 | v5 |
|---|---|---|
| Unseen types, exact match | 84.5% | 87.5% |
| 70 hand-written and real messages | 92.9% | 94.3% |
| 68 public SMS | 97.1% | 94.1% |
| Synthetic same-schema / missing / non-transaction | 98.5 / 98.5 / 100% | 98.0 / 98.0 / 99.5% |

No clear improvement (the unseen-types gain is within noise), so v4 stays the final model. Details: [results_summary/v5_vs_v4.md](results_summary/v5_vs_v4.md).
</details>

## Version history

| Version | What changed | Evidence |
|---|---|---|
| Base | no fine-tuning | 20.0% of 70 messages, 10.3% of 68 public messages |
| v1 | first LoRA fine-tune on 4 synthetic document types | synthetic tests looked excellent, but manual probes found invented dates and a balance copied into the account field |
| v2 | every field nullable, missing fields in the data, date-aware scoring | 55.7% of 70 messages; unseen types 90.0% |
| v3 | non-transaction messages with all-null answers, direction wording, informal payees | 94.3% of 70; 76.5% of 68 public; unseen types 83.0% |
| **v4 (final)** | year-less dates are null, bare reference IDs, ATM and EMI debits, "M/S" payees, more notices | 92.9% of 70; **97.1% of 68 public**; unseen types 84.5% |
| v5 (experiment) | v4 data plus public schema-to-JSON examples | 94.3% of 70; 94.1% of 68 public; unseen types 87.5%: not adopted |

## Limitations

- All training data is **synthetic**. GSTINs, names and numbers are fake; no real personal documents are used.
- Dates are read **day first**, and a date without a year is `null`.
- Test sets are small, and synthetic test sets share templates with the training data, so their scores are optimistic.
- Weak on document types it was not trained on, and only one real bank transaction was tested.
- The hand-written messages in this repository are sanitized real SMS and invented ones; the third-party public set is not included.
- Not for legal, tax or financial decisions without human review.

## Project structure

```
Model and data      schemas.py  generate_data.py  noise.py  train_lora.py  modeling.py  grounding.py
Evaluation          evaluate.py  metrics.py  probe.py  rescore.py  compare_report.py  import_public_sms.py  import_text_json.py
Use                 app.py (web UI)  extract.py (one message)
Publishing          upload_to_hf.py  make_space.py  MODEL_CARD.md
Test messages       my_probes_starter.jsonl  nontransaction_probes.jsonl  real_sms_probes.jsonl
Notebooks (Colab)   try_it_in_colab  demo_on_colab  train_on_colab_or_kaggle  train_v5_mixed_on_colab  probe_on_colab  public_sms_on_colab  api_compare_on_colab
Documentation       README.md  SETUP.md  SUPPORTED.md  DATA.md  LABELING.md  results_summary/
```

## Credits and license

- Base model: [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (Apache 2.0). The adapter is a derivative; follow the base model's terms.
- Third-party data, used only as an outside test or experiment: `4-alokk/flashflow-bank-sms` (no license stated) and `suneeldk/text-json` (Apache 2.0).
- Code in this repository: MIT, see [LICENSE](LICENSE).
