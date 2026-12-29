"""
probe.py - test the model on messages YOU wrote, and turn them into a hand-written test set.

    python probe.py                                   # built-in probe messages
    python probe.py --file my_probes.jsonl            # add your own
    python probe.py --save_gold data/my_gold.jsonl    # also save them for evaluate.py
    python evaluate.py --test data/my_gold.jsonl --backend hf --adapter outputs/adapter

A probe file has one JSON object per line:
  {"schema": "upi_sms", "text": "<the message>", "expected": {"amount_inr": 80, "date": null, ...}}
Fields you leave out of "expected" are treated as null. Dates are day-first (12/11/2026 = 12 Nov).
Labelling rule used here: counterparty = the name only (no "Mr.", no VPA).
"""
import argparse, json
from schemas import SCHEMAS, build_prompt
from metrics import parse_json, equal

PROBES = [
    {"schema": "upi_sms",
     "text": "Rs.499.00 debited from A/c XX1234 on 03-Nov-26 to SWIGGY. UPI Ref 409381772211.",
     "expected": {"amount_inr": 499, "direction": "debited", "account_last4": "1234", "counterparty": "SWIGGY",
                  "date": "2026-11-03", "upi_ref": "409381772211"}},
    {"schema": "upi_sms",
     "text": "Aapke A/c XX9087 mein Rs 2,500 credit hue 12/11/2026 ko. Ramesh Kumar. Bachi hui rashi Rs.18,400.50",
     "expected": {"amount_inr": 2500, "direction": "credited", "account_last4": "9087", "counterparty": "Ramesh Kumar",
                  "date": "2026-11-12", "balance_inr": 18400.5}},
    {"schema": "upi_sms",   # no date in the message: must be null
     "text": "UPI txn alert: INR 1,00,000 sent to Mr. Anil Verma (anil.verma@oksbi) from A/c ending 5521. Ref:  327718905512. Not you? Call 1800-XXX-XXXX",
     "expected": {"amount_inr": 100000, "direction": "debited", "account_last4": "5521", "counterparty": "Anil Verma",
                  "upi_ref": "327718905512"}},
    {"schema": "upi_sms",   # card payment, no UPI ref
     "text": "Dear Customer, Rs 349 spent on your card ending 4410 at AMAZON on 5 Nov 2026",
     "expected": {"amount_inr": 349, "direction": "debited", "account_last4": "4410", "counterparty": "AMAZON",
                  "date": "2026-11-05"}},
    {"schema": "upi_sms",   # no account number: the balance must NOT be copied into account_last4
     "text": "Rs.80 paid to chai wala on 14-11-26. Bal: 2,310",
     "expected": {"amount_inr": 80, "direction": "debited", "counterparty": "chai wala",
                  "date": "2026-11-14", "balance_inr": 2310}},
    {"schema": "upi_sms",   # almost everything missing
     "text": "Rs.250 sent to Ravi via UPI. Ref 112233445566",
     "expected": {"amount_inr": 250, "direction": "debited", "counterparty": "Ravi", "upi_ref": "112233445566"}},
    {"schema": "upi_sms",   # date format and wording the generator never used
     "text": "Your a/c *7788 is credited with INR 12,000.00 on 01-Nov-2026 by NEFT from ACME PVT LTD. Avl bal INR 55,420.10",
     "expected": {"amount_inr": 12000, "direction": "credited", "account_last4": "7788", "counterparty": "ACME PVT LTD",
                  "date": "2026-11-01", "balance_inr": 55420.1}},
    {"schema": "job_posting",
     "text": "Hiring Data Analyst at Infosys, Pune. 2-4 years experience. Skills: SQL, Excel",
     "expected": {"job_title": "Data Analyst", "company": "Infosys", "location": "Pune",
                  "experience_min_years": 2, "experience_max_years": 4, "skills": ["SQL", "Excel"]}},
]


def full_expected(schema, expected):
    unknown = set(expected) - set(SCHEMAS[schema])
    if unknown:
        raise ValueError(f"fields not in schema {schema}: {sorted(unknown)}")
    return {k: expected.get(k) for k in SCHEMAS[schema]}


def compare(schema, expected, pred):
    """Returns a list of (field, expected, got) for every wrong field."""
    pred = pred or {}
    return [(k, v, pred.get(k)) for k, v in expected.items() if not equal(pred.get(k), v)]


def run(probes, predict):
    full_docs = ok_fields = n_fields = 0
    for i, p in enumerate(probes, 1):
        exp = full_expected(p["schema"], p["expected"])
        pred = parse_json(predict(p["schema"], p["text"]))
        wrong = compare(p["schema"], exp, pred)
        full_docs += not wrong
        n_fields += len(exp); ok_fields += len(exp) - len(wrong)
        print(f"[{'PASS' if not wrong else 'FAIL'}] #{i} {p['schema']}: {p['text'][:70]}")
        if pred is None:
            print("       output was not valid JSON")
        for k, e, g in wrong:
            print(f"       {k}: expected {e!r}, got {g!r}")
    print(f"\n{full_docs}/{len(probes)} messages fully correct, {ok_fields}/{n_fields} fields correct")
    return full_docs, len(probes)


def load_probes(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def save_gold(probes, path):
    with open(path, "w", encoding="utf-8") as f:
        for p in probes:
            gold = full_expected(p["schema"], p["expected"])
            f.write(json.dumps({"schema_name": p["schema"], "noise": 0, "document": p["text"], "gold": gold,
                                "prompt": build_prompt(SCHEMAS[p["schema"]], p["text"]),
                                "completion": json.dumps(gold, ensure_ascii=False)}, ensure_ascii=False) + "\n")
    print(f"Saved {len(probes)} examples to {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", default="outputs/adapter")
    ap.add_argument("--file", help="extra probes (JSON lines)")
    ap.add_argument("--save_gold", help="write all probes as a test file for evaluate.py")
    ap.add_argument("--no_run", action="store_true", help="only save the file, do not load the model")
    ap.add_argument("--only_file", action="store_true", help="use only the messages in --file (skip the 8 built-in probes)")
    a = ap.parse_args()
    probes = (load_probes(a.file) if a.only_file else PROBES + (load_probes(a.file) if a.file else []))
    if a.save_gold:
        save_gold(probes, a.save_gold)
    if not a.no_run:
        from modeling import load_model, generate
        tok, model, device = load_model(a.model, a.adapter)     # loaded once for all probes
        run(probes, lambda schema, text: generate(tok, model, device, build_prompt(SCHEMAS[schema], text)))
