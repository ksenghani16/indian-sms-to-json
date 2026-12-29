"""
import_public_sms.py - turn a THIRD-PARTY bank-SMS dataset into an outside test set for this project.

Source: Hugging Face dataset 4-alokk/flashflow-bank-sms (synthetic, made by someone else's templates;
the page shows no license, so use it for your own evaluation, credit it, and do NOT commit the output file to GitHub).

Their labels use different fields and some are not derivable from the text, so rows are filtered hard:
  - kept: INR debits/credits with a clear amount, and non-transaction messages (all fields null)
  - dropped: foreign currency, refunds/reversals, wallet top-ups, cashback, balance alerts, UPI-ID payees,
             relative dates (Today, Yesterday, 2 days ago), dates without a year, doubled decimals (666.00.00),
             rows with two account numbers, and any row where a label value is not supported by the text.

    python import_public_sms.py --out public_sms_test.jsonl --n 150
    python import_public_sms.py --local some_rows.jsonl --out out.jsonl      # test on a local file
"""
import argparse, json, random, re
from collections import Counter
from metrics import date_in_doc, _in_doc

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="4-alokk/flashflow-bank-sms")
ap.add_argument("--split", default="test")
ap.add_argument("--local", help="read a local JSONL with input/output columns instead of downloading")
ap.add_argument("--out", default="public_sms_test.jsonl")
ap.add_argument("--n", type=int, default=150, help="how many messages to keep in total")
ap.add_argument("--neg_share", type=float, default=0.3, help="share of non-transaction messages")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

if a.local:
    rows = [json.loads(l) for l in open(a.local, encoding="utf-8") if l.strip()]
else:
    from datasets import load_dataset
    rows = list(load_dataset(a.dataset, split=a.split))
print("rows read:", len(rows))

REL = re.compile(r"\b(today|yesterday|\d+\s+days?\s+ago)\b", re.I)
DOUBLE_DEC = re.compile(r"\.00\.00")      # artifact like 666.00.00 (not a dotted date such as 25.01.2024)
AMBIG = re.compile(r"refund|reversal|cashback|wallet|balance is|statement", re.I)
last4 = lambda s: (re.sub(r"\D", "", str(s)) or "")[-4:]
drops, txn, neg, seen = Counter(), [], [], set()

for r in rows:
    text = (r.get("input") or "").strip()
    try:
        lab = json.loads(r["output"])
    except Exception:
        drops["label not valid JSON"] += 1; continue
    if not text or text in seen:
        drops["empty or duplicate"] += 1; continue
    seen.add(text)
    if DOUBLE_DEC.search(text): drops["doubled decimals"] += 1; continue
    if lab.get("transaction_type") is None:              # non-transaction message
        if AMBIG.search(text) or lab.get("sender_acc"): drops["ambiguous non-transaction"] += 1; continue
        neg.append({"schema": "upi_sms", "text": text, "expected": {}, "note": "flashflow-bank-sms (third-party synthetic)"})
        continue
    if lab.get("currency") != "INR" or not lab.get("amount"): drops["not INR / no amount"] += 1; continue
    if AMBIG.search(text): drops["refund/wallet/cashback"] += 1; continue
    cp = lab.get("counterparty_name")
    if cp and "@" in cp: drops["UPI-ID payee"] += 1; continue
    if lab.get("sender_acc") and lab.get("receiver_acc"): drops["two accounts"] += 1; continue
    if REL.search(text): drops["relative date"] += 1; continue
    acct = last4(lab.get("sender_acc") or lab.get("receiver_acc") or "")
    exp = {"amount_inr": float(lab["amount"]), "direction": lab["transaction_type"]}
    if acct: exp["account_last4"] = acct
    if cp: exp["counterparty"] = cp
    if lab.get("date"): exp["date"] = lab["date"]
    if lab.get("reference_id"): exp["upi_ref"] = str(lab["reference_id"])
    if lab.get("balance_after") is not None: exp["balance_inr"] = float(lab["balance_after"])
    if exp["direction"] not in ("debited", "credited"): drops["odd direction"] += 1; continue
    nocomma = text.replace(",", "")
    bad = [k for k, v in exp.items() if k not in ("direction", "date") and
           not (_in_doc(v, text, nocomma) if k != "account_last4" else v in text)]
    if lab.get("date") and not date_in_doc(lab["date"], text): bad.append("date")
    if not lab.get("date") and re.search(r"\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}|\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b", text, re.I):
        bad.append("date missing from label")
    if bad: drops["label not supported by text: " + bad[0]] += 1; continue
    txn.append({"schema": "upi_sms", "text": text, "expected": exp, "note": "flashflow-bank-sms (third-party synthetic)"})

print(f"usable transactions: {len(txn)} | usable non-transactions: {len(neg)}")
print("rows dropped, by reason:")
for k, v in drops.most_common(): print(f"   {v:5d}  {k}")
rng = random.Random(a.seed); rng.shuffle(txn); rng.shuffle(neg)
n_neg = min(len(neg), round(a.n * a.neg_share)); n_txn = min(len(txn), a.n - n_neg)
keep = txn[:n_txn] + neg[:n_neg]; rng.shuffle(keep)
with open(a.out, "w", encoding="utf-8") as f:
    for k in keep: f.write(json.dumps(k, ensure_ascii=False) + "\n")
print(f"wrote {len(keep)} messages ({n_txn} transactions, {n_neg} non-transactions) to {a.out}")
for k in keep[:4]: print("  e.g.", repr(k["text"])[:100], "->", k["expected"])
