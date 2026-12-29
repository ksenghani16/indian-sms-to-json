"""
import_text_json.py - mix the public dataset suneeldk/text-json (Apache-2.0, 2,000 English examples, 53 schemas) into the training data.

Goal of this experiment: more schema variety to improve results on document types the model never trained on.
Each example in the dataset is one text:   ### Input: <text>  ### Schema: <json schema>  ### Output: <json>

Rows are converted to this project's prompt format (schemas.build_prompt) and filtered so that
  - schemas about the held-out test types (electricity bills, train tickets and similar) are REMOVED: the unseen-type test must stay unseen
  - schemas that overlap with types already in the synthetic data (bank/UPI, invoices, addresses, job posts) are removed: conflicting labeling rules
  - very long examples are removed (they would be cut off during training)

    python import_text_json.py --inspect                                   # look at the data first
    python import_text_json.py --n 1500 --out data/train_sft_mixed.jsonl   # build the mixed training file
"""
import argparse, json, random, re
from schemas import build_prompt

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="suneeldk/text-json")
ap.add_argument("--file", default="dataset.jsonl", help="name of the data file inside the dataset repo")
ap.add_argument("--local", help="read a local JSONL with a 'text' field instead of downloading (for testing)")
ap.add_argument("--inspect", action="store_true", help="only print the columns, two raw rows and the parsing statistics")
ap.add_argument("--n", type=int, default=1500, help="maximum number of external examples to add")
ap.add_argument("--base", default="data/train_sft.jsonl", help="the synthetic training file made by generate_data.py")
ap.add_argument("--out", default="data/train_sft_mixed.jsonl")
ap.add_argument("--max_chars", type=int, default=3000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--exclude", default=(
    r"utility|electric|power bill|consumer|kwh|units consumed|ticket|flight|booking|train|railway|pnr|boarding|journey|berth|itinerary|reservation|"   # held-out test types
    r"bank|upi|transaction|debit|credit|balance|invoice|gst|address|job|posting|salary|ctc|payslip"))                                                 # types already trained
a = ap.parse_args()

def load_rows():
    """Read the JSON-lines file itself. The dataset file contains a few bytes that are not valid UTF-8 (for example a Windows-1252
    pound sign), which makes datasets.load_dataset crash, so decode line by line and fall back to Windows-1252."""
    if a.local:
        path = a.local
    else:
        from huggingface_hub import hf_hub_download, list_repo_files
        names = [f for f in list_repo_files(a.dataset, repo_type="dataset") if f.endswith((".jsonl", ".json"))]
        fname = a.file if a.file in names else (names[0] if names else a.file)
        path = hf_hub_download(a.dataset, fname, repo_type="dataset")
    rows, fallback, broken = [], 0, 0
    with open(path, "rb") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                text = line.decode("utf-8")
            except UnicodeDecodeError:
                text = line.decode("cp1252", errors="replace"); fallback += 1
            try:
                rows.append(json.loads(text))
            except json.JSONDecodeError:
                broken += 1
    print(f"file: {path} | lines not valid UTF-8 (decoded as Windows-1252): {fallback} | lines that are not valid JSON: {broken}")
    return rows


rows = load_rows()
print("rows read:", len(rows), "| columns:", list(rows[0].keys()) if rows else None)

PAT = re.compile(r"###\s*Input:\s*(.*?)\s*###\s*Schema:\s*(.*?)\s*###\s*Output:\s*(.*)$", re.S)


def parse(row):
    text = row.get("text")
    if text is None and all(k in row for k in ("input", "schema", "output")):
        return str(row["input"]), str(row["schema"]), str(row["output"])
    m = PAT.search(text or "")
    return (m.group(1).strip(), m.group(2).strip(), m.group(3).strip()) if m else None


def fix_types(v):
    """Make the dataset's type words match this project's wording: 'string|null' -> 'string or null'."""
    if isinstance(v, str):
        return v.replace("|null", " or null").replace("ISO date", "date YYYY-MM-DD")
    if isinstance(v, dict):
        return {k: fix_types(x) for k, x in v.items()}
    if isinstance(v, list):
        return [fix_types(x) for x in v]
    return v


if a.inspect:
    for r in rows[:2]:
        print("\n--- raw row ---\n", repr(r.get("text", r))[:900])
    ok = sum(1 for r in rows if parse(r)); print(f"\nrows that parse as Input/Schema/Output: {ok}/{len(rows)}")
    raise SystemExit

kept, stats, seen, excluded_examples = [], {"unparsable": 0, "bad json": 0, "excluded domain": 0, "too long": 0, "duplicate": 0}, set(), []
ex = re.compile(a.exclude, re.I)
for r in rows:
    p = parse(r)
    if not p:
        stats["unparsable"] += 1; continue
    text, schema_s, out_s = p
    try:
        schema, out = json.loads(schema_s), json.loads(out_s)
        assert isinstance(schema, dict) and isinstance(out, dict)
    except Exception:
        stats["bad json"] += 1; continue
    if ex.search(schema_s) or ex.search(text):
        stats["excluded domain"] += 1
        if len(excluded_examples) < 4: excluded_examples.append(schema_s[:80])
        continue
    prompt = build_prompt(fix_types(schema), text); completion = json.dumps(out, ensure_ascii=False)
    if len(prompt) + len(completion) > a.max_chars:
        stats["too long"] += 1; continue
    if text in seen:
        stats["duplicate"] += 1; continue
    seen.add(text); kept.append({"prompt": prompt, "completion": completion})

print("dropped:", stats, "| usable:", len(kept))
if excluded_examples: print("examples of removed schemas:", excluded_examples)
rng = random.Random(a.seed); rng.shuffle(kept); kept = kept[:a.n]
base = [json.loads(l) for l in open(a.base, encoding="utf-8") if l.strip()]
mixed = base + kept; rng.shuffle(mixed)
with open(a.out, "w", encoding="utf-8") as f:
    for m in mixed: f.write(json.dumps(m, ensure_ascii=False) + "\n")
print(f"wrote {len(mixed)} examples to {a.out} ({len(base)} synthetic + {len(kept)} public)")
if kept: print("\n--- one converted example ---\n" + kept[0]["prompt"] + kept[0]["completion"])
