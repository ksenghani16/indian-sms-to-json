"""
rescore.py - re-score SAVED results with the current metrics.py (no model needed).

Use it after changing metrics.py, or to check results without re-running the model.
The documents and correct answers are regenerated from the same seed, so use the
SAME generate_data.py version that made the data for the run:

    python generate_data.py --n_train 3000 --n_val 200 --n_test 200 --seed 42 --out data_regen
    python rescore.py --results results --data data_regen
"""
import argparse, glob, json, os
from metrics import parse_json, score_example, summarize
from schemas import SCHEMAS

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True, help="folder with base_*.json / tuned_*.json")
ap.add_argument("--data", required=True, help="folder made by generate_data.py")
a = ap.parse_args()

print(f"{'file':<24}{'exact (old -> new)':<22}{'F1 (old -> new)':<20}{'null acc':<10}{'halluc'}")
for path in sorted(glob.glob(os.path.join(a.results, "*.json"))):
    stem = os.path.basename(path)[:-5]                    # e.g. tuned_heldout
    if "_" not in stem:
        continue
    test_path = os.path.join(a.data, "test_" + stem.split("_", 1)[1] + ".jsonl")
    if not os.path.exists(test_path):
        continue
    saved = json.load(open(path, encoding="utf-8"))
    test = [json.loads(l) for l in open(test_path, encoding="utf-8")]
    preds = saved["predictions"]
    if len(test) != len(preds) or any(t["schema_name"] != p["schema"] for t, p in zip(test, preds)):
        print(f"{stem:<24}SKIPPED: regenerated data does not line up with this run")
        continue
    per, valid = [], []
    for t, p in zip(test, preds):
        pred = parse_json(p["raw"])
        per.append(score_example(pred, t["gold"], SCHEMAS[t["schema_name"]], t["document"]))
        valid.append(pred is not None)
    new, old = summarize(per, valid), saved["report"]["overall"]
    na = "n/a" if new["null_accuracy"] is None else f"{new['null_accuracy']:.3f}"
    warn = "  <-- LOWER than before: data probably differs from the run" if new["exact_match"] + 1e-9 < old["exact_match"] else ""
    print(f"{stem:<24}{old['exact_match']:.3f} -> {new['exact_match']:.3f}     "
          f"{old['f1']:.3f} -> {new['f1']:.3f}     {na:<10}{new['hallucination']:.3f}{warn}")
