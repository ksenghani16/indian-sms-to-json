"""
evaluate.py - scores a model on a test file.

Examples:
  # 1. check the scoring pipeline works (uses the answers themselves, should give ~100%)
  python evaluate.py --test data/test_in_schema.jsonl --backend gold

  # 2. the untuned base model (your 'before' number)
  python evaluate.py --test data/test_heldout.jsonl --backend hf --model Qwen/Qwen2.5-1.5B-Instruct

  # 3. your fine-tuned model (your 'after' number)
  python evaluate.py --test data/test_heldout.jsonl --backend hf --model Qwen/Qwen2.5-1.5B-Instruct --adapter outputs/adapter

  # 4. an API model (OpenAI-compatible: Groq, Gemini, OpenAI ...). Set API_KEY, API_BASE, API_MODEL env vars
  python evaluate.py --test data/test_heldout.jsonl --backend api --fewshot data/train_full.jsonl
"""
import argparse, json, os, time, random
from collections import defaultdict
from metrics import parse_json, score_example, summarize
from schemas import SCHEMAS

ap = argparse.ArgumentParser()
ap.add_argument("--test", required=True)
ap.add_argument("--backend", choices=["gold", "hf", "api"], default="hf")
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--adapter", default=None)
ap.add_argument("--fewshot", default=None, help="train_full.jsonl to take examples from (api backend)")
ap.add_argument("--k", type=int, default=3, help="number of worked examples shown to the API model")
ap.add_argument("--rules", default="LABELING.md", help="labeling rules given to the API model as its system prompt ('none' to disable)")
ap.add_argument("--sleep", type=float, default=0.0, help="seconds to wait between API calls (free tiers have rate limits)")
ap.add_argument("--retries", type=int, default=5)
ap.add_argument("--resume", default=None, help="earlier API results file: keep its answers and only call the API for messages that got none")
ap.add_argument("--timeout", type=float, default=180, help="seconds to wait for one API answer")
ap.add_argument("--max_examples", type=int, default=None)
ap.add_argument("--out", default=None)
a = ap.parse_args()

rows = [json.loads(l) for l in open(a.test, encoding="utf-8")]
if a.max_examples:
    rows = rows[:a.max_examples]

# ---------------------------------------------------------------- backends
last = {}
api_failures = []
if a.backend == "hf":
    from modeling import load_model, generate
    tok, model, device = load_model(a.model, a.adapter)
    predict = lambda r: generate(tok, model, device, r["prompt"])
elif a.backend == "api":
    import requests
    key, name = os.environ["API_KEY"], os.environ["API_MODEL"]
    base = os.environ["API_BASE"].rstrip("/")                  # e.g. https://generativelanguage.googleapis.com/v1beta/openai
    extra = json.loads(os.environ.get("API_EXTRA", "{}"))       # optional extra request fields, as JSON
    pool = [json.loads(l) for l in open(a.fewshot, encoding="utf-8")] if a.fewshot else []
    rules = open(a.rules, encoding="utf-8").read() if a.rules and a.rules.lower() != "none" and os.path.exists(a.rules) else ""
    system = ("You extract structured data from Indian bank SMS and other messages. Reply with ONE JSON object only, "
              "using exactly the keys of the schema you are given, and null for anything not stated in the message.")
    if rules:
        system += "\n\nFollow these labeling rules exactly:\n" + rules

    def pick_shots(r):
        """Worked examples: same document type from the TRAINING data (two with answers, one all-null); never from the test sets."""
        same = [p for p in pool if p["schema_name"] == r["schema_name"]] or [p for p in pool if p["schema_name"] != r["schema_name"]]
        full = [p for p in same if any(v is not None for v in p["gold"].values())]
        empty = [p for p in same if all(v is None for v in p["gold"].values())]
        rng = random.Random(0); rng.shuffle(full); rng.shuffle(empty)
        return (full[:max(1, a.k - 1)] + empty[:1]) if a.k >= 2 else full[:a.k]

    def predict(r):
        msgs = [{"role": "system", "content": system}]
        for sh in pick_shots(r):
            msgs += [{"role": "user", "content": sh["prompt"]}, {"role": "assistant", "content": sh["completion"]}]
        msgs.append({"role": "user", "content": r["prompt"]})
        body = {"model": name, "messages": msgs, "temperature": 0, **extra}
        resp = None
        for attempt in range(a.retries):
            t_req = time.time()
            try:
                resp = requests.post(f"{base}/chat/completions", timeout=a.timeout, headers={"Authorization": f"Bearer {key}"}, json=body)
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
                print(f"  API did not answer in time (attempt {attempt + 1}/{a.retries}); retrying...")
                resp = None; time.sleep(min(60, 2 ** attempt * 2)); continue
            if resp.status_code == 400 and "reasoning_effort" in body and "reasoning" in resp.text.lower():
                print("  the API does not accept reasoning_effort; continuing without it"); body.pop("reasoning_effort"); extra.pop("reasoning_effort", None); continue
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(60, 2 ** attempt * 2)); continue
            break
        if resp is None or resp.status_code in (429, 500, 502, 503, 504):
            api_failures.append(1); print("  giving up on this message after retries; it counts as a failed answer")
            if a.sleep: time.sleep(a.sleep)
            return ""
        if resp.status_code >= 400:                       # wrong key, wrong model name, bad request: stop and say so
            raise SystemExit(f"API error (HTTP {resp.status_code}): {resp.text[:500]}")
        last["latency"] = time.time() - t_req             # time of the successful request only (not the sleeps or earlier retries)
        try:
            data = resp.json(); text = data["choices"][0]["message"]["content"] or ""
        except Exception:
            raise SystemExit(f"Unexpected API answer: {resp.text[:500]}")
        u = data.get("usage") or {}
        last["usage"] = {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"), "total_tokens": u.get("total_tokens")}
        if a.sleep: time.sleep(a.sleep)
        return text
else:
    predict = lambda r: r["completion"]

# ---------------------------------------------------------------- run
per_doc, valid, latencies, records = [], [], [], []
prev, reused = {}, 0
if a.resume and os.path.exists(a.resume):
    prev_preds = json.load(open(a.resume, encoding="utf-8"))["predictions"]
    prev = {j: p for j, p in enumerate(prev_preds) if p.get("raw", "").strip() and j < len(rows) and p.get("schema") == rows[j]["schema_name"]}
    print(f"resuming: {len(prev)} answers reused, {len(rows) - len(prev)} messages will be sent to the API")
for i, r in enumerate(rows):
    t0 = time.time()
    old_rec = prev.get(i)
    if old_rec is not None:                           # answered in an earlier run: reuse it, spend no tokens
        raw = old_rec["raw"]; last["latency"] = old_rec.get("latency")
        last["usage"] = {k: old_rec.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens")} if old_rec.get("prompt_tokens") is not None else None
        reused += 1
    else:
        raw = predict(r)
    lat = last.pop("latency", None)
    if lat is None and a.backend != "api":
        lat = time.time() - t0                       # local model: wall time of the generation
    if lat is not None:
        latencies.append(lat)                        # failed API calls have no latency and are left out of the average
    pred = parse_json(raw)
    schema = SCHEMAS[r["schema_name"]]
    per_doc.append(score_example(pred, r["gold"], schema, r["document"]))
    valid.append(pred is not None)
    rec = {"schema": r["schema_name"], "noise": r.get("noise"), "raw": raw, "latency": lat}
    if last.get("usage"): rec.update(last.pop("usage"))
    records.append(rec)
    if (i + 1) % 20 == 0:
        print(f"  {i + 1}/{len(rows)} done")

report = {"overall": summarize(per_doc, valid),
          "avg_latency_sec": sum(latencies) / max(1, len(latencies))}
if api_failures:
    report["api_failures"] = len(api_failures)
    print(f"WARNING: {len(api_failures)} message(s) got no answer from the API and count as wrong; re-run, or raise --timeout / --retries")
toks = [(x.get("prompt_tokens"), x.get("completion_tokens")) for x in records if x.get("prompt_tokens") is not None]
if toks:
    report["avg_prompt_tokens"] = sum(t[0] for t in toks) / len(toks)
    report["avg_completion_tokens"] = sum((t[1] or 0) for t in toks) / len(toks)
    tt = [x["total_tokens"] - x["prompt_tokens"] for x in records if x.get("total_tokens") and x.get("prompt_tokens") is not None]
    if tt:        # total minus prompt = everything billed as output, including hidden "thinking" tokens if the provider counts them in the total
        report["avg_output_tokens_billed"] = sum(tt) / len(tt)
for key in ("schema", "noise"):
    groups = defaultdict(list)
    for idx, rec in enumerate(records):
        groups[rec[key]].append(idx)
    report["by_" + key] = {str(g): summarize([per_doc[i] for i in ix], [valid[i] for i in ix])
                           for g, ix in sorted(groups.items(), key=lambda kv: str(kv[0]))}

def show(title, m):
    na = "n/a" if m["null_accuracy"] is None else f"{m['null_accuracy']:.3f}"
    print(f"{title:<22} n={m['n']:<4} valid={m['json_valid']:.3f} F1={m['f1']:.3f} "
          f"exact={m['exact_match']:.3f} null_acc={na} halluc={m['hallucination']:.3f}")

print("\n=== RESULTS ===")
show("OVERALL", report["overall"])
for k, m in report["by_schema"].items(): show("schema: " + k, m)
for k, m in report["by_noise"].items(): show("noise level: " + k, m)
print(f"avg latency per doc: {report['avg_latency_sec']:.2f}s")
if a.resume and prev: print(f"{reused} answers were reused from {a.resume}")
if toks: print(f"avg tokens per doc: {report['avg_prompt_tokens']:.0f} in, {report['avg_completion_tokens']:.0f} out" + (f" ({report['avg_output_tokens_billed']:.0f} counting thinking tokens)" if 'avg_output_tokens_billed' in report else ""))

out = a.out or f"results/{a.backend}_{os.path.basename(a.test).replace('.jsonl', '')}.json"
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump({"report": report, "predictions": records}, open(out, "w"), indent=2, ensure_ascii=False)
print("Saved", out)
