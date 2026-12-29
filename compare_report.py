"""
compare_report.py - one table comparing your model with an API model: accuracy, speed, tokens and estimated cost.

    python compare_report.py \
        --runs "Base 1.5B=results/base_my_gold.json" "Fine-tuned v4=results/tuned_my_gold.json" "API model=results/api_my_gold.json" \
        --price_in 0.30 --price_out 2.50 --gpu_hourly 0.40 --server_monthly 300

Prices are USD per 1 million tokens, taken from the provider's PUBLIC pricing page (not what you paid; free tiers do not count).
--gpu_hourly: what one hour of the GPU you would deploy on costs. --server_monthly: monthly cost of keeping that server up.
Every cost here is an ESTIMATE from your measured latency and token counts; say so when you quote it.
"""
import argparse, json

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True, help='"Label=path/to/result.json" for each model')
ap.add_argument("--price_in", type=float, help="API price, USD per 1M input tokens")
ap.add_argument("--price_out", type=float, help="API price, USD per 1M output tokens")
ap.add_argument("--gpu_hourly", type=float, help="USD per GPU hour for the local model")
ap.add_argument("--free_tier", action="store_true", help="the API runs were made on a free tier (you paid nothing)")
ap.add_argument("--server_monthly", type=float, help="USD per month for a server running the local model")
a = ap.parse_args()

rows, api_cost, local_cost, local_latency = [], None, None, None
for item in a.runs:
    label, path = item.split("=", 1)
    rep = json.load(open(path, encoding="utf-8"))["report"]; o = rep["overall"]
    lat = rep["avg_latency_sec"]; tin, tout = rep.get("avg_prompt_tokens"), rep.get("avg_output_tokens_billed", rep.get("avg_completion_tokens"))   # billed output includes thinking tokens when reported
    cost = None
    if tin is not None and a.price_in is not None and a.price_out is not None:      # API run
        cost = (tin * a.price_in + tout * a.price_out) / 1e6 * 1000; api_cost = cost
    elif tin is None and a.gpu_hourly is not None:                                  # local run
        cost = lat * 1000 / 3600 * a.gpu_hourly
        if "base" not in label.lower(): local_cost, local_latency = cost, lat
    na = "n/a" if o["null_accuracy"] is None else f"{o['null_accuracy']:.1%}"
    rows.append((label, o["n"], f"{o['exact_match']:.1%}", f"{o['f1']:.3f}", na, f"{o['hallucination']:.1%}", f"{o['json_valid']:.0%}",
                 f"{lat:.2f}", "-" if tin is None else f"{tin:.0f} / {tout:.0f}", "-" if cost is None else f"${cost:.2f}"))

head = ["Model", "n", "Fully correct", "Field F1", "Null accuracy", "Hallucination", "Valid JSON", "Seconds per message", "Tokens in / out", "Est. cost per 1,000 messages"]
print("| " + " | ".join(head) + " |"); print("|" + "---|" * len(head))
for r in rows: print("| " + " | ".join(str(x) for x in r) + " |")
if api_cost is not None and local_cost:
    print(f"\nEstimated cost ratio: the API costs {api_cost / local_cost:.1f}x more per message than the fine-tuned model on a rented GPU "
          f"(${api_cost:.2f} vs ${local_cost:.2f} per 1,000 messages), at one message at a time.")
if api_cost is not None and a.server_monthly:
    per_msg = api_cost / 1000
    capacity = 30 * 24 * 3600 / local_latency if local_latency and local_latency > 0.01 else None
    print(f"Break-even: a ${a.server_monthly:.0f}/month server beats the API above about {a.server_monthly / per_msg:,.0f} messages per month"
          + (f" (one GPU at this speed can process about {capacity:,.0f} per month)." if capacity else "."))
if a.free_tier:
    print("\nThe API runs used a free tier, so you paid $0. The cost column shows what the same usage would cost at the paid list price (what a production user would pay).")
print("\nCosts are estimates from measured latency and token counts at list prices. Latency was measured on different hardware for the "
      "local model (your GPU) and the API (network round trips), so compare speed with care.")
