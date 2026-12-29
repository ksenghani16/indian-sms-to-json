| Model | n | Fully correct | Field F1 | Null accuracy | Hallucination | Valid JSON | Seconds per message | Tokens in / out | Est. cost per 1,000 messages |
|---|---|---|---|---|---|---|---|---|---|
| Base 1.5B | 70 | 20.0% | 0.729 | 70.9% | 18.3% | 100% | 2.77 | - | $0.31 |
| Fine-tuned v4 | 70 | 92.9% | 0.979 | 98.9% | 0.0% | 100% | 2.19 | - | $0.24 |
| openai/gpt-oss-120b via free API | 70 | 95.7% | 0.991 | 100.0% | 0.0% | 100% | 0.31 | 1477 / 102 | $0.28 |

Estimated cost ratio: the API costs 1.2x more per message than the fine-tuned model on a rented GPU ($0.28 vs $0.24 per 1,000 messages), at one message at a time.
Break-even: a $300/month server beats the API above about 1,060,453 messages per month (one GPU at this speed can process about 1,183,189 per month).

The API runs used a free tier, so you paid $0. The cost column shows what the same usage would cost at the paid list price (what a production user would pay).

Costs are estimates from measured latency and token counts at list prices. Latency was measured on different hardware for the local model (your GPU) and the API (network round trips), so compare speed with care.
