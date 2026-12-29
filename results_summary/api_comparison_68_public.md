| Model | n | Fully correct | Field F1 | Null accuracy | Hallucination | Valid JSON | Seconds per message | Tokens in / out | Est. cost per 1,000 messages |
|---|---|---|---|---|---|---|---|---|---|
| Base 1.5B | 68 | 10.3% | 0.623 | 71.1% | 18.8% | 100% | 2.85 | - | $0.32 |
| Fine-tuned v4 | 68 | 97.1% | 0.987 | 98.4% | 0.0% | 100% | 2.34 | - | $0.26 |
| openai/gpt-oss-120b via free API | 68 | 91.2% | 0.987 | 99.6% | 0.0% | 100% | 0.43 | 1410 / 108 | $0.28 |

Estimated cost ratio: the API costs 1.1x more per message than the fine-tuned model on a rented GPU ($0.28 vs $0.26 per 1,000 messages), at one message at a time.
Break-even: a $300/month server beats the API above about 1,086,904 messages per month (one GPU at this speed can process about 1,105,620 per month).

The API runs used a free tier, so you paid $0. The cost column shows what the same usage would cost at the paid list price (what a production user would pay).

Costs are estimates from measured latency and token counts at list prices. Latency was measured on different hardware for the local model (your GPU) and the API (network round trips), so compare speed with care.
