# v5 experiment (public data mixed in) vs v4: same test files

| Test | v4 | v5 |
|---|---|---|
| Held-out schemas, exact match (200 documents) | 84.5% | 87.5% |
| Held-out schemas, field F1 | 0.976 | 0.979 |
| 70 hand-written and real messages, fully correct | 92.9% (65) | 94.3% (66) |
| 68 public third-party SMS, fully correct | 97.1% (66) | 94.1% (64) |
| Synthetic same-schema (200) | 98.5% | 98.0% |
| Synthetic 2+ missing fields (200) | 98.5% | 98.0% |
| Synthetic non-transaction messages (200) | 100% | 99.5% |

Decision: v4 kept as the final model (no clear improvement from v5). v5 added up to 1,500 filtered examples from `suneeldk/text-json` (Apache-2.0).
