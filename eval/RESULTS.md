| System | n | Accuracy | Macro F1 | Coverage | Acc. when answered | Recall TRUE | Recall FALSE | Median time |
|---|---|---|---|---|---|---|---|---|
| Single LLM, no retrieval | 60 | 0.02 | 0.03 | 0.03 | 0.50 | 0.03 | 0.00 | 15s |
| Single LLM + retrieval | 60 | 0.27 | 0.26 | 0.52 | 0.52 | 0.53 | 0.00 | 34s |
| Multi-agent (this project) | 60 | 0.17 | 0.25 | 0.28 | 0.59 | 0.23 | 0.10 | 222s |
