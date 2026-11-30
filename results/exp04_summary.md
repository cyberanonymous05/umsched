# Exp 04 pilot -- KV-cache quantization quality (ctx 2048, 6 windows x 64 scored tokens, group 64)
| model | ppl fp16 KV | ppl 8-bit | ppl 4-bit | dNLL 8-bit | dNLL 4-bit |
|---|---|---|---|---|---|
| Qwen3-0.6B (router)      | 27.86 | 27.86 | 409.96 | -0.0001 | +2.689 |
| Llama-3.2-1B (extractor) | 20.72 | 20.71 |  24.01 | -0.0006 | +0.147 |
| Qwen3-1.7B (summarizer)  | 23.76 | 23.74 | 880.27 | -0.0010 | +3.612 |
| Qwen3-4B (reasoner)      | 17.18 | 16.90 |  27.46 | -0.0166 | +0.469 |

All four measured. Preregistered quality bound: dNLL <= 0.05 -> 8-bit passes everywhere, 4-bit fails everywhere.
Caveat: 6 windows only; confirm with >= 30 windows and multiple context lengths before claiming in the paper.
