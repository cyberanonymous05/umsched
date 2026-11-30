"""Summary and prediction check for exp14 (PREREGISTRATION Amendment 27): system wired memory of the 8-bit KV effect.
Reads results/exp14_kvwired_accounting.csv. Writes results/exp14_summary.json and results/exp14_table_rows.tex.
W1: kv8/2048 median wired peak > fp16/2048 for every model. W2: kv8/256 < fp16/2048 for every model.
W3: (kv8-fp16 wired difference) within 0.5 GiB of (kv8-fp16 MLX-counter difference) for every model.
"""
import json, os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = pd.read_csv(os.path.join(ROOT, "results", "exp14_kvwired_accounting.csv"))
names = {"router": "Qwen3-0.6B", "extractor": "Llama-3.2-1B", "summarizer": "Qwen3-1.7B", "reasoner": "Qwen3-4B"}
g = d.groupby(["model", "cond"]).agg(wired=("d_wired_gen_peak_gib", "median"), wired_min=("d_wired_gen_peak_gib", "min"), wired_max=("d_wired_gen_peak_gib", "max"),
                                    mlx=("mlx_peak_gib", "median"), w=("mlx_weights_gib", "median"), n=("rep", "count")).reset_index()
res, rows = {}, []
for m in ["router", "extractor", "summarizer", "reasoner"]:
    x = g[g.model == m].set_index("cond")
    if not {"fp16_2048", "kv8_2048", "kv8_256"} <= set(x.index):
        continue
    wd = x.loc["kv8_2048", "wired"] - x.loc["fp16_2048", "wired"]
    md = x.loc["kv8_2048", "mlx"] - x.loc["fp16_2048", "mlx"]
    w256 = x.loc["kv8_256", "wired"] - x.loc["fp16_2048", "wired"]
    m256 = x.loc["kv8_256", "mlx"] - x.loc["fp16_2048", "mlx"]
    res[m] = dict(wired_fp16=x.loc["fp16_2048", "wired"], wired_kv8=x.loc["kv8_2048", "wired"], wired_kv8_256=x.loc["kv8_256", "wired"],
                  mlx_fp16=x.loc["fp16_2048", "mlx"], mlx_kv8=x.loc["kv8_2048", "mlx"], mlx_kv8_256=x.loc["kv8_256", "mlx"],
                  dwired_kv8=wd, dmlx_kv8=md, dwired_256=w256, dmlx_256=m256,
                  W1=bool(wd > 0), W2=bool(w256 < 0), W3=bool(abs(wd - md) <= 0.5), W3_256=bool(abs(w256 - m256) <= 0.5),
                  counter_offset_fp16=x.loc["fp16_2048", "wired"] - x.loc["fp16_2048", "mlx"], reps=int(x.loc["fp16_2048", "n"]))
    rows.append(f"{names[m]} & {x.loc['fp16_2048','wired']:.2f} & {x.loc['kv8_2048','wired']:.2f} & {x.loc['kv8_256','wired']:.2f} & "
                f"{x.loc['fp16_2048','mlx']:.2f} & {x.loc['kv8_2048','mlx']:.2f} & {x.loc['kv8_256','mlx']:.2f}\\\\")
res["all_W1"] = all(v["W1"] for k, v in res.items() if isinstance(v, dict))
res["all_W2"] = all(v["W2"] for k, v in res.items() if isinstance(v, dict) and "W2" in v)
res["all_W3"] = all(v["W3"] for k, v in res.items() if isinstance(v, dict) and "W3" in v)
json.dump(res, open(os.path.join(ROOT, "results", "exp14_summary.json"), "w"), indent=1, default=float)
open(os.path.join(ROOT, "results", "exp14_table_rows.tex"), "w").write("\n".join(rows) + "\n")
print(json.dumps(res, indent=1, default=float)); print("\n".join(rows))
