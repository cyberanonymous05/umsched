"""Coverage of the paired-difference intervals used for MMLU (third version; simulation only, no runs).

Simulates N paired answers with P(lost) = p01 and P(gained) = p10 set to the rates observed for Qwen3-4B on 300 questions
(4/300 and 3/300) and for Qwen3-0.6B (5/300 and 9/300), and reports how often the 90% interval contains the true difference:
the Tango score interval (third version) and the conditional Clopper-Pearson mapping of the first two versions.
Writes results/tango_coverage.json.
"""
import json, os, sys
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kv_noninferiority import tango_interval
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def conditional_cp(n01, n10, n, conf=0.90):
    d = n01 + n10
    if d == 0:
        return 0.0, 0.0
    ci = stats.binomtest(n01, d).proportion_ci(confidence_level=conf, method="exact")
    return (d - 2 * ci.high * d) / n, (d - 2 * ci.low * d) / n


out = {}
rng = np.random.default_rng(0)
for label, n, p01, p10 in (("Qwen3-4B rates, N=300", 300, 4 / 300, 3 / 300), ("Qwen3-0.6B rates, N=300", 300, 5 / 300, 9 / 300),
                           ("Qwen3-4B rates, N=600", 600, 2 / 600, 2 / 600)):
    true = p10 - p01
    hit_t = hit_c = 0
    S = 20000
    draws = rng.multinomial(n, [p01, p10, 1 - p01 - p10], size=S)
    cache = {}
    for a, b, _ in draws:
        key = (int(a), int(b))
        if key not in cache:
            _, lo, hi = tango_interval(*key, n)
            cache[key] = ((lo, hi), conditional_cp(*key, n))
        (tl, th), (cl, ch) = cache[key]
        hit_t += tl <= true <= th
        hit_c += cl <= true <= ch
    out[label] = dict(simulations=S, nominal=0.90, tango=round(hit_t / S, 4), conditional_cp=round(hit_c / S, 4))
    print(label, out[label])
json.dump(out, open(os.path.join(ROOT, "results", "tango_coverage.json"), "w"), indent=1)
