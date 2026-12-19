"""Compare rescored December results with the stored ones: python -I known_answer.py <new score dir> <stored dir>"""
import json
import sys


def flat(x, p=""):
    if isinstance(x, dict):
        return {q: v for k, y in x.items() for q, v in flat(y, f"{p}/{k}").items()}
    if isinstance(x, list):
        return {q: v for k, y in enumerate(x) for q, v in flat(y, f"{p}/{k}").items()}
    return {p: x}


bad = 0
for s in ("score", "score25"):
    a, b = (flat(json.load(open(f"{d}/{s}/score.json"))) for d in sys.argv[1:3])
    miss = set(a) ^ set(b)
    d = {k: abs(a[k] - b[k]) / max(abs(b[k]), 1e-9) for k in set(a) & set(b) if isinstance(b[k], (int, float)) and b[k] == b[k]}
    w = max(d, key=d.get)
    print(f"{s}: {len(b)} stored numbers, {len(miss)} without a partner, largest relative difference {d[w]:.1e} at {w}")
    bad += bool(miss) or d[w] > 1e-5
print("known answer", "FAILED" if bad else "PASSED")
sys.exit(bool(bad))
