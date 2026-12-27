"""B0 等價檢查：同一份資料包，上一版與這一版算出的權重、名次、名單必須逐位元相同。
    git worktree add /tmp/base 126e8f4 && python verification/b0_equivalence.py /tmp/base"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = r'''
import sys, json, hashlib, pickle, numpy as np
sys.path.insert(0, sys.argv[1])
from kosto import __version__
from kosto.bundle import Bundle
from kosto.config import load_config
from kosto.research import Research
from kosto import tournament as T
B = Bundle.load(sys.argv[2] + "/artifacts/bundle.npz"); cfg = load_config()
res = pickle.load(open(sys.argv[2] + "/artifacts/results.pkl", "rb"))["res"]
R = Research(B, cfg, log=lambda *_: None); out = {"version": __version__}
for h in ("short", "mid", "long"):
    v = T.variant_of(R, h, T.base_params(cfg, h)); cp = res["horizons"][h]["chosen_pool"]; a = (cp["rule"], int(cp["size"]))
    W, _ = R.schedule(*a, h, v)
    w = np.stack([x if x is not None else np.zeros(len(B.factors), np.float32) for x in W]).astype(np.float32)
    t = R.rank_table(h, *a, v)
    lt = R.latest(h, *a, v)
    out[h] = {"weights": hashlib.sha256(w.tobytes()).hexdigest(), "ranks": hashlib.sha256(t[["ticker", "score", "rank"]].to_csv(index=False, float_format="%.17g").encode()).hexdigest(),
              "picks": [p["ticker"] for p in lt["picks"]], "n_sections": int(len(W))}
print(json.dumps(out))
'''


def run(root):
    r = subprocess.run([sys.executable, "-c", CODE, str(root), str(ROOT)], cwd=root, capture_output=True, text=True, check=True)
    return json.loads(r.stdout.strip().splitlines()[-1])


if __name__ == "__main__":
    a, b = run(Path(sys.argv[1]).resolve()), run(ROOT)
    same = all(a[h] == b[h] for h in ("short", "mid", "long"))
    print(json.dumps({"base": a["version"], "now": b["version"], "identical": same, "digest": hashlib.sha256(json.dumps({h: b[h] for h in ("short", "mid", "long")}).encode()).hexdigest(),
                      "short_mid_weights_equal": b["short"]["weights"] == b["mid"]["weights"]}, ensure_ascii=False, indent=1))
    sys.exit(0 if same else 1)
