"""3.54.0 第七組：使用者 12/24 真實因子表推估出來的東西，要能一字不差重算，而且不准偷看最後 12 個月。"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kosto import catalog as C, rc20_weights as W
from kosto.signals20 import HINDSIGHT

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def rr():
    sys.path.insert(0, str(ROOT / "verification"))
    sp = importlib.util.spec_from_file_location("real_rc20", ROOT / "verification" / "real_rc20.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def health(rr):
    return pd.read_csv(rr.SRC, encoding="utf-8-sig")


@pytest.mark.parametrize("h", W.HZ)
def test_the_frozen_weights_come_from_the_development_period_only(rr, health, h):
    s = health[health["h"] == h].set_index("factor")
    assert rr.dev_weights(h, s) == W.DEV[h] and abs(sum(map(abs, W.DEV[h].values())) - 1) < 1e-9
    t = s.copy()                                                                                      # 最後 12 個月的數字全部換掉，權重不能變
    r = np.random.default_rng(0)
    for c in ("ic_holdout", "ic_1y", "t_1y", "ic_all", "t_all", "ic_prev", "weight"):
        t[c] = r.normal(size=len(t))
    assert rr.dev_weights(h, t) == W.DEV[h]
    assert not set(W.DEV[h]) & (set(HINDSIGHT) | set(C.LOOKAHEAD))                                     # 用今天的分類回算的不准參加
    assert max(map(abs, W.DEV[h].values())) <= .125


def test_published_files_are_what_the_script_makes(rr, tmp_path, monkeypatch):
    old = {n: (ROOT / "docs/v3540/real" / f"rc20_{n}.csv").read_bytes() for n in ("weight_sets", "themes", "designs_ck", "weights", "persistence", "theme_weights")}
    app = {n: (ROOT / "kosto/data" / f"rc20_real_{n}.csv").read_bytes() for n in ("weight_sets", "themes", "theme_weights")}
    r = rr.main()
    assert all((ROOT / "docs/v3540/real" / f"rc20_{n}.csv").read_bytes() == b for n, b in old.items()) and all(app[n] == old[n] for n in app)
    a = r["weight_sets"]
    assert a.groupby("期間").size().eq(10).all() and a["t"].abs().max() < 2                             # 沒有一組比現行好到 2 個標準誤：文件只能寫「方向」，不能寫「證明」
    x = a[a["權重"].str.contains("R20-DEV")].set_index("期間")["比現行多_近一年窗口"]
    assert abs(x["長線"]) < .01                                                                       # 換相鄰窗口就沒有優勢：這件事一定要寫出來
    assert "換一個相鄰的窗口，長線的優勢就不見了" in (ROOT / "docs/v3.54.0_protocol.md").read_text(encoding="utf-8")


def test_negative_weights_do_not_inflate_the_estimate(rr, health):
    """兩個很像的因子一正一負：分母不能因為互相抵消變小，推估的 IC 不能變大。"""
    s = health[health["h"] == "mid"].set_index("factor")
    one = rr.composite({"t_high252": 1.0}, s)["開發期_高"]
    two = rr.composite({"t_high252": .5, "t_rs120": -.5}, s)
    assert two["開發期_高"] < one
