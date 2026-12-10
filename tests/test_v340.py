"""v3.40 瘦身：記憶體看門狗、研究物件只留一份、母池矩陣算完就丟、快取都有上限。"""
import ast
import re
from pathlib import Path

import numpy as np

from kosto import memwatch as MW

ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text(encoding="utf-8")


def test_rss_and_limits(tmp_path):
    assert MW.rss_mb() > 10 and MW.peak_mb() >= MW.rss_mb() - 1
    f = tmp_path / "memory.max"
    f.write_text("2899102924\n")
    assert abs(MW.limit_mb((str(f),)) - 2764.8) < 1
    f.write_text("max\n")
    assert MW.limit_mb((str(f),)) is None
    f.write_text("9223372036854771712\n")                              # cgroup v1 沒設上限
    assert MW.limit_mb((str(f),)) is None
    assert MW.limit_mb(("/nope/x",)) is None
    assert MW.threshold_mb(None) == MW.ABS_MB and MW.threshold_mb(1000) == 700 and MW.threshold_mb(4000) == MW.ABS_MB


def test_should_clean_and_cooldown():
    st = {"last": 0.0}
    assert MW.should_clean(1700, None, now=1000, state=st) and not MW.should_clean(1500, None, now=1000, state=st)
    assert MW.should_clean(710, 1000, now=1000, state=st) and not MW.should_clean(None, 1000, now=1000, state=st)
    st["last"] = 900
    assert not MW.should_clean(1700, None, now=1000, state=st)          # 5 分鐘內不重複清
    calls = []
    st2 = {"cleaned": 0, "last": 0.0}
    MW.clean(lambda: calls.append(1), state=st2, now=5000)
    assert calls == [1] and st2["cleaned"] == 1 and st2["last"] == 5000


def test_bundle_changed_per_kind():
    st = {}
    assert not MW.bundle_changed("a", "real", st) and not MW.bundle_changed("a", "real", st)
    assert not MW.bundle_changed("demo1", "demo", st)                   # 有人看示範：不算正式資料換新
    assert MW.bundle_changed("b", "real", st) and st["bid_changes"] == 1
    assert not MW.bundle_changed("b", "real", st)


def test_research_trim_keeps_ic(tmp_path):
    import sys
    sys.path.insert(0, str(ROOT / "tests"))
    import test_v326 as T26
    from kosto.research import Research
    B, cfg = T26._bundle(tmp_path)
    R = Research(B, cfg, log=lambda m: None)
    rule = B.meta["rules"][0]
    ic = R.ic(rule, 100, "mid")
    z = np.array(R.view(rule, 100).Z[-1])
    assert R.trim() == 1 and R.trim() == 0
    assert R.ic(rule, 100, "mid") is ic                                  # IC 留著，不用重算
    assert np.array_equal(np.array(R.view(rule, 100).Z[-1]), z)         # 母池矩陣重算結果一樣
    R.max_views = 1
    R.view(rule, 50)
    assert len(R._views) == 1 and (rule, 100, "mid") in R._ics          # 超過上限只丟矩陣，IC 還在


def _decorated():
    tree = ast.parse(APP)
    out = []
    for n in tree.body:
        if isinstance(n, ast.FunctionDef):
            for d in n.decorator_list:
                src = ast.get_source_segment(APP, d)
                if src.startswith("st.cache_data") or src.startswith("st.cache_resource"):
                    out.append((n.name, src, [a.arg for a in n.args.args]))
    return out


def test_every_bundle_or_time_keyed_cache_is_bounded():
    bad = [(name, src) for name, src, args in _decorated()
           if args and args[0] in ("bid", "bundle_id", "slot", "_slot", "day", "query", "codes", "syms", "key")
           and "max_entries" not in src]
    assert not bad, bad


def test_app_wiring_v340():
    assert re.search(r"@st\.cache_resource\(max_entries=1\)[^\n]*\ndef research_obj", APP)
    assert "r.max_views = 3" in APP and "ttl=2 * 3600" in APP
    assert "MW.bundle_changed(BID" in APP and "MW.should_clean(MW.rss_mb(), MW.limit_mb())" in APP
    assert "if R.trim():" in APP and "_MW.release()" in APP
    for fn in ("hold_base", "entry_compute", "uslink_study"):
        assert re.search(r"@st\.cache_resource\([^\n]*max_entries=1\)[^\n]*\ndef " + fn, APP), fn
    assert 'safe_block("記憶體", memory_section)' in APP and "def memory_section" in APP
    assert "max_entries=600" not in APP
    assert '__version__ = "3.' in (ROOT / "kosto" / "__init__.py").read_text(encoding="utf-8")
    assert (ROOT / "docs" / "v3.40_notes.md").exists()


def test_holdcheck_table_is_compact():
    import sys
    sys.path.insert(0, str(ROOT / "tests"))
    from kosto import holdcheck as HC
    import test_v337 as T37
    tab = HC.base_table(T37._toy())
    assert all(str(tab[c].dtype) == "float32" for c in tab.columns if c != "k") and str(tab["k"].dtype) == "int32"


def test_adopt_and_retire_generations():
    gen, pend = {}, []
    b1, r1, b2 = object(), object(), object()
    res1, res2 = {"x": 1}, {"y": 2}
    assert not MW.adopt("real", (b1, res1, r1), now=0, gen=gen, pending=pend)
    assert not MW.adopt("real", (b1, res1, r1), now=10, gen=gen, pending=pend)      # 同一份
    assert MW.adopt("real", (b2, res2, r1), now=20, gen=gen, pending=pend)          # 換了 Bundle，研究物件剛好沿用
    assert pend[0][2] == (b1, res1, None)                                            # 新的一份還在用的不退休
    got = []
    assert MW.retire_due(got.append, now=50, delay=90, pending=pend) == 0 and pend
    assert MW.retire_due(got.append, now=120, delay=90, pending=pend) == 1 and not pend and got == [(b1, res1, None)]
    assert not MW.adopt("demo", (object(), None, None), now=0, gen=gen, pending=pend)   # 示範資料分開記


def test_app_retire_and_stale_guard():
    assert APP.count("        stale_guard()\n") + APP.count("    stale_guard()\n") >= 13
    assert "def _retire(objs):" in APP and 'b.meta["_stale"] = True' in APP and "threading.Timer(MW.RETIRE_DELAY + 5" in APP
    assert "if R.B is not B:" in APP
    assert "disconnectedSessionTTL = 60" in (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
