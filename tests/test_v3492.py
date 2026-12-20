"""v3.49.2：依 2026-12-18 真實驗證報告修正（換股日與資料日分開、前瞻紀錄不被覆蓋、因子權重顯示、W18–W20 預先登錄）。
全部是新測試；舊測試只改版本號。"""
import ast
import dataclasses
import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kosto import loop as LP
from kosto import tournament as T
from kosto import vreport as VR
from kosto import vstatus as VS
from kosto import watch as W
from kosto.research import Variant

ROOT = Path(__file__).resolve().parents[1]


def _app_func(name: str, extra: dict | None = None):
    """從 app.py 取出單一函式（不啟動 Streamlit）。"""
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    node.decorator_list = []
    mod = ast.Module(body=[node], type_ignores=[])
    ns = {"dataclasses": dataclasses, "pd": pd, **(extra or {})}
    exec(compile(mod, "app.py", "exec"), ns)  # noqa: S102
    return ns[name]


# ---------------------------------------------------------------- 1. vkey：快取鍵要能完整重建正式模型
def test_vkey_round_trip_keeps_every_field():
    vkey = _app_func("vkey")
    v = Variant("B0", mode="sparse", lam=0.3, exposure="none", gates=True, k=4, tmin=1.5, anchor=0.2, growth_blend=0.25,
                hyp_blend=0.5, label_h="mid", exclude=("f_size",), top_k=8)
    v2 = Variant(*vkey(v))
    assert v2 == v
    assert (v2.anchor, v2.growth_blend, v2.hyp_blend, v2.label_h, v2.k, v2.tmin) == (0.2, 0.25, 0.5, "mid", 4, 1.5)
    hash(vkey(v))                                                           # 仍可當 st.cache_data 參數


def test_vkey_old_bug_would_lose_hypotheses():
    """3.49.1 的寫法只有前 5 欄：重建後假說占比歸零（App 因子頁與驗證報告權重錯誤的原因）。"""
    v = Variant("B0", mode="sparse", hyp_blend=0.5, growth_blend=0.25, anchor=0.2)
    old = Variant(*(v.name, v.mode, v.lam, v.exposure, v.gates))
    assert old.hyp_blend == 0 and old.growth_blend == 0 and old != v


# ---------------------------------------------------------------- 2. 資料日 vs 換股日
def test_data_day_prefers_last_trading_day():
    data_day = _app_func("data_day", {"B": None})
    b = SimpleNamespace(days=pd.to_datetime(["2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18"]),
                        sig_dates=pd.to_datetime(["2026-12-08", "2026-12-15"]))
    assert data_day(b) == pd.Timestamp("2026-12-18")
    b2 = SimpleNamespace(sig_dates=pd.to_datetime(["2026-12-15"]))
    assert data_day(b2) == pd.Timestamp("2026-12-15")


def test_vstatus_data_day_current_is_not_stopped():
    """2026-12-18 的報告：資料到 12-18（週五），名單日 12-15 → 3.49.1 誤判「每日研究停了（落後 3）」。"""
    r = VS.status("2026-12-18", "2026-12-18", signal_date="2026-12-15")
    assert r["research"]["state"] not in ("late", "stopped")
    assert r["research"].get("signal") in ("2026-12-15", pd.Timestamp("2026-12-15"))
    bad = VS.status("2026-12-15", "2026-12-18")                            # 舊寫法（拿換股日當資料日）才會落後
    assert bad["research"]["behind"] == 3


def test_vstatus_behind_skips_tw_holiday():
    r = VS.status("2026-12-31", "2027-01-04")                              # 1/1 元旦休市，1/2、1/3 週末
    assert r["research"]["behind"] == 1


# ---------------------------------------------------------------- 3. 前瞻紀錄：換股日倒退不覆蓋、定版後封存
def _res(d, picks, final=False):
    hz = {h: {"days": 20, "latest": {"picks": [{"ticker": t} for t in picks]}} for h in ("short", "mid")}
    return {"protocol": {"last_date": d}, "horizons": hz, "data_status": {"final": final}}


def test_log_picks_regress_does_not_overwrite_published_list():
    st = {}
    for d, p in (("2026-12-15", ["2330", "2317"]), ("2026-12-16", ["2454"]), ("2026-12-17", ["2603"]), ("2026-12-18", ["1303"])):
        st = T.log_picks(st, _res(d, p), now=pd.Timestamp(f"{d} 20:00", tz="Asia/Taipei"))
    before = [dict(x) for x in st["picks_log"]]
    st = T.log_picks(st, _res("2026-12-15", ["9999"]), now=pd.Timestamp("2026-12-19 01:00", tz="Asia/Taipei"))
    assert st["picks_log"] == before                                        # 12-15 公布的名單保持原樣
    ev = st["signal_events"][-1]
    assert ev["type"] == "regress" and ev["run_signal_date"] == "2026-12-15" and ev["newest_logged"] == "2026-12-18"


def test_log_picks_sealed_after_23_not_overwritten():
    st = T.log_picks({}, _res("2026-12-18", ["2330"], final=True), now=pd.Timestamp("2026-12-18 23:30", tz="Asia/Taipei"))
    assert all(x.get("sealed") for x in st["picks_log"])
    st = T.log_picks(st, _res("2026-12-18", ["9999"], final=True), now=pd.Timestamp("2026-12-19 06:00", tz="Asia/Taipei"))
    assert {tuple(x["picks"]) for x in st["picks_log"]} == {("2330",)}


def test_log_picks_same_day_before_seal_still_updates():
    st = T.log_picks({}, _res("2026-12-18", ["2330"]), now=pd.Timestamp("2026-12-18 19:00", tz="Asia/Taipei"))
    st = T.log_picks(st, _res("2026-12-18", ["2454"], final=True), now=pd.Timestamp("2026-12-18 21:30", tz="Asia/Taipei"))
    assert {tuple(x["picks"]) for x in st["picks_log"]} == {("2454",)}
    assert not any(x.get("sealed") for x in st["picks_log"])                # 23:00 前不封存


def test_cli_data_status_before_log_picks():
    src = (ROOT / "cli.py").read_text(encoding="utf-8")
    assert src.index('res["data_status"] = data_status(B, res)') < src.index('res["auto"] = T.log_picks(dict(prev), res)')
    assert '"schedule": sig' in src and "signal_regress" in src


# ---------------------------------------------------------------- 4. 實績閉環：封存用資料日、倒退亮紅燈
def test_seal_uses_data_day_and_records_signal_date():
    res = {"protocol": {"last_date": "2026-12-15"}, "data_status": {"final": True, "text": "定版"}, "horizons": {}}
    meta = {"days": ["2026-12-17", "2026-12-18"], "sig_dates": ["2026-12-15"], "data_dates": {"price": "2026-12-18"}}
    s = LP.make_seal(res, meta, {}, "3.49.2", pd.Timestamp("2026-12-18 23:40", tz=LP.TZ), commit="abc")
    assert s["data_asof"] == "2026-12-18" and s["signal_date"] == "2026-12-15"
    assert s["kind"] == "sealed_2300"                                       # 依資料日 12-18 的 23:00 判斷


def test_seal_regress_is_not_contract_ok():
    res = {"protocol": {"last_date": "2026-12-15"}, "horizons": {},
           "data_status": {"final": True, "signal_regress": {"run_signal_date": "2026-12-15", "newest_logged": "2026-12-18"}}}
    s = LP.make_seal(res, {"days": ["2026-12-18"]}, {}, "3.49.2", pd.Timestamp("2026-12-18 23:40", tz=LP.TZ), commit="abc")
    assert s["contract"]["ok"] is False and s["contract"]["signal_regress"]


def test_heartbeat_regress_red_and_schedule_green():
    r = {"data_status": {"signal_regress": {"run_signal_date": "2026-12-15", "newest_logged": "2026-12-18"}}}
    hb = LP.heartbeat([], r, None, pd.Timestamp("2026-12-19 10:00", tz=LP.TZ))
    it = {i["name"]: i for i in hb["items"]}
    assert it["換股日倒退"]["level"] == "red" and hb["light"] == "red"
    ok = {"data_status": {"schedule": {"data": "2026-12-18", "signal": "2026-12-15"}}}
    it2 = {i["name"]: i for i in LP.heartbeat([], ok, None, pd.Timestamp("2026-12-19 10:00", tz=LP.TZ))["items"]}
    assert it2["換股排程"]["level"] == "green" and "換股日倒退" not in it2


# ---------------------------------------------------------------- 5. W18–W20 預先登錄
def test_w18_w20_registered_and_wait_since():
    it = {i["key"]: i for i in W.ITEMS}
    for k, hz in (("W18", ("short", "mid", "long")), ("W19", ("long",)), ("W20", ("mid",))):
        assert it[k]["since"] == "2026-12-21" and it[k]["wait_since"] is True and it[k]["hz"] == hz
    assert W.HALVE == {"W19": "t_high252", "W20": "t_lowidio"}
    rows = LP.load_registry()
    ids = [r["variant_id"] for r in rows]
    for k in ("W17", "W18", "W19", "W20"):
        assert k in ids
    assert ids.index("W17") < ids.index("W18") < ids.index("W19") < ids.index("W20")    # 只能追加


class _FakeR:
    def __init__(self, F):
        self.B = SimpleNamespace(factors=F)
        self.cfg = {"research": {"overlay": {}}}
        self.calls = []

    def schedule(self, rule, size, h, v):
        self.calls.append(v)
        return [np.ones(len(self.B.factors), np.float32) / len(self.B.factors)], None


def test_w18_drops_fixed_hypotheses_only():
    F = ["t_rs120", "t_high252", "f_rev_rel"]
    R = _FakeR(F)
    v = Variant("B0", mode="sparse", hyp_blend=0.5, growth_blend=0.25, anchor=0.2, k=4, tmin=1.0, label_h="mid")
    out = W.variant(R, "W18", "mid", "r", 30, v, [np.ones(3, np.float32) / 3], "spec")
    v2 = R.calls[-1]
    assert (v2.hyp_blend, v2.growth_blend, v2.anchor) == (0.0, 0.0, 0.0)
    assert (v2.k, v2.tmin, v2.label_h, v2.mode) == (4, 1.0, "mid", "sparse")
    assert out[1] == "spec"
    assert W.variant(R, "W18", "mid", "r", 30, Variant("X", mode="sparse"), [None], "spec") is None   # 本來就沒假說 → 不成立


def test_w19_w20_halve_one_factor():
    F = ["t_rs120", "t_high252", "t_lowidio"]
    R = _FakeR(F)
    w = np.array([0.5, 0.3, 0.2], np.float32)
    for key, j in (("W19", 1), ("W20", 2)):
        (ws, _) = W.variant(R, key, "long", "r", 30, Variant("B0"), [w, None], "spec")
        assert ws[1] is None
        r = ws[0] / ws[0][0]
        assert r[j] == pytest.approx((w[j] * 0.5) / w[0], rel=1e-5)
        assert float(np.abs(ws[0]).sum()) == pytest.approx(1.0, rel=1e-5)
    assert W.variant(_FakeR(["t_rs120"]), "W19", "long", "r", 30, Variant("B0"), [w], "spec") is None


# ---------------------------------------------------------------- 6. 驗證報告：換股排程與 3.49.x 摘要
def _B():
    return SimpleNamespace(days=pd.to_datetime(["2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18"]),
                           sig_dates=pd.to_datetime(["2026-12-08", "2026-12-15"]))


def test_schedule_info_lag_and_events():
    ev = [{"type": "regress", "run_signal_date": "2026-12-15", "newest_logged": "2026-12-18", "at": "2026-12-19T01:00:00+08:00"}]
    sc = VR.schedule_info(_B(), {}, ev)
    assert (sc["data"], sc["signal"], sc["lag"], sc["ok"]) == ("2026-12-18", "2026-12-15", 3, True)
    dx = VR.diagnostics({"schedule": sc})
    assert dx and dx[0]["level"] == "high" and dx[0]["area"] == "換股排程"
    assert not [d for d in VR.diagnostics({"schedule": VR.schedule_info(_B(), {}, [])}) if d["area"] == "換股排程"]


def test_report_has_schedule_r349_loop_sections():
    inp = {"version": "3.49.2", "data_last": "2026-12-18", "built_at": "2026-12-20 01:00", "synthetic": True,
           "schedule": VR.schedule_info(_B(), {}, []),
           "r349": VR.r349_brief({"asof": "2026-12-15", "contract": [{"name": "覆蓋率", "ok": True, "text": "ok"}],
                                  "weights": {"state": "ready", "weights": {"rev": 0.25, "chip": 0.2}}, "forward_stats": {"n": 3, "mean_net": 0.01}}),
           "loop": VR.loop_brief({"heartbeat": {"light": "green", "items": [{"name": "換股排程", "level": "green", "text": "x"}]}, "role": "official",
                                  "proposals": [{"id": "A1", "kind": "A", "title": "t", "signed": False}]}, [{"x": 1}])}
    z = zipfile.ZipFile(io.BytesIO(VR.build(inp)))
    names = z.namelist()
    html = z.read([n for n in names if n.endswith(".html")][0]).decode("utf-8")
    assert "11. 資料日與換股日" in html and "12. R2′ 影子線與實績閉環" in html and "落後 0～4 天屬正常" in html
    js = json.loads(z.read([n for n in names if n.endswith(".json")][0]).decode("utf-8"))
    assert js["schedule"]["signal"] == "2026-12-15" and js["loop"]["chain_n"] == 1 and js["r349"]["weights"]["rev"] == 0.25
    x = pd.ExcelFile(io.BytesIO(z.read([n for n in names if n.endswith(".xlsx")][0])))
    assert {"換股排程", "R2′影子線", "實績閉環"} <= set(x.sheet_names)


def test_report_shadow_wording_is_screening():
    dx = VR.diagnostics({"watch": {"rows": [{"key": "W18", "name": "n", "h": "mid", "status": "lead", "status_zh": "領先", "days": 30}]}})
    assert any("初篩" in d["action"] for d in dx if d["area"] == "影子模型")


def test_version():
    from kosto import __version__
    assert __version__ == "3.49.3"
