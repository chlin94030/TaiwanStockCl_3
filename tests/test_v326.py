"""v3.26：融資券更快補上（名單先發布、同一天不重算、21:13 起）、盤中更即時、巴菲特式選股、參數高原、美股夜盤、301／232 情境。"""
import argparse
import ast
import importlib.util
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from kosto import buffett as BF
from kosto import freshness as F
from kosto import impact as I
from kosto import overnight as OV
from kosto import plateau as PL
from kosto import review as rv
from kosto import tournament as T
from kosto import ui
from kosto import watch as W

ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text(encoding="utf-8")
TZ = "Asia/Taipei"


def _cli():
    spec = importlib.util.spec_from_file_location("kcli326", ROOT / "cli.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _exec(names, g):
    tree = ast.parse(APP)
    for fn in names:
        node = next(n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.Assign)) and getattr(n, "name", None) == fn)
        exec(ast.get_source_segment(APP, node), g)


# ---------------------------------------------------------------------------------------------- 時效
def test_margin_note_by_time():
    T_ = lambda s: pd.Timestamp(s, tz=TZ)  # noqa: E731
    p, m = "2026-12-02", "2026-12-01"
    assert F.margin_note(T_("2026-12-02 19:00"), p, p) == ""                                    # 已補上
    a = F.margin_note(T_("2026-12-02 19:00"), p, m)
    assert "21:00～21:30 公布" in a and "30～40 分鐘" in a
    assert "補上中" in F.margin_note(T_("2026-12-02 22:05"), p, m, running=True)
    b = F.margin_note(T_("2026-12-02 23:03"), p, m)
    assert "還沒補上" in b and "再試" in b and "立即更新" in b                                   # v3.28：每 20～30 分鐘檢查
    c = F.margin_note(T_("2026-12-03 08:00"), p, m)
    assert "12/01" in c and "待補" in c
    for t in (a, b, c):                                                                         # 頁首仍標「部分完成」
        assert F.state_label("green", "已是最新" + t) == "部分完成"
    assert F.margin_note(T_("2026-12-02 19:00"), None, m) == ""


def test_freshness_and_workflow_schedule():
    run = {"status": "completed", "conclusion": "success", "created": "2026-11-17T00:53:00Z", "event": "push", "url": "u"}
    lv, tx, _ = F.status(pd.Timestamp("2026-11-17 19:20", tz=TZ), pd.Timestamp("2026-11-16"), run)
    assert lv == "amber" and "30 分鐘" in tx                                                       # v3.28：15:13 起每 30 分鐘
    wf = (ROOT / ".github" / "workflows" / "pipeline.yml").read_text(encoding="utf-8")
    for s in ('cron: "7,27,47 13-14 * * 1-5"', "--publish", "git checkout FETCH_HEAD -- status/status.json",
              "timeout-minutes: 155", "python cli.py bundle\n"):
        assert s in wf, s
    assert 'cron: "40 13 * * 1-5"' not in wf
    assert wf == (ROOT / "pipeline_workflow_COPY.txt").read_text(encoding="utf-8")
    assert "time.sleep(180)" in (ROOT / "kosto" / "build.py").read_text(encoding="utf-8")


def test_carry_extras_rules():
    cli = _cli()
    pk = lambda ts: {"mid": {"latest": {"picks": [{"ticker": t} for t in ts]}}}   # noqa: E731
    prev = {"protocol": {"last_date": "2026-12-02"}, "horizons": pk(["2330", "3017"]), "beat0050": {"x": 1}, "crowd": {"y": 2},
            "extras": {"date": "2026-12-02", "complete": True}, "skipped": []}
    res = {"protocol": {"last_date": "2026-12-02"}, "horizons": pk(["2330", "3017"])}
    ex = cli.carry_extras(prev, res)
    assert ex["fresh"] and res["beat0050"] == {"x": 1} and set(ex["keys"]) == {"beat0050", "crowd"}
    res2 = {"protocol": {"last_date": "2026-12-02"}, "horizons": pk(["2330", "2454"])}          # 名單變了 → 重算
    assert not cli.carry_extras(prev, res2)["fresh"] and res2["crowd"] == {"y": 2}             # 先顯示舊的
    res3 = {"protocol": {"last_date": "2026-12-03"}, "horizons": pk(["2330", "3017"])}          # 新的一天 → 重算
    assert not cli.carry_extras(prev, res3)["fresh"]
    prev4 = {**prev, "extras": {"date": "2026-12-02", "complete": False}, "skipped": ["贏 0050 研究"]}
    res4 = {"protocol": {"last_date": "2026-12-02"}, "horizons": pk(["2330", "3017"])}
    assert not cli.carry_extras(prev4, res4)["fresh"] and res4["skipped_prev"] == ["贏 0050 研究"]
    assert not cli.carry_extras({}, {"protocol": {"last_date": "2026-12-02"}, "horizons": {}})["fresh"]


def _bundle(tmp_path):
    from kosto.bundle import build_bundle
    from kosto.config import load_config
    from kosto.panel import build_panel
    from kosto.sources.synthetic import write_demo
    from kosto.store import Store
    st = Store(tmp_path / "data")
    write_demo(st, 120, 3, start="2017-01-02", end="2022-12-30")
    cfg = load_config(overrides={"data": {"dir": str(tmp_path / "data")}, "research": {"start": "2019-01-01", "holdout_months": 6},
                                 "pools": {"sizes": [60, 100], "rules": ["ADV", "MCAP"]}})
    return build_bundle(build_panel(st), cfg, log=lambda *a: None), cfg


def test_research_publishes_core_then_extras(tmp_path, monkeypatch):
    cli = _cli()
    B, cfg = _bundle(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GITHUB_REPOSITORY", raising=False)
    (tmp_path / "artifacts").mkdir()
    B.save(tmp_path / "artifacts" / "bundle.npz")
    logs = []
    monkeypatch.setattr(cli, "log", lambda m: logs.append(str(m)))
    a = argparse.Namespace(bundle=str(tmp_path / "artifacts" / "bundle.npz"), quick=False, horizons="mid", compare=None,
                           publish="python -c \"import pathlib,pickle;r=pickle.loads(pathlib.Path('artifacts/results.pkl').read_bytes())['res'];"
                                   "pathlib.Path('pub.txt').write_text(str(sorted(r.get('extras',{}).get('keys',[]))))\"")
    cli.cmd_research(a, cfg)
    assert (tmp_path / "pub.txt").read_text() == "[]"                    # 先發布時：只有核心，還沒有選用研究
    res = pickle.loads((tmp_path / "artifacts" / "results.pkl").read_bytes())["res"]
    assert res["timing"]["core_done"] and res["timing"].get("published_core") and "extras_min" in res["timing"]
    assert res["extras"]["date"] == res["protocol"]["last_date"] and res["extras"]["fresh"] and "buffett" in res
    assert any("名單已先發布" in x for x in logs) and any("① 核心名單完成" in x for x in logs)
    logs.clear()
    cli.cmd_research(argparse.Namespace(**{**vars(a), "publish": None}), cfg)  # 同一天再跑（21:13 補融資券那次）→ 沿用
    assert any("沿用" in x for x in logs) and not any("② 選用研究完成" in x for x in logs)
    res2 = pickle.loads((tmp_path / "artifacts" / "results.pkl").read_bytes())["res"]
    assert res2["extras"]["fresh"] and res2["extras"]["carried"] and res2.get("buffett", {}).get("asof") == res["buffett"]["asof"]


def test_cli_wiring():
    src = (ROOT / "cli.py").read_text(encoding="utf-8")
    for s in ("def carry_extras", "def publish(", "def extras(", 'r.add_argument("--publish"', "res[\"auto\"] = T.update(prev, rows, res, cfg, cfg_eff)",
              'res["buffett"] = buffett.summary(R, res)', 'res["plateau"] = plateau.summary(rows, res, cfg_eff)', "overnight.update_log("):
        assert s in src, s
    assert "21:40" not in src


# ---------------------------------------------------------------------------------------------- 巴菲特、W13、高原
def test_buffett_study_and_w13(tmp_path):
    from kosto.research import Research
    B, cfg = _bundle(tmp_path)
    R = Research(B, cfg, log=lambda m: None)
    if not all(f in B.factors for f in ("f_roe", "f_ep", "t_lowvol")):
        return
    i = R.S - 1
    p = BF.persist(B, i)
    u = np.where(B.a["U"][i, :, list(B.factors).index("f_roe")] > 0, B.a["U"][i, :, list(B.factors).index("f_roe")] / 65535.0, np.nan)
    ok = np.isfinite(p) & np.isfinite(u)
    assert ok.any() and np.all(p[ok] <= u[ok] + 1e-9)                                   # 持續性＝最低，不會高於現在
    pk = BF.picks_at(B, i)
    assert len(pk) == BF.PICK and set(pk) <= set(BF.pool(B, i))
    fear = BF.fear_states(B)
    assert fear.dtype == bool and len(fear) == len(B.days)
    res = R.run_all(["mid"], quick=True, progress=lambda m: None)
    out = BF.summary(R, res)
    assert not out["errors"] and [x["key"] for x in out["rows"]] == ["BF1", "BF2", "BF3"]
    assert {r["key"] for r in out["refs"]} >= {"R0", "BF4"} and all("gates" in x and "q" in x for x in out["rows"])
    bf4 = next(r for r in out["refs"] if r["key"] == "BF4")
    assert bf4["full"]["mdd"] >= bf4["full"]["b_mdd"] - 1e-9                               # 九成 0050＋一成現金：回撤一定比 0050 淺
    keys = {it["key"]: it for it in W.ITEMS}
    assert keys["W13"]["since"] == "2026-12-03" and keys["W13"]["hz"] == ("mid", "long")
    v = R.model_variant("mid")
    Wt, _ = R.schedule("ADV", 100, "mid", v)
    w13 = W.variant(R, "W13", "mid", "ADV", 100, v, Wt, R.spec("mid", v))
    view = R.view("ADV", 100)
    k = R.first_oos + 10
    share = w13[1].no_new[k, view.members[k]].mean()
    assert w13[0] is Wt and 0.2 < share < 0.4
    assert BF.quality_mask(SimpleNamespace(B=SimpleNamespace(factors=["x"])), "ADV", 100) is None


def test_plateau_verdicts():
    cfg = {"horizons": {"mid": {"model": {"k": 5, "hyp_blend": 0.5, "growth_blend": 0.3}, "hysteresis": 2.5, "top_k": 8}},
           "research": {"top_k": 8}}
    champ = T.base_params(cfg, "mid")
    res = {"protocol": {"last_date": "2026-12-02"}, "horizons": {"mid": {}}}

    def rows(deltas):
        out = []
        for ph in range(5):
            out.append({"phase": ph, "h": "mid", "key": T.key(champ), "params": champ, "dev_excess": 0.10, "dev_mdd": -0.30, "hold_cagr": 0.2})
            for c, d in zip(T.challengers(champ), deltas):
                out.append({"phase": ph, "h": "mid", "key": T.key(c), "params": c, "dev_excess": 0.10 + d, "dev_mdd": -0.31, "hold_cagr": 0.19})
        return out
    n = len(T.challengers(champ))
    flat = PL.summary(rows([-0.01] * (n - 1) + [0.02]), res, cfg)["h"]["mid"]
    assert flat["verdict"] == "高原（穩健）" and flat["rank"] == 2 and flat["of"] == n + 1 and len(flat["better"]) == 1
    assert flat["better"][0]["label"] in T.LABEL.values()
    peak = PL.summary(rows([-0.08] * n), res, cfg)["h"]["mid"]
    assert peak["verdict"] == "尖峰（小心）" and peak["rank"] == 1
    assert PL.summary([], res, cfg)["h"] == {}


# ---------------------------------------------------------------------------------------------- 美股夜盤
def _payload():
    """台北 12/08（週二）：美東 12/07 正規時段收 100，夜盤（台北 10:00 起）漲到 13:30 的 102、17:00 前 103。"""
    et = "America/New_York"
    reg = pd.date_range("2026-12-07 09:30", "2026-12-07 15:55", freq="5min", tz=et)
    ovn = pd.date_range("2026-12-07 21:00", "2026-12-08 03:55", freq="5min", tz=et)
    t = list(reg) + list(ovn)
    tpe = [x.tz_convert(TZ).tz_localize(None) for x in ovn]
    c = [100.0] * len(reg) + [102.0 if x <= pd.Timestamp("2026-12-08 13:30") else 103.0 for x in tpe]
    ts = [int(x.timestamp()) for x in t]
    s0, e0 = int(pd.Timestamp("2026-12-07 09:30", tz=et).timestamp()), int(pd.Timestamp("2026-12-07 16:00", tz=et).timestamp())
    return {"chart": {"result": [{"meta": {"symbol": "NVDA", "previousClose": 99.0, "tradingPeriods": {"regular": [[{"start": s0, "end": e0}]]}},
                                  "timestamp": ts, "indicators": {"quote": [{"close": c, "volume": [1000] * len(c)}]}}]}}


def test_overnight_session_stats_and_log():
    a, b = OV.session("2026-12-08")
    assert (a, b) == (pd.Timestamp("2026-12-08 10:00"), pd.Timestamp("2026-12-08 17:00"))      # 冬令
    assert OV.session("2027-06-08")[0] == pd.Timestamp("2027-06-08 09:00")                      # 夏令
    assert OV.active(pd.Timestamp("2026-12-08 11:00", tz=TZ)) and not OV.active(pd.Timestamp("2026-12-08 09:30", tz=TZ))
    assert not OV.active(pd.Timestamp("2026-12-05 11:00", tz=TZ)) and not OV.active(pd.Timestamp("2026-12-04 11:00", tz=TZ))
    d = OV.parse_ext(_payload())
    s = OV.stats(d, "2026-12-08")
    assert s["base"] == 100.0 and abs(s["ret_1330"] - 0.02) < 1e-9 and abs(s["ret"] - 0.03) < 1e-9 and s["n"] == 84
    s2 = OV.stats(d, "2026-12-08", now=pd.Timestamp("2026-12-08 12:00"))
    assert abs(s2["ret"] - 0.02) < 1e-9 and s2["n"] < s["n"]
    assert OV.stats(None, "2026-12-08")["n"] == 0
    assert abs(OV.adr_premium(300, 32, 1800) - (300 * 32 / 5 / 1800 - 1)) < 1e-12 and np.isnan(OV.adr_premium(300, 32, 0))
    Bs = SimpleNamespace(days=pd.DatetimeIndex(["2026-12-07", "2026-12-08"]))
    lg = OV.update_log([], Bs, fetch=lambda sym: d)
    assert lg[-1]["date"] == "2026-12-08" and abs(lg[-1]["NVDA"]["ret_1330"] - 0.02) < 1e-9
    lg2 = OV.update_log(lg, Bs, fetch=lambda sym: None)                                          # v3.49.8 同一天重跑抓不到 → 保留已存的，不用空值蓋掉
    assert len(lg2) == 1 and lg2[0]["NVDA"] == lg[-1]["NVDA"]
    assert OV.update_log(["x"], SimpleNamespace(days=pd.DatetimeIndex(["2026-12-04"])), fetch=lambda s: d) == ["x"]   # 夜盤開始前不記
    assert list(OV.log_frame(lg).columns) == ["date"] + [s for s, _ in OV.SYMS]


def test_app_overnight_html():
    g = {"ui": ui, "pd": pd, "np": np, "OVN": OV, "_slot": lambda fast: "x", "overnight_rows": lambda slot: []}
    _exec(["overnight_html"], g)
    pre = g["overnight_html"]([], now=pd.Timestamp("2026-12-03 11:00"))
    assert "12/07（一）台北 10:00 起" in pre and g["overnight_html"]([], now=pd.Timestamp("2026-12-03 11:00"), compact=True) == ""
    rows = [{"sym": "NVDA", "name": "輝達", "n": 30, "price": 181.5, "ret": 0.021, "ret_1330": 0.018, "time": "2026-12-08 13:25"},
            {"sym": "TSM", "name": "台積電 ADR", "n": 20, "price": 300.0, "ret": -0.01, "ret_1330": -0.012, "time": "2026-12-08 13:20"},
            {"sym": "MU", "name": "美光", "n": 0, "price": np.nan, "ret": np.nan, "ret_1330": np.nan, "time": None}]
    h = g["overnight_html"](rows, now=pd.Timestamp("2026-12-08 11:00"), fx=32.0, tw=1800.0)
    for s in ("美股夜盤", "輝達", "+2.10%", "13:25", "台積電 ADR 夜盤換算溢價", "+6.7%", "限價單", "docs/v3.26_protocol.md"):
        assert s in h, s
    assert "美光" not in h
    c = g["overnight_html"](rows, now=pd.Timestamp("2026-12-08 11:00"), compact=True)
    assert "輝達" in c and "美光" not in c
    assert "沒有夜盤成交資料" in g["overnight_html"](rows[2:], now=pd.Timestamp("2026-12-08 11:00"))


def test_app_wiring_v326():
    for s in ("def header_html(", "@st.fragment(run_every=15 if live else None)", "freshness.margin_note(", "late_margin",          # v3.29：15 秒
              "def extras_note", "def overnight_section", "overnight_section()", "OVN.active()", "def buffett_html", "def plateau_html",
              "巴菲特式選股與最佳參數（v3.26）", 'us_slot(ph in ("pre", "regular", "post") or OVN.active())'):
        assert s in APP, s
    assert "21:40" not in APP


def test_app_extras_note_and_buffett_html():
    g = {"ui": ui, "pd": pd, "np": np, "HZ": {"mid": "中線", "long": "長線"}, "NAMES": ["台積電"], "TIDX": {"2330": 0}}
    _exec(["_pp", "_beat_verdict", "beat_rows", "extras_note", "buffett_html", "plateau_html"], g)
    g["RES"] = {"protocol": {"last_date": "2026-12-02"}, "timing": {"core_done": "2026-12-02 21:58:03"},
                "extras": {"date": "2026-12-01", "fresh": False}}
    assert "21:58 算完" in g["extras_note"]() and "後補中" in g["extras_note"]() and "12-01" in g["extras_note"]()
    g["RES"]["extras"] = {"date": "2026-12-02", "fresh": True}
    assert "今天（2026-12-02）" in g["extras_note"]()
    g["RES"] = {}
    assert g["extras_note"]() == "" and "下一次每日研究" in g["buffett_html"]() and "下一次每日研究" in g["plateau_html"]()
    seg = {"cagr": 0.20, "b_cagr": 0.18, "mdd": -0.30, "b_mdd": -0.34}
    row = {"key": "BF1", "name": "好公司合理價", "full": seg, "dev": seg, "recent": seg, "fwd": {}, "years": [(2021, 0.3, 0.2)], "p_boot": 0.93,
           "q": 0.05, "gates": {"g1": False, "g2": True}, "pass": False}
    g["RES"] = {"buffett": {"rows": [row], "refs": [{**row, "key": "BF4", "name": "90/10"}], "start": "2019-07-01", "asof": "2026-12-02",
                            "current": {"fear": {"on": False, "dd": 0.08}, "BF1": ["2330"]},
                            "watch": [{"key": "W13", "name": "品質過濾", "h": "mid", "days": 0, "status_zh": "等待新資料"}]},
                "plateau": {"h": {"mid": {"champion": {"k": 5, "hyp_blend": 0.5, "growth_blend": 0.3, "hysteresis": 2.5, "top_k": 8},
                                          "dev_excess": 0.12, "rank": 2, "of": 11, "median": -0.01, "worst": -0.04, "hold_rank": 3,
                                          "verdict": "高原（穩健）", "better": [{"label": "持股檔數", "from": 8, "to": 10, "d_excess": 0.01}]}}}}
    h = g["buffett_html"]()
    for s in ("BF1", "好公司合理價", "90/10", "不是恐懼區", "2330 台積電", "W13", "巴菲特（1930–2026"):
        assert s in h, s
    p = g["plateau_html"]()
    assert "高原（穩健）" in p and "持股檔數 8→10（+1.0）" in p and "2／11" in p


# ---------------------------------------------------------------------------------------------- 關稅、文件
def test_tariff_scenario_v326():
    sc = I.SCEN_BY_ID["tariff_301"]
    imp = {g: d for g, d, *_ in sc["impacts"]}
    assert imp["drv"] == -2 and imp["server"] == imp["pc"] == imp["network"] == -1 and imp["chassis"] == imp["bmc"] == 0
    txt = " ".join(sc["facts"])
    for s in ("15%", "最惠國", "電視", "耳機", "配額內 0%", "2027-01-05", "2027-01-25"):
        assert s in txt, s
    assert len(sc["sources"]) >= 4 and "尚未定案" in (sc["note"] + txt)


def test_docs_and_review_v326():
    doc = (ROOT / "docs" / "v3.26_protocol.md").read_text(encoding="utf-8")
    for s in ("看任何結果之前", "主模型本版不改", "BF1", "BF2", "BF3", "W13", "高原", "尖峰", "120 個交易日", "不進模型", "g6 換股日平移本版不做"):
        assert s in doc, s
    notes = (ROOT / "docs" / "v3.26_notes.md").read_text(encoding="utf-8")
    for s in ("名單先發布", "21:13", "22:17", "巴菲特", "夜盤", "參數高原"):
        assert s in notes, s
    assert rv.V326_BUFFETT_NOTE and len(rv.V326_TIMING) >= 4
    row = [x for x in rv.IDEAS if x[0] == "v3.26"][0]
    assert row[2] == "使用者提問" and not row[5].startswith("✅")
    assert '__version__ = "3.' in (ROOT / "kosto" / "__init__.py").read_text(encoding="utf-8")
