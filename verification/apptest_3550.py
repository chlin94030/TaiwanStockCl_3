"""3.55.0 桌面冒煙測試（Streamlit AppTest，合成研究結果 artifacts/；行情來源指到本機）：
「歷史驗效」四個分頁都有內容，真實數字和 docs/v3550/real 的 CSV 一致，合成的盲走一定標成不是績效；「自動驗效」四個分頁、沒有狀態檔時說明怎麼開始；
首頁四格有自動驗效與真實刻度；24 頁都打得開，沒有「推薦」「必買」。
    python verification/apptest_3550.py            # 需要先有 artifacts/（示範流程＋rc21-replay）
"""
from __future__ import annotations

import os
import pickle
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
from apptest_348 import text_of  # noqa: E402

PAGES = ("daily", "sync", "flash", "live", "insight", "market", "world", "chain", "score", "screens", "rebound", "us", "etf", "alloc", "health", "lab", "guide", "validate")
BAN = re.compile("推薦|必買|保證獲利|穩賺")


def main() -> dict:
    for k in ("KOSTO_YAHOO", "KOSTO_MONITOR", "KOSTO_CONTEXT"):
        os.environ.pop(k, None)
    for k in ("KOSTO_MIS_HOST", "KOSTO_YAHOO_HOST", "KOSTO_TAIFEX_HOST", "KOSTO_TWSE_HOST"):
        os.environ[k] = "http://127.0.0.1:9/"
    from streamlit.testing.v1 import AppTest
    from streamlit.testing.v1 import element_tree as ET

    def indices(self):
        v = self.value
        v = [] if v is None else (list(v) if isinstance(v, (list, tuple)) else [v])
        names = [o.content for o in self.options]
        return [names.index(getattr(f, "content", str(f))) for f in map(self.format_func, v)]
    ET.ButtonGroup.indices = property(indices)
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    import pandas as pd
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    made = []

    def page(url, more=(), query=None):
        p = ROOT / f"_at_{url}3550.py"
        s = src if url == "home" else src.replace('url_path="home", default=True', 'url_path="home"').replace(f'url_path="{url}")', f'url_path="{url}", default=True)')
        assert url == "home" or s != src, url
        s = s.replace('CUR_PAGE = getattr(_nav, "url_path", "") or "home"', f'CUR_PAGE = "{url}"')
        for a, b in more:
            assert a in s, a
            s = s.replace(a, b, 1)
        p.write_text(s, encoding="utf-8")
        made.append(p)
        at = AppTest.from_file(str(p), default_timeout=1200)
        for k, v in (query or {}).items():
            at.query_params[k] = v
        at.run()
        t = text_of(at)
        assert not at.exception, [e.message[:400] for e in at.exception]
        assert "暫時無法顯示" not in t, "區塊出錯：" + t[max(0, t.find("暫時無法顯示") - 300): t.find("暫時無法顯示") + 300]
        w = re.sub(r"<[^>]+>", "\n", re.sub(r"<style.*?</style>", "", t, flags=re.S))
        assert not BAN.search(w), (url, re.findall(r".{0,24}(?:推薦|必買|保證獲利|穩賺).{0,24}", w)[:3])
        return at, t

    tab = lambda at, lab: "".join(str(m.value) for t in at.tabs if t.label == lab for m in t.markdown)                       # noqa: E731
    out = {}
    from kosto import freshness as FR
    from kosto import pricetag as PT
    from kosto import quotes as QT
    from kosto.bundle import Bundle
    k0, k1 = FR.expected_data_day, QT.market_phase
    FR.expected_data_day, QT.market_phase = (lambda *a, **k: pd.Timestamp("2026-10-23")), (lambda now=None: "盤前")
    pkl = ROOT / "artifacts" / "results.pkl"
    raw = pkl.read_bytes()
    import json
    art = ROOT / "artifacts"
    js = {n: (art / n).read_bytes() if (art / n).is_file() else None for n in ("rc21.json", "autopilot.json", "forward.json", "intraday.json")}
    try:
        t0 = time.time()
        res, B = pickle.loads(raw)["res"], Bundle.load(ROOT / "artifacts" / "bundle.npz")
        rc = res["rc20"]
        real = json.loads((ROOT / "kosto" / "data" / "real_history.json").read_text(encoding="utf-8"))
        csv = pd.read_csv(ROOT / "docs" / "v3550" / "real" / "各模型費後績效比較.csv", encoding="utf-8-sig")
        clean = lambda q: re.sub(r"<[^>]+>", "", q)                                                                         # noqa: E731
        # 歷史驗效：真實報告
        src_rc = art / "evidence" / "rc21" / "rc21.json"
        if js["rc21.json"] is None and src_rc.is_file():
            (art / "rc21.json").write_bytes(src_rc.read_bytes())
        at, x = page("history")
        assert [t.label for t in at.tabs if t.label not in ("中線 20 日", "短線 5 日", "長線 60 日")][:5] == ["真實歷史重跑", "真的跑過的六年", "逐日盲走", "2013 年起", "怎麼驗、還缺什麼"]
        a = tab(at, "真的跑過的六年")
        assert "pv-tk" in a and "pv-six" in a and "pv-fan" in a and "不能當成以後也會這樣" in x
        r = csv[(csv["版本"] == "v1.9") & (csv["期間"] == "mid")].iloc[0]
        assert abs(real["h"]["mid"]["versions"]["v1.9"]["account"]["cagr"] - r["年化"]) < 1e-5 and f"{r['年化']:.0%}" in clean(a)
        b0 = next(q for q in real["b0"]["rows"] if "短線" in q["name"])
        assert f"+{100 * b0['3y_ret']:.0f}%" in clean(a) and f"0050 +{100 * b0['3y_b']:.0f}%" in clean(a)                     # 近三年輸 0050 要看得到
        b = tab(at, "逐日盲走")
        w = json.loads((art / "rc21.json").read_text(encoding="utf-8"))
        assert w["synthetic"] and "這是示範資料算出來的，只證明流程能跑，不是績效" in b and "八道關卡" in b
        assert all(m["name"] in b for m in w["h"]["mid"]["models"].values()) and not any(m["verdict"]["ok"] for z in w["h"].values() for m in z["models"].values())
        assert w["coverage"]["with_list"] == w["coverage"]["trading_days"] and f"{w['coverage']['with_list']:,}／{w['coverage']['trading_days']:,} 個交易日都有名單" in b
        assert "三年訓練、三年比較、一年驗收" in tab(at, "2013 年起") and "一格不差" in tab(at, "怎麼驗、還缺什麼")
        out["歷史驗效"] = {"真實名單": int(csv["名單數"].sum()), "盲走決策日": w["signal_days"], "模型": len(w["h"]["mid"]["models"])}
        # 自動驗效：有狀態與沒有狀態
        for n in ("autopilot.json", "forward.json", "intraday.json"):
            (art / n).unlink(missing_ok=True)
        at, x = page("autopilot")
        assert "還沒開始" in clean(x) and "autopilot.yml" in x and "pv-dl" in x
        import subprocess
        import tempfile
        fl = res.get("fastlane") or {}
        from kosto.rc20_daily import expected as fast_all
        assert fl.get("ok") and fl["have"] == fl["expected"] == len(fast_all()), fl                                                       # 每日快線：登錄的每一組都不少（v3.57.0 起 40 組）
        stf = Path(tempfile.mkdtemp()) / "status.json"
        stf.write_text(json.dumps({"research": {"data_date": "2026-10-23"}, "seal": {"official": "2026-10-23"}, "fast": {**fl, "date": "2026-10-23"}}), encoding="utf-8")
        env = {**os.environ, "PYTHONPATH": str(ROOT), "KOSTO_ALLOW_MIXED": "1", "KOSTO_STATUS": str(stf)}
        for c in (["settle"], ["watch"], ["review"]):
            q = subprocess.run([sys.executable, "autopilot.py", *c], cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
            assert q.returncode == 0, (c, q.stdout[-600:], q.stderr[-600:])
        import streamlit
        streamlit.cache_data.clear()
        at, x = page("autopilot")
        assert [t.label for t in at.tabs][:4] == ["現在", "前瞻成績", "漂移與審查", "紀錄與回復"]
        a, c, d = tab(at, "現在"), tab(at, "漂移與審查"), tab(at, "紀錄與回復")
        assert all(q in a for q in ("每日行情", "正式封存", "登錄線名單", "每日結算", "歷史盲走重播")) and "會自動補跑" in a
        assert "模型漂移" in c and "升降級審查" in c and "要你同意才會換" in c and "最後一份好的結果" in d and "每日結算" in d
        out["自動驗效"] = {"檢查": a.count("<i></i><b>"), "審查列": c.count("繼續觀察")}
        # 首頁四格
        _, x = page("home")
        assert "自動驗效" in x and "過去一年，每天照著買" in x and "歷史模型 v1.9" in x and "kd-nx" in x and "pv-tk mini" in x
        for u in (*PAGES, "arena", "picks", "stock"):
            page(u)
        out["頁數"] = len(PAGES) + 6
        out["秒"] = round(time.time() - t0)
        return out
    finally:
        pkl.write_bytes(raw)
        for n, v in js.items():
            (art / n).unlink(missing_ok=True) if v is None else (art / n).write_bytes(v)
        FR.expected_data_day, QT.market_phase = k0, k1
        for p in made:
            p.unlink(missing_ok=True)


if __name__ == "__main__":
    print(main())
    print("PASS apptest_3550")
