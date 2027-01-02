"""3.54.0 桌面冒煙測試（Streamlit AppTest，合成研究結果 artifacts/；行情來源指到本機）：
「重新競爭」六個分頁都有內容、寫明是合成資料、結論只說維持或可以開始封存；名單每一檔的成本與晃動，首頁、選股、個股說的是同一個數字，也等於帳本公式；
22 頁全部打得開，沒有「推薦」「必買」；沒有新結果（舊研究檔）時，新頁說明原因而不是出錯。
    python verification/apptest_3540.py            # 需要先有 artifacts/（python cli.py demo --stocks 300 --seed 7）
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
        p = ROOT / f"_at_{url}3540.py"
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
    try:
        t0 = time.time()
        res, B = pickle.loads(raw)["res"], Bundle.load(ROOT / "artifacts" / "bundle.npz")
        rc = res["rc20"]
        # 新頁：六個分頁、誠實的標示
        at, x = page("arena")
        assert [t.label for t in at.tabs][:6] == ["中線 20 日", "短線 5 日", "長線 60 日", "三個期間合起來", "每天封存與預警", "資料缺口"]
        assert "這是示範資料算出來的，只證明流程能跑，不是績效" in x and "不是績效" in x
        for lab, h in (("中線 20 日", "mid"), ("短線 5 日", "short"), ("長線 60 日", "long")):
            b, z = tab(at, lab), rc["h"][h]
            assert "class='ar-" in b and "沒過的原因" in b and "維持原模型" in b and "B0R" not in re.sub(r"<[^>]+>", "", b), lab
            assert z["blocked_designs"]["all"] == {"mid": 81, "short": 81, "long": 27}[h] and z["tried"] > 40
            assert f"{len(z['rows']) - 1}" and all(r["id"] == "B0R" or r["name"] in b for r in z["rows"]), lab                # 每一個參賽者（含沒過的）都列得到
        b = tab(at, "每天封存與預警")
        assert b.count("權重寫死") == 13 and b.count("規則寫死") == 6 and "失效預警" in b and "重新最佳化的提案" in b
        b = tab(at, "資料缺口")
        assert all(q["what"] in b and q["collect"][:12] in b for q in rc["blocked"])
        assert "內部互抵" in tab(at, "三個期間合起來")
        out["重新競爭"] = {"試過": sum(z["tried"] for z in rc["h"].values()), "擋下": sum(z["blocked_designs"]["blocked"] for z in rc["h"].values())}
        # 成本與晃動：三個地方同一個數字，也等於公式
        rk = lambda s: {t: re.sub(r"<[^>]+>", "", m) for t, m in re.findall(r"<details class='lx-r'>.*?<span>([0-9A-Z]+)　(?:(?!<details class='lx-r'>).)*?<p class=rk>(.*?)</p>", s, re.S)}                       # noqa: E731
        _, x = page("home")
        h1 = rk(x)
        _, x = page("picks")
        h2 = rk(x)
        from kosto.config import load_config
        cap = float(load_config()["research"]["capital"])
        assert len(h1) >= 3 and all(h1[t] == h2[t] for t in h1 if t in h2)
        for t, s in h1.items():
            v = PT.of(B, B.tickers.index(t), 20, cap)
            assert f"{100 * v['cost']['pct']:.2f}%" in s and f"{100 * abs(min(v['swing']['bad'], 0)):.0f}%" in s, (t, s, v)
        t = next(iter(h1))
        _, x = page("stock", query={"s": t})
        assert h1[t].split("%")[0].split()[-1] + "%" in re.sub(r"<[^>]+>", " ", x) and "要付多少、可能怎麼晃" in x
        out["成本列"] = {"檔數": len(h1), "例": h1[t]}
        for q in PAGES:
            page(q)
        # 舊研究檔（3.53.0 以前產生的）沒有這一塊：說明，不出錯
        d = pickle.loads(raw)
        d["res"].pop("rc20")
        pkl.write_bytes(pickle.dumps(d))
        import streamlit as st
        st.cache_data.clear()
        st.cache_resource.clear()
        at, x = page("arena")
        assert any("還沒有結果" in str(i.value) for i in at.info) and "扣成本後，誰比現行模型好" not in x                     # 不拿空表充數
        assert "用你 12 月 24 日匯出的真實因子表推估" in x and "只能當方向" in x and "還缺哪些資料" in x                          # 真實推估現在就看得到
        out["舊結果"] = "說明原因"
        return {"ok": True, "seconds": round(time.time() - t0), "頁數": len(PAGES) + 4, **out}
    finally:
        pkl.write_bytes(raw)
        FR.expected_data_day, QT.market_phase = k0, k1
        for p in made:
            p.unlink(missing_ok=True)


if __name__ == "__main__":
    print(main())
    print("PASS apptest_3540")
