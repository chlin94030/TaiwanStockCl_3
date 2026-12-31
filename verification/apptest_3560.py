"""3.56.0 桌面冒煙測試（Streamlit AppTest，合成研究結果 artifacts/；行情來源指到本機）：
首頁與今日選股的名單一檔一列、總分滿分 100 而且等於「50＋模型分數 × 100」、名次照舊；分數與風險圖、共同點都在；個股頁同一個分數；
當天收盤後到隔天 00:30 是「資料整理中」：名單看得到、任何價位都收起來；過了 00:30 才寫「今日排名暫停」；24 頁兩種狀態都打得開。
    python verification/apptest_3560.py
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
    import streamlit
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    made = []

    def page(url, more=(), query=None):
        p = ROOT / f"_at_{url}3560.py"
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

    out = {}
    from kosto import freshness as FR
    from kosto import pricetag as PT  # noqa: F401
    from kosto import quotes as QT
    from kosto.bundle import Bundle
    k0, k1, k2 = FR.expected_data_day, QT.market_phase, FR.stage
    FR.expected_data_day, QT.market_phase = (lambda *a, **k: pd.Timestamp("2026-10-23")), (lambda now=None: "盤後")
    pkl = ROOT / "artifacts" / "results.pkl"
    clean = lambda q: re.sub(r"<[^>]+>", "", q)                                                                         # noqa: E731
    try:
        t0 = time.time()
        res, B = pickle.loads(pkl.read_bytes())["res"], Bundle.load(ROOT / "artifacts" / "bundle.npz")
        lt = res["horizons"]["mid"]["latest"]
        want = [50 + 100 * p["score"] for p in lt["picks"]]
        same = lambda r: len(r) == len(want) and all(abs(b - w) <= 1 for (_, b), w in zip(r, want))                        # noqa: E731  畫面由逐因子底帳重算，四捨五入最多差 1
        zone = re.compile(r"(?:參考買進區|追價上限|警戒價)</dt><dd>\s*[\d,.]+")

        def rows(x):
            return [(clean(a), int(b)) for a, b in re.findall(r"<details class='lx-r'><summary><span class='no'>(.*?)</span>.*?aria-label='總分 (\d+)，滿分 100'", x, flags=re.S)]
        # ① 平常：名單、分數、兩張圖
        FR.stage = lambda *a, **k: "fresh"
        for u in ("home", "picks"):
            _, x = page(u)
            r = rows(x)
            assert [int(a) for a, _ in r] == list(range(1, len(want) + 1)) and same(r) and [b for _, b in r] == sorted((b for _, b in r), reverse=True), (u, r, want)
            top = r[0][1]
            assert "滿分 100" in x and "lx-pl" in x and "這幾檔像不像" in x and "50 分＝同池平均" in clean(x) and "今日排名暫停" not in clean(x)
            assert "換名單" in x and "因模型可新增" in x and re.search(r"\d+/\d+ 的資料", clean(x))
        assert "lx-pf" in x and "看不出差別" in clean(x)
        t = lt["picks"][0]["ticker"]
        _, s1 = page("stock", query={"s": t})
        assert f"aria-label='總分 {top}，滿分 100'" in s1 and f"＝ {top} 分" in clean(s1)
        assert zone.search(page("picks")[1])                                                                             # 平常有價位參考
        out["總分"] = [b for _, b in r]
        # ② 當天收盤後：整理中。名單照常，價位一律收起來
        FR.stage = lambda *a, **k: "wait"
        streamlit.cache_data.clear()
        for u in ("home", "picks"):
            _, x = page(u)
            assert same(rows(x)) and "的資料整理中" in clean(x) and "今日排名暫停" not in clean(x), u
            assert not zone.search(x), (u, zone.search(x)[0])
        _, s1 = page("stock", query={"s": t})
        assert not zone.search(s1) and "資料整理中" in clean(s1)
        for u in PAGES:
            page(u)
        # ③ 過了 00:30 還沒有：照舊暫停
        FR.stage = k2
        FR.expected_data_day = lambda *a, **k: pd.Timestamp("2026-10-27")
        streamlit.cache_data.clear()
        _, x = page("home")
        assert "今日排名暫停" in clean(x) and "研究資料只到 10/23" in clean(x) and not zone.search(x)
        out["頁數"], out["秒"] = len(PAGES) + 3, round(time.time() - t0)
        return out
    finally:
        FR.expected_data_day, QT.market_phase, FR.stage = k0, k1, k2
        for p in made:
            p.unlink(missing_ok=True)


if __name__ == "__main__":
    print(main())
    print("PASS apptest_3560")
