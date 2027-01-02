"""3.58.0 桌面冒煙測試（Streamlit AppTest，合成研究結果 artifacts/；行情來源指到本機）：
首頁第一張卡先講狀態；名單先列三檔；三份名單合成一個帳戶；產業鏈三個固定位置與四格；線型漏斗；
歷史驗效第一頁是真實歷史重跑；過期時改口；24 頁都打得開。
    python verification/apptest_3580.py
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

PAGES = ("daily", "sync", "flash", "live", "insight", "market", "world", "us", "etf", "alloc", "validate", "history", "arena", "autopilot", "health", "lab", "guide")
BAN = re.compile("推薦|必買|保證獲利|穩賺")


def main() -> dict:
    for k in ("KOSTO_YAHOO", "KOSTO_MONITOR", "KOSTO_CONTEXT"):
        os.environ.pop(k, None)
    os.environ["KOSTO_US_NOBUILD"] = "1"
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
    made, seen = [], []

    def page(url, query=None):
        p = ROOT / f"_at_{url}3580.py"
        s = src if url == "home" else src.replace('url_path="home", default=True', 'url_path="home"').replace(f'url_path="{url}")', f'url_path="{url}", default=True)')
        assert url == "home" or s != src, url
        s = s.replace('CUR_PAGE = getattr(_nav, "url_path", "") or "home"', f'CUR_PAGE = "{url}"')
        p.write_text(s, encoding="utf-8")
        made.append(p)
        at = AppTest.from_file(str(p), default_timeout=1200)
        for k, v in (query or {}).items():
            at.query_params[k] = v
        at.run()
        t = text_of(at)
        assert not at.exception, [e.message[:400] for e in at.exception]
        assert "暫時無法顯示" not in t, (url, query, "區塊出錯：" + t[max(0, t.find("暫時無法顯示") - 300): t.find("暫時無法顯示") + 300])
        w = re.sub(r"<[^>]+>", "\n", re.sub(r"<style.*?</style>", "", t, flags=re.S))
        assert not BAN.search(w), (url, re.findall(r".{0,24}(?:推薦|必買|保證獲利|穩賺).{0,24}", w)[:3])
        seen.append(url)
        return at, t

    from kosto import freshness as FR
    from kosto import quotes as QT
    from kosto import supply as S
    from kosto.bundle import Bundle
    k0, k1, k2 = FR.expected_data_day, QT.market_phase, FR.stage
    FR.expected_data_day, QT.market_phase, FR.stage = (lambda *a, **k: pd.Timestamp("2026-10-23")), (lambda now=None: "盤後"), (lambda *a, **k: "fresh")
    clean = lambda q: re.sub(r"<[^>]+>", "", q)                                                                         # noqa: E731
    out: dict = {}
    try:
        t0 = time.time()
        res, B = pickle.loads((ROOT / "artifacts" / "results.pkl").read_bytes())["res"], Bundle.load(ROOT / "artifacts" / "bundle.npz")
        n = len(res["horizons"]["mid"]["latest"]["picks"])
        # ① 首頁：第一張卡先講狀態，三個實數；名單先列三檔，其他收起來；次要的兩張圖收成一行
        at, x = page("home")
        w = clean(x)
        assert "今天只觀察" in w and "因模型可新增 0%" in w and "真的驗過" in w and "三份合計最集中" in w and "卡在哪一關" in w
        assert x.index("今天只觀察") < x.index("id='kq-list'") and f"其他 {n - 3} 檔" in w and "分數是同池排序，不是勝率" in w
        assert x.index("這幾檔像不像") < x.index("class='lx-fd'") and x.count("<summary><b>") >= 2 and "三份名單合成一個帳戶" in w and "等於幾檔" in w
        assert "看研究名單" in w and "換名單與資料" in w
        # ② 名單頁同一套；標題不再用最高分的股票
        _, x = page("picks")
        assert "研究名單" in clean(x) and f"其他 {n - 3} 檔" in clean(x) and not re.search(r"\d 分最高", clean(x))
        # ③ 產業鏈：三個固定位置、追熱門的歷史緊接著、照規則進退場；四格
        _, x = page("chain")
        assert "class='hv-s3'" in x and all(q in x for q in ("升溫最快", "廣度最強", "熱門但轉弱")) and x.index("class='hv-s3'") < x.index("class='hv-t'") < x.index("class='hv-bp'")
        inb = [t for t in map(str, B.tickers) if S.groups_of(t)]
        if inb:
            _, x = page("chain", {"s": inb[0]})
            assert "class='pl-4'" in x and all(q in x for q in ("位置", "重要性", "獨特性", "連動", "資料可信度")) and "人工整理" in x
        # ④ 線型：漏斗
        _, x = page("screens")
        assert "class='sv-fn'" in x and "全部上市櫃" in x and "也在今天名單" in x
        # ⑤ 歷史驗效：真實歷史重跑，三個期間、逐年、六題；逐日盲走先看交付前跑好的那一份
        at, x = page("history")
        w = clean(x)
        assert [t.label for t in at.tabs][0] == "真實歷史重跑" and "沒有一條可以取代現行模型" in w and "1／25" in w and x.count("class='rv-c'") == 9 and x.count("class='q'") == 7
        assert "不是實績" in w and "真實行情" in w
        # ⑥ 自動驗效：還沒有台帳時寫清楚
        _, x = page("autopilot")
        assert "該做的事有沒有準時" in x
        # ⑦ 過期：第一張卡改口，不給名單按鈕
        FR.expected_data_day, FR.stage = (lambda *a, **k: pd.Timestamp("2026-10-27")), k2
        streamlit.cache_data.clear()
        _, x = page("home")
        assert "今日排名暫停：研究資料只到" in clean(x) and "今天只觀察" not in clean(x)
        FR.expected_data_day, FR.stage = (lambda *a, **k: pd.Timestamp("2026-10-23")), (lambda *a, **k: "fresh")
        streamlit.cache_data.clear()
        for u in PAGES:
            if u not in seen:
                page(u)
        out["頁次"], out["秒"] = len(seen), round(time.time() - t0)
        return out
    finally:
        FR.expected_data_day, QT.market_phase, FR.stage = k0, k1, k2
        for p in made:
            p.unlink(missing_ok=True)


if __name__ == "__main__":
    print(main())
    print("PASS apptest_3580")
