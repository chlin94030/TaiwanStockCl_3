"""3.57.0 桌面冒煙測試（Streamlit AppTest，合成研究結果 artifacts/；行情來源指到本機）：
名單每一列都有寫數字的 60 日走勢；三份名單放在一起；分數有白話說明；「資料怎麼說」照因子表回答；
線型頁每一種策略一張圖、?k= 直接到那一種；綜合評分的卡片有價位階梯，過期就收起來；跌深反彈逐項比較；
產業鏈七個分頁，?s= 定位、?g= 全景圖、?f= 與 ?tab=cyber 特別分析；開盤報先給八個重點再給簡報；
24 頁都打得開。每一頁的字數另外用瀏覽器量（verification/text_budget.py）。
    python verification/apptest_3570.py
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

CHAP = """
import streamlit as st
from kosto import keys as KY, ui
KY.install()
with KY.chapters("t"):
    st.markdown(ui.section("第一段") + "<div>甲</div>", unsafe_allow_html=True)
    st.markdown(ui.section("第二段", "副標") + "<div>乙</div>" + ui.section("第三段*") + "<div>丙</div><details><summary>x</summary>" + ui.section("包在裡面") + "</details>", unsafe_allow_html=True)
    with st.container():
        st.markdown(ui.section("別的區塊裡") + "<div>丁</div>", unsafe_allow_html=True)
    a, b = st.columns(2)
    a.markdown(ui.section("欄位裡") + "<div>戊</div>", unsafe_allow_html=True)
st.markdown("<div>外面</div>", unsafe_allow_html=True)
"""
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
        p = ROOT / f"_at_{url}3570.py"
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
    from kosto import screens as SC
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
        # ⓪ 分段收起：第一段攤開，後面收成題目；內容一個字都不少，別的區塊裡的標題不動
        p0 = ROOT / "_at_chap3570.py"
        p0.write_text(CHAP, encoding="utf-8")
        made.append(p0)
        a0 = AppTest.from_file(str(p0)).run()
        t0_ = " ".join(m.value for m in a0.markdown)
        assert not a0.exception and [e.label for e in a0.expander] == ["第二段", "第三段\\*"], [e.label for e in a0.expander]
        assert all(q in t0_ for q in ("第一段", "甲", "第二段", "副標", "乙", "丙", "包在裡面", "別的區塊裡", "丁", "欄位裡", "戊", "外面")) and "想看更多" in t0_
        t0_ = " ".join(m.value for m in a0.expander[1].markdown)
        assert "丙" in t0_ and "丁" in t0_ and "外面" not in t0_
        # ① 名單：走勢旁邊有漲跌與高低；三份名單放在一起；分數是什麼
        _, x = page("home")
        tr = re.findall(r"<div class='rd-t'>.*?<b class='\w*'>([+−]?[\d.]+%)</b><small>([\d.]+～[\d.]+)</small>", x, flags=re.S)
        assert len(tr) >= n, (len(tr), n)
        assert "短、中、長線放在一起看" in x and "這個分數代表什麼" in x and "不是勝率" in x and "同池平均" in clean(x)
        assert "rd-ch" in page("home")[1] and re.search(r"離 100 分差|差 \d", clean(x))
        at, x = page("picks")
        lb = [t.label for t in at.tabs]
        assert lb[:4] == ["名單與理由", "並排比較", "整合候選", "價位參考"] and "資料怎麼說" in lb, lb
        assert x.count("<p class='q'>") >= 3 and "短線該追漲勢嗎" in x and "台股不看營收和 EPS 嗎" in x
        b = x[x.index("<div class='pb'>"): x.index("</ol>", x.index("<div class='pb'>"))]                                  # 價位尺：一檔一列，八檔共用同一把尺
        assert b.count("<div class='wd ") == n and b.count("aria-label='現價") == 3 * n and "落在參考買進區" in x and "離警戒價" in x
        more = [e.label for e in at.expander]
        assert all(any(m.startswith(k) for m in more) for k in ("持股追蹤（何時賣）", "候補與排除", f"{n} 檔的大卡", "該不該等拉回", "回測成績", "個股看盤", "跟著費半")), more
        # ② 線型與策略：一種一張圖；?k= 直接到那一種；空方要換到空方
        _, x = page("screens")
        bull = [k for k, v in SC.SCREENS.items() if v[1] == "bull"]
        assert x.count("class='gl") >= len(bull) + 1 and "sv-d" in x and "sv-t" in x and "種線型與策略" in clean(x)
        _, x = page("screens", {"k": "s_ma_lose"})
        assert "<h3>跌破均線" in x and "偏空" in clean(x)
        # ③ 綜合評分：有分數、有階梯；過期就把價位收起來
        _, x = page("score")
        assert "sv-r" in x and ("sv-l" in x or "空手" in clean(x))
        _, x = page("rebound")
        assert "多加一個條件，有沒有變好" in x and x.count("天後") >= 3
        FR.expected_data_day, FR.stage = (lambda *a, **k: pd.Timestamp("2026-10-27")), k2
        streamlit.cache_data.clear()
        _, x = page("picks")
        assert "<div class='pb'>" not in x and "當時的動作清單" in x and "價位回顧" in str([t.label for t in _.tabs]) and "class='kq-top5'" not in x         # 過期：不給價位
        _, x = page("score")
        assert "class='sv-l'" not in x and ("資料過期，暫停" in x or "空手" in clean(x)) and "追價上限（次日開盤）" not in x
        FR.expected_data_day, FR.stage = (lambda *a, **k: pd.Timestamp("2026-10-23")), (lambda *a, **k: "fresh")
        streamlit.cache_data.clear()
        # ④ 產業鏈：熱度、定位、全景圖、特別分析
        at, x = page("chain")
        assert [t.label for t in at.tabs][:7] == ["現在最熱", "我的股票在哪一格", "全景圖", "AI 伺服器拆解", "題材", "消息衝擊", "盤中即時"]
        assert "hv-bp" in x and x.count("熱度，滿分 100") >= 3 and "怎麼算的" in x and x.count("class='pl-map'") == 1
        inb = [t for t in map(str, B.tickers) if S.groups_of(t)]
        if inb:
            _, x = page("chain", {"s": inb[0]})
            assert S.group_name(S.groups_of(inb[0])[0]) in x and "誰供貨給它" in x and "獨特性" in x
        _, x = page("chain", {"g": "foundry"})
        assert "晶圓代工" in x and "hv-im" in x and "格受傷" in x
        _, x = page("chain", {"tab": "cyber"})
        assert "是不是顯學" in x and "特別分析" in x
        # ⑤ 開盤報：先重點，再簡報
        _, x = page("daily")
        assert "ky-ag" in x or "還沒" in clean(x) or "尚未" in clean(x)
        at, x = page("insight")                                                                                              # 盤勢儀表板：每個分頁先給一段，其他收成題目
        lb = [e.label for e in at.expander]
        assert sum(q in lb for q in ("分批計畫", "模型 vs 0050", "模型的時效", "修正期反彈候選（與主模型分開）", "重大消息衝擊", "底線：加權指數的關鍵價位")) >= 5, lb
        assert all(q in x for q in ("怎麼解讀限空", "體檢結論", "因子權重平衡", "盤前評析"))                                 # 收起來，不是刪掉
        # ⑥ 其他頁都打得開（字數由 verification/text_budget.py 在瀏覽器裡量，那裡才分得出收起來的字）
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
    print("PASS apptest_3570")
