"""3.53.0 桌面冒煙測試（Streamlit AppTest，合成研究結果 artifacts/；行情來源指到本機）：
每一檔的六塊加減分相加等於總分，也等於模型自己的分數；沒有係數的面向標成參考；同一檔在首頁、選股、個股、比較說的是同一件事；
封存章由名單雜湊決定；21 頁全部打得開，而且哪一頁都不再出現「推薦」「必買」；新的三個分頁有內容；三個期間的比較一起校正。
    python verification/apptest_3530.py            # 需要先有 artifacts/（python cli.py demo --stocks 300 --seed 7）
"""
from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
from apptest_348 import text_of  # noqa: E402

PAGES = ("daily", "sync", "flash", "live", "insight", "market", "world", "chain", "score", "screens", "rebound", "us", "etf", "alloc", "health", "lab", "guide")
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
        p = ROOT / f"_at_{url}3530.py"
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

    num = lambda s: float(s.replace("−", "-").replace("+", ""))                                             # noqa: E731

    def rows(x):
        """名單總表 → {代號: {總分, 六塊（從堆疊圖的讀屏文字）, 每一欄的加減分, 是不是參考}}。"""
        out = {}
        for r in re.findall(r"<details class='lx-r'>(.*?)<p class='go'>", x, re.S):                                      # 3.56.0：一檔一列、點開看五個面向；總分改成滿分 100
            t = re.search(r"<span>([0-9A-Z]+)　", r)[1]
            s = re.search(r"<div class='lx-sum'>.*?<p>(.*?)</p>", r, re.S)[1]
            out[t] = {"total": float(re.search(r"aria-label='總分 (\d+)，滿分 100'", r)[1]), "parts": {k: num(v) for k, v in (z.rsplit(" ", 1) for z in re.findall(r"<span class='k-\w+'>(.*?)</span>", s))},
                      "cells": {k: ("參考" if v == "參考" else num(v), bool(ref)) for k, ref, v in re.findall(r"<li class='k-(\w+)( ref)?'><b>.*?<strong>(.*?)</strong>", r[r.index("class='lx-5'"):], re.S)}}
        return out
    out = {}
    from kosto import facets as FA
    from kosto import freshness as FR
    from kosto import quotes as QT
    k0, k1 = FR.expected_data_day, QT.market_phase
    FR.expected_data_day, QT.market_phase = (lambda *a, **k: pd.Timestamp("2026-10-23")), (lambda now=None: "盤前")
    try:
        t0 = time.time()
        at, x = page("home")
        h = rows(x)
        zh = {**FA.ZH, "size": FA.SIZE_ZH}
        assert len(h) >= 3
        for t, v in h.items():
            assert abs(50 + sum(v["parts"].values()) - v["total"]) <= .5 + .05 * len(v["parts"]) + 1e-9, (t, v)                    # 六塊（各四捨五入到 0.1）相加＝總分（四捨五入到整數）
            for k, (p, ref) in v["cells"].items():
                assert (p == "參考") == ref and (ref or abs(p - v["parts"].get(zh[k], 0.0)) < .051), (t, k, p, v["parts"])                # 欄位寫的和圖上的是同一個數字
        # 和模型自己的分數相同：直接從研究結果讀
        import pickle
        res = pickle.loads((ROOT / "artifacts" / "results.pkl").read_bytes())["res"]
        from kosto.bundle import Bundle
        from kosto import frontpage as FP
        B, hb = Bundle.load(ROOT / "artifacts" / "bundle.npz"), res["horizons"]["mid"]
        cp = hb["chosen_pool"]
        want = {r["ticker"]: 50 + 100 * sum(d["contrib"] for d in r["detail"]) for r in FP.explain(B, hb["latest"], cp["rule"], int(cp["size"]))}
        assert set(want) == set(h) and all(abs(want[t] - h[t]["total"]) <= .5 for t in h), (want, {t: v["total"] for t, v in h.items()})
        sh = FA.share(hb["latest"]["weights"])
        assert all(ref == (sh[k] <= 1e-6) for v in h.values() for k, (_, ref) in v["cells"].items())
        seal = re.search(r"<svg class='mt-seal.*?</svg>", x, re.S)[0]
        assert x.count("class='mt-seal") == 1 and "由名單的雜湊畫出" in seal and "lx-rg" in x and "<h1>今天只觀察" in x                    # v3.58.0 首頁標題只講狀態
        out["首頁"] = {"檔數": len(h), "參考欄": sorted(k for k, (_, r) in next(iter(h.values()))["cells"].items() if r)}
        at, x = page("picks")
        assert rows("".join(str(m.value) for m in at.tabs[0].markdown)) == h and re.search(r"<svg class='mt-seal.*?</svg>", x, re.S)[0] == seal            # 同一份名單，同一個章
        ci = x[x.index("class='lx-pf'"):]                                                                                    # 3.56.0：同一組數字，表格換成圖
        ci = ci[: ci.index("</ul>")]
        assert ci.count("<li ") == 9 and "27 個比較一起校正" in x and set(re.findall(r"<em>(.*?)</em>", ci)) <= {"站得住", "看不出差別", "還沒定論"}
        t = next(iter(h))
        _, x = page("stock", query={"s": t})
        one = x[x.index("class='kd-bd one'"):]
        assert f"aria-label='總分 {h[t]['total']:.0f}，滿分 100'" in one and "過去比同池" in one
        at, x = page("validate")
        for lab in ("重估與權重", "選池與籌碼", "應封清單"):
            body = "".join(str(m.value) for tb in at.tabs if tb.label == lab for m in tb.markdown)
            assert len(body) > 200 or any("還沒有" in str(i.value) for tb in at.tabs if tb.label == lab for i in tb.info), lab
        if res.get("evidence4"):
            assert "D 每個換股日重估、帶原持股（實際名單）" in x and "C11" in x and "拿掉動能一族（三項）" in x
        if res.get("weight_bridge"):
            assert "差小於百萬分之一" in x and "對不平" not in re.sub("對不平會寫出來", "", x)
        for q in PAGES:
            page(q)
        return {"ok": True, "seconds": round(time.time() - t0), "頁數": len(PAGES) + 4, **out}
    finally:
        FR.expected_data_day, QT.market_phase = k0, k1
        for p in made:
            p.unlink(missing_ok=True)


if __name__ == "__main__":
    print(main())
    print("PASS apptest_3530")
