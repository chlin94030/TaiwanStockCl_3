"""（3.53.0：兩位審查者都指出「推薦」會被當成買進指示，全站改成名次詞；這裡同一組檢查改讀新的詞與欄位，一項都沒有少）
3.52.0 桌面冒煙測試（Streamlit AppTest，合成研究結果 artifacts/；行情來源指到本機）：
每一檔都寫清楚技術、基本、籌碼哪幾面推薦；首頁、選股、個股、比較說的是同一件事；過期時名單收起來；沒有照片；和 0050 的差拆成五塊；
使用者看不懂的「靠」「反證」哪一頁都不能再出現；21 頁全部打得開。
    python verification/apptest_3520.py            # 需要先有 artifacts/（python cli.py demo --stocks 300 --seed 7）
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

PAGES = ("daily", "sync", "flash", "live", "insight", "market", "world", "chain", "picks", "score", "screens", "rebound", "stock", "us", "etf", "alloc", "validate", "health", "lab", "guide")


def main() -> dict:
    for k in ("KOSTO_YAHOO", "KOSTO_MONITOR", "KOSTO_CONTEXT"):
        os.environ.pop(k, None)
    for k in ("KOSTO_MIS_HOST", "KOSTO_YAHOO_HOST", "KOSTO_TAIFEX_HOST", "KOSTO_TWSE_HOST"):                      # 指到本機沒有服務的埠：不連外部行情
        os.environ[k] = "http://127.0.0.1:9/"
    from streamlit.testing.v1 import AppTest
    from streamlit.testing.v1 import element_tree as ET

    def indices(self):                                               # 測試工具只支援多選；單選的 segmented_control 重跑時會出錯，這裡補上（不影響 App）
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
        p = ROOT / f"_at_{url}3520.py"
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
        assert "<img" not in t and "static/art/" not in t and "static/road/" not in t, url                          # 沒有任何一頁還有照片
        w = re.sub(r"<style.*?</style>", "", t, flags=re.S)
        w = re.sub(r"<[^>]+>", "\n", w)
        assert "反證" not in w and not re.search(r"\n靠[：\n]", w), (url, re.findall(r".{0,20}反證.{0,20}|\n靠.{0,20}", w)[:3])
        return at, t

    def rows(x):
        """名單總表 → {代號: {面向: (結論, 位置)}}。"""
        out = {}
        for r in re.findall(r"<details class='lx-r'>(.*?)<p class='go'>", x, re.S):                                      # 3.56.0：柱子的等級（hi／md／lo）取代「前 30%／中段／後 40%」四個字
            t = re.search(r"<span>([0-9A-Z]+)　", r)[1]
            out[t] = {k: ({"hi": "前 30%", "md": "中段", "lo": "後 40%"}[a], b) for k, a, b in re.findall(r"<li class='k-(\w+) (hi|md|lo)(?: ref)?'.*?<em>(\d+)</em></li>", r[:r.index("</summary>")], re.S)}
            out[t]["line"] = re.search(r"<p class='lx-ln'>(.*?)</p>", r, re.S)[1]
        return out
    out = {}
    try:
        t0 = time.time()
        # ---------------------------------------------------------------- 資料過期：名單收起來，不和「暫停」打架
        at, x = page("home")
        assert "今日排名暫停：研究資料只到" in x and any("當時的名單與理由（回顧，不是今天的名單）" in e.label for e in at.expander)
        inner = "".join(str(m.value) for e in at.expander if "當時的名單與理由" in e.label for m in e.markdown)
        assert "<section class='lx'>" in inner and x.count("<section class='lx'>") == inner.count("<section class='lx'>")
        # ---------------------------------------------------------------- 資料是新的
        from kosto import freshness as FR
        from kosto import quotes as QT
        k0, k1 = FR.expected_data_day, QT.market_phase
        FR.expected_data_day, QT.market_phase = (lambda *a, **k: pd.Timestamp("2026-10-23")), (lambda now=None: "盤前")
        try:
            at, x = page("home")
            home = rows(x)
            assert len(home) >= 3 and all({"tech", "fund", "chip", "value"} <= set(v) for v in home.values())
            for t, v in home.items():                                                                                # 詞和數字要對得上；總結要和三個面向對得上
                for k in ("tech", "fund", "chip"):
                    w, n = v[k]
                    assert w == ("前 30%" if int(n) >= 70 else "後 40%" if int(n) < 40 else "中段"), (t, k, v[k])
                on = {z for k, z in (("tech", "技術"), ("fund", "基本"), ("chip", "籌碼")) if v[k][0] == "前 30%"}
                said = set(re.split("、", re.sub(r"都?在前 30%$", "", v["line"]))) if v["line"].endswith("在前 30%") and not v["line"].startswith("沒有") else set()
                assert said == on and (on or "沒有一面在前 30%" in v["line"]), (t, v)
            all3 = [t for t, v in home.items() if "都在前 30%" in v["line"]]
            title = re.search(r"<h1>(.*?)</h1>", x)[1]
            assert title.startswith("今天只觀察") and "因模型可新增" in title and "只供研究" in x and "不是上漲機率" in x and "滿分 100" in x
            out["首頁"] = {"檔數": len(home), "三面都在前 30%": all3, "標題": re.sub("<[^>]+>", "", title)}
            # 今日選股：同一份名單、同一套結論
            at, x = page("picks")
            pick = rows("".join(str(m.value) for m in at.tabs[0].markdown))
            assert pick == home, "首頁和選股頁說的不一樣"
            assert "歷史門檻" in x and "前 30% 的那一群，過去有沒有比較好" in x and "沒有扣成本" in x
            cmp_ = "".join(str(m.value) for m in at.tabs[1].markdown)
            assert "kd-vs" in cmp_ and cmp_.count("class='nm'") >= 2
            # 個股診斷：名單第一檔和名單外的一檔
            t = next(iter(home))
            _, x = page("stock", query={"s": t})
            one = {k: (a, b) for k, a, b in re.findall(r"class='c k-(\w+) \w+(?: ref)?'><span class='lb'>.*?<span class='tg \w+'>(.*?)</span>.*?(?:同池位置 (\d+))?", x[x.index("class='kd-bd one'"):], re.S)}
            assert one and home[t]["line"] in x and "模型選它" in x and "什麼情況算看錯" in x, t
            import numpy as np
            from kosto.bundle import Bundle
            tick = [str(q) for q in Bundle.load(ROOT / "artifacts" / "bundle.npz").tickers]
            other = next(q for q in tick if q not in home and re.fullmatch(r"\d{4}", q))
            _, x = page("stock", query={"s": other})
            assert "class='kd-bd one'" in x and ("未入選" in x or "名次夠" in x or "不在模型選股範圍" in x), other
            assert np.isfinite(len(tick))
            # 模型驗證：和 0050 的差拆成五塊（合成資料沒有上線紀錄，這裡用同一份資料包裡以前的名單試一次）
            fake = ("    log, _ = _live_log()\n    return lagwhy.table", "    log = [{'date': str(B.sig_dates[i].date()), 'h': h, 'days': d, 'picks': [p for p in B.tickers[:8]], 'sealed': True, 'w': [.125] * 8} for i in range(200, 230, 3) for h, d in (('short', 5), ('mid', 20))]\n    return lagwhy.table")
            _, x = page("validate", more=(fake,))
            s = x[x.index("和 0050 的差，是哪裡來的"):]
            assert "kd-lag" in s and all(q in s for q in ("一般股與 0050", "產業", "選股", "沒買到", "成本")) and "影響最大的是" in s
            v = [[float(q) for q in re.findall(r"([+-]\d+\.\d\d)</td>", r)] for r in re.findall(r"<tr><td>[短中]線.*?</tr>", s[: s.index("</table>")], re.S)]
            assert len(v) == 2 and all(len(r) == 6 and abs(sum(r[:5]) - r[5]) < .03 for r in v), v                   # 五塊相加＝合計（四捨五入以內）
            out["五塊"] = v
            for q in PAGES:
                if q not in ("picks", "stock", "validate"):
                    page(q)
        finally:
            FR.expected_data_day, QT.market_phase = k0, k1
        return {"ok": True, "seconds": round(time.time() - t0), "頁數": len(PAGES) + 1, **out}
    finally:
        for p in made:
            p.unlink(missing_ok=True)


if __name__ == "__main__":
    print(main())
    print("PASS apptest_3520")
