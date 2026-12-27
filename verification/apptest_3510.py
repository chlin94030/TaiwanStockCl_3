"""3.51.0 桌面冒煙測試（Streamlit AppTest，合成研究結果 artifacts/；行情來源指到本機）：
第一眼的四格與六道柵欄跟著實際狀態、選股卡的拔河圖與重複合併、並排比較的同日同本金、風控先寫理由再給金額、
配置頁沒選試算就不給金額、ETF 兩張榜、模型驗證的四層權重與逐項移除、系統狀態的交易日曆；資料過期時改成暫停排名。
    python verification/apptest_3510.py            # 需要先有 artifacts/（python cli.py demo --stocks 300 --seed 7）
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

ACT = re.compile("開盤要做的事|可進場|可以買但|先買順序|照名單執行|照中線名單|照模型名單操作|照計畫執行|掛買進區|可分批進場|建議價位|小量加碼|空手的人|模型推薦")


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
    from kosto import photo as F
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    made = []

    def page(url):
        p = ROOT / f"_at_{url}3510.py"
        s = src if url == "home" else src.replace('url_path="home", default=True', 'url_path="home"').replace(f'url_path="{url}")', f'url_path="{url}", default=True)')
        assert url == "home" or s != src, url
        s = s.replace('CUR_PAGE = getattr(_nav, "url_path", "") or "home"', f'CUR_PAGE = "{url}"')
        p.write_text(s, encoding="utf-8")
        made.append(p)
        at = AppTest.from_file(str(p), default_timeout=1200)
        at.run()
        t = text_of(at)
        assert not at.exception, [e.message[:400] for e in at.exception]
        assert "暫時無法顯示" not in t, "區塊出錯：" + t[max(0, t.find("暫時無法顯示") - 300): t.find("暫時無法顯示") + 300]
        used = set(re.findall(re.escape(F.URL) + r"([a-z]_[a-z0-9_]+)\.webp", t))
        assert used <= set(F.index()), used - set(F.index())
        return at, t, used

    def cells(x):
        m = re.search(r"<div class='kq-ans([^']*)'[^>]*>(.*?)</div>", x, re.S)
        return m[1].strip(), re.findall(r"<span>(.*?)</span><b>(.*?)</b>", m[2])

    def road(x):
        """圖片停在第幾道、文字停在第幾道、步驟列過了幾道：三個要一致。"""
        k = max(int(q) for q in re.findall(r"gate(\d)\.webp", x))
        s = x[x.index("<section class='kq-road'"):]
        s = s[:s.index("</ol>")]
        assert s.count("class='ok'") == k and (k == 6 or f"停在第 {k + 1} 道" in s)
        return k, s
    out = {}
    try:
        t0 = time.time()
        # ---------------------------------------------------------------- 資料過期（示範資料停在過去）
        at, x, _ = page("home")
        c, q = cells(x)
        assert c == "stop" and [a for a, _ in q] == ["排名", "資料截至", "新增上限", "下次檢查"] and dict(q)["排名"] == "暫停" and dict(q)["新增上限"] == "0%", q
        k, s = road(x)
        assert k == 0 and "研究資料過期" in s                                                                       # 資料過期：狗停在第一道
        assert "設計分數" not in x and "工程分" not in x                                                             # 首頁不放設計分數
        out["過期"] = dict(q)
        # ---------------------------------------------------------------- 資料是新的，模型還沒過檢查點
        from kosto import freshness as FR
        from kosto import quotes as QT
        k0, k1 = FR.expected_data_day, QT.market_phase
        FR.expected_data_day, QT.market_phase = (lambda *a, **k: pd.Timestamp("2026-10-23")), (lambda now=None: "盤前")
        try:
            at, x, u = page("home")
            c, q = cells(x)
            q = dict(q)
            k, s = road(x)
            assert c == "" and q["狀態"] == "只供觀察" and q["新增上限"] == "0%" and re.fullmatch(r"\d+ 檔", q["今日研究"]) and k >= 1
            stop = re.search(r"停在第 \d 道<br>(.*?)</h2>", s)[1]
            assert q["卡在"] == stop, (q, stop)                                                                     # 四格、柵欄、文字說的是同一關
            out["新鮮"] = {**q, "柵欄": k}
            pos = [x.index(z) for z in ("<div class='kq-bar", "<section class='kq-cover", "<section class='kq-road'", "<div class='kq-sheet", "<figure class='kq-leash")]
            assert pos == sorted(pos) and "x_man" in u, pos                                                          # 先看能不能用、停在哪一關，再看名單，最後才是大盤
            assert x[pos[0]:pos[3]].count("只供觀察") <= 3, x[pos[0]:pos[3]].count("只供觀察")                          # 刊頭的狀態燈、手機四格、封面大標：每一種寬度最多看到兩次
            # 風控：不能做的原因在金額前面
            a, b = x.index("先看這幾件不行的"), x.index("試算金額")
            assert a < b and "模型此刻不新增部位" in x[a:b]
            assert not ACT.search(x), ACT.findall(x)
            at, x, u = page("picks")
            brief = "".join(str(m.value) for m in at.tabs[0].markdown)
            assert brief.count("<div class='bk'>") == 3 and brief.count("class='tug'") == 3 and brief.count("反證") >= 3 and "持有 20 日" in brief
            assert brief.count("資料日期、權重、成本、反例") == 3 and "紙上權重，不是建議部位" in brief and "來回成本" in brief and "反例" in brief
            w = [float(z) for z in re.findall(r"width:([\d.]+)%'></s>", brief)]
            assert w and max(w) == 50.0                                                                            # 共用一把尺：最長的一條剛好滿格
            cmp_ = "".join(str(m.value) for m in at.tabs[1].markdown)
            assert "kq-cmp" in cmp_ and "同一天、同一筆 100 萬" in cmp_ and "0050" in cmp_ and any(t.key == "cmp_q" for t in at.text_input)
            assert not ACT.search(x), ACT.findall(x)
            next(g for g in at.button_group if g.key == "pick_h").set_value(["short"])                              # 切到短線：和中線重複的只列一行
            at.run()
            y = "".join(str(m.value) for m in at.tabs[0].markdown)
            dup, cards = re.search(r"和中線重複的 (\d+) 檔", y), y.count("<div class='bk'>")
            assert not at.exception and dup, y[:400]
            out["短線"] = {"和中線重複": int(dup[1]), "大卡": cards}
            at, x, _ = page("alloc")
            assert "模型目前不新增部位" in x and "這筆錢怎麼放，模型現在沒有意見" in x and "合計手續費" not in x                  # 沒選試算之前，不出現任何一檔要買多少
            next(g for g in at.button_group if g.key == "mn_mode").set_value(["只放 0050（試算）"])
            at.run()
            y = text_of(at)
            assert not at.exception and "合計手續費" in y and "試算" in y
            at, x, _ = page("etf")
            labels = [t.label for t in at.tabs]
            goal = next(g for g in at.button_group if g.key == "eb_goal")
            assert "兩張榜" in labels and [o.content for o in goal.options] == ["資產成長", "每年有現金", "自己挑幾檔比"] and "基金費用已經反映在淨值" in x
            goal.set_value(["每年有現金"])
            at.run()
            y = text_of(at)
            assert not at.exception and ("還沒有配息紀錄" in y or ("依含息總報酬排，不依殖利率" in y and "未知（公開資料沒有逐檔揭露）" in y))
            at, x, _ = page("validate")
            assert road(x)[0] == k and x[x.index("kq-gates"):].count(stop) >= 1                                       # 和首頁停在同一道
            for w_ in ("逐項移除", "四件事分開看", "這條放行規則會看錯幾次"):
                assert w_ in x + "".join(t.label for t in at.tabs), w_
            _, x, _ = page("health")
            assert "行事曆到" in x and "kq-dqs" in x and "程式" in x
            for q_ in ("daily", "stock", "live", "score"):
                _, x, _ = page(q_)
                assert not ACT.search(x), (q_, ACT.findall(x))
                assert cells(x)[1] if q_ in ("daily", "stock", "score") else True
        finally:
            FR.expected_data_day, QT.market_phase = k0, k1
        # ---------------------------------------------------------------- 照片沒上傳：柵欄退回向量版，數字不變
        from kosto import road as RO
        keep, keep2 = F.index, RO.index
        F.index = RO.index = lambda: {}
        try:
            _, x, u = page("home")
            assert not u and "kq-gates" in x and "/road/gate" not in x and dict(cells(x)[1])["新增上限"] == "0%"
        finally:
            F.index, RO.index = keep, keep2
        return {"ok": True, "seconds": round(time.time() - t0), **out}
    finally:
        for p in made:
            p.unlink(missing_ok=True)


if __name__ == "__main__":
    print(main())
    print("PASS apptest_3510")
