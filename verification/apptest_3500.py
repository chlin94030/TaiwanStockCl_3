"""3.50.0 桌面冒煙測試（Streamlit AppTest，合成研究結果 artifacts/；行情來源指到本機，開盤報頁抓不到新聞也要打得開）：封面、名單照片、卡片照片、產業鏈照片，和照片沒上傳時的退回版；
牽繩小圖、名單重點、並排比較、整合候選 KX、資料品質與模型信心、異地備份、停用與試行的兩條規矩、過期時不給價位與動作。
    python verification/apptest_3500.py            # 需要先有 artifacts/（python cli.py demo --stocks 300 --seed 7）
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
        p = ROOT / f"_at_{url}3500.py"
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
        used = set(re.findall(re.escape(F.URL) + r"([a-z]_[a-z_]+)\.webp", t))
        assert used <= set(F.index()), used - set(F.index())                                                       # 頁面上每一張圖都真的有檔案
        return at, t, used
    out = {}
    try:
        t0 = time.time()
        at, x, u = page("home")
        sheet = x[x.index("kq-sheet"):]
        n = len(re.findall(r"<i>\d+</i>", sheet[:sheet.index("class='x s")]))
        assert "kq-cover ph" in x and "封面：" in x and F.NOTE in x and n >= 3 and {"x_man"} < u and len([k for k in u if k.startswith("s_")]) >= 4
        cov = re.search(r"kq-cover ph.*?(s_[a-z_]+)\.webp", x, re.S)[1]
        big = re.search(r"class='t big'.*?(s_[a-z_]+)\.webp", x, re.S)
        out["home"] = {"檔數": n, "封面": F.alt(cov), "第一名": F.alt(big[1]) if big else ""}
        for h in ("short", "long"):                                                                                # 換持有天數，名單照片跟著換
            next(g for g in at.button_group if g.key == "fq_h").set_value([h])
            at.run()
            assert not at.exception and "kq-sheet" in text_of(at)
        stale = "今日排名暫停" in x                                                                                   # 示範資料停在過去：全站要說清楚而且不給動作
        assert stale and "研究資料截至" in x and "回顧" in x and "照計畫執行" not in x and x.count("kq-lg") >= n
        at, x, u = page("picks")
        assert "p_picks" in u and x.count("kq-rcard") >= 3 and len([k for k in u if k.startswith("s_")]) >= 3
        labels = [t.label for t in at.tabs]
        assert labels[:3] == ["名單重點", "並排比較", "整合候選"] and "回顧" in labels[3], labels
        head = "".join(str(m.value) for t in at.tabs[:3] for m in t.markdown)
        assert "kq-bks" in head and "kq-cmp" in head and "kq-vs" in head and "KX" in head and not re.search("建議買進區|追價上限 <|可以買", head)
        _, x, _ = page("health")
        assert "kq-dqs" in x and "資料品質" in x and "模型信心" in x and "待證" in x and "異地備份" in x and "offsite_backup.jsonl" in x
        at, x, _ = page("validate")
        labels = [t.label for t in at.tabs]
        assert [k for k in labels if k in ("現況", "研究證據", "歷史體檢", "歷年檢驗")] == ["現況", "研究證據", "歷史體檢", "歷年檢驗"] and "押在哪裡" in labels, labels
        assert not re.search("[\u2705\u274c\U0001F300-\U0001FAFF]", x)
        assert "停用以後怎麼重來" in x and "最多占 15%" in x and "真的有九成把握嗎" in x and "class='kq-pause'" not in x
        _, x, _ = page("score")
        assert "高分但這次不選" in x and ">追價上限</th>" not in x and "資料過期，暫停" in x and "追價上限（次日開盤）" not in x          # 過期時名單上不留任何動作價位
        _, x, _ = page("guide")
        assert "今日排名暫停" in x and "加入主畫面" in x and "上限是 0%" in x
        _, x, _ = page("alloc")
        assert "因模型新增的部位上限是 0%" in x and "試算" in x
        _, x, u = page("stock")
        assert "kq-pics" in x and "p_stock" in u                                                                 # 還沒選股票：從今天的名單挑
        _, x, u = page("chain")
        assert {f"s_{v}" for v in F.LAYER.values()} <= u and x.count("cm-layer") >= 9
        _, x, u = page("daily")
        assert "x_dog" in u and "kp-cover-svg" in x
        # 資料是新的、模型還沒過檢查點（使用者平常每天看到的狀態）：把「應該要有的資料日」撥成示範資料日，每一頁都只供觀察，沒有買賣動作
        from kosto import freshness as FR
        from kosto import quotes as QT
        k0, k1 = FR.expected_data_day, QT.market_phase
        FR.expected_data_day, QT.market_phase = (lambda *a, **k: pd.Timestamp("2026-10-23")), (lambda now=None: "盤前")
        act = re.compile("開盤要做的事|可進場|可以買但|先買順序|照名單執行|照中線名單|照模型名單操作|照計畫執行|掛買進區|可分批進場|建議價位|小量加碼|空手的人|模型推薦")
        try:
            at, x, _ = page("home")
            assert "只供觀察" in x and "今日排名暫停" not in x and "class='kq-pause'" not in x and "名單怎麼用" in x and "美股只看 ETF" in x
            seen = {"home": act.findall(x)}
            at, x, _ = page("picks")
            assert [t.label for t in at.tabs][:4] == ["名單重點", "並排比較", "整合候選", "價位參考"] and "名單的變動" in x and "紙上紀錄" in x and "開盤後才判斷" in x and "無法計算候補" not in x and "即時名單略過" not in x
            seen["picks"] = act.findall(x)
            at, x, _ = page("alloc")
            assert "照現在的上限" in x + str([g.options for g in at.button_group if g.key == "mn_mode"]) and next(g for g in at.button_group if g.key == "mn_mode").value in ("照現在的上限", ["照現在的上限"])
            # 3.50.0 這裡要求「上限 0% → 預設全部放核心 ETF（0050 100%）」；RC17 7.2 第 6 問與工單 12 要求反過來：沒選試算就不給任何配置。原文在 3.50.0 的封存，理由在 docs/v3.51.0_protocol.md 1c
            assert "<div class='kq-mlist'>" not in x and "合計手續費" not in x and "模型目前不新增部位" in x
            seen["alloc"] = act.findall(x)
            for q in ("score", "live", "etf", "insight", "daily", "stock"):
                _, x, _ = page(q)
                seen[q] = act.findall(x)
            assert not any(seen.values()), seen
        finally:
            FR.expected_data_day, QT.market_phase = k0, k1
        keep, F_index = F.index, F.index()                                                                         # 照片資料夾沒上傳：每一頁照樣打得開
        F.index = lambda: {}
        try:
            for q in ("home", "picks", "stock", "chain", "daily"):
                _, x, u = page(q)
                assert not u and "<svg" in x, q
        finally:
            F.index = keep
        out["照片"] = len(F_index)
        return {"ok": True, "seconds": round(time.time() - t0), **out}
    finally:
        for p in made:
            p.unlink(missing_ok=True)


if __name__ == "__main__":
    print(main())
    print("PASS apptest_3500")
