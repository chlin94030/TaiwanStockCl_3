"""3.49.7 桌面冒煙測試（Streamlit AppTest，示範資料，不連外部行情）：首頁三個問題、研究證據頁、成交回報閉環、消息狀態、三種市場切換。
    python verification/apptest_3497.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
from apptest_348 import text_of  # noqa: E402


def main() -> dict:
    for k in ("KOSTO_YAHOO", "KOSTO_MONITOR", "KOSTO_CONTEXT"):
        os.environ.pop(k, None)
    from streamlit.testing.v1 import AppTest
    from streamlit.testing.v1 import element_tree as ET

    def indices(self):                                               # 測試工具只支援多選；單選的 segmented_control 重跑時會出錯，這裡補上（不影響 App）
        v = self.value
        v = [] if v is None else (list(v) if isinstance(v, (list, tuple)) else [v])
        names = [o.content for o in self.options]
        return [names.index(getattr(f, "content", str(f))) for f in map(self.format_func, v)]
    ET.ButtonGroup.indices = property(indices)

    def pick(at, key, v):
        next(b for b in at.button_group if b.key == key).set_value([v])
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    made = []

    def txt(at):
        t = text_of(at) + "\n" + "\n".join(str(x.value) for g in (at.info, at.warning, at.error, at.success, at.caption) for x in g)
        assert not at.exception, [e.message[:400] for e in at.exception]
        assert "暫時無法顯示" not in t, "區塊出錯（safe_block／guarded）：" + t[max(0, t.find("暫時無法顯示") - 300): t.find("暫時無法顯示") + 300]
        return t

    def page(url):
        p = ROOT / f"_at_{url}3497.py"
        s = src if url == "home" else src.replace('url_path="home", default=True', 'url_path="home"').replace(f'url_path="{url}")', f'url_path="{url}", default=True)')
        assert url == "home" or s != src, url
        p.write_text(s, encoding="utf-8")
        made.append(p)
        at = AppTest.from_file(str(p), default_timeout=1200)
        at.session_state["demo"] = True
        at.run()
        return at, txt(at)
    try:
        t = time.time()
        at, x = page("home")
        for w in ("為什麼選它", "買了要承擔什麼", "原始值", "同池百分位", "實際係數", "來源與時間", "不要用這份名單新增部位", "今日排名暫停", "占 20 日均量", "來回成本", "最後有效成交", "示範資料，數字沒有投資意義"):
            assert w in x, w
        pick(at, "fq_mk", "美股")
        at.run()
        x = txt(at)
        assert "沒有任何一條參考線通過驗證" in x and "MINVOL 100" in x and "−3.62" in x.replace("-3.62", "−3.62") and "未過" in x
        pick(at, "fq_mk", "ETF")
        at.run()
        assert "先選同一組再比較" in "".join(str(s.label) for s in at.selectbox) and "1 年總報酬" in txt(at)
        pick(at, "fq_mk", "台股")
        next(t for t in at.text_area if t.key == "fq_hold").set_value("0050,600000\n2330,300000")
        at.run()
        x = txt(at)
        assert "超過單一公司" in x or "超過同一供應鏈" in x or "成分不明" in x, x[-1200:]
        at, x = page("validate")
        if "M 頭：避開下跌" not in x:                                     # 示範模式沒有每日研究結果：按「現在計算」
            next(b for b in at.button if b.key == "ev_run").click()
            at.run()
            x = txt(at)
        for w in ("M 頭：避開下跌，還是排掉強勢股", "簡單對照", "名次差異來自哪裡", "歷史歸因", "修正基準 B1b"):
            assert w in x, w
        at, x = page("lab")
        pick(at, "loop_view", "實帳匯入與落差")
        at.run()
        x = txt(at)
        assert "成交回報閉環" in x and "不會儲存或上傳" in x, x[-1500:]
        print(f"AppTest 3.49.7 PASS（{time.time() - t:.0f}s）")
        return {"ok": True}
    finally:
        for p in made:
            p.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
