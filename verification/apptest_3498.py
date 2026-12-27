"""3.49.8 桌面冒煙測試（Streamlit AppTest，合成研究結果 artifacts/，不連外部行情）：停用與試行、因子總表、名次斜率、因子增量、B1c、影子封存、多重試驗、開盤後、ETF 驗證、進場比較。
    python verification/apptest_3498.py            # 需要先有 artifacts/（python cli.py demo --stocks 300 --seed 7）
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
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    made = []

    def page(url):
        p = ROOT / f"_at_{url}3498.py"
        s = src if url == "home" else src.replace('url_path="home", default=True', 'url_path="home"').replace(f'url_path="{url}")', f'url_path="{url}", default=True)')
        assert url == "home" or s != src, url
        p.write_text(s, encoding="utf-8")
        made.append(p)
        at = AppTest.from_file(str(p), default_timeout=1200)
        at.run()
        t = text_of(at) + "\n" + "\n".join(str(x.value) for g in (at.info, at.warning, at.error, at.success, at.caption) for x in g)
        assert not at.exception, [e.message[:400] for e in at.exception]
        assert "暫時無法顯示" not in t, "區塊出錯：" + t[max(0, t.find("暫時無法顯示") - 300): t.find("暫時無法顯示") + 300]
        return at, t
    try:
        t0 = time.time()
        at, x = page("validate")
        for w in ("停用、試行與因子證據", "因模型新增部位的上限", "還沒到檢查點", "費後超額", "不重疊 0／12 份", "名次加碼", "扣掉現有訊號後", "一次多改一項", "＋籌碼欄", "正式封存", "過度擬合機率", "運氣門檻", "開盤前預測封存", "同一訊號、持有期不同"):
            assert w in x, w
        d = [f.value for f in at.dataframe if "證據分" in getattr(f.value, "columns", [])]
        assert d and len(d[0]) >= 330 and {"t_rs120", "h_conc_res", "q_gp_assets", "kite_w1"} <= set(d[0]["id"])
        next(i for i in at.text_input if i.key == "cat_q").set_value("MACD")
        at.run()
        d = next(f.value for f in at.dataframe if "證據分" in getattr(f.value, "columns", []))
        assert 1 <= len(d) < 40 and "t_macd" in set(d["id"])
        for u in ("home", "etf"):
            page(u)
        return {"ok": True, "seconds": round(time.time() - t0)}
    finally:
        for p in made:
            p.unlink(missing_ok=True)


if __name__ == "__main__":
    print(main())
    print("PASS apptest_3498")
