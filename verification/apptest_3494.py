"""3.49.4 桌面冒煙測試（Streamlit AppTest，示範資料，不連網）：

* 系統狀態頁新增「即時報價來源」表：證交所與備援來源（Yahoo 奇摩、Yahoo 分時；有 FUGLE_API_KEY 時多富果）都列出，沒有例外。
* 首頁（頁首報價狀態、QuoteHub 帶備援來源）沒有例外。各來源的選擇規則由 tests/test_v3494.py 驗證。
    python verification/apptest_3494.py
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
    from streamlit.testing.v1 import AppTest
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    tmp_h = ROOT / "_at_health3494.py"
    tmp_h.write_text(src.replace('url_path="home", default=True', 'url_path="home"').replace('url_path="health")', 'url_path="health", default=True)'),
                     encoding="utf-8")
    tmp_home = ROOT / "_at_home3494.py"
    tmp_home.write_text(src, encoding="utf-8")

    def one(path: Path):
        at = AppTest.from_file(str(path), default_timeout=1200)
        at.session_state["demo"] = True
        at.run()
        assert not at.exception, [e.message[:300] for e in at.exception]
        extra = [x.value for x in at.info] + [x.value for x in at.warning] + [x.value for x in at.error] + [x.value for x in at.success]
        txt = text_of(at) + "\n" + "\n".join(map(str, extra))
        assert "暫時無法顯示" not in txt, "區塊出錯（safe_block／guarded）"
        return at, txt
    try:
        t = time.time()
        at, txt = one(tmp_h)
        # v3.49.5 依 RC12 Q4 修訂：Yahoo 備援預設關閉，表上不再列出（3.49.4 原本斷言「Yahoo 奇摩」「Yahoo 分時」在表上）
        assert "即時報價來源" in txt and "證交所 MIS" in txt, txt[-1500:]
        assert "最近錯誤（種類｜訊息）" in txt and "FUGLE_API_KEY" in txt
        at, txt = one(tmp_home)
        assert "研究資料日" in txt
        print(f"AppTest 3.49.4 PASS（{time.time() - t:.0f}s）")
        return {"ok": True}
    finally:
        for p in (tmp_h, tmp_home):
            try:
                p.unlink()
            except FileNotFoundError:
                pass


if __name__ == "__main__":
    main()
