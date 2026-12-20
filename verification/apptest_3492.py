"""3.49.2 桌面冒煙測試（Streamlit AppTest，示範資料，不連網）：

* 首頁（含驗證燈號、頂端研究資料日、新鮮度）改用資料日後沒有例外；資料日與名單日的判斷本身由 tests/test_v3492.py 驗證。
* 研究室各分頁（st.tabs 全部執行，含「📊 因子」——快取鍵改為 Variant 全欄位——與「🔁 實績閉環」）沒有例外。
    python verification/apptest_3492.py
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
    tmp_lab = ROOT / "_at_lab3492.py"
    tmp_lab.write_text(src.replace('url_path="home", default=True', 'url_path="home"').replace('url_path="lab")', 'url_path="lab", default=True)'),
                       encoding="utf-8")
    tmp_home = ROOT / "_at_home3492.py"
    tmp_home.write_text(src, encoding="utf-8")

    def one(path: Path, tab: str | None = None):
        at = AppTest.from_file(str(path), default_timeout=1200)
        at.session_state["demo"] = True
        if tab:
            at.query_params["tab"] = tab
        at.run()
        assert not at.exception, [e.message[:300] for e in at.exception]
        extra = [x.value for x in at.info] + [x.value for x in at.warning] + [x.value for x in at.error] + [x.value for x in at.success]
        txt = text_of(at) + "\n" + "\n".join(map(str, extra))
        assert "這一頁有一部分暫時無法顯示" not in txt, "頁面層級出錯（guarded）"
        assert "暫時無法顯示" not in txt, "分頁出錯（safe_block）"
        return at, txt
    try:
        t = time.time()
        at, txt = one(tmp_home)
        assert "研究資料日" in txt or "資料至" in txt, txt[:1500]
        at, txt = one(tmp_lab, "loop")
        assert "實績驗效閉環" in txt and "因子" in txt
        print(f"AppTest 3.49.2 PASS（{time.time() - t:.0f}s）")
        return {"ok": True}
    finally:
        for p in (tmp_lab, tmp_home):
            try:
                p.unlink()
            except FileNotFoundError:
                pass


if __name__ == "__main__":
    main()
