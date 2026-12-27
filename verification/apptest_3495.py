"""3.49.5 桌面冒煙測試（Streamlit AppTest，示範資料，不連網）：

* 系統狀態頁：「即時報價來源」（預設只有證交所；Yahoo 備援預設關閉）與「報價品質」四指標面板，沒有例外。
* 模型驗證頁：「前瞻樣本對帳與模型結構」（有效檔數、價格動能占比）。今日選股頁：四色說明（研究排名／開盤試算／個人結果／盤中規則）。
    python verification/apptest_3495.py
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
    tmp_h = ROOT / "_at_health3495.py"
    tmp_h.write_text(src.replace('url_path="home", default=True', 'url_path="home"').replace('url_path="health")', 'url_path="health", default=True)'),
                     encoding="utf-8")
    tmp_home = ROOT / "_at_val3495.py"
    tmp_home.write_text(src.replace('url_path="home", default=True', 'url_path="home"').replace('url_path="validate")', 'url_path="validate", default=True)'),
                        encoding="utf-8")
    tmp_picks = ROOT / "_at_picks3495.py"
    tmp_picks.write_text(src.replace('url_path="home", default=True', 'url_path="home"').replace('url_path="picks")', 'url_path="picks", default=True)'),
                         encoding="utf-8")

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
        assert "即時報價來源" in txt and "證交所 MIS" in txt and ">Yahoo 奇摩<" not in txt, txt[-1500:]     # Yahoo 備援預設關閉；v3.49.6 起授權清冊會提到它的名字，所以只檢查來源表沒有這一列
        assert "報價品質" in txt and "誤亮" in txt and "可用率" in txt
        at, txt = one(tmp_home)
        assert "前瞻樣本對帳與模型結構" in txt and "7.23 檔" in txt and "41.20%" in txt, txt[-2000:]
        at, txt = one(tmp_picks)
        assert "研究排名＝相對強弱，不是成交結果" in txt and "逾 120 秒留空" in txt
        print(f"AppTest 3.49.5 PASS（{time.time() - t:.0f}s）")
        return {"ok": True}
    finally:
        for p in (tmp_h, tmp_home, tmp_picks):
            try:
                p.unlink()
            except FileNotFoundError:
                pass


if __name__ == "__main__":
    main()
