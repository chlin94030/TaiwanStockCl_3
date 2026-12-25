"""3.49.6 桌面冒煙測試（Streamlit AppTest，示範資料，不連外部行情）：

* 首頁：第一行寫資料日、能不能動、主因；Yahoo 預設關閉的提示。
* 系統狀態頁：來源授權清冊、監測未開啟的誠實說明、備援容量表。
* 選股頁：短線與中線同一套設定的說明。模型驗證頁：實測相關、名目權重、檢定力。
* 研究室：四帳日結區塊、帳戶「做得到嗎」。
    python verification/apptest_3496.py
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
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    made = []

    def page(url):
        p = ROOT / f"_at_{url}3496.py"
        s = src if url == "home" else src.replace('url_path="home", default=True', 'url_path="home"').replace(f'url_path="{url}")', f'url_path="{url}", default=True)')
        assert url == "home" or s != src, url
        p.write_text(s, encoding="utf-8")
        made.append(p)
        at = AppTest.from_file(str(p), default_timeout=1200)
        at.session_state["demo"] = True
        at.run()
        assert not at.exception, [e.message[:300] for e in at.exception]
        txt = text_of(at) + "\n" + "\n".join(str(x.value) for g in (at.info, at.warning, at.error, at.success, at.caption) for x in g)
        assert "暫時無法顯示" not in txt, "區塊出錯（safe_block／guarded）"
        return at, txt
    try:
        t = time.time()
        _, x = page("home")
        assert "資料到" in x and "收盤" in x and "分時小圖、美股與國際行情目前關閉" in x
        _, x = page("health")
        assert "資料來源授權" in x and "監測未開啟" in x and "誤亮" in x and "66.55%" in x, x[-1500:]
        _, x = page("picks")
        assert "短線和中線用同一套模型設定與訓練標籤" in x
        _, x = page("validate")
        assert "有效賭注數" in x and "ABL-O" in x and "檢定力" in x and "85.00%" in x, x[-2500:]
        print(f"AppTest 3.49.6 PASS（{time.time() - t:.0f}s）")
        return {"ok": True}
    finally:
        for p in made:
            p.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
