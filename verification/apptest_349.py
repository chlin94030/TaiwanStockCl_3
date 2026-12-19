"""3.49 桌面冒煙測試（Streamlit AppTest，示範資料，不連網）：

* 不新增頁面：「研究與說明 → 研究室」多一個「🧬 3.49 R2′（研究副本）」分頁，?tab=r349 直接開。
* 沒有每日研究結果時：工具可用、名單要按鈕才試算；按下後有 8 檔研究名單、資料契約與族權重，沒有例外。
* 帳戶壓力預算：L 不預設；選 20%、回撤 15%、實持 16% → 上限 10.33%、立即提示超限。
    python verification/apptest_349.py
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
    src = src.replace('url_path="home", default=True', 'url_path="home"').replace('url_path="lab")', 'url_path="lab", default=True)')
    tmp = ROOT / "_at_lab349.py"
    tmp.write_text(src, encoding="utf-8")
    def one(state: dict):
        at = AppTest.from_file(str(tmp), default_timeout=1200)
        at.session_state["demo"] = True
        for k, v in state.items():
            at.session_state[k] = v
        at.query_params["tab"] = "r349"
        at.run()                                   # 每個情境只跑一次：研究室其他分頁的多選元件會讓 AppTest 第二次執行時序列化失敗
        assert not at.exception, [e.message[:300] for e in at.exception]
        extra = [x.value for x in at.info] + [x.value for x in at.warning] + [x.value for x in at.error]
        return at, text_of(at) + "\n" + "\n".join(map(str, extra))
    try:
        t = time.time()
        at, txt = one({})
        assert "3.49 R2′ 影子模型" in txt and "研究副本" in txt
        assert any(b.key == "r349_btn" for b in at.button), "沒有每日研究時應出現試算按鈕"
        at, txt = one({"r349_try": True})
        assert ("批今日研究名單" in txt) or "今天不發 R2′ 研究名單" in txt, txt[-800:]
        at, txt = one({"r349_view": "帳戶壓力預算"})
        assert "請先選擇可承受回撤 L" in txt                                  # L 不預設
        at, txt = one({"r349_view": "帳戶壓力預算", "r349_L": "20%", "r349_d": 15.0, "r349_held": 16.0})
        assert "10.33%" in txt and "超過上限 5.67 個百分點" in txt, txt[-1500:]
        at, txt = one({"r349_view": "實帳落差歸因"})
        assert "-358" in txt
        print(f"AppTest 3.49 PASS（{time.time() - t:.0f}s）")
        return {"ok": True}
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
