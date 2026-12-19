"""3.49.1 桌面冒煙測試（Streamlit AppTest，示範資料，不連網）：

* 不新增頁面：研究室多一個「🔁 實績閉環」分頁，?tab=loop 直接開；沒有每日研究結果時有說明、工具可用、沒有例外。
* 帳戶壓力預算：L 選項含 50%（有警告）；L＝40% 檢查 K4 → 衝突並下修（中線 35.01%、現金 14.99%）；逼賣帶；最低手續費表。
* 規則檢視寫明不採用期中檢視與不劣性檢定的理由。
    python verification/apptest_3491.py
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
    tmp = ROOT / "_at_lab3491.py"
    tmp.write_text(src, encoding="utf-8")

    def one(state: dict, tab: str):
        at = AppTest.from_file(str(tmp), default_timeout=1200)
        at.session_state["demo"] = True
        for k, v in state.items():
            at.session_state[k] = v
        at.query_params["tab"] = tab
        at.run()
        assert not at.exception, [e.message[:300] for e in at.exception]
        extra = [x.value for x in at.info] + [x.value for x in at.warning] + [x.value for x in at.error] + [x.value for x in at.success]
        txt = text_of(at) + "\n" + "\n".join(map(str, extra))
        assert "這一頁有一部分暫時無法顯示" not in txt, "頁面層級出錯（guarded）"
        assert "「3.49.1 實績閉環」暫時無法顯示" not in txt and "「3.49 R2′ 研究副本」暫時無法顯示" not in txt, "分頁出錯（safe_block）"
        return at, txt
    try:
        t = time.time()
        at, txt = one({}, "loop")
        assert "實績驗效閉環" in txt and "每日研究還沒有實績閉環結果" in txt, txt[-800:]
        at, txt = one({"loop_view": "規則"}, "loop")
        assert "不採用" in txt and "10.0%" in txt
        at, txt = one({"loop_view": "調整提案與簽核"}, "loop")
        assert "四級受控調整" in txt and "100:0" in txt
        at, txt = one({"loop_view": "實帳匯入與落差"}, "loop")
        assert "不會上傳" in txt
        at, txt = one({"r349_view": "帳戶壓力預算", "r349_L": "50%"}, "r349")
        assert "可能虧損一半" in txt
        at, txt = one({"r349_view": "帳戶壓力預算", "r349_L": "40%", "r349_mix": "K4 核心衛星：0050 五成＋中線五成"}, "r349")
        assert "衝突" in txt and "35.01%" in txt and "14.99%" in txt and "逼賣帶" in txt and "最低手續費的實際成本" in txt, txt[-2000:]
        at, txt = one({"r349_view": "帳戶壓力預算", "r349_L": "20%", "r349_d": 15.0, "r349_held": 16.0}, "r349")
        assert "10.33%" in txt and "超過上限 5.67 個百分點" in txt                 # 3.49 的驗收照舊
        print(f"AppTest 3.49.1 PASS（{time.time() - t:.0f}s）")
        return {"ok": True}
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
