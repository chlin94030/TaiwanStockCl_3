"""3.48 桌面頁面冒煙測試（Streamlit AppTest，示範資料，不連網）：

* 預設首頁回到 KOSTO 原導覽（不再直接進入每日決策單頁）。
* 「選股 → 今日選股」頁內切到「每日決策（手機同步）」（不新增頁面）、沒有例外，卡片有個股現行細節（風度、均線、多空力道、RSI、停損參考）。
* 「選股 → 綜合評分排名」有今日決策（最多 3 檔或空手）、合格原因與驗證表。
    python verification/apptest_348.py [輸出資料夾]
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def render(page: str, demo_desk: bool = False, timeout: int = 900):
    from streamlit.testing.v1 import AppTest
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    src = src.replace('url_path="home", default=True', 'url_path="home"').replace(f'url_path="{page}")', f'url_path="{page}", default=True)')
    tmp = ROOT / f"_at_{page}.py"
    tmp.write_text(src, encoding="utf-8")
    try:
        at = AppTest.from_file(str(tmp), default_timeout=timeout)
        at.session_state["demo"] = True
        if demo_desk:
            at.session_state["_show_demo"] = True
            at.session_state["picks_view"] = "每日決策（手機同步）"
        t = time.time()
        at.run()
        return at, time.time() - t
    finally:
        tmp.unlink(missing_ok=True)


def text_of(at) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    try:
        parts += [h.proto.body for h in at.get("html")]
    except Exception:  # noqa: BLE001
        pass
    return "\n".join(str(p) for p in parts)


def main(out: Path | None = None) -> dict:
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    res = {}
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert 'os.environ.get("KOSTO_DESK_ONLY") == "1"' in src and "歷史研究工具 · 這裡的模型" not in src
    for page, demo_desk, need in (("picks", True, ("母池風度", "多空力道", "RSI(14)", "60日位置", "停損參考", "研究分", "chip solid")),
                                  ("score", False, ("今日決策", "最多 3 檔", "高分但這次不選", "開發期：五種門檻", "綜合分"))):
        at, sec = render(page, demo_desk)
        errs = [e.message[:400] for e in at.exception]
        txt = text_of(at)
        miss = [k for k in need if k not in txt]
        res[page] = {"seconds": round(sec, 1), "exceptions": errs, "missing": miss}
        print(page, f"{sec:.0f}s", "exceptions", errs, "missing", miss, flush=True)
        if out:
            out.mkdir(parents=True, exist_ok=True)
            (out / f"apptest_{page}.txt").write_text(txt, encoding="utf-8")
        assert not errs and not miss, (page, errs, miss)
    print("AppTest 3.48 PASS")
    return res


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
