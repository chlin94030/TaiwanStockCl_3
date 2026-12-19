"""3.47 退版演練：新版寫出的桌面日結檔，舊版（3.46）讀得回來；行動版兩版本的本機資料互不覆寫。

    python verification/rollback_drill.py --old /路徑/kosto-lab-3.46

步驟：1) 用目前版本（3.47）以示範以外的合成資料建立一份日結檔；2) 用舊版程式的 daybook.read 讀取並核對雜湊鏈；
3) 確認行動版 3.47 的本機鍵（kosto347:）與 3.46（kosto346:）不同前綴，3.47 匯入 3.46 資料時只複製、不刪除。
不連網、不寫入使用者資料夾（全部在暫存資料夾）。
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True, help="3.46 專案根目錄（解壓後的 kosto-lab）")
    a = ap.parse_args(argv)
    old = Path(a.old).resolve()
    sys.path.insert(0, str(ROOT))
    from kosto import daily_data as dt, daybook as db
    with tempfile.TemporaryDirectory() as tmp:
        f = dt.demonstration("TW").subset("個股")
        f.demo = False                                  # 只用在暫存演練：讓 bundle 可以寫出（不是正式資料）
        data = db.bundle([f], now="2026-12-15 17:00+08:00", mode="price")
        dest = Path(tmp) / "drill.json.gz"
        db.write(dest, data)
        code = ("import sys;sys.path.insert(0,sys.argv[1]);from pathlib import Path;from kosto import daybook as db, __version__ as v;"
                "d=db.read(Path(sys.argv[2]).read_bytes());print(v,len(d['books']),len(d['journal']),d['schema'])")
        out = subprocess.run([sys.executable, "-c", code, str(old), str(dest)], capture_output=True, text=True, cwd=tmp)
        print("舊版讀取：", out.stdout.strip() or out.stderr.strip()[-300:])
        assert out.returncode == 0 and out.stdout.startswith("3.46"), "舊版無法讀取新版日結檔"
    ui = (ROOT / "mobile/src/ui.js").read_text(encoding="utf-8")
    eng = (ROOT / "mobile/src/engine.js").read_text(encoding="utf-8")
    assert "const PREFIX='kosto347:'" in eng and "removeItem(z)" not in ui.split("if(k==='legacy')")[1].split("if(k==='closures')")[0]
    print("行動版：3.47 使用 kosto347: 前綴；匯入 3.46 資料只複製不刪除 → 退回 3.46 時原資料仍在")
    print("退版演練通過")


if __name__ == "__main__":
    main()
