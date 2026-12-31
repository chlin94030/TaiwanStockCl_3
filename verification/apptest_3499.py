"""3.49.9 桌面冒煙測試（Streamlit AppTest，合成研究結果 artifacts/，不連外部行情）：扣成本的照名單操作、規則靈敏度、因子前段、B1c 公布時點、前瞻紀錄保全、美股第五輪與前瞻結算。
    python verification/apptest_3499.py            # 需要先有 artifacts/（python cli.py demo --stocks 300 --seed 7）
"""
from __future__ import annotations

import os
import re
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
        p = ROOT / f"_at_{url}3499.py"
        s = src if url == "home" else src.replace('url_path="home", default=True', 'url_path="home"').replace(f'url_path="{url}")', f'url_path="{url}", default=True)')
        assert url == "home" or s != src, url
        s = s.replace('CUR_PAGE = getattr(_nav, "url_path", "") or "home"', f'CUR_PAGE = "{url}"')                       # 測試工具把這一頁當預設頁，網址是空的；告訴它現在是哪一頁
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
        _, x = page("validate")
        for w in ("這些規則有多靈敏", "三年內停用", "前一成減母池：開發期", "＋公布時點", "開盤前預測封存", "扣成本"):
            assert w in x, w
        at, x = page("health")
        assert "前瞻紀錄保全" in x and "正式名單" in x and "最近備份" in x
        next(b for b in at.button if b.key == "vault_btn").click()
        at.run()
        assert not at.exception and at.session_state["vault_raw"][:2] == b"\x1f\x8b"
        from kosto import vault as VT
        a, h = VT.unpack(at.session_state["vault_raw"])
        assert h["counts"]["picks_log"] == len(a["picks_log"]) > 0
        from kosto.us import view as UV
        a, b = UV.round5_html()
        assert "沒有通過" in a and a.count("沒有通過") == 5 and b.count("不支持") == 4
        # 版面：3.49.9 是封面、蛋盒、開版、前兩名的研究短評；3.52.0 使用者要求拿掉插圖，改查一句結論、四格、每一檔的理由（不只前兩名）
        at, x = page("home")
        assert "class='kd-hd" in x and "離年線" in x and x.count("<details class='lx-r'>") >= 2 and x.count("<div class='hs'>什麼情況算看錯") == x.count("<details class='lx-r'>")
        import json
        from kosto import openers
        for u in ("picks", "market"):
            _, x = page(u)
            want = r"<h1>\d\d/\d\d 的中線名單（回顧）</h1>" if u == "picks" else f"<h1>{openers.PAGES[u][2]}</h1>"          # v3.50.0 今日選股的標題改成名單日期（過期時不能還寫「今天的名單」）
            assert re.search(want, x) and x.count("<h1>") == 1, u
        at, x = page("stock")
        tk = [str(o).split()[0] for o in at.selectbox(key="diag_sel").options]
        seen = {"續抱": 0, "新入": 0, "未入選": 0, "名次": 0, "不排它的名次": 0, "沒有評分": 0}
        for t in tk[:: max(1, len(tk) // 40)]:                       # 四十檔：名單內、名單外、被風控擋下、不在股票池，都要寫得出來
            at.selectbox(key="diag_sel").set_value(t)
            at.run()
            x = text_of(at)
            assert not at.exception and "暫時無法顯示" not in x and x.count("class='kd-bd one'") == 1, (t, [e.message[:200] for e in at.exception], x[max(0, x.find("暫時無法顯示") - 200):][:400] if "暫時無法顯示" in x else "")
            n = x[x.index("class='kd-bd one'"):][:9000]
            assert "nan" not in n and "None" not in n and "目標價" not in n, t
            for k in seen:
                seen[k] += k in n
        assert seen["未入選"] and seen["沒有評分"] + seen["不排它的名次"], seen
        print("研究短評", json.dumps(seen, ensure_ascii=False))
        return {"ok": True, "seconds": round(time.time() - t0)}
    finally:
        for p in made:
            p.unlink(missing_ok=True)


if __name__ == "__main__":
    print(main())
    print("PASS apptest_3499")
