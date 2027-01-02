"""v3.57.0 每一頁裡面的分頁也量一次（verification/ui_width.py 只量每頁打開時的那一個分頁）。
用法：python verification/tab_width.py [http://127.0.0.1:8501] [360,768,1024]
檢查：整頁左右晃、圖上的字小於 10 px、輸入框字小於 16 px（iPhone 會自動放大）、橫向滑動的卡片互相疊住、JS 錯誤。"""
import json, re, sys, time
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8501").rstrip("/")
WS = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "360,768,1024").split(",")]
PAGES = ("picks", "chain", "screens", "us", "insight", "stock", "score", "etf", "history", "world")
BASE = re.search(r'JS\s*=\s*"""(.*?)"""', (Path(__file__).with_name("ui_width.py")).read_text(encoding="utf-8"), re.S)[1]
OVER = """()=>{const out=[];document.querySelectorAll('[data-testid=stMain] ol,[data-testid=stMain] ul,[data-testid=stMain] div').forEach(o=>{const c=getComputedStyle(o);if(!/auto|scroll/.test(c.overflowX)||o.scrollWidth<=o.clientWidth+4)return;const k=[...o.children].filter(e=>e.getBoundingClientRect().width>2);let n=0;for(let i=1;i<k.length;i++){const a=k[i-1].getBoundingClientRect(),b=k[i].getBoundingClientRect();if(Math.abs(a.top-b.top)<4&&b.left<a.right-2)n++}if(n)out.push((o.className||o.tagName).toString().slice(0,40)+':'+n)});return out}"""


def settle(pg, w: float) -> None:
    time.sleep(w)
    for _ in range(60):
        if not pg.query_selector("[data-testid=stStatusWidget]"):
            break
        time.sleep(1)
    time.sleep(.8)


bad, n = [], 0
with sync_playwright() as p:
    b = p.chromium.launch()
    for w in WS:
        c = b.new_context(viewport={"width": w, "height": 900}, is_mobile=w < 700, has_touch=True)
        pg, errs = c.new_page(), []
        pg.on("pageerror", lambda e: errs.append(str(e)[:120]))
        for u in PAGES:
            pg.goto(f"{URL}/{u}", timeout=120000)
            pg.wait_for_selector("[data-testid=stMain] [data-testid=stMarkdownContainer]", timeout=60000, state="attached")
            settle(pg, 5)
            tabs = [(not t.evaluate("e=>!!e.closest('[role=tabpanel]')"), t.inner_text().strip()) for t in pg.query_selector_all("[data-testid=stMain] [role=tab]") if t.is_visible()]
            tabs = [t for _, t in sorted(tabs, key=lambda x: x[0])]                               # 第一個分頁裡面的小分頁先點；先換到別的分頁就點不到了
            for t in list(dict.fromkeys(tabs)):
                try:
                    pg.get_by_role("tab", name=t, exact=True).first.click(timeout=8000)
                except Exception as e:  # noqa: BLE001
                    print(w, u, t, "點不到", str(e)[:80], flush=True)
                    bad.append((w, u, t, "點不到"))
                    n += 1
                    continue
                settle(pg, 1.6)
                r, o = pg.evaluate(BASE), pg.evaluate(OVER)
                n += 1
                q = {k: r[k] for k in ("svg", "bad", "inp") if r.get(k)} | ({"over": r["over"]} if r.get("over", 0) > 1 else {}) | ({"疊住": o} if o else {})
                if q:
                    bad.append((w, u, t))
                    print(w, u, t, json.dumps(q, ensure_ascii=False), flush=True)
        if errs:
            bad.append((w, "JS", errs[:3]))
        print(w, "js errors", errs[:3], flush=True)
        c.close()
    b.close()
print(f"{n - len(bad)}／{n} 通過", bad)
raise SystemExit(bool(bad))
