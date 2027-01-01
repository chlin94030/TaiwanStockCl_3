"""每一頁有多少字：同一份示範資料、390 px 寬，量「不點開就看得到」的字數、超過 45 字的長句、圖形個數、頁長；和上一版比，並檢查上限。
使用者 2027-01-01：「大部分頁面太多解釋型文字，文字太多反而不知道重點在哪」。收在摺疊裡沒有打開的不算（內容沒有刪，是收起來）。
要先啟動 App：streamlit run app.py --server.port <埠>
    python verification/text_budget.py 3.56.0=8597 3.57.0=8598 [輸出.csv] [--tabs]        最後一個版本超過上限就回傳 1
--tabs：連每一頁裡面的分頁都點開來量（很多字以前藏在第二個分頁以後，只量打開時那一頁看不出來）；另外檢查手機頁長不超過 TALL。"""
import csv
import sys
import time

from playwright.sync_api import sync_playwright

PAGES = ("", "daily", "sync", "flash", "live", "insight", "market", "world", "chain", "picks", "score", "screens", "rebound", "stock", "us", "etf", "alloc", "validate", "history", "autopilot", "arena", "health", "lab", "guide")
LONG = {"": 220, "picks": 220, "arena": 450, "history": 420, "market": 320, "stock": 700, "guide": 480, "score": 380}                       # 長句總字數上限；沒列的頁一律 260
TAB_LONG, TALL = {"health/報價與來源": 800, "history": 420, "chain/全景圖": 420}, 6000                                                    # 分頁：長句總字數上限（沒列的 360）、手機頁長上限（px）
JS = '''()=>{const m=document.querySelector('[data-testid=stMain]');const b=m.querySelector('[data-testid=stMainBlockContainer]')||m;
const vis=e=>{const r=e.getBoundingClientRect(),c=getComputedStyle(e);return r.width>0&&r.height>0&&c.visibility!='hidden'&&c.display!='none'};
let t='',long=0,n=0;const w=document.createTreeWalker(b,NodeFilter.SHOW_TEXT),seen=new Map();
while(w.nextNode()){const e=w.currentNode.parentElement;if(!e||['STYLE','SCRIPT'].includes(e.tagName))continue;if(e.closest('details:not([open])')&&!e.closest('summary'))continue;if(!vis(e))continue;
const s=w.currentNode.textContent.trim();t+=s+' ';if(e.closest('svg'))continue;const k=e.closest('p,li,td,div,figcaption')||e;seen.set(k,(seen.get(k)||'')+s)}
for(const v of seen.values()){const q=v.replace(/\\s/g,'').length;if(q>=45){long+=q;n++}}
return {h:Math.round(b.scrollHeight),chars:t.replace(/\\s/g,'').length,long:long,n:n,svg:[...b.querySelectorAll('svg')].filter(vis).length}}'''


def settle(pg, w: float) -> None:
    time.sleep(w)
    for _ in range(60):
        if not pg.query_selector("[data-testid=stStatusWidget]"):
            break
        time.sleep(1.5)
    time.sleep(1)


def every_tab(pg, u: str) -> list[tuple[str, dict]]:
    """把這一頁的分頁一個一個點開來量。"""
    names = [t.inner_text().strip() for t in pg.query_selector_all("[data-testid=stMain] [role=tab]") if t.is_visible()]
    out = []
    for t in dict.fromkeys(names):
        try:
            pg.get_by_role("tab", name=t, exact=True).first.click(timeout=8000)
        except Exception:  # noqa: BLE001
            continue
        settle(pg, 1.5)
        out.append((t, pg.evaluate(JS)))
    return out


def main() -> int:
    rows, bad = [], []
    vs = [x.split("=") for x in sys.argv[1:] if "=" in x]
    with sync_playwright() as p:
        b = p.chromium.launch()
        for v, port in vs:
            for u in PAGES:
                c = b.new_context(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True, device_scale_factor=1)
                pg = c.new_page()
                pg.goto(f"http://127.0.0.1:{port}/{u}", timeout=120000)
                pg.wait_for_selector(".kq-tick,.kq-meta", state="attached", timeout=100000)
                settle(pg, 7)
                got = [("", pg.evaluate(JS))] + (every_tab(pg, u) if "--tabs" in sys.argv else [])
                c.close()
                for t, r in got:
                    k = f"{u or 'home'}/{t}" if t else u or "home"
                    cap = LONG.get(u, 260) if not t else TAB_LONG.get(k, TAB_LONG.get(u, max(360, LONG.get(u, 0))))
                    rows.append({"版本": v, "頁": k, "看得到的字": r["chars"], "長句字數": r["long"], "長句": r["n"], "圖形": r["svg"], "頁長（px）": r["h"], "長句上限": cap if v == vs[-1][0] else ""})
                    if v == vs[-1][0] and (r["long"] > cap or t and r["h"] > TALL):
                        bad.append((k, r["long"], cap, r["h"]))
                    print(rows[-1], flush=True)
        b.close()
    out = [x for x in sys.argv[1:] if x.endswith(".csv")]
    if out:
        with open(out[0], "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print("超過上限：", bad or "沒有")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
