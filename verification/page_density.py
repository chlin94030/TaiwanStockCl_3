"""頁面有多擠：同一份示範資料、同樣 390 px 寬，量兩個版本的頁長、看得到的字數、數字個數、圖形個數。
收在摺疊裡沒有打開的不算（內容沒有刪，是收起來）。要先各自啟動 App：streamlit run app.py --server.port <埠>
用法：python verification/page_density.py 3.55.0=8597 3.56.0=8598 [輸出.csv]"""
import csv
import sys
import time

from playwright.sync_api import sync_playwright

JS='''()=>{const m=document.querySelector('[data-testid=stMain]');const b=m.querySelector('[data-testid=stMainBlockContainer]')||m;
const vis=e=>{const r=e.getBoundingClientRect(),c=getComputedStyle(e);return r.width>0&&r.height>0&&c.visibility!='hidden'&&c.display!='none'};
let t='';const w=document.createTreeWalker(b,NodeFilter.SHOW_TEXT);while(w.nextNode()){const e=w.currentNode.parentElement;if(!e||['STYLE','SCRIPT'].includes(e.tagName))continue;if(e.closest('details:not([open])')&&!e.closest('summary'))continue;if(vis(e))t+=w.currentNode.textContent.trim()+' '}
return {h:Math.round(b.scrollHeight),chars:t.replace(/\\s/g,'').length,nums:(t.match(/[0-9][0-9.,]*/g)||[]).length,svg:[...b.querySelectorAll('svg')].filter(vis).length,t:t}}'''
rows = []
with sync_playwright() as p:
    b = p.chromium.launch()
    for v, port in (x.split("=") for x in sys.argv[1:] if "=" in x):
        for u, zh in (("", "首頁"), ("picks", "今日選股")):
            c = b.new_context(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True, device_scale_factor=1)
            pg = c.new_page()
            pg.goto(f"http://127.0.0.1:{port}/{u}", timeout=120000)
            pg.wait_for_selector(".kq-tick,.kq-meta", state="attached", timeout=100000)
            time.sleep(9)
            while pg.query_selector("[data-testid=stStatusWidget]"):
                time.sleep(1.5)
            time.sleep(3)
            r = pg.evaluate(JS)
            rows.append({"版本": v, "頁": zh, "頁長（px，390 寬）": r["h"], "看得到的字數": r["chars"], "數字個數": r["nums"], "圖形個數": r["svg"]})
            print(rows[-1], flush=True)
            c.close()
    b.close()
out = [x for x in sys.argv[1:] if x.endswith(".csv")]
if out:
    with open(out[0], "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
