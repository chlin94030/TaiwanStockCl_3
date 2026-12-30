"""逐頁量測手機與平板：21 頁有沒有把整頁撐寬、沒有名稱的按鈕、太小的字、JS 錯誤。
v3.49.9：360 寬與 390 寬加大字。v3.50.0（RC16 T14）：再加 430、768、820 加大字、1024。
v3.51.0：再量圖上的字「實際顯示」多大（CSS 字級 × 圖縮小的比例）；以前只看 CSS 字級，手機把整張圖縮小也看不出來。小於 10 px 算不過。
    先啟動 App（streamlit run app.py --server.port 8599），再執行：python verification/ui_width.py [http://127.0.0.1:8599] [頁面,…]
需要 Playwright；不在自動測試裡。任何一頁超出寬度就以非 0 結束。
v3.55.0：環境變數 KOSTO_ENGINE=webkit 用 Safari 的引擎跑（要先 playwright install webkit；autopilot.yml 的 webkit 工作會做）；觸控裝置的輸入框小於 16 px 也算不過（iPhone 會自己放大）。"""
import json
import os
import sys
import time

from playwright.sync_api import sync_playwright
URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8599"
P = sys.argv[2].split(",") if len(sys.argv) > 2 else ["home", "daily", "picks", "stock", "score", "etf", "validate", "history", "autopilot", "arena", "alloc", "rebound", "live", "market", "chain", "world", "us", "insight", "screens", "flash", "lab", "health", "guide", "sync"]
JS="""()=>{const W=document.documentElement.clientWidth;const main=document.querySelector('[data-testid=stMain]')||document.body;
const over=main.scrollWidth-main.clientWidth;const bad=[];
document.querySelectorAll('[data-testid=stMain] *').forEach(e=>{const r=e.getBoundingClientRect();if(r.width>0&&r.right>W+2&&r.left<W){let p=e.parentElement,sc=false;while(p&&p!==main){const s=getComputedStyle(p).overflowX;if(s==='auto'||s==='scroll'||s==='hidden'){sc=true;break}p=p.parentElement}if(!sc)bad.push((e.className||e.tagName).toString().slice(0,50)+':'+Math.round(r.right-W))}});
const small=[];document.querySelectorAll('[data-testid=stMain] button,[data-testid=stMain] a').forEach(e=>{const r=e.getBoundingClientRect();if(r.width>0&&r.height>0&&(r.height<30)&&getComputedStyle(e).display!=='inline')small.push((e.innerText||e.getAttribute('aria-label')||'').slice(0,18)+':'+Math.round(r.height))});
const noname=[...document.querySelectorAll('[data-testid=stMain] button')].filter(e=>!(e.innerText||'').trim()&&!e.getAttribute('aria-label')&&!e.title).length;
const tiny=new Set();document.querySelectorAll('[data-testid=stMain] *').forEach(e=>{if(e.childNodes.length&&[...e.childNodes].some(n=>n.nodeType===3&&n.textContent.trim())){const f=parseFloat(getComputedStyle(e).fontSize);if(f<11)tiny.add((e.className||e.tagName).toString().slice(0,30)+':'+f)}});
const svg=[];document.querySelectorAll('[data-testid=stMain] svg').forEach(s=>{const v=s.viewBox&&s.viewBox.baseVal,r=s.getBoundingClientRect();if(!v||!v.width||r.width<60||r.height<30)return;const k=r.width/v.width;let m=99,n='';s.querySelectorAll('text').forEach(t=>{if(t.closest('.hv')||!t.textContent.trim())return;const f=parseFloat(getComputedStyle(t).fontSize)*k;if(f<m){m=f;n=t.textContent.trim().slice(0,10)}});if(m<10)svg.push(n+':'+m.toFixed(1))});
const small16=[...new Set([...document.querySelectorAll('[data-testid=stMain] input,[data-testid=stMain] textarea')].filter(e=>e.getBoundingClientRect().width>40&&['checkbox','radio','range'].indexOf(e.type)<0&&parseFloat(getComputedStyle(e).fontSize)<16).map(e=>(e.getAttribute('aria-label')||e.type).slice(0,16)+':'+getComputedStyle(e).fontSize))];
return {inp:small16.slice(0,6),svg:svg.slice(0,6),over,bad:[...new Set(bad)].slice(0,6),small:[...new Set(small)].slice(0,8),noname,tiny:[...tiny].slice(0,6)}}"""
out={}
with sync_playwright() as p:
    b=getattr(p, os.environ.get("KOSTO_ENGINE") or "chromium").launch()
    for name,vp,scale in (("360",{"width":360,"height":780},1),("390大字",{'width':390,'height':844},1.35),("430",{"width":430,"height":932},1),("768",{"width":768,"height":1024},1),("820大字",{"width":820,"height":1180},1.35),("1024",{"width":1024,"height":1366},1)):
        c=b.new_context(viewport=vp,device_scale_factor=1,is_mobile=vp["width"]<700,has_touch=True); pg=c.new_page(); errs=[]
        pg.on('pageerror',lambda e:errs.append(str(e)[:120]))
        for u in P:
            try:
                pg.goto(f'{URL}/{"" if u == "home" else u}',timeout=120000); pg.wait_for_selector('[data-testid=stMain] [data-testid=stMarkdownContainer]',timeout=60000,state='attached'); time.sleep(6)
                for _ in range(60):
                    if not pg.query_selector('[data-testid=stStatusWidget]'): break
                    time.sleep(1)
                time.sleep(1.5)
                if scale!=1: pg.add_style_tag(content=f'html{{font-size:{16*scale}px!important}}'); time.sleep(.5)
                r=pg.evaluate(JS)
            except Exception as e: r={'err':str(e)[:150]}
            out[f'{name}/{u or "home"}']=r
            if r.get('err') or r.get('over',0)>1 or r.get('bad') or r.get('svg') or r.get('inp') or r.get('noname') or r.get('tiny'): print(name,u or 'home',json.dumps(r,ensure_ascii=False)[:420],flush=True)
        print(name,'js errors',errs[:3]); c.close()
    b.close()
bad = [k for k, r in out.items() if r.get('err') or r.get('over', 0) > 1 or r.get('bad') or r.get('svg') or r.get('inp')]
print(f'{len(out) - len(bad)}／{len(out)} 通過', bad)
raise SystemExit(bool(bad))
