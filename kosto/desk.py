"""KOSTO Daily, responsive Streamlit view over one immutable snapshot per context."""
from __future__ import annotations
from pathlib import Path
import os,json,io,html,math,time
import streamlit as st
import pandas as pd
from . import daily_data as data, daily_model as model, daybook, decision, __version__
from .sessions import clock,trading
from .daily_data import LABELS,DEFAULT

SS=st.session_state
MENU=["今日","找標的","市場","組合","驗效"]
ROOT=Path(__file__).resolve().parents[1]
ROUTES={"home":0,"daily":0,"picks":1,"score":1,"screens":1,"stock":1,"rebound":1,"us":1,"etf":1,
        "live":2,"flash":2,"sync":2,"insight":2,"market":2,"world":2,"chain":2,"alloc":3,
        "validate":4,"arena":4,"health":4,"lab":4,"guide":4}
def esc(v):return html.escape(str(v),quote=True)
SHOW={"產業及跨市":"同業動能"}                              # v3.50.0 只改顯示：這一族實際只有同產業 20 日平均報酬。內部鍵不動，前瞻紀錄與手機版的識別碼才接得上
def zh(v):
    v=str(v)
    for a,b in SHOW.items():v=v.replace(a,b)
    return v
def stale(s,now=None):
    """這份名單是不是過期。台股 18:00 前還不要求今天的資料（每日研究 15:13 起才開始）；美股容許晚一個交易日（每日研究在台北下午才跑）。"""
    from datetime import date,timedelta
    m=s["scope"].split("_")[0];c=clock(m,now);e=c["asof"]
    if not e:return False
    if m!="TW" or c["phase"]=="盤後" and c["time"].hour<18:
        d=date.fromisoformat(e)-timedelta(days=1)
        while not trading(m,d,strict=False):d-=timedelta(days=1)
        e=str(d)
    return str(s["asof"])<e
def off():return bool(SS.get("_desk_stale"))
def num(n,k=1):return "—" if n is None or not math.isfinite(n) else f"{n:,.{k}f}"
def pct(n):return "—" if n is None or not math.isfinite(n) else f"{n:+.2%}"
def chip(t,c=""):return f'<span class="chip {c}">{esc(t)}</span>'
def markup(t):st.html(t)
def rich(t):
    """含 SVG 的卡片：st.html 會濾掉 SVG，改用 st.markdown（先壓成一行，避免被當成 Markdown 程式碼區塊）。"""
    st.markdown(" ".join(t.split()),unsafe_allow_html=True)
def title(t,n=""):markup(f'<div class="sect"><span>{esc(t)}</span><small>{esc(n)}</small></div>')
def line(a,b):return f'<div class="kv"><span>{esc(a)}</span><b>{esc(b)}</b></div>'
def info(t):markup(f'<div class="note">{esc(t)}</div>')
def spark(p):
    v=[x for x in p if x is not None]
    if len(v)<2:return ""
    a=min(v);r=max(v)-a or 1
    color=UP if v[-1]>=v[0] else DOWN
    n=len(p);pts=[]
    for k,y in enumerate(p):
        if y is not None:pts.append(f"{100*k/(n-1):.2f},{40-36*(y-a)/r:.2f}")
    base=40-36*(v[0]-a)/r
    return ('<svg class="spark" viewBox="0 0 100 42" preserveAspectRatio="none" role="img" aria-label="近三十日還原收盤走勢">'
            f'<line x1="0" x2="100" y1="{base:.2f}" y2="{base:.2f}" stroke="var(--muted)" stroke-dasharray="2 2" stroke-width=".6" vector-effect="non-scaling-stroke"/>'
            f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="1.8" vector-effect="non-scaling-stroke"/></svg>')

UP,DOWN="#d3262f","#12804a"
WIND={"強風":"#2552aa","亂流":"#8a5a00","陣風":"#1f3f8f","無風":"#586480"}
def updown(x):return "var(--muted)" if x is None or not math.isfinite(x) or x==0 else UP if x>0 else DOWN

def css(standalone=True):
    """3.48：改用 KOSTO 原本的主題（kosto/ui.py 的變數；深色海軍藍＋金色字標、紅漲綠跌）。嵌在 KOSTO 導覽裡時不改整頁背景。"""
    from . import ui
    if standalone:
        st.html(ui.css(True))
    st.html("""<style>
    .mast,.sect,.kv,.flexrow{display:flex;align-items:center;justify-content:space-between;gap:10px}
    .mast{background:var(--panel2);border:1px solid var(--line);border-radius:12px;padding:10px 16px;margin-bottom:6px}
    .mast .brand{font-weight:800;font-size:19px;color:var(--accent);letter-spacing:4px}.mast .brand i{font-style:normal;color:var(--muted);letter-spacing:1px;font-size:13px;margin-left:8px;font-weight:500}
    .mast small,.sect small,.sub,.kv span,.dim{color:var(--muted);font-size:12.5px;font-weight:450;line-height:1.5}
    .sect{margin:14px 0 2px;justify-content:flex-start}.sect span{font-size:17px;font-weight:700;color:var(--strong);padding-left:10px;border-left:3px solid var(--accent);line-height:1.15}
    .hero{background:var(--panel);border:1px solid var(--line);border-left:4px solid var(--accent);border-radius:12px;padding:14px 18px;line-height:1.6}
    .hero h2{font-size:clamp(21px,2.6vw,27px);font-weight:800;color:var(--strong);margin:0!important;padding:6px 0 4px!important}
    .hero p{font-size:14.5px;margin:2px 0;color:var(--text)}.hero .sub{color:var(--muted)}
    .box{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:8px 16px;box-shadow:var(--shadow)}
    .note{border-radius:10px;padding:9px 14px;font-size:13.5px;background:var(--ybg);color:var(--ytx);border:1px solid var(--yline)}
    .chip{display:inline-block;font-size:12px;font-weight:600;padding:2px 9px;border-radius:999px;color:var(--gtx);background:var(--gbg);border:1px solid var(--gline);white-space:nowrap}
    .chip.warm{color:var(--ytx);background:var(--ybg);border-color:var(--yline)}.chip.gray{color:var(--tagtx);background:var(--tagbg);border-color:var(--tagline)}
    .chip.up{color:var(--up);background:color-mix(in srgb,var(--up) 12%,transparent);border-color:color-mix(in srgb,var(--up) 45%,transparent)}
    .chip.dn{color:var(--dn);background:color-mix(in srgb,var(--dn) 12%,transparent);border-color:color-mix(in srgb,var(--dn) 45%,transparent)}
    .chip.solid{color:#fff;border:0}
    .kv{padding:7px 0;font-size:13.5px;border-bottom:1px dashed var(--line)}.kv:last-child{border:none}
    .kv b{text-align:right;font-variant-numeric:tabular-nums;font-weight:600;color:var(--strong)}
    .kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
    .kpis>div{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:10px 14px}
    .kpis b{font-size:22px;display:block;font-weight:700;color:var(--strong);font-variant-numeric:tabular-nums}.kpis small{font-size:12px;color:var(--muted)}
    .tile{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:11px 13px;box-shadow:var(--shadow);line-height:1.45}
    .tile.pick{border-color:color-mix(in srgb,var(--accent) 60%,var(--line))}
    .tile .top{display:flex;justify-content:space-between;gap:8px;align-items:flex-start}
    .tile .name{font-size:15.5px;font-weight:700;color:var(--strong)}.tile .code{color:var(--accent);font-weight:600;font-variant-numeric:tabular-nums;margin-left:6px}
    .tile .px{font-size:26px;font-weight:800;font-variant-numeric:tabular-nums;line-height:1.1;margin-top:4px}
    .tile .chg{font-size:13px;font-weight:600;font-variant-numeric:tabular-nums}
    .tile .point{font-size:24px;font-weight:800;color:var(--accent);text-align:right;line-height:1.05}.tile .point small{display:block;font-size:12px;color:var(--muted);font-weight:500}
    .tile .tags{display:flex;flex-wrap:wrap;gap:5px;margin:7px 0 3px}
    .tile .why{font-size:12.5px;color:var(--text);margin-top:6px}
    .dgrid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:4px 10px;margin-top:7px;font-size:12px;color:var(--muted)}
    .dgrid b{display:block;font-size:14px;color:var(--strong);font-variant-numeric:tabular-nums}
    .levels{display:flex;flex-wrap:wrap;gap:4px 14px;margin-top:7px;font-size:12px;color:var(--muted)}.levels b{color:var(--strong);font-variant-numeric:tabular-nums}
    .spark{width:100%;height:46px;margin-top:6px}
    .wstrip{display:flex;flex-wrap:wrap;gap:14px;align-items:center;background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:10px 14px}
    .wstrip i{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:2px}
    .bars{display:grid;grid-template-columns:102px 1fr 64px;align-items:center;gap:10px;padding:6px 0;font-size:13.5px}
    .bar{position:relative;background:var(--track);border-radius:5px;height:11px}
    .bar>span{position:absolute;height:11px;border-radius:3px}
    .bar:after{content:"";position:absolute;top:-3px;left:50%;width:1px;background:var(--muted);height:17px}
    @media(max-width:640px){.kpis>div{padding:8px}.kpis b{font-size:17px}.tile .px{font-size:22px}.dgrid{font-size:12px}.hero{padding:12px}}
    /* v3.50.0 和其他頁同一套版式：粗線分段、沒有圓角卡片、數字用 Archivo、說明用楷體 */
    .mast{background:none;border:0;border-top:5px solid var(--ink);border-radius:0;padding:12px 0 6px;margin:6px 0 0}.mast .brand{letter-spacing:0;font-size:19px;font-weight:900;color:var(--ink)}.mast small{font-family:var(--kai);font-size:15px;text-align:right}
    .sect{border-top:1px solid var(--ink);margin:30px 0 8px;padding-top:12px;justify-content:space-between;align-items:baseline;flex-wrap:wrap}.sect span{border-left:0;padding-left:0;font-size:25px;font-weight:900;color:var(--ink);letter-spacing:-.01em}.sect small{font-family:var(--kai);font-size:15.5px}
    .hero{background:none;border:0;border-radius:0;padding:14px 0 6px}.hero .sub{font-family:var(--kai);font-size:16px}.hero h2{font-size:clamp(30px,4vw,54px);font-weight:900;color:var(--ink);letter-spacing:-.02em;line-height:1.14;padding:4px 0 8px!important}.hero p{font-family:var(--kai);font-size:18px;line-height:1.6;max-width:44em}
    .box{background:none;border:0;border-top:1px solid var(--ink);border-bottom:1px solid var(--ink);border-radius:0;box-shadow:none;padding:0}.kv{border-bottom:1px solid var(--line2);padding:9px 0;font-size:14.5px}.kv span{font-size:14px}.kv b{color:var(--ink)}
    .note{border:0;border-radius:0;background:var(--ybg);font-size:14.5px;padding:10px 14px}.chip{border-radius:0;font-weight:700}
    .kpis{gap:0 28px;margin:22px 0 6px}.kpis>div{background:none;border:0;border-top:3px solid var(--ink);border-radius:0;padding:10px 0 4px}.kpis small{font-family:var(--kai);font-size:15px}.kpis b{font:900 clamp(26px,3.4vw,46px)/1.05 'Archivo',var(--sans);letter-spacing:-.03em;color:var(--ink);margin-top:4px}
    .tile,.tile.pick{background:none;border:0;border-top:3px solid var(--ink);border-radius:0;box-shadow:none;padding:14px 0 8px}.tile .name{font-size:22px;font-weight:900;color:var(--ink)}.tile .code{color:var(--muted);font-weight:600;font-size:14px}.tile .px{font:900 34px/1.05 'Archivo',var(--sans);letter-spacing:-.03em;margin-top:8px}.tile .point{font:900 46px/.9 'Archivo',var(--sans);letter-spacing:-.04em;color:var(--ink)}.tile .point{flex:none}.tile .point small{font:400 14px/1.4 var(--kai);font-size:14px!important;letter-spacing:0;margin-top:6px;white-space:nowrap}
    .tile .why{font-size:14px;line-height:1.6;border-top:1px solid var(--line2);margin-top:10px;padding-top:9px}.dgrid{gap:8px 14px;border-top:1px solid var(--line2);margin-top:10px;padding-top:10px;font-size:12.5px}.dgrid b{font:700 17px/1.3 'Archivo',var(--sans);color:var(--ink)}.levels{border-top:1px solid var(--line2);margin-top:10px;padding-top:9px;font-size:13px}
    .wstrip{background:none;border:0;border-bottom:1px solid var(--line);border-radius:0;padding:10px 0 14px;gap:10px 16px}.wstrip i{width:13px;height:20px;border-radius:0;margin-right:2px}.wstrip .dim{font-family:var(--kai);font-size:15px}
    .bar{border-radius:0;height:14px;background:none;border-bottom:1px solid var(--line2)}.bar>span{border-radius:0;height:14px}.bar:after{background:var(--ink);top:-2px;height:18px}
    @media(max-width:640px){.sect small,.mast small{text-align:left}.mast{display:block}.mast small{display:block;margin-top:3px}.kpis{gap:0 16px}.kpis b{font-size:25px}.tile .px{font-size:30px}.tile .point{font-size:40px}.hero p{font-size:17px}}
    </style>""")

def kpi(items):
    markup('<div class="kpis">'+''.join(f'<div><small>{esc(k)}</small><b>{esc(v)}</b></div>' for k,v in items)+'</div>')

def hero(label,heading,detail):
    markup(f'<div class="hero"><div class="sub">{esc(label)}</div><h2>{esc(heading)}</h2><p>{esc(detail)}</p></div>')

def secret(k):
    try:return st.secrets.get(k,os.getenv(k,""))
    except Exception:return os.getenv(k,"")

@st.cache_data(ttl=300,show_spinner=False,max_entries=4)
def read_asset(path,stamp):
    return daybook.read(Path(path).read_bytes())

@st.cache_data(ttl=300,max_entries=4,show_spinner=False)
def remote(repo,market,token):
    from .remote import fetch_asset,RESEARCH_TAG
    return daybook.read(fetch_asset(repo,RESEARCH_TAG,f"daily-{market}.json.gz",token or None,timeout=20))

@st.cache_data(ttl=1800,max_entries=3,show_spinner=False)
def native(m,path,stamp):
    from daily import local_feeds
    return local_feeds(m,path)

@st.cache_data(show_spinner=False,max_entries=12)
def sample(scope,group,h):
    return model.run(data.demonstration(scope).subset(group),h)

def reset():
    for k in list(SS):
        if k.startswith(("_loaded_","_screen_","_quote_","_csv_","_chosen_")):SS.pop(k,None)
    SS.pop("_show_demo",None)
    read_asset.clear();native.clear();remote.clear()

def menu(embedded=False):
    if embedded:
        route=SS.get("_route","home")
    else:
        def noop():pass
        links=[]
        for k in ROUTES:
            links.append(st.Page(noop,title=k,url_path=k,default=k=="home"))
        pg=st.navigation(links,position="hidden")
        route=pg.url_path or "home"
    if SS.get("_route")!=route or "nav" not in SS:
        SS["_route"]=route
        SS["nav"]=MENU[ROUTES.get(route,0)]
        if route in ("us","etf"):SS["market"]="美股" if route=="us" else "台股 ETF"
    if "market" not in SS:SS["market"]="台股"
    def retain(k,default):
        if SS.get(k) is None:SS[k]=SS.get("_last_"+k,default)
        else:SS["_last_"+k]=SS[k]
    nowpage=st.segmented_control("功能",MENU,default=None,key="nav",on_change=retain,args=("nav","今日"),label_visibility="collapsed",width="stretch") or MENU[0]
    scope=st.segmented_control("市場",list(LABELS.values()),default=None,key="market",on_change=retain,args=("market","台股"),label_visibility="collapsed",width="stretch") or "台股"
    scope=next(k for k,v in LABELS.items() if v==scope)
    hs=[20,60,120] if "ETF" in scope else [5,20,60]
    period_key="period_"+str("ETF" in scope)
    if period_key not in SS:SS[period_key]=SS.get("_last_"+period_key,hs[1])
    h=st.segmented_control("持有期間",hs,format_func=lambda x:f"{x} 日",default=None,key=period_key,on_change=retain,args=(period_key,hs[1]),label_visibility="collapsed",width="stretch") or hs[1]
    return nowpage,scope,h

def source_box(scope):
    m=scope.split("_")[0]
    handle="_loaded_"+scope
    saved=SS.get(handle)
    if not saved and SS.get("_show_demo"):saved=("教學模擬",None)
    from .setup_page import detect_repo
    repo=detect_repo(secret("GITHUB_REPO"))[0]
    folder=ROOT/"artifacts"
    dest=folder/f"desk-{scope}.json.gz"
    files=[dest,folder/f"import-{scope}.json.gz",folder/f"daily-{m}.json.gz",folder/f"watch-{m}.json.gz"]
    local=sorted([p for p in files if p.is_file()],key=lambda p:-p.stat().st_mtime_ns)
    raw=ROOT/"artifacts"/("bundle.npz" if m=="TW" else "us_bundle.pkl.gz")
    available=bool(local or raw.is_file() or repo)
    if not saved and not available:
        hero("首次使用  /  "+LABELS[scope],"先選擇今天的資料來源","可取得自選清單日線、匯入自己的檔案，或用離線範例試看。資料不足時不產生模擬配置。")
    src_name=saved[0] if saved else "封存日報" if local else "每日資料包" if available else "尚未載入"
    with st.expander("資料來源與更新　·　"+src_name,expanded=not saved and not available):
        if not saved and len(local)>1:
            choice=st.selectbox("選擇本機日結檔",[p.name for p in local],key="_chosen_"+scope)
            local=[p for p in local if p.name==choice]
        if st.button("開啟離線教學",key="learn",width="stretch"):
            SS["_show_demo"]=True;SS[handle]=("教學模擬",None);st.rerun()
        st.caption("教學使用虛擬公司及合成走勢。正式排名可由自選池、CSV 或日結排程產生。")
        with st.form("watch_"+scope):
            text=st.text_area("自選觀察池 · 最多 80 檔",DEFAULT[scope],height=88)
            years=st.selectbox("自選日線年數（長期驗效可選較長區間）",[5,10,18],key="years_"+scope)
            st.caption("僅送出上述代碼至 Yahoo Finance，不含帳戶。公開日線可能延遲，台股上櫃請用 .TWO。")
            if st.form_submit_button("取得最新完整日線",type="primary",width="stretch"):
                try:
                    with st.spinner("下載日線與檢查交易日…"):
                        rawcsv,bad=data.fetch_watch(scope,text,years)
                        feed=data.csv_feed(io.BytesIO(rawcsv),scope,"Yahoo Finance · 自選日線 "+str(years)+" 年",failed=bad)
                    SS[handle]=("自選日線",feed)
                    SS["_csv_"+scope]=rawcsv
                    st.rerun()
                except Exception as ex:st.error("更新失敗，未替換資料。"+str(ex)[:170])
        if SS.get("_csv_"+scope):
            st.download_button("另存自選日線",SS["_csv_"+scope],file_name=scope+"_bars.csv",mime="text/csv")
        f=st.file_uploader("匯入日線 CSV · 代號請保留前導零",type=["csv"],key="upload_"+scope)
        if f is not None and st.button("檢查並載入 CSV",key="read_csv"):
            try:
                SS[handle]=("匯入檔案",data.csv_feed(io.BytesIO(f.getvalue()),scope));st.rerun()
            except Exception as ex:st.error("未載入。"+str(ex)[:180])
        st.caption("欄位需有 date、ticker、open、close、adj、amount。基金請補 group 分類。附加因子請用逐欄可知時點 <欄位>_available_at（含時區，3.47）；"
                   "只有單一 known_at 的多因子檔案可以看排名，但不進前瞻驗效。格式見 docs/v347/README.md。")
        if saved and isinstance(saved[1],data.Feed) and not saved[1].demo:
            if os.environ.get("KOSTO_LOCAL_DESK")=="1":
                st.caption("本機日結會保存目前市場的研究名單與評分，不含持股。請在收盤更新後、下個交易日開盤前執行。")
                if st.button("封存今日並結算到期名單",key="save_"+scope,width="stretch"):
                    try:
                        from daily import save
                        with st.spinner("核對交易日期、寫入各期間日結…"):
                            result=save([saved[1]],dest)
                        SS[handle]=("本機日結",result)
                        SS.pop("_chosen_"+scope,None)
                        SS["_receipt_"+scope]=True
                        st.rerun()
                    except Exception as ex:st.error("日結未完成。"+str(ex)[:190])
            else:
                st.caption("目前為暫存試看。自動驗效使用日結排程，本機一鍵啟動版另有手動封存按鈕。")
        if st.button("重讀日結資料與清除暫存",width="stretch"):
            reset();st.rerun()
    if saved:return saved
    if not available:return None,None
    with st.spinner("載入日結資料…"):
        errors=[]
        for path in local:
            try:
                book=read_asset(str(path),path.stat().st_mtime_ns)
                if any(s["scope"]==scope for s in book["books"].values()):return "封存日報",book
            except Exception as ex:errors.append("日報無法驗證 "+type(ex).__name__)
        if repo:
            try:return "雲端日報",remote(repo,m,secret("GITHUB_TOKEN"))
            except Exception as ex:errors.append("雲端日報未就緒 "+type(ex).__name__)
        if raw.is_file():
            try:
                for feed in native(m,str(raw),raw.stat().st_mtime_ns):
                    if feed.scope==scope:return "本機日線",feed
            except Exception as ex:errors.append("本機資料包無法載入 "+type(ex).__name__)
        st.warning("／".join(errors) or "資料包沒有目前市場的完整日線")
        st.caption("可展開「資料來源與更新」，用自選池或 CSV 先進行研究。")
    return None,None

def select_book(scope,h,kind,v):
    if not kind:return None
    if kind=="教學模擬":groups=["成長型","收益型"] if "ETF" in scope else ["個股"]
    elif isinstance(v,dict):
        groups=sorted({z["group"] for z in v["books"].values() if z["scope"]==scope and z["h"]==h})
        if not groups:
            st.warning("目前日報無這個市場或期間。可展開資料來源匯入。")
            return None
    else:groups=sorted({z["group"] for z in v.info.values()})
    if not groups:return None
    group=st.selectbox("ETF 僅在相同分類內比較",groups,key="cat_"+scope) if "ETF" in scope else groups[0]
    if kind=="教學模擬":return sample(scope,group,h)
    if isinstance(v,dict):
        return next(z for z in v["books"].values() if z["scope"]==scope and z["group"]==group and z["h"]==h)
    key=(scope,h,group,v.stamp,v.asof,clock(v.market)["asof"])
    cache=SS.get("_screen_"+scope,{})
    if cache.get("key")!=key:
        with st.spinner("計算排名與不重疊期間的歷史檢查…"):
            cache={"key":key,"book":model.run(v.subset(group),h)}
            SS["_screen_"+scope]=cache
    return cache["book"]


def accountbox(m,demo):
    key="_acct_"+m+str(demo)
    if key not in SS:SS[key]=decision.account(capital=1_000_000 if m=="TW" else 30_000)
    ac=SS[key]
    with st.expander("持股與風險預算　·　"+("已套用情境" if ac["positions"] else "尚未輸入持股")):
        st.caption("只保留於本次連線。請將全部持股依同一幣別估值後填入占總資產百分比。台、美股情境分開保存，跨市場曝險請在兩份情境中均列入。")
        with st.form("account"+key):
            cap=st.number_input("帳戶資產（"+("新臺幣" if m=="TW" else "美元")+"）",min_value=1.,max_value=1e12,value=float(ac["capital"]),step=1000.)
            txt=st.text_area("持股，每行一檔 · 代號,比重%,產業，基金再加 ,ETF",value=SS.get(key+"_txt",""),
                             placeholder="2330,6,半導體\nTSM,2,半導體\n0050,15,基金,ETF",height=94)
            detail=st.text_area("ETF 穿透 · 基金代號,公司代號,占基金%,產業",value=SS.get(key+"_funds",""),
                                placeholder="ETF01,甲公司,40,科技\nETF01,乙公司,60,金融",height=78)
            st.caption("使用最新持股揭露，自行核對同一產業的命名。TSM 與 2330 等已知對照會合併。未提供成分視為可能重疊。")
            pauses=st.text_area("重大事件暫停新增 · 每行填代號,原因",value=SS.get(key+"_pauses",""),
                                placeholder="代號,待核對重大公告或財報",height=72)
            st.caption("此清單由你維護，連線結束後清除。已揭露的 ETF 持股若含暫停公司，該 ETF 同步暫停。原始評分與驗效名單保留。")
            floor=st.slider("保留現金 %",0,100,round(ac["reserve"]*100))
            co=st.slider("單一公司曝險上限 %",1,100,round(ac["limit"]*100))
            sec=st.slider("單一產業曝險上限 %",1,100,round(ac["sector_limit"]*100))
            item=st.slider("每檔新增試算上限 %",0,30,round(ac["sleeve"]*100))
            if st.form_submit_button("套用持股與限制",type="primary",width="stretch"):
                try:
                    ac=decision.account(txt,detail,cap,floor/100,co/100,sec/100,item/100,pauses)
                    SS[key]=ac;SS[key+"_txt"]=txt;SS[key+"_funds"]=detail;SS[key+"_pauses"]=pauses
                    st.success("已依目前持股重算。")
                except ValueError as ex:
                    st.error("持股未套用。"+str(ex));st.stop()
    return ac

def wind_chip(w,prefix=""):
    return f'<span class="chip solid" style="background:{WIND.get(w,"#586480")}">{esc(prefix+w)}</span>' if w else ""

def detail_bits(r):
    """3.48 個股現行細節（details-v1，只顯示、不進分數）：標籤、三格數字、價位線。"""
    d=r.get("detail") or {}
    if not d:return "",""
    al={"多頭排列":"up","空頭排列":"dn"}.get(d["align"],"gray")
    tags=wind_chip(d["wind"],"個股")+chip(d["align"],al)+''.join(chip(t,"dn" if t in ("跌破月線","爆量長黑") else "up") for t in d["tags"][:3])
    c=r.get("confirm")
    if c is not None:tags=(chip("多重確認","up") if c["ok"] else chip("待確認："+"、".join(c["miss"][:2]),"gray"))+tags
    vr=d.get("volr")
    grid=('<div class="dgrid">'
          f'<div>多空力道<b style="color:{updown(d["power"])}">{d["power"]:+.1f}</b></div>'
          f'<div>RSI(14)<b>{d["rsi"]:.0f}</b></div>'
          f'<div>60日位置<b>{d["pos60"]*100:.0f}%</b></div>'
          f'<div>量比<b>{"—" if vr is None else f"{vr:.2f}"}</b></div>'
          f'<div>距20日高<b>{d["hi20"]:+.1%}</b></div>'
          f'<div>連續紅K<b>{d["redk"]}</b></div></div>')
    return tags,grid

def tile(r,action=True):
    q=r["quote"]
    pick=r.get("confirm") is not None                     # 只有入選研究名單才有多重確認
    tags,grid=detail_bits(r)
    px=r["price"];ch=r.get("change")
    col=updown(ch)
    d=r.get("detail") or {}
    lv=(f'<div class="levels"><span>追價上限 <b>{num(r.get("next_open_limit") or r.get("ceiling"),2)}</b></span>'
        f'<span>月線 <b>{num(d.get("ma20"),2)}</b></span><span>60日線 <b>{num(r.get("ma60"),2)}</b></span>'
        f'<span>停損參考 <b>{num(d.get("stop20"),2)}</b>／<b>{num(d.get("stop7"),2)}</b></span></div>') if r.get("price") else ""
    if off() and lv:lv='<div class="levels"><span>追價上限、停損參考：資料過期，暫停</span></div>'                     # v3.50.0 RC16 T12
    tip=r["limits"][0] if r["limits"] else "加分最多 "+zh(r["driver"])+"　·　扣分最多 "+zh(r["contra"])
    live=f'　{"成交" if q.get("fresh") else "參考"} {num(q["price"],2)}' if q.get("price") else ""
    rich(f'''<div class="tile {'pick' if pick else ''}"><div class="top"><div><span class="name">{esc(r["name"])}</span><span class="code">{esc(r["ticker"])}</span>
    <div class="sub">{esc(r["sector"])}　{chip(r["state"],"warm" if r["limits"] else "")}</div>
    <div class="px" style="color:{col}">{num(px,2)}</div><div class="chg" style="color:{col}">{pct(ch)}<span class="dim">{esc(live)}</span></div></div>
    <div class="point">{num(r["score"])}<small>研究分 · 第 {r["rank"] or "—"} 名</small></div></div>
    {spark(r["path"])}<div class="tags">{tags}</div>{grid}{lv}<div class="why">{esc(tip)}</div></div>''')
    if action:
        if st.button(f'{r["ticker"]}　查看依據與限制　›',width="stretch",key="tile_"+r["ticker"]):detail(r)

@st.dialog("個別標的",width="large")
def detail(r):
    tile(r,False)
    q=r["quote"]
    if r["limits"]:info(" · ".join(r["limits"]))
    else:info("扣分最多　"+zh(r["contra"])+"　／　"+r["reason"])
    title("為什麼得到這個分數","中性分 50")
    parts=""
    for k,d in sorted(r["contributions"].items(),key=lambda v:-(v[1] or 0)):
        width=min(50,abs(d or 0)*2)
        left=50 if (d or 0)>=0 else 50-width
        color=UP if left==50 else DOWN
        val="缺項" if d is None else f"{d:+.2f}"
        parts+=f'<div class="bars"><span>{esc(zh(k))}</span><div class="bar"><span style="background:{color};left:{left}%;width:{width}%"></span></div><b style="text-align:right">{val}</b></div>'
    markup(parts)
    st.caption("缺值以中性計入且降低涵蓋率。研究分只描述相對位置，無法當成上漲機率。")
    d=r.get("detail") or {}
    if d:
        title("個股現行細節","只顯示，不進分數")
        markup('<div class="box">'+line("5／10／20／60 日線",f'{num(d["ma5"],2)}／{num(d["ma10"],2)}／{num(d["ma20"],2)}／{num(d["ma60"],2)}')
               +line("均線排列",d["align"])+line("個股風度",d["wind"]+f'（MACD 柱 {d["hist"]:+.3f}）')
               +line("多空力道（5 日線對 40 日線）",f'{d["power"]:+.2f}%')+line("RSI(14)",f'{d["rsi"]:.1f}')
               +line("60 日位置",f'{d["pos60"]:.0%}')+line("量比（對前 5 日）","—" if d["volr"] is None else f'{d["volr"]:.2f}')
               +line("距 20 日高點",f'{d["hi20"]:+.2%}')+line("連續紅 K",f'{d["redk"]} 天')+line("線型","、".join(d["tags"]) or "無")
               +("" if off() else line("停損參考：跌破月線／−7%",f'{num(d["stop20"],2)}／{num(d["stop7"],2)}'))+'</div>')
        st.caption("資料過期，價位與估算股數暫停；下面只留當時的數字。" if off() else "停損參考只是價位線，不是模型規則；研究名單的驗效固定在第 H 個交易日收盤出場。")
    markup('<div class="box">'+line("有效涵蓋",f'{r["coverage"]:.0%}')+line("20 日成交額均值",num(r["adv"],0))
           +line("20 日線乖離",pct(r["bias"]))+line("60 日線",num(r["ma60"],2))
           +("" if off() else line("追價觀察上限",num(r["next_open_limit"],2)))+line("時點提示",q["reason"])
           +line("行情來源",q.get("source","未取得"))+line("行情時間",q.get("stamp","—"))
           +("" if off() else line("估算股數／模擬候選股數",f'{r["trial_qty"]:,} ／ {r["target_qty"]:,}'))+'</div>')
    st.caption("若跳空超過上限、出現停牌或產業曝險超標，需重新檢視。價格不是自動委託。")

def table(rows):
    def dd(r,k):return (r.get("detail") or {}).get(k)
    return pd.DataFrame([{"名次":r["rank"],"代碼":r["ticker"],"名稱":r["name"],"分數":None if r["score"] is None else round(r["score"],1),
        "狀態":r["state"],"主要原因":r["reason"],"收盤":r["price"],"漲跌":None if r.get("change") is None else round(100*r["change"],2),
        "個股風度":dd(r,"wind"),"均線":dd(r,"align"),"多空力道":None if dd(r,"power") is None else round(dd(r,"power"),1),
        "RSI":None if dd(r,"rsi") is None else round(dd(r,"rsi")),"量比":None if dd(r,"volr") is None else round(dd(r,"volr"),2),
        "線型":"、".join(dd(r,"tags") or []),"行情":r["quote"].get("price"),
        "報價狀態":r["quote"]["reason"],"正向":zh(r["driver"]),"扣分最多":zh(r["contra"]),"有效資料":f'{r["coverage"]:.0%}'} for r in rows])

def wind_strip(s):
    w=s.get("wind")
    if not w:return
    seq=''.join(f'<i title="{esc(dd)} {esc(x)}" style="background:{WIND.get(x,"#cbd2de")}"></i>' for dd,x in w["seq"])
    play={"強風":"強勢股可依規則找進場點，第 3 根以上紅 K 不追。","陣風":"線下但動能轉強，只做最強的。",
          "亂流":"線上但動能轉弱，短線有賺先落袋。","無風":"線下且動能轉弱，新單先不進場。"}.get(w["wind"],"")
    if off():play="這是當時的風度，今天不適用。"
    markup(f'''<div class="wstrip"><b style="color:var(--ink)">策略・母池風度</b>{wind_chip(w["wind"])}
    <span class="chip warm">{esc(w["cycle"])}</span><span>{seq}</span><span class="dim">{esc(play)}　{esc(w["basis"])}，近 15 日</span></div>''')

def home(s,d):
    watch=d["watch"]
    lead=d["rows"][0]
    if d["alerts"]: info("持股優先　"+d["alerts"][0])
    caution=("教學數據，不代表實際投資機會。" if s["demo"] else "、".join(d["problems"]))
    label=f'{LABELS[s["scope"]]}　/　{s["h"]} 交易日　·　{s["model"]}　·　{d["clock"]}'
    heading=(f'優先研究 {len(watch)} 檔' if watch else "本次沒有新增候選")+("　·　可模擬" if d["paper"] else "　·　暫不配置")
    skip=(f'第 1 名 {lead["ticker"]} 暫緩，{lead["reason"]}。' if lead["rank"] and lead["ticker"] not in watch else "")
    sub=skip+(caution or ("先核對開盤價格、帳戶與交易成本。" if d["paper"] else "選股證據尚不足，保留研究名單。"))
    if off():                                                 # v3.50.0 過期：先說資料日期，不寫「優先研究」也不給價位
        a=f'{s["asof"][5:7]}/{s["asof"][8:10]}'
        heading,sub=f"{a} 的紀錄，今日暫停",f'這一份應該要有 {(clock(s["scope"].split("_")[0])["asof"] or "")[5:].replace("-","/")} 的收盤。過期的資料只能回顧，不排名、不給價位。'+("這是示範資料。" if s["demo"] else "")
    hero(label,heading,sub)
    wind_strip(s)
    if not s["demo"] and d["problems"]:
        st.warning("目前只提供研究與查核。請在「市場」確認資料日期與報價，再檢查組合風險。")
    if watch:
        title(f"{a} 當時的優先研究" if off() else "優先研究","只供回顧" if off() else "點開檢查扣分項與估價")
        cols=st.columns(max(2,len(watch)))
        for col,t in zip(cols,watch):
            with col:tile(next(r for r in d["rows"] if r["ticker"]==t))
    else:
        title("最接近的觀察標的","保留原排名")
        with st.columns(2)[0]:tile(lead)
    kpi([("已評分",str(s["score_count"])+" / "+str(len(d["rows"]))),("分數門檻",str(s["threshold"])),("模擬新增",str(len(d["paper"]))+" 檔")])
    delta=d["forward"].get("changes")
    if delta:
        title("原始候選變化","較前次封存 "+delta["date"])
        markup('<div class="box">'+line("新入選","、".join(delta["entered"]) or "無")
               +line("退出名單","、".join(delta["left"]) or "無")
               +line("門檻",str(delta["before_threshold"])+" → "+str(s["threshold"]))
               +''.join(line(t+" 分數變化",f"{x:+.1f}") for t,x in delta["delta"].items())+'</div>')
        st.caption("只比對同一套規則與來源的前瞻名單。退出名單不等於持股賣出訊號。")
    if watch:
        others=[r for r in d["rows"] if r["ticker"] not in watch][:3]
        if others:
            title("高分仍要等待","先查排除原因")
            markup('<div class="box">'+''.join(line(f'#{r["rank"] or "—"}  {r["name"]}',r["reason"]) for r in others)+'</div>')
    title("本次檢查")
    markup('<div class="box">'+line("下次開盤檢查","更新後再算" if off() else d["open_at"] or "待更新日曆")
           +line("資料狀態","／".join(d["problems"]) or "收盤資料可用")
           +line("歷史保留期","通過研究標準" if s["history"]["passed"] else "證據不足或未通過")
           +line("前瞻結算",d["forward"]["review"])+line("帳戶限制",d["alerts"][0] if d["alerts"] else "按輸入試算，未填視為全現金")+"</div>")
    st.caption("可用「找標的」比較名次，於「組合」填入持股和檢查資金。「驗效」保留原始名單成績。")

def finder(s,d):
    title("全部排名",s["group"]+" · "+str(len(d["rows"]))+" 檔")
    q=st.text_input("搜尋代號、名稱、產業",placeholder="搜尋代號、名稱、產業",label_visibility="collapsed").strip().upper()
    key=s["scope"]+str(s["demo"])
    stars=st.multiselect("本次自選",options=[r["ticker"] for r in d["rows"]],key="stars"+key,placeholder="可直接輸入代號")
    pick=st.segmented_control("篩選",["全部","優先","自選","持有","等待"],default="全部",label_visibility="collapsed")
    rows=[r for r in d["rows"] if q in (r["name"]+r["ticker"]+r["sector"]).upper() and
          (not pick or pick=="全部" or pick=="自選" and r["ticker"] in stars or pick=="優先" and r["ticker"] in d["watch"]
           or pick=="持有" and r["held"] or pick=="等待" and r["limits"])]
    if not rows:
        info("符合條件的標的為零，請調整篩選。");return
    opts={r["ticker"]:r for r in rows}
    pair=st.multiselect("挑選一檔看詳情，兩檔並排比較",list(opts),max_selections=2,format_func=lambda t:t+"  "+opts[t]["name"],
                        placeholder="選擇兩檔標的",key="pair"+key)
    if pair:
        cols=st.columns(len(pair))
        for t,col in zip(pair,cols):
            with col:tile(opts[t])
        if len(pair)==2:
            a,b=[opts[t] for t in pair]
            markup('<div class="box">'+line("因子貢獻",pair[0]+" ／ "+pair[1])+''.join(line(zh(k),num(v,2)+" ／ "+num(b["contributions"][k],2)) for k,v in a["contributions"].items())+line("扣分最多",zh(a["contra"])+" ／ "+zh(b["contra"]))+'</div>')
    title("研究分與狀態",f"共 {len(rows)} 檔")
    if not pair:
        for r in rows[:2]:tile(r)
    table_df=table(rows)
    st.dataframe(table_df,hide_index=True,width="stretch",height=min(490,40+len(rows)*36))
    st.caption("同一交易日與同一類別內排序。缺行情保持空白，上市與上櫃代碼請核對來源。")

def market(s,d):
    rows=d["rows"]; valid=[r["change"] for r in rows if r["change"] is not None]
    up=sum(x>0 for x in valid); down=sum(x<0 for x in valid)
    title("母池廣度","僅計有可比收盤報酬者")
    kpi([("上漲",str(up)),("平盤",str(len(valid)-up-down)),("下跌",str(down))])
    if valid:
        markup('<div style="height:9px;display:flex;border-radius:6px;overflow:hidden">'+''.join(f'<div style="width:{100*v/len(valid)}%;background:{color}"></div>' for v,color in [(up,"#72dec7"),(len(valid)-up-down,"#738697"),(down,"#e5ae62")])+'</div>')
    q=sorted([r for r in rows if r["quote"].get("price")],key=lambda r:r["ticker"])
    title("盤中逐檔報價","不變更盤後正式名次")
    if q:
        st.dataframe([{"代碼":r["ticker"],"參考價":r["quote"]["price"],"買":r["quote"].get("bid"),"賣":r["quote"].get("ask"),
            "來源":r["quote"]["source"],"時間":r["quote"]["stamp"],"狀態":r["quote"]["reason"]} for r in q],hide_index=True)
    else:info("尚未取得當日盤中報價。可在交易時段啟用候選報價。")
    if s["scope"]=="TW_ETF":
        st.caption("同一大類內仍有指數設計差異。009803 有動能取向，009804 有權重上限，00939 屬高息動能。請另外核對最新持股。")
    title("各產業概況","本清單內，非全市場")
    df=pd.DataFrame(rows)
    tab=df.groupby("sector").agg(檔數=("ticker","size"),平均研究分=("score","mean"),日報酬=("change","mean")).sort_values("平均研究分",ascending=False)
    tab["日報酬"]=tab["日報酬"].map(pct)
    st.dataframe(tab.round(1),width="stretch")
    title("來源與時點")
    markup('<div class="box">'+line("日線",s["source"])+line("收盤 / 應到",s["asof"]+" / "+str(clock(s["scope"].split("_")[0])["asof"]))
           +line("建立或匯入",s["origin_at"] or "範例")+line("檢查時間",d["time"])
           +line("原始檔 SHA-256",(s.get("data_hash") or "—")[:16])
           +line("附加因子時點",{"per-column-v1":"逐欄證明","native-lag1":"官方公布時程（收盤後資料延到下一次訊號）",
                                 "synthetic-by-construction":"合成資料"}.get(s.get("pit",""),"未逐欄證明（多因子不進驗效）") if s.get("model")=="多因子" else "價量模式，不適用")
           +line("盤中新價",f'{d["fresh"]} / {len(s["leaders"])} 原始候選')+line("下載未成功","、".join(s["failures"][:25]) or "本批未記錄失敗")+'</div>')
    st.caption("台灣候選以證交所 MIS 的時間、成交和買賣盤檢查。美股分鐘線可能延遲，僅觀察。財報和營收依資料包可用時點，缺乏可回溯的新聞時間序列，消息不另加分。")
    st.markdown("[臺灣證交所](https://www.twse.com.tw/)　 [櫃買中心](https://www.tpex.org.tw/)　 [公開資訊觀測站](https://mops.twse.com.tw/)　 [SEC EDGAR](https://www.sec.gov/edgar/search/)　 [NYSE](https://www.nyse.com/markets/hours-calendars)")


def portfolio(s,d,ac):
    title("持股與現金",d["currency"]+" · 假設情境")
    if not ac["positions"]:info("尚未輸入持股，預設全為現金。展開上方「持股與風險預算」可帶入現況。")
    for v in d["alerts"]:info(v)
    kpi([("目前現金",f'{ac["cash"]:.1%}'),("保留現金",f'{ac["reserve"]:.1%}'),("試算後現金",num(d["cash_trial"],0))])
    title("穿透後的公司曝險","含 ETF 間接持有")
    if ac["company"]:
        for t,w in sorted(ac["company"].items(),key=lambda z:-z[1])[:15]:
            st.progress(min(1.,w/ac["limit"]),text=f"{t}　{w:.1%} ／ {ac['limit']:.1%}")
    if ac["sectors"]:markup('<div class="box">'+''.join(line(g,f"{w:.1%}") for g,w in ac["sectors"].items())+'</div>')
    present={r["ticker"] for r in d["rows"]}
    absent=[k for k in ac["positions"] if k not in present]
    if absent:info("不在此母池，金額已列入曝險，缺少價格風險檢查　"+"、".join(absent))
    title("資金情境試算","不送出委託")
    st.caption(f'來回交易成本假設 {s["bp"]:g} 基點，另限制單檔名目金額不超過近 20 日均成交額 0.1%。限價與股數須另核對交易單位及券商最低費用。')
    rows=[r for r in d["rows"] if r["ticker"] in s["leaders"] or r["held"]]
    if off():info("資料過期，資金試算暫停；更新後再算。");return
    if not rows:info("沒有達標的標的，保留目前持倉與現金。")
    for r in rows:
        markup('<div class="box">'+line(r["ticker"]+" "+r["name"],r["state"])+line("原因",r["reason"])+line("試算參考價",num(r["estimate_price"],2))+
               line("若採配置上限",str(r["trial_qty"])+" 股 · "+num(r["trial_value"],0))+line("預估來回成本",num(r["trial_fee"],2))+
               line("雙重驗效後的模擬新增",str(r["target_qty"])+" 股")+'</div>')
    st.caption("試算依名次逐檔扣除預算。沒有符合條件的模擬部位時，正式新增為零。未實作跨幣別最佳化或自動賣出。")

def validation(s,d):
    h=s["history"]; fw=d["forward"];t=h["test"]
    title("前瞻驗效",fw["review"])
    kpi([("原始名單",str(fw["records"])),("已結算",str(fw["settled"])),("未結算",str(fw["pending"]))])
    markup('<div class="box">'+line("有選股的非重疊樣本",str(fw["test"]["n"]))+line("逾期缺資料",str(fw["late"]))+
           line("已結算平均費後超額（兩邊都扣成本）",pct(fw["test"].get("mean_net",fw["test"]["mean"])))+line("等權因子版平均超額（兩邊都扣成本）",pct(fw["shadow"].get("mean_net",fw["shadow"]["mean"])))+
           line("研究狀態",fw["action"])+'</div>')
    if not fw["records"]:info("尚無可採計的前瞻紀錄。即時試看和歷史回測均不會補入前瞻帳本。")
    if not s["demo"]:
        st.caption(f'本期至少需 12 組有入選的非重疊樣本，理想連續情境要 {12*s["h"]} 個交易日。前瞻合格前只列研究與風險試算。')
    if fw["recent"]:
        st.dataframe([dict(訊號日=v["date"],預計到期日=v["due"],標的="、".join(v["names"]) or "空手",
             平均費後超額=pct((v["result"] or {}).get("diff")) if v["names"] else "空手") for v in fw["recent"]],hide_index=True)
    title("保留期間的歷史重播",h["split"]+" 起")
    kpi([("非重疊樣本",str(t["n"])),("平均費後超額（兩邊都扣成本）",pct(t.get("mean_net",t["mean"]))),("最大回撤",pct(t["maxdd"]))])
    markup('<div class="box">'+line("採用門檻",str(s["threshold"])+(" · 開發期入選" if h["calibrated"] else " · 固定觀察值"))+
           line("成本加倍的平均超額",pct(t.get("stress_net",t["stress"])))+line("勝過母池比例",pct(t.get("win_net",t["win"])))+line("有效成交比率",pct(t["fill"]))+
           line("未結清／空手期間",str(t["unknown"])+" ／ "+str(t["empty"]))+line("因子等權對照超額",pct(h["shadow"]["mean"]))+
           line("是否達研究要求","通過" if h["passed"] else "未通過或證據不足")+'</div>')
    if t["n"]<12:
        st.caption("保留期有選股的樣本不足 12 組。可改用更長的逐日歷史資料，增加同期間持股數無法補足時間。")
    with st.expander("門檻比較與計算方式"):
        st.dataframe([{"門檻":r["threshold"],"期數":r["n"],"費後超額":pct(r["mean"]),"保守估計":pct(r["lower"]),"兩倍成本":pct(r["stress"]),"缺資料":r["unknown"]} for r in h["table"]],hide_index=True)
        st.write("前段選研究門檻，後段只檢查。收盤後在下一交易日開盤近似進場，持有至第 "+str(s["h"])+" 個交易日收盤。最多三檔等權，跳空受限保留現金。基準為同日可評分名單等權、未扣成本。")
        st.caption("保守估計為均值減 2.6 倍標準誤，僅作篩選。重播未校正母池存活偏差或所有公司行動，最大回撤僅按非重疊批次端點估算，未含期間內最大損失。")
    title("分數怎麼算",s["model"])
    for k,w in s["weights"].items():st.progress(int(w),text=f"{zh(k)}　{w:g}%")
    st.caption("按市場、持有期與同類母池計算相對分數。分數不代表勝率。新權重、門檻都須獨立複核，系統不自動換版。")
    st.caption("策略 "+s["key"]+"　快照 "+s["snapshot_id"])

def main(embedded=False):
    """embedded＝嵌在 KOSTO 原導覽（app.py「選股 → 每日決策」）裡；否則是單獨一頁（KOSTO_DESK_ONLY=1）。"""
    if not embedded:
        st.set_page_config(page_title="KOSTO · 每日決策",layout="wide",initial_sidebar_state="collapsed",page_icon="◈")
    css(standalone=not embedded)
    markup('<div class="mast"><span class="brand">每日決策（手機同步）</span><small>規則 daily-345：和手機離線版同一套計分，和正式模型 B0 是兩套規則　v'+__version__+'</small></div>')
    page,scope,h=menu(embedded)
    kind,v=source_box(scope)
    try:s=select_book(scope,h,kind,v)
    except (ValueError,KeyError,IndexError) as exc:
        st.error("未能建立名單。"+str(exc)[:180]);return
    if not s:return
    if isinstance(v,dict):
        if SS.pop("_receipt_"+scope,False):
            if s.get("forward",{}).get("current_saved"):
                st.success("已封存。這份名單已列入前瞻追蹤，重複執行不重複計算。")
            else:st.warning("已儲存研究快照。本次資料時點、完整度或同日版本未符前瞻採計條件。")
        if v.get("issues"):
            with st.expander("日結完整度 · 另有未完成項目"):
                for item in v["issues"]:st.write(item)
        prev=v.get("last_complete",{}).get(s["key"])
        if prev:
            with st.expander("上次完整快照 · "+prev["asof"]+" · 僅供查閱"):
                st.dataframe([{"代碼":z["ticker"],"研究分":z["score"],"當時收盤":z["price"]} for z in prev["rows"]],hide_index=True)
    m=scope.split("_")[0]
    ctx=clock(m)
    SS["_desk_stale"]=stale(s)
    markup('<div class="flexrow">'+chip("教學模擬" if s["demo"] else s["model"]+"版","warm" if s["demo"] else "")+
           f'<span class="sub">{esc(s["asof"])} 收盤　·　{esc(ctx["phase"])}　·　{esc(s["group"])}</span></div>')
    if page=="組合":ac=accountbox(m,s["demo"])
    else:ac=SS.get("_acct_"+m+str(s["demo"])) or decision.account(capital=1000000 if m=="TW" else 30000)
    live=False
    if not s["demo"] and ctx["phase"]=="盤中":
        live=st.toggle("每 45 秒查詢候選報價 · 最多 30 檔",key="quotes"+scope)
    @st.fragment(run_every="45s" if live else None)
    def body():
        quotes={}
        if live:
            try:
                with st.spinner("核對行情…"):
                    syms=s["leaders"]+[r["ticker"] for r in s["rows"][:12]]
                    quotes=decision.pull(s,syms)
            except Exception:st.warning("報價未取得，保留收盤名單。")
        d=decision.decide(s,ac,quotes)
        if page=="今日":home(s,d)
        elif page=="找標的":finder(s,d)
        elif page=="市場":market(s,d)
        elif page=="組合":portfolio(s,d,ac)
        else:validation(s,d)
        with st.expander("匯出決策與來源紀錄"):
            st.caption("決策 "+d["decision_id"]+" · "+d["time"]+"。檔案含持股試算資訊，請自行保管。")
            nature="研究試算：每日決策的自選池排名，不是正式名單，也不是可新增部位"                     # v3.51.0（RC17 8.3）匯出檔帶資料截止日與性質
            output=dict(asof=s["asof"],nature=nature,data={k:v for k,v in s.items() if k!="rows"},decision=d)
            st.download_button("下載完整 JSON",json.dumps(output,ensure_ascii=False,allow_nan=False,indent=2).encode(),
                       file_name="KOSTO_"+d["decision_id"]+".json",mime="application/json",width="stretch")
            plain=table(d["rows"]).map(lambda v:"'"+v if isinstance(v,str) and v.lstrip().startswith(("=","+","-","@")) else v)
            plain=plain.assign(資料截止=s["asof"],性質=nature)
            st.download_button("下載排名 CSV",plain.to_csv(index=False).encode("utf-8-sig"),
                       file_name="KOSTO_"+s["snapshot_id"]+".csv",mime="text/csv",width="stretch")
        st.caption("未連接券商 · 沒有自動下單。報價、成交和費用均須以交易管道確認。")
    body()

