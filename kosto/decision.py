"""Pure decision logic. One scenario and read timestamp for all five views."""
import math
from collections import defaultdict
import pandas as pd
from .daily_model import asnum,digest
from .sessions import clock,local
from .daybook import view,day_end

def canonical(t):
    t=str(t).strip().upper()
    return {"TSM":"2330","UMC":"2303","ASX":"3711","GOOGL":"GOOG","BRK.B":"BRK-B","BRK.A":"BRK-B"}.get(t,t)

def account(text="",funds="",capital=1000000,reserve=.2,limit=.1,sector_limit=.35,sleeve=.04,pauses=""):
    """Portfolio weights in percentage points. Each line uses ticker, weight, sector, [ETF]."""
    if not all(math.isfinite(q) and 0<=q<=1 for q in (reserve,limit,sector_limit,sleeve)) or not 0<capital<=1e12:
        raise ValueError("請核對資金與風險上限")
    constituents=defaultdict(list)
    def rows(src):
        for row in src.splitlines():
            if not row.strip():continue
            yield [y.strip() for y in row.replace("，",",").split(",")]
    def weight(v):
        w=float(v)/100
        if not 0<w<=1:raise ValueError("比重應介於 0 與 100 之間")
        return w
    for row in rows(funds):
        if len(row)!=4:raise ValueError("成分格式為 基金代號,公司代號,占基金%,產業")
        f,t,w,sector=row
        if not f or not t or not sector:raise ValueError("基金缺少代號或產業")
        k=f.upper()
        if any(y[0]==canonical(t) for y in constituents[k]):raise ValueError("基金成分重複，須先合併")
        constituents[k].append((canonical(t),weight(w),sector))
        if sum(x[1] for x in constituents[k])>1+1e-9:raise ValueError("基金成分超過 100%")
    pos={};company=defaultdict(float);sectors=defaultdict(float);unknown=0.
    for row in rows(text):
        if len(row) not in (3,4):raise ValueError("持股格式為 代號,市值占總資產%,產業，基金另加 ,ETF")
        t,v,g=row[:3];t=t.upper();w=weight(v)
        if not t or not g or t in pos:raise ValueError("代號或產業空白、重複，請先合併")
        if len(row)==4 and row[3].upper()!="ETF":raise ValueError("第四欄僅接受 ETF")
        isfund=len(row)==4 or t in constituents
        pos[t]=dict(weight=w,sector=g,etf=isfund)
        if isfund:
            comp=constituents.get(t,[])
            unknown+=w*max(0,1-sum(x[1] for x in comp))
            for u,q,s in comp:
                company[u]+=q*w;sectors[s]+=q*w
        else:
            company[canonical(t)]+=w;sectors[g]+=w
    cash=1-sum(r["weight"] for r in pos.values())
    if cash< -1e-9:raise ValueError("持股加總超過 100%，不支援槓桿")
    warn=[f"{k} 合計 {v:.1%} 已達公司上限" for k,v in company.items() if v>=limit-1e-9]
    warn+=[f"{k} 產業合計 {v:.1%} 已達上限" for k,v in sectors.items() if v>=sector_limit-1e-9]
    if cash<reserve-1e-9:warn.append("可用現金低於保留額度")
    if unknown>1e-8:warn.append(f"{unknown:.1%} ETF 尚未穿透，以重疊上界估算")
    paused={}
    for row in rows(pauses):
        if len(row)<2 or not row[0] or not row[1]:raise ValueError("事件暫停格式為 代號,暫停原因")
        t=canonical(row[0])
        paused[t]="，".join(row[1:])[:140]
    if paused:warn.append("使用者暫停新增 "+str(len(paused))+" 個標的或公司，請核對公告")
    return dict(positions=pos,paused=paused,company=dict(company),sectors=dict(sectors),unknown=unknown,funds=dict(constituents),
                cash=max(cash,0),capital=capital,reserve=reserve,limit=limit,sector_limit=sector_limit,sleeve=sleeve,warnings=warn)

def pull(s,syms):
    if s["demo"]:return {}
    m=s["scope"].split("_")[0]
    if clock(m)["phase"]!="盤中":return {}
    meta={r["ticker"]:r for r in s["rows"]}
    import re
    syms=[t for t in dict.fromkeys(syms) if t in meta and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]{0,13}",t)][:30]
    if not syms:return {}
    if m=="TW":
        from .quotes import channel,Quotes
        df=Quotes(timeout=4).fetch([channel(t,meta[t]["board"]) for t in syms])
        return {a["ticker"]:dict(stamp=str(a["date"])+" "+str(a["time"]),price=asnum(a["price"]),
              ask=asnum(a["ask"]),bid=asnum(a["bid"]),kind=a["src"],locked=bool(a["lock"]),
              source="TWSE MIS") for a in df.to_dict("records") if a["ticker"] in syms}
    from .us.data import quotes
    _,bars=quotes(syms,interval="1m",timeout=4)
    out={}
    for t,b in bars.items():
        b=b[b.session=="regular"]
        if len(b):out[t]=dict(price=asnum(b.price.iloc[-1]),stamp=b.t.iloc[-1].isoformat(),kind="delayed",source="Yahoo 分鐘線")
    return out

def quote(q,m,now):
    if not q or not q.get("price") or q["price"]<=0:return dict(fresh=False,reason="未取得盤中價")
    try:
        at=local(m,q["stamp"])
        age=(now-at).total_seconds()
        if not math.isfinite(age):raise ValueError()
    except (KeyError,TypeError,ValueError):return dict(fresh=False,reason="缺行情時間")
    bad=(clock(m,now)["phase"]!="盤中" or at.date()!=now.date() or clock(m,at)["phase"]!="盤中" or not 0<=age<=60)
    p=q["price"]; ask=q.get("ask") or 0;bid=q.get("bid") or 0
    reason=("過期、未開盤或時點異常" if bad else "延遲行情或非成交" if q.get("kind") not in ("trade","fugle")
            else "鎖價或無雙邊報價" if q.get("locked") or not 0<bid<=ask
            else "買賣價差過大" if (ask-bid)/p>.005 else "")
    return dict(**q,fresh=not bool(reason),age=int(age),reason=reason or "成交與雙邊報價可查")

def decide(s,ac=None,quotes=None,now=None):
    m=s["scope"].split("_")[0]; etf="ETF" in s["scope"]
    ac=ac or account()
    c=clock(m,now);ts=c["time"]
    fw=s.get("forward") or view([],s)
    errors=list(s["blocked"])
    if not s["demo"] and (not c["asof"] or c["asof"]!=s["asof"]):errors.append("非最近完整收盤")
    if fw["late"]:errors.append("曾發布的名單缺少到期結果")

    errors=list(dict.fromkeys(errors))
    during=c["phase"]=="盤中"
    quote_map={t:quote((quotes or {}).get(t),m,ts) for t in s["leaders"]}
    fresh=sum(bool(v["fresh"]) for v in quote_map.values())
    if during and not s["demo"] and fresh!=len(s["leaders"]):errors.append(f"盤中候選新價 {fresh}/{len(s['leaders'])}，僅供觀察")
    if c["phase"]=="缺交易曆":errors.append("日曆待更新")
    can=bool(not s["demo"] and not errors and fw["current_saved"] and fw["passed"] and s["history"]["passed"])
    if any(v>ac["limit"]+1e-9 for v in ac["company"].values()) or any(v>ac["sector_limit"]+1e-9 for v in ac["sectors"].values()):
        errors.append("既有部位已超限，先檢查持股")
        can=False
    nav=ac["capital"];cash=max(0.,ac["cash"]-ac["reserve"])
    co=defaultdict(float,ac["company"]);se=defaultdict(float,ac["sectors"])
    warnings=list(ac["warnings"]);open_funds=ac["unknown"]
    add=[];items=[];review=[];priority=[]
    for r in s["rows"]:
        t=r["ticker"];issue=list(r["issues"]);q=quote_map.get(t) or quote((quotes or {}).get(t),m,ts)
        holding=ac["positions"].get(t)
        if holding:
            if r["price"] is None: warnings.append(f"{t} 持股缺價")
            elif r["ma60"] and r["price"]<r["ma60"]:warnings.append(f"{t} 收盤低於 60 日均線，需檢視原假設")
            elif r["score"] is not None and r["score"]<50:warnings.append(f"{t} 研究分低於中性值")
        owner=canonical(t)
        sector=r["sector"] if r["sector"] not in ("NA","未知","其他","") else (holding or {}).get("sector","未知")
        if etf:
            legs=ac["funds"].get(t,[])
            if not legs or sum(x[1] for x in legs)<1-1e-8:issue.append("ETF 成分未完整，暫停新增試算")
        else:legs=[(owner,1.,sector)]
        def look(legs,by):
            d=defaultdict(float)
            for u,p,g in legs:d[u if by=="company" else g]+=p
            return d
        cc=look(legs,"company");ss=look(legs,"sector")
        for u in dict.fromkeys([owner]+list(cc)):
            if u in ac.get("paused",{}):
                issue.append("重大事件暫停 "+u+" · "+ac["paused"][u])
                if holding:warnings.append(t+" "+issue[-1])
        limits=[cash,ac["sleeve"],(r["adv"] or 0)*.001/nav]
        for u,p in cc.items():limits.append((ac["limit"]-co.get(u,0)-open_funds)/p)
        for g,p in ss.items():limits.append((ac["sector_limit"]-se.get(g,0)-open_funds)/p)
        room=max(0,min(limits))
        if room<1e-8:issue.append("現金、集中度或流動性限制")
        if sector=="未知" and not etf:issue.append("待核對產業")
        if holding:issue.append("已有持股，優先複核")
        if during and q["fresh"] and r["price"] and r["ceiling"]:
            gap=q["ask"]/r["price"]-1
            if not (-.09<gap<.035-1e-12) or q["ask"]>r["ceiling"]:issue.append("盤中價格超出觀察區間")
        indicative=(q["ask"] if q.get("fresh") and during else r["price"])
        cost=s["bp"]/10000
        lots=math.floor(nav*room/(indicative*(1+cost))) if indicative and indicative>0 and not issue else 0
        if not lots and not issue:issue.append("資金不足一股")
        weight=lots*(indicative or 0)/nav
        if t in s["leaders"] and not holding and not set(issue).difference({"ETF 成分未完整，暫停新增試算","待核對產業"}):
            priority.append(t)
        if not issue and t in s["leaders"]:
            review.append(t)
            cash=max(0,cash-weight*(1+cost))
            for u,p in cc.items():co[u]+=p*weight
            for g,p in ss.items():se[g]+=p*weight
        # No automatic trading. Unknown industry/ETF look-through and stale quotes block paper allocation.
        state=("持股複核" if holding else "僅研究" if issue and t in priority else "等待" if issue else "教學觀察" if s["demo"] else "資料待補" if errors
               else "模擬候選" if can else "優先研究")
        if can and not issue and t in s["leaders"]:add.append(t)
        items.append(dict(**r,quote=q,held=bool(holding),state=state,limits=issue,reason=(issue or errors or
                     (["僅供模擬複核"] if can else ["尚未通過歷史與前瞻雙重檢查"]))[0],
                     next_open_limit=min(r["price"]*1.035,r["ceiling"]) if r["price"] and r["ceiling"] else None,
                     trial_qty=lots,trial_value=round(weight*nav,2),trial_fee=round(weight*nav*cost,2),
                     target_qty=lots if can and not issue and t in s["leaders"] else 0,estimate_price=indicative))
    acct=digest(ac)
    result=dict(snapshot_id=s["snapshot_id"],context=acct,clock=c["phase"],time=ts.isoformat(timespec="seconds"),
                problems=errors,forward=fw,watch=priority,trial=review,paper=add,alerts=warnings,rows=items,
                fresh=fresh,open_at=day_end(m,s["asof"],1),cash_trial=round((cash+min(ac["reserve"],ac["cash"]))*nav,2),
                currency="TWD" if m=="TW" else "USD",live_enabled=False)
    # Page refresh alone must not create a new economic decision.
    signature=dict(snapshot=s["snapshot_id"],keys=acct,phase=c["phase"],problems=errors,forward=fw,
                   quotes=quotes or {},fresh=fresh,positions=[(r["ticker"],r["state"],r["trial_qty"],r["target_qty"],r["limits"],r["quote"]["reason"]) for r in items])
    result["decision_id"]=digest(signature)[:20]
    return result
