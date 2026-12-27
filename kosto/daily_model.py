"""Daily desk. All features and filters use only information at the decision close.
The relative score, eligibility, paper trial and position size remain separate.
"""
from pathlib import Path
import math,json,hashlib
import numpy as np
import pandas as pd
from .sessions import clock, trading, CLOSED
from . import details
from . import __version__

ROOT=Path(__file__).resolve().parents[1]
PRIOR=json.loads((ROOT/"config/daily/priors.json").read_text(encoding="utf-8"))["weights"]
POLICY="daily-345.r1"
K=3
MIN_HISTORY=121
FLOOR={"TW":10_000_000,"TW_ETF":5_000_000,"US":10_000_000,"US_ETF":5_000_000}
BP={"TW":68,"TW_ETF":48,"US":25,"US_ETF":20}

def digest(o):
    return hashlib.sha256(json.dumps(o,sort_keys=True,ensure_ascii=False,allow_nan=False,
                                      separators=(",",":"),default=str).encode()).hexdigest()

def asnum(v):
    return float(v) if pd.notna(v) and np.isfinite(v) else None

def pct(x,mask):
    x=x.where(mask).replace([np.inf,-np.inf],np.nan)
    size=x.count(axis=1)
    return (x.rank(method="average",axis=1)-.5).div(size.where(size>=3),axis=0)

def weighted(parts,weights,limit):
    available=sum(parts[k].notna().astype(float)*v for k,v in weights.items())
    values=sum((parts[k].fillna(.5)-.5)*v for k,v in weights.items())
    return (.5+values/sum(weights.values())).where(available>=limit*sum(weights.values())-1e-9), available/sum(weights.values())

def features(f,h,mode="auto"):
    if h not in ((20,60,120) if f.etf else (5,20,60)):raise ValueError("期間與商品類型不符")
    C=f.c.where((f.raw>0)&(f.c>0)).astype(float)
    if len(C)<MIN_HISTORY: raise ValueError("需至少 121 個已收盤交易日，現在有 "+str(len(C)))
    a=f.amount.astype(float)
    adv=a.rolling(20,min_periods=18).mean()
    ret=C/C.shift(1)-1
    vol=ret.rolling(20,min_periods=18).std()
    ma20=C.rolling(20,min_periods=18).mean()
    ma60=C.rolling(60,min_periods=55).mean()
    bias=C/ma20-1
    mask=(C>0)&(a>0)&(adv>=FLOOR[f.scope])&(C.rolling(121).count()==121)&(ret.abs()<.40)
    if f.market=="TW" and not f.etf:mask &= f.raw>=10
    def rank(x):return pct(x,mask)
    def group(*xs):
        p={i:rank(x) for i,x in enumerate(xs)}
        return weighted(p,{i:1 for i in p},.6)[0]
    # Each source of information gets a single family budget.
    long=h>=(120 if f.etf else 60)
    trend=group(C/C.shift(60)-1,C.shift(20)/C.shift(120)-1 if long else C/C.shift(20)-1)
    risk=group(-vol,C/C.rolling(60).max()-1)
    liquidity=rank(adv)
    ex=f.extra
    full=({"quality","tracking","spread"} if f.etf else {"sales","accel","margin","earnings","pe","pb"} |
          ({"flows"} if f.market=="TW" else set()))
    ready=full.issubset(ex.keys())
    if mode=="full" and not ready: raise ValueError("缺少多因子欄位 "+", ".join(sorted(full-set(ex))))
    rich=ready and mode!="price"
    if f.etf:
        if rich:
            w=PRIOR["股票型 ETF "+str(h)+" 日"].copy()
            parts={"相對趨勢":trend,"持股品質":rank(ex["quality"]),"下檔風險":risk,
                   "追蹤與費用":rank(-ex["tracking"].abs()),"流動性與價差":group(adv,-ex["spread"].abs())}
        else:
            w=dict(zip(["相對趨勢","下檔風險","流動性"],{20:[50,25,25],60:[40,40,20],120:[30,50,20]}[h]))
            parts={"相對趨勢":trend,"下檔風險":risk,"流動性":liquidity}
    else:
        setup=group(-((C.shift(1)/C.shift(6))-1),ret)
        parts={"趨勢":trend,"反轉與型態":setup,"穩定性":risk}
        if rich:
            w=PRIOR[("台 " if f.market=="TW" else "美 ")+str(h)].copy()
            sectors=pd.Series({t:f.info[t].get("sector","未知") for t in C})
            sec=sectors.where(~sectors.isin(["NA","其他","未知","",None]))
            past=(C/C.shift(20)-1).where(mask)
            grouped=past.T.groupby(sec)
            sector=grouped.transform("mean").T.where(grouped.transform("count").T>=2)
            parts.update({"營收成長":group(ex["sales"],ex["accel"]),
                          "獲利品質":group(ex["margin"],ex["earnings"]),
                          "估值":group(1/ex["pe"].where(ex["pe"]>0),1/ex["pb"].where(ex["pb"]>0)),
                          "產業及跨市":rank(sector)})
            if f.market=="TW":
                flow=ex["flows"]
                parts["籌碼"]=group(flow.rolling(5).sum()/a.rolling(5).sum(),
                                 flow.shift(5).rolling(15).sum()/a.shift(5).rolling(15).sum())
        else:
            parts["流動性"]=liquidity
            w=dict(zip(["趨勢","反轉與型態","穩定性","流動性"],{5:[30,25,25,20],20:[45,10,30,15],60:[45,0,40,15]}[h]))
    w={k:v for k,v in w.items() if v>0}
    if sum(w.values())!=100:raise ValueError("權重不守恆")
    parts={k:parts[k] for k in w}
    score,cov=weighted(parts,w,.80)
    equal=weighted(parts,dict.fromkeys(w,1),.80)[0]
    # 3.47 P0-06：分數由名次分數組成，常常剛好等於門檻（60、65…）。兩端的浮點加總順序不同會差 1e-14，
    # 造成同一檔在一端入選、另一端落選。分數一律取到小數第 9 位，門檻與同分排序才會兩端一致。
    score=(100*score.where(mask)).round(9)
    equal=(100*equal.where(mask & score.notna())).round(9)
    cap=(vol*2.5).clip(lower=.035,upper=.095)
    ceiling=ma20*(1+cap)
    # Upper price is always in nominal currency, never a back-adjusted historical quote.
    ceiling_raw=ceiling*f.raw/C
    safe=mask & (C<=ceiling) & (C>=ma60) & (vol<=.055) & (ret.abs()<(.095 if f.market=="TW" else .15))
    if rich:
        for k in (["持股品質","追蹤與費用"] if f.etf else ["營收成長","獲利品質"]):
            safe &= parts[k].notna()
    if f.etf and any(v["group"]=="待分類" for v in f.info.values()):
        safe.loc[:,[t for t in C if f.info[t]["group"]=="待分類"]]=False
    return dict(score=score,coverage=cov,parts=parts,weights=w,model="多因子" if rich else "價量",
                mask=mask, safe=safe, equal=equal, ceiling=ceiling_raw, adv=adv,vol=vol,ret=ret,
                bias=bias,ma60=ma60*f.raw/C)

def slate(x,i,t,shadow=False):
    s=x["equal" if shadow else "score"].iloc[i]
    return s.where(x["safe"].iloc[i] & (s>=t)).dropna().sort_index().sort_values(ascending=False,kind="stable").head(K).index.tolist()

def settle(f,i,h,names,pool,bp,caps=None):
    """Signal at close, next opening auction to H-th close. Never replace a rejected order."""
    if i+1>=len(f.c) or i+h>=len(f.c):return None
    if not names:return dict(net=0.,stress=0.,bench=None,diff=None,fills=0,legs=[],abstain=True)
    codes=list(dict.fromkeys(list(names)+list(pool)))
    if any(t not in f.c for t in codes):return None
    day=f.c.index[i]
    if any(d.year in CLOSED[f.market] and trading(f.market,d) for d in
           pd.date_range(day+pd.Timedelta(days=1),f.c.index[i+h]).difference(f.c.index[i+1:i+h+1])):
        return None
    opening=f.o.iloc[i+1].reindex(codes).to_numpy(float)
    final=f.c.iloc[i+h].reindex(codes).to_numpy(float)
    prev=f.c.iloc[i].reindex(codes).to_numpy(float)
    turns=f.amount.iloc[[i+1,i+h]][codes].to_numpy(float)
    if not all((np.isfinite(v)&(v>0)).all() for v in (opening,final,prev,turns)):return None
    idx={k:j for j,k in enumerate(codes)}
    legs=[]
    for t in names:
        j=idx[t]
        # Guard the opening price with a conservative gap limit. No use of intraday lows.
        gap=opening[j]/prev[j]-1
        filled=(-.09<gap<.035-1e-12) if f.market=="TW" else (-.15<gap<.035-1e-12)
        if caps is not None:
            cap=caps.get(t)
            if cap is None or not np.isfinite(cap) or cap<=0:return None
            # Compare nominal prices at signal t with the next open expressed on the same basis.
            filled=filled and (opening[j]/prev[j]*float(f.raw[t].iloc[i]))<=cap+1e-8
        if filled and f.market=="TW":
            prev_exit=float(f.c[t].iloc[i+h-1])
            if not np.isfinite(prev_exit) or prev_exit<=0 or final[j]/prev_exit-1<=-.095:return None
        gross=final[j]/opening[j]-1 if filled else 0.
        legs.append(dict(ticker=t,filled=bool(filled),gross=float(gross),net=float(gross-bp/10000 if filled else 0),
                         reason="次日開盤近似" if filled else "跳空限制，保留現金"))
    rate=len([k for k in legs if k["filled"]])/len(names)
    net=float(np.mean([k["net"] for k in legs]))
    bench=float(np.mean([final[idx[t]]/opening[idx[t]]-1 for t in pool]))
    return dict(net=net,stress=net-rate*bp/10000,bench=bench,diff=net-bench,diff_net=net-(bench-bp/10000),
                fills=int(sum(k["filled"] for k in legs)),legs=legs,abstain=False)

def summarize(trades):
    valid=[v for v in trades if v is not None and not v["abstain"]]
    result={"n":len(valid),"unknown":sum(v is None for v in trades),"empty":sum(v is not None and v["abstain"] for v in trades)}
    if not valid:return {**result,"mean":None,"mean_net":None,"win_net":None,"stress_net":None,"lower_net":None,"net":None,"win":None,"stress":None,"lower":None,"maxdd":None,"fill":None}
    # v3.51.0（第二份審查 NEW-P2-01）：畫面與報告用兩邊都扣成本的 *_net；mean、win、stress、lower 是 3.48 寫死的合格規則（基準不扣成本，比較嚴），只給 passed() 用，不因為換口徑而變鬆。
    dif=np.array([x["diff"] for x in valid])
    dn=np.array([x["diff_net"] for x in valid])
    fee=np.array([x["diff_net"]-x["diff"] for x in valid])
    net=np.array([x["net"] for x in valid])
    nav=np.cumprod(np.r_[1,1+net])
    # Diagnostic only. Adjacent observations here use disjoint holding windows.
    return {**result,"mean":float(dif.mean()),"mean_net":float(dn.mean()),"win_net":float(np.mean(dn>0)),"stress_net":float(np.mean([x["stress"]-x["bench"] for x in valid]+2*fee)),
            "lower_net":float(dn.mean()-2.6*dn.std(ddof=1)/math.sqrt(len(dn))) if len(dn)>1 else None,"net":float(net.mean()),"win":float(np.mean(dif>0)),
            "stress":float(np.mean([x["stress"]-x["bench"] for x in valid])),
            "lower":float(dif.mean()-2.6*dif.std(ddof=1)/math.sqrt(len(dif))) if len(dif)>1 else None,
            "maxdd":float(np.min(nav/np.maximum.accumulate(nav)-1)),
            "fill":float(sum(x["fills"] for x in valid)/sum(len(x["legs"]) for x in valid))}

def passed(st,min_n=12):
    return bool(st["n"]>=min_n and not st["unknown"] and st["net"]>0 and st["lower"]>0
                and st["stress"]>0 and st["maxdd"]>=-.20 and st["fill"]>=.75)

def historical(f,x,h,bp):
    """Compare thresholds on development windows. Freeze before the test window."""
    split=120+max(0,int((len(f.c)-120)*.60))
    sched=list(range(120,len(f.c)-h,h))
    dev=[i for i in sched if i+h<split]
    test=[i for i in sched if i>=split]
    idx=x["score"].notna()
    # Unlevered, contemporaneous equal-weight universe, gross of costs.
    pools={i:idx.columns[idx.iloc[i]].tolist() for i in sched}
    def compute(T,period,shadow=False):
        records=[]
        for i in period:
            names=slate(x,i,T,shadow)
            caps={k:min(x["ceiling"][k].iloc[i],float(f.raw[k].iloc[i])*1.035) for k in names}
            records.append(settle(f,i,h,names,pools[i],bp,caps))
        return summarize(records)
    table=[{"threshold":t,**compute(t,dev)} for t in (60,65,70,75,80)]
    ok=[s for s in table if passed(s,8)]
    best=max(ok,key=lambda y:(y["lower"],y["n"]))["threshold"] if ok else 65
    blind=compute(best,test)
    return dict(table=table,threshold=best,calibrated=bool(ok),test=blind,shadow=compute(best,test,True),
                split=str(f.c.index[min(len(f.c)-1,split)].date()),passed=bool(ok) and passed(blind))

def run(f,h,mode="auto",bp=None,now=None):
    bp=float(bp if bp is not None else BP[f.scope])
    if f.etf and len({v["group"] for v in f.info.values()})!=1:raise ValueError("不同 ETF 類別必須分開評分")
    if not 0<bp<=1000:raise ValueError("需填寫合理的正交易成本")
    x=features(f,h,mode)
    hist=historical(f,x,h,bp)
    t=hist["threshold"]
    c=clock(f.market,now)
    asof=f.asof
    tags=[]
    if f.demo:tags.append("教學模擬")
    if not f.demo and (not c["asof"] or c["asof"]!=asof):tags.append("收盤資料與交易曆不符")
    if f.failed:tags.append(f"{len(f.failed)} 檔下載失敗")
    active = (f.raw.tail(21).iloc[:-1].notna().sum()>=15) | f.raw.iloc[-1].notna()
    coverage=((f.raw.iloc[-1]>0)&(f.c.iloc[-1]>0)&(f.amount.iloc[-1]>0))
    if (active & ~coverage).any(): tags.append("活躍母池有缺價、停牌或無成交額")
    if f.raw.shape[1] < 3:tags.append("母池太小")
    score=x["score"].iloc[-1]
    if score.count()<3:tags.append("可比樣本不足三檔")
    if f.etf and any(k.get("group")=="待分類" for k in f.info.values()):tags.append("須先確認 ETF 類別")
    if c["asof"] and len(f.c)>1:
        missing=pd.date_range(f.c.index[-121],f.c.index[-1]).difference(f.c.index)
        if any(trading(f.market,d) for d in missing):tags.append("近 121 日缺交易日")
    # 3.47 P0-03：多因子模式的附加因子要能證明每一欄的可知時點，否則只能看、不能進前瞻驗效
    if x["model"]=="多因子" and not f.demo and not getattr(f,"pit",""):tags.append("附加因子時點未逐欄證明（不進驗效）")
    merits=slate(x,-1,t)
    rows=[]
    ranking=score.rank(method="min",ascending=False)
    for sym in sorted(score.index,key=lambda k:(-score[k] if pd.notna(score[k]) else 999,k)):
        def last(k):return asnum(x[k].at[x[k].index[-1],sym])
        p=asnum(f.raw[sym].iloc[-1])
        contrib={k:(float(v[sym].iloc[-1]-.5)*x["weights"][k] if pd.notna(v[sym].iloc[-1]) else None)
                 for k,v in x["parts"].items()}
        positives=[k for k in contrib if (contrib[k] or 0)>0]
        negatives=[k for k in contrib if (contrib[k] or 0)<0]
        reasons=[]
        if p is None or p<=0: reasons.append("缺收盤價")
        if not x["mask"][sym].iloc[-1]:reasons.append("成交額、價格或歷史不足")
        if last("coverage")<.8:reasons.append("因子涵蓋不足")
        if last("vol") is not None and last("vol")>.055:reasons.append("日波動過高")
        if p and last("ceiling") and p>last("ceiling"):reasons.append("超出追價上限")
        if p and last("ma60") and p<last("ma60"):reasons.append("跌破 60 日線")
        if not reasons and not x["safe"][sym].iloc[-1]:reasons.append("缺必要因子、類別或價格異常")
        if last("score") is None:reasons.append("暫無有效分數")
        elif score[sym]<t:reasons.append("低於研究門檻")
        elif not reasons and sym not in merits:reasons.append("合格但非前三")
        det=details.from_feed(f,sym)                       # 3.48 details-v1：只顯示、不進分數
        rows.append(dict(ticker=sym,**f.info[sym],rank=int(ranking[sym]) if pd.notna(ranking[sym]) else None,
            detail=det,confirm=details.confirm(det) if sym in merits else None,
            score=last("score"),coverage=last("coverage"),price=p,vol=last("vol"),adv=last("adv"),change=last("ret"),
            bias=last("bias"),ceiling=last("ceiling"),ma60=last("ma60"),
            driver=max(positives,key=contrib.get) if positives else "缺乏強項",
            contra=min(negatives,key=contrib.get) if negatives else "留意市場同步回落",
            contributions=contrib,issues=reasons,
            path=[asnum(y) for y in f.c[sym].tail(30).values]))
    group=next(iter(f.info.values()))["group"]
    policy=dict(version=__version__,policy=POLICY,scope=f.scope,group=group,h=h,weights=x["weights"],bp=bp,
                model=x["model"],source=f.origin,rule="development-LCB-v1/fallback65",basket=K)
    if x["model"]=="多因子" and getattr(f,"pit",""):policy["pit"]=f.pit     # 新的時點規則＝新的策略識別碼（不繼承舊前瞻）
    # A different hand-selected universe is a distinct experiment. Native feeds use
    # the same declared rolling eligibility rule; each day's actual pool is frozen separately.
    if f.origin not in ("TWSE／TPEx 日資料與申報資料包","證交所 ETF 日報與配息資料","美股日資料包 · Yahoo Finance"):
        policy["universe_key"]=digest(sorted(f.c.columns))[:16]
    key=digest(policy)[:20]
    ids=sorted([r["ticker"] for r in rows if r["score"] is not None])
    out=dict(**policy,key=key,asof=asof,history=hist,expected=c["asof"],demo=f.demo,failures=f.failed,
             origin_at=f.stamp,bench="當日可評分母池等權（未扣成本）",rows=rows,blocked=tags,leaders=merits,
             equal=slate(x,-1,t,True),pool=ids,score_count=len(ids),threshold=t,
             data_hash=getattr(f,"data_hash",""),events_hash=getattr(f,"events_hash",""),wind=details.pool_wind(f.c))
    out["snapshot_id"]=digest({k:v for k,v in out.items() if k!="origin_at"})[:24]
    return out
