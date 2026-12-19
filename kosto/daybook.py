"""Publish actual daily observations, settle exactly the stored names, never overwrite.
No broker, no historical backfill pretending to be an observed forward decision.
"""
from __future__ import annotations
import gzip,json,os,tempfile
from contextlib import contextmanager
from pathlib import Path
from datetime import timedelta
import pandas as pd
from .daily_model import digest,settle,summarize,passed,run
from .sessions import clock,local,trading,hours

def seal(d):
    return {**d,"sha256":digest(d)}

def checked(d):
    if d.get("sha256")!=digest({k:v for k,v in d.items() if k!="sha256"}):
        raise ValueError("每日資料摘要與內容不符")
    return d

def read(blob):
    d=json.loads(gzip.decompress(blob))
    checked(d)
    if d.get("schema")!="kosto-daily-1":raise ValueError("決策資料格式不相符")
    verify(d["journal"])
    return d

def write(dest,obj):
    dest=Path(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    checked(obj)
    raw=gzip.compress(json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode(),mtime=0)
    with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as f:
        f.write(raw);f.flush();os.fsync(f.fileno())
    try:
        read(Path(f.name).read_bytes())
        os.replace(f.name,dest)
    finally:Path(f.name).unlink(missing_ok=True)

@contextmanager
def exclusive(path):
    path=Path(str(path)+".lock")
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x") as fp:fp.write(str(os.getpid()))
    try:yield
    finally:path.unlink(missing_ok=True)

def verify(log):
    prev="0"*64
    for e in log:
        checked(e)
        if e["prev"]!=prev:raise ValueError("歷史順序不符")
        prev=e["sha256"]
    return prev

def append(log,event):
    log.append(seal(dict(prev=log[-1]["sha256"] if log else "0"*64,**event)))

def day_end(m,day,n):
    day=pd.Timestamp(day).date()
    for _ in range(n*4+30):
        day+=timedelta(days=1)
        if trading(m,day):
            n-=1
            if not n:return str(day)
    return None

def finalize(f,s,log,now=None):
    """Only the first eligible pre-open publication of a day enters the forward trial."""
    verify(log)
    ts=local(f.market,now)
    c=clock(f.market,ts)
    when=ts.isoformat(timespec="seconds")
    if f.demo or s["demo"]:return view([],s)
    past=[e for e in log if e["key"]==s["key"]]
    settled={e["id"] for e in past if e["type"]=="settled"}
    pending=[e for e in past if e["type"]=="signal" and e["eligible"] and e["id"] not in settled]
    for e in pending:
        due=e["due"]
        if not due or f.asof<due or not c["asof"] or due>c["asof"]:continue
        a=f.c.index.get_indexer([pd.Timestamp(e["date"])])[0]
        if a<0 or a+s["h"]>=len(f.c) or str(f.c.index[a+s["h"]].date())!=due:continue
        if not all(t in f.raw and pd.notna(f.raw[t].iloc[a]) and
                   abs(float(f.raw[t].iloc[a])/p-1)<1e-4 for t,p in e["entry_reference"].items()):continue
        result=settle(f,a,s["h"],e["names"],e["pool"],s["bp"],e["caps"])
        equal=settle(f,a,s["h"],e["shadow"],e["pool"],s["bp"],e["caps"])
        if result is not None and equal is not None:
            append(log,dict(key=s["key"],type="settled",id=e["id"],date=e["date"],recorded=when,
                            due=due,result=result,shadow=equal))
    same=[e for e in past if e["type"]=="signal" and e["date"]==s["asof"]]
    if same and same[-1]["id"]==s["snapshot_id"]:return view(log,s)
    eligible=(not s["blocked"] and c["asof"]==f.asof and c["phase"] in ("盤後","盤前","休市","僅交割") and
              not any(k["eligible"] for k in same))
    due=day_end(f.market,f.asof,s["h"])
    if not due:eligible=False
    if any(e["date"]>f.asof for e in past if e["type"]=="signal"):raise ValueError("拒絕用舊資料覆寫較新快照")
    append(log,dict(key=s["key"],type="signal",date=f.asof,id=s["snapshot_id"],recorded=when,
                    rev=len(same)+1,due=due,eligible=eligible,threshold=s["threshold"],blocked=s["blocked"],
                    names=s["leaders"],shadow=s["equal"],pool=s["pool"],
                    caps={r["ticker"]:min(r["price"]*1.035,r["ceiling"]) for r in s["rows"] if r["ticker"] in s["leaders"]+s["equal"]},
                    entry_reference={r["ticker"]:r["price"] for r in s["rows"] if r["ticker"] in s["leaders"]+s["equal"]},
                    scores=[[r["ticker"],r["score"],r["issues"]] for r in s["rows"]]))
    return view(log,s)

def view(log,s):
    past=[v for v in log if v["key"]==s["key"]]
    events=[v for v in past if v["type"]=="signal" and v["eligible"]]
    closed={v["id"]:v for v in past if v["type"]=="settled"}
    unresolved=[v for v in events if v["id"] not in closed]
    late=sum(bool(v["due"] and v["due"]<=s["asof"]) for v in unresolved)
    paired=[];end=""
    for v in events:
        if v["date"]<end or v["id"] not in closed:continue
        paired.append(closed[v["id"]]);end=v["due"]
    a=summarize([v["result"] for v in paired])
    b=summarize([v["shadow"] for v in paired])
    # One locked comparator. Keep different universes, currencies and horizons separate.
    rel=[v["result"]["net"]-v["shadow"]["net"] for v in paired]
    good=bool(passed(a) and not late and len(rel)>=12 and sum(rel)>0 and
              all(sum(rel[j*len(rel)//3:(j+1)*len(rel)//3])>0 for j in range(3)))
    retained=bool(events and events[-1]["id"]==s["snapshot_id"])
    previous=next((v for v in reversed(events) if v["date"]<s["asof"]),None)
    change=None
    if retained and previous:
        before={t:v for t,v,_ in previous["scores"]}
        current={r["ticker"]:r["score"] for r in s["rows"]}
        entered=[t for t in s["leaders"] if t not in previous["names"]]
        left=[t for t in previous["names"] if t not in s["leaders"]]
        diff={t:current[t]-before[t] for t in dict.fromkeys(s["leaders"]+left)
              if current.get(t) is not None and before.get(t) is not None}
        change=dict(date=previous["date"],entered=entered,left=left,delta=diff,
                    before_threshold=previous["threshold"])
    return dict(changes=change,records=len(events),pending=len(unresolved),late=late,settled=len(closed),independent=len(paired),
                test=a,shadow=b,passed=good,current_saved=retained,
                review=("資料待補" if late else "模擬複核" if good else "累積中" if a["n"]<12 else "未達要求"),
                action=("可提案研究等權版" if len(rel)>=12 and sum(rel)<0 and passed(b) and not late else "維持現版，不自動改權重"),
                recent=[dict(date=e["date"],due=e["due"],id=e["id"],names=e["names"],
                             result=closed.get(e["id"],{}).get("result")) for e in events[-30:][::-1]])

def bundle(feeds,previous=None,now=None,mode="auto",bp=None):
    from .daily_data import LABELS
    if previous is not None:
        checked(previous);verify(previous["journal"])
    log=list((previous or {}).get("journal",[]))
    books={};issues=[]
    for f in feeds:
        if f.demo:raise ValueError("教學資料不可發布或寫入正式驗效")
        groups=sorted({v["group"] for v in f.info.values()})
        for g in groups:
            try:
                a=f.subset(g,now)
                if len(a.c.columns)<3:
                    issues.append(f"{LABELS[f.scope]} {g} 可比較標的不足三檔")
                    continue
                for h in ((20,60,120) if f.etf else (5,20,60)):
                    s=run(a,h,mode,bp,now)
                    s["forward"]=finalize(a,s,log,now)
                    books[s["key"]]=s
            except (ValueError,IndexError,KeyError) as ex:
                issues.append(f"{LABELS[f.scope]} {g} · {ex}")
    if not books:raise ValueError("無可用快照。"+"、".join(issues))
    # Retain prior complete observations as labelled fallbacks, never carry their actions over.
    fallback=dict((previous or {}).get("last_complete",{}))
    for k,v in books.items():
        prev=(previous or {}).get("books",{}).get(k)
        if not v["blocked"]:fallback.pop(k,None)
        elif prev and not prev["blocked"]:fallback[k]=prev
    fallback={k:v for k,v in fallback.items() if k in books}
    return seal(dict(schema="kosto-daily-1",created=pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
                     issues=issues,books=books,last_complete=fallback,journal=log))

