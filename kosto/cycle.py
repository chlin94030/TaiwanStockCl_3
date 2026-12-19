"""KOSTO offline reference. Python 3.11+, standard library.
freeze PLAN DEV LOCK | evaluate LOCK LEDGER THROUGH OUT | demo DIRECTORY
One market, horizon, universe, base currency and prospectively frozen pair per run.
No network, credentials, model deployment or broker calls. Read the master specification.
"""
from __future__ import annotations
import csv, json, hashlib, random, statistics as st, math, os, sys, tempfile
from datetime import date,datetime,timedelta
from pathlib import Path
from contextlib import contextmanager
from zoneinfo import ZoneInfo
VERSION="1.0"
BENCH=["candidate","incumbent","equal","benchmark","unchanged","candidate_2x","incumbent_2x"]
PHASE=["phase"+str(i) for i in range(5)]
COLS=["day","lock_id","batch","data_ok","execution_ok","risk_ok","matured_entries","pending_entries"]+BENCH+PHASE
def need(ok,msg):
    if not ok: raise ValueError(msg)
def digest(o):
    return hashlib.sha256(json.dumps(o,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def load(p): return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def save(p,v):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=p.parent,delete=False) as f:
        json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,p)
@contextmanager
def busy(root):
    root.mkdir(parents=True,exist_ok=True)
    name=root/".running"
    with name.open("x") as file: file.write(str(os.getpid()))
    try: yield
    finally: name.unlink(missing_ok=True)
def readrows(p,fields):
    with Path(p).open(encoding="utf-8-sig",newline="") as f:
        rd=csv.DictReader(f)
        need(rd.fieldnames==fields,"wrong CSV schema or column order")
        rows=list(rd)
    need(all(None not in r and all(str(v).strip() for v in r.values() if v is not None) and None not in r.values() for r in rows),"blank/extra field")
    return rows
def writecsv(p,fields,rows):
    with Path(p).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader();w.writerows(rows)
def dt(s):
    v=date.fromisoformat(s)
    need(v.isoformat()==s,"ISO date required")
    return v
def number(x):
    v=float(x)
    need(math.isfinite(v),"missing/nonfinite number")
    return v
def timestamp(s):
    t=datetime.fromisoformat(s)
    need(t.utcoffset() is not None,"timezone required")
    return t
def propose(prior,history,cut,tz):
    """One bounded transfer supported by several pre-freeze folds. Each input is a paired
    full-minus-ablation net utility for an entire non-overlapping development fold."""
    names=list(prior)
    need(len(names)>=4 and all(0<=number(prior[k])<=30 for k in names) and abs(sum(prior.values())-100)<1e-7,"prior")
    need(len(history)>=6,"fewer than 6 development folds")
    end=None
    for r in history:
        a,b=dt(r['start']),dt(r['end'])
        known=timestamp(r['available_at'])
        need((end is None or a>end) and a<=b<=known.astimezone(tz).date() and known<cut,"overlapping or immature development")
        end=b
    scores={}
    for k in names:
        x=[number(r[k]) for r in history]
        scores[k]=dict(median=st.median(x),positive=sum(y>0 for y in x)/len(x),negative=sum(y<0 for y in x)/len(x))
    pos=[k for k in names if scores[k]['positive']>=2/3 and 0<prior[k]<=28 and scores[k]['median']>0]
    neg=[k for k in names if scores[k]['negative']>=2/3 and prior[k]>=2 and scores[k]['median']<0]
    w=dict(prior)
    if pos and neg:
        order=lambda k:(scores[k]['median'],k)
        w[max(pos,key=order)]+=2
        w[min(neg,key=order)]-=2
    return w,scores
def freeze(plan,dev,lock):
    cfg=load(plan)
    for k in ('campaign','scope','calendar_version','universe','currency','incumbent_id','data_version','timezone','frozen_at'):
        need(bool(cfg[k]),'missing '+k)
    tz=ZoneInfo(cfg['timezone'])
    cut=timestamp(cfg['frozen_at'])
    days=[dt(d) for d in cfg['sessions']]
    need(days and days==sorted(set(days)) and days[0]>cut.astimezone(tz).date(),"session calendar")
    need(cfg['horizon'] in (5,20,60,120,252) and type(cfg['trials'])==int and 1<=cfg['trials']<=500,'period/trials')
    need(type(cfg['synthetic'])==bool,'synthetic must be a boolean')
    devrows=readrows(dev,['start','end','available_at']+list(cfg['prior']))
    w,ab=propose(cfg['prior'],devrows,cut,tz)
    body=dict(version=VERSION,engine_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),plan=cfg,weights=w,
              development_hash=digest(devrows),evidence=ab,changed=w!=cfg['prior'],live_enabled=False)
    lock_id=digest(body)
    obj=dict(lock_id=lock_id,body=body)
    target=Path(lock)
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():need(load(target)==obj,"lock immutable; create a new campaign")
    else:
        with target.open("x",encoding="utf-8") as f:json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
    return obj
def path_stats(x):
    nav=peak=1.;dd=0.
    for r in x:
        nav*=1+r;peak=max(nav,peak);dd=max(dd,1-nav/peak)
    return dict(total=nav-1,mdd=dd,worst_5pct=st.mean(sorted(x)[:max(1,math.ceil(len(x)*.05))]))
def largest_dd_gap(candidate,parent):
    a=b=pa=pb=1.
    worst=0.
    for ca,cb in zip(candidate,parent):
        a*=1+ca;b*=1+cb
        pa=max(pa,a);pb=max(pb,b)
        worst=max(worst,b/pb-a/pa)
    return worst
def moving_lower(d,L,alpha,seed=344):
    """Circular moving-block percentile lower bound on mean daily paired log excess.
    A proposed research gate, not a promise of valid inference in every market regime."""
    n=len(d);rng=random.Random(seed)
    pref=[0.]
    for x in d+d:pref.append(pref[-1]+x)
    k,rest=divmod(n,L)
    windows=[pref[i+L]-pref[i] for i in range(n)]
    tail=[pref[i+rest]-pref[i] for i in range(n)]
    draws=max(5000,math.ceil(25/alpha))
    dist=[(sum(rng.choices(windows,k=k))+rng.choice(tail))/n for _ in range(draws)]
    return sorted(dist)[max(0,math.floor(alpha*(draws+1))-1)],draws
def inspect(lock,ledger,through):
    obj=load(lock);b=obj['body'];cfg=b['plan'];uid=obj['lock_id']
    need(uid==digest(b) and b['version']==VERSION and b['live_enabled'] is False,'lock or protocol changed')
    need(b['engine_sha']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'evaluator changed')
    days=cfg['sessions']
    need(through in days,'through must be a settled session in locked calendar')
    obs=readrows(ledger,COLS)
    need([r['day'] for r in obs]==days[:days.index(through)+1],"calendar gap, duplicate, future row or unsorted")
    n=len(obs);L=max(20,cfg['horizon'])
    need(len(set(o['batch'] for o in obs))==n,'duplicate daily batch')
    for r in obs:
        need(r['lock_id']==uid,'changed candidate')
        need(r['data_ok']=='1' and r['execution_ok']=='1','data quality or replay mismatch')
        need(r['risk_ok'] in ('1','0'),'unknown risk')
        need(all(r[k].isdigit() for k in ['matured_entries','pending_entries']),'entry counts')
    x={k:[number(o[k]) for o in obs] for k in BENCH+PHASE}
    need(all(v>-1 for k in x for v in x[k] if k in BENCH),'invalid daily return')
    m={k:path_stats(x[k]) for k in BENCH}
    d=[math.log1p(a)-math.log1p(z) for a,z in zip(x['candidate'],x['incumbent'])]
    need(all(abs(x["phase0"][i]-v)<1e-10 for i,v in enumerate(d)),"phase0 inconsistent with ledger")
    md=m['candidate']['mdd']-m['incumbent']['mdd']
    gap=largest_dd_gap(x['candidate'],x['incumbent'])
    r=dict(id=uid,through=through,synthetic=cfg['synthetic'],days=n,planned=len(days),block=L,
           full_blocks=n//L,live_enabled=False,net_paths=m,delta_mdd=md,largest_current_dd_gap=gap,
           matured_entries=sum(int(o['matured_entries']) for o in obs),pending_at_close=int(obs[-1]['pending_entries']),
           primary_daily_log=st.mean(d),campaign=cfg['campaign'],candidate_weights=b['weights'])
    if not b['changed']: r.update(status='NO_CHANGE',reasons=['no robust development signal'])
    elif any(o['risk_ok']!='1' for o in obs) or max(md,gap)>.02+1e-12:
        r.update(status='PAUSE_RISK',reasons=['risk flag or extra drawdown over 2 percentage points'])
    elif n<len(days):r.update(status='OBSERVE',reasons=['not at scheduled final look'])
    elif n//L<12 or not r['matured_entries'] or r['pending_at_close']>0:r.update(status='INSUFFICIENT',reasons=['insufficient blocks, no settled entries or pending at final close'])
    else:
        alpha=.05/cfg['trials']
        low,B=moving_lower(d,L,alpha)
        phase=[sum(x[k]) for k in PHASE]
        tests={'paired_lower_above_zero':low>0,
               'beats_same_names_equal':m['candidate']['total']>m['equal']['total'],
               'beats_benchmark':m['candidate']['total']>m['benchmark']['total'],
               'beats_no_trade':m['candidate']['total']>m['unchanged']['total'],
               'paired_stress':m['candidate_2x']['total']>m['incumbent_2x']['total'],
               'robust_phases':sum(v>0 for v in phase)>=4,
               'multiple_positive_periods':all(sum(d[j*n//3:(j+1)*n//3])>0 for j in range(3))}
        r.update(alpha=alpha,lower_daily_log=low,resamples=B,phase_sums=phase,checks=tests,
                 status='PAPER_REVIEW' if all(tests.values()) else 'REJECT',reasons=[k for k,v in tests.items() if not v])
    return r,obs
def evaluate(lock,ledger,through,out):
    """A journal is the single source of truth. Idempotent for the same data prefix."""
    root=Path(out)
    with busy(root):
        try:
            r,obs=inspect(lock,ledger,through)
            book=root/'history.json';log=load(book) if book.exists() else []
            prev='0'*64
            for record in log:
                need(record['hash']==digest(record['payload']) and record['payload']['prev']==prev,'history changed')
                old=record['payload']
                k=old['report']['days']
                need(k<=len(obs) and old['report']['id']==r['id'] and digest(obs[:k])==old['rows_hash'],'historical inputs changed')
                prev=record['hash']
            if not log or log[-1]['payload']['report']['days']!=len(obs):
                payload=dict(report=r,prev=prev,rows_hash=digest(obs))
                log.append(dict(hash=digest(payload),payload=payload))
                save(book,log)
            else:
                need(r==log[-1]['payload']['report'],'non-reproducible')
            save(root/'status.json',r)
            return r
        except Exception as e:
            save(root/'status.json',dict(status='BLOCK_DATA',live_enabled=False,reason=str(e)))
            raise

def demo(root):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    need(not any(root.iterdir()),'demo requires empty directory')
    d0=date(2025,1,2)
    days=[str(d0+timedelta(days=i)) for i in range(345) if (d0+timedelta(days=i)).weekday()<5][:240]
    prior=dict(trend=15,setup=20,flows=25,sales=10,quality=5,value=5,sector=10,defensive=10)
    cfg=dict(synthetic=True,campaign='offline-example-01',scope='DEMO_5D',calendar_version='MOCK_WEEKDAYS',
        universe='DEMO',currency='TWD',incumbent_id='fixture-01',data_version='DEMO',timezone='Asia/Taipei',
        frozen_at='2025-01-01T18:00:00+08:00',prior=prior,horizon=5,trials=4,sessions=days)
    fold=[]
    for j in range(6):
        d=date(2023,1,1)+timedelta(days=100*j)
        fold.append(dict(start=str(d),end=str(d+timedelta(days=85)),available_at=str(d+timedelta(days=93))+'T18:00:00+08:00',
                        **{k:(.004 if k=='flows' else -.002 if k=='setup' else 0) for k in prior}))
    save(root/'plan.json',cfg)
    writecsv(root/'folds.csv',list(fold[0]),fold)
    u=freeze(root/'plan.json',root/'folds.csv',root/'lock.json')
    rows=[]
    rng=random.Random(444)
    for i,day in enumerate(days):
        z=rng.uniform(-.004,.004);delta=.00045+rng.uniform(-.0003,.0003)
        rows.append(dict(day=day,lock_id=u['lock_id'],batch='mock'+str(i),data_ok=1,execution_ok=1,risk_ok=1,
                      matured_entries=int(i>=5 and i%5==4),pending_entries=int(i<len(days)-1),
                      incumbent=z,candidate=z+delta,equal=z+.00001,benchmark=z-.00004,unchanged=z+.00008,
                      candidate_2x=z+delta-.0001,incumbent_2x=z-.00006,**{k:math.log1p(z+delta)-math.log1p(z)-.00002*j for j,k in enumerate(PHASE)}))
    for i in (100,len(days)):
        fn=root/('day100.csv' if i==100 else 'paired.csv')
        writecsv(fn,COLS,rows[:i])
        v=evaluate(root/'lock.json',fn,days[i-1],root/'journal')
    return v
if __name__=="__main__":
    try:
        mode,*a=sys.argv[1:]
        result={'freeze':freeze,'evaluate':evaluate,'demo':demo}[mode](*a)
        print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    except Exception as e:
        print("BLOCKED:",str(e),file=sys.stderr)
        sys.exit(2)

