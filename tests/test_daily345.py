"""Contracts for v3.45: dates, eligibility, UI decisions and immutable forward settlement."""
import copy, io, json, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from kosto import daily_data as dt,daily_model as dm,decision as dc,daybook as db
from kosto.sessions import clock,local
from kosto.config import load_config
from kosto.intraday import best_quote
from kosto.us.engine import universe_table

@pytest.fixture(scope="module")
def demo():return dt.demonstration("TW")

@pytest.fixture(scope="module")
def snap(demo):return dm.run(demo,20,now="2026-12-15 17:00")

@pytest.mark.parametrize("scope",list(dt.LABELS))
def test_all_scopes_and_horizons(scope):
    f=dt.demonstration(scope);g=next(iter(f.info.values()))["group"]
    f=f.subset(g)
    for h in ((20,60,120) if f.etf else (5,20,60)):
        s=dm.run(f,h)
        assert s["demo"] and len(s["rows"])==len(f.c.columns)
        assert all(x["group"]==g for x in s["rows"])
        assert sum(s["weights"].values())==100
        assert not dc.decide(s)["paper"]
        assert all(x["score"] is None or x["score"]==pytest.approx(50+sum(v or 0 for v in x["contributions"].values())) for x in s["rows"])
        json.dumps(s,allow_nan=False)

def test_no_publication_demo(demo,snap):
    with pytest.raises(ValueError):db.bundle([demo])
    assert not db.finalize(demo,snap,[])["current_saved"]

def test_demo_no_live_network(snap):
    assert dc.pull(snap,["TW04"])=={}
    d=dc.decide(snap)
    assert d["live_enabled"] is False and not d["paper"]

@pytest.mark.parametrize("market,time,phase",[
 ("TW","2026-10-26 10:00","休市"),("TW","2027-02-02 10:00","僅交割"),
 ("TW","2026-12-16 13:30","盤後"),("US","2026-11-26 10:30","休市"),
 ("US","2026-11-27 13:01","盤後"),("TW","2035-04-11 10:00","缺交易曆")])
def test_clock(market,time,phase):assert clock(market,time)["phase"]==phase

def test_timezones():
    assert clock("US","2026-07-08 22:00+08:00")["phase"]=="盤中"
    assert clock("US","2026-12-15 22:00+08:00")["phase"]=="盤前"

def test_account_exposure():
    a=dc.account("2330,10,半導體\nTSM,5,半導體\n0050,50,基金,ETF","0050,2330,40,半導體",limit=.35)
    assert a["company"]["2330"]==pytest.approx(.35)
    assert a["unknown"]==pytest.approx(.3)
    assert a["cash"]==pytest.approx(.35)
    assert a["warnings"]

@pytest.mark.parametrize("text,funds",[("2330,105,半導體",""),("A,nan,tech",""),("A,20,a\nA,50,b",""),
        ("A,10,c","F,A,20,a\nF,B,100,c"),("A,-3,c",""),("A,50,b","F,A,20,a\nF,A,30,a")])
def test_invalid_account(text,funds):
    with pytest.raises(ValueError):dc.account(text,funds)

def test_risk_limits(snap):
    sig=dc.decide(snap)
    assert sig["trial"]
    a=dc.account("TW04,10,消費",reserve=.30,limit=.1)
    z=dc.decide(snap,a)
    assert "TW04" not in z["trial"] and z["alerts"]
    assert z["cash_trial"]>=a["capital"]*.3
    assert not dc.decide(snap,dc.account(reserve=1))["trial"]
    assert sig["decision_id"]!=z["decision_id"]

def test_quote_types():
    at=local("TW","2026-12-16 10:30")
    q=dict(stamp="20261216 10:29:45",price=100.,ask=100.,bid=99.9,kind="trade")
    assert dc.quote(q,"TW",at)["fresh"]
    for spec in ({"kind":"delayed"},{"bid":98.},{"stamp":"20261216 10:31:00"},{"locked":True},
                 {"stamp":"20261216 10:20:00"},{"stamp":"20261215 10:29:45"},{"ask":None}):
        assert not dc.quote({**q,**spec},"TW",at)["fresh"]
    assert not dc.quote({},"TW",at)["fresh"]

def test_no_paper_when_unverified(snap):
    z=copy.deepcopy(snap)
    z.update(demo=False,blocked=[])
    assert not dc.decide(z,now="2026-12-15 16:00")["paper"]
    z["forward"]={**db.view([],z),"current_saved":True,"passed":True}
    z["history"]["passed"]=True
    # Only for forcing the gating branches of the pure function.
    d=dc.decide(z,now="2026-12-15 16:00")
    assert d["paper"] and not d["live_enabled"]
    assert not dc.decide(z,now="2026-12-16 10:00")["paper"]
    assert not dc.decide(z,now="2026-12-16 17:00")["paper"]
    q={r["ticker"]:dict(stamp="20261216 09:30:15",price=r["price"],kind="trade",ask=r["price"],bid=.999*r["price"]) for r in z["rows"] if r["ticker"] in z["leaders"]}
    d=dc.decide(z,quotes=q,now="2026-12-16 09:30:30")
    assert d["paper"] and d["fresh"]==len(z["leaders"])
    assert d["decision_id"]==dc.decide(z,quotes=q,now="2026-12-16 09:30:31")["decision_id"]

def test_file_rejected():
    header="date,ticker,close,adj,open,amount"
    r="2026-12-15,0050,100,100,99,12000000"
    def read(x):return dt.csv_feed(io.StringIO(x),"TW_ETF")
    demo=read(header+"\n"+r)
    assert "0050" in demo.raw.columns
    with pytest.raises(ValueError):read(header+"\n"+r+"\n"+r)
    with pytest.raises(ValueError):read(header+"\n"+r.replace("2026-12-15","2026-12-13"))
    with pytest.raises(ValueError):read(header+",pe,known_at\n"+r+",10,2026-12-15T16:00+08:00")
    good=read(header+",pe,known_at\n"+r+",10,2026-12-15T11:30+08:00")
    assert good.extra["pe"].iloc[-1,0]==10

def test_forward_immutable_and_gap(demo):
    # Artificial inputs in a temporary journal, never a distribution artifact.
    f=copy.deepcopy(demo);f.demo=False
    sub=f.subset("個股","2026-11-30 17:00")
    x=dm.run(sub,5,now="2026-11-30 17:00")
    assert not x["blocked"] and "教學模擬" not in x["blocked"]
    log=[]
    v=db.finalize(sub,x,log,"2026-11-30 17:00")
    assert len(log)==1 and v["pending"]==1
    db.finalize(sub,x,log,"2026-11-30 20:00")
    assert len(log)==1
    y=dm.run(f,5,now="2026-12-15 17:00")
    v=db.finalize(f,y,log,"2026-12-15 17:00")
    assert len(log)==3 and log[1]["type"]=="settled" and v["settled"]==1
    log[0]["threshold"]=222
    with pytest.raises(ValueError):db.verify(log)

def test_no_late_backfill(demo):
    f=copy.deepcopy(demo);f.demo=False
    s=dm.run(f,20,now="2026-12-16 10:00")
    log=[];view=db.finalize(f,s,log,"2026-12-16 10:00")
    assert view["pending"]==0 and not log[0]["eligible"]

def test_missing_outcome_not_replaced(demo):
    f=copy.deepcopy(demo);i=len(f.c)-10
    cols=list(f.c.columns)
    f.o.iloc[i+1,0]=np.nan
    assert dm.settle(f,i,5,cols[:2],cols,50) is None
    assert dm.settle(f,i,5,[],cols,50)["abstain"]

def test_no_future_for_score_or_cutoff(demo):
    f=copy.deepcopy(demo)
    x=dm.run(f,20)
    f.c.iloc[-100:]*=1.1
    y=dm.run(f,20)
    assert x["history"]["table"]==y["history"]["table"]
    assert x["threshold"]==y["threshold"]
    a=dm.features(f,20)["score"]
    b=dm.features(demo,20)["score"]
    pd.testing.assert_frame_equal(a.iloc[:-100],b.iloc[:-100])

def test_cash_flow_bp(demo):
    f=copy.deepcopy(demo); i=120; tick=list(f.c.columns[:2])
    f.o.iloc[i+1,:2]=f.c.iloc[i,:2]
    a=dm.settle(f,i,5,tick,tick,50)
    assert a["fills"]==2 and a["diff"]==pytest.approx(-.005)
    assert a["stress"]-a["bench"]==pytest.approx(-.01)
    f.o.iloc[i+1,0]*=1.1
    assert dm.settle(f,i,5,tick,tick,50)["fills"]==1

def test_integrity(tmp_path):
    p=tmp_path/"a.gz"
    x=db.seal(dict(schema="kosto-daily-1",journal=[],books={}))
    db.write(p,x)
    assert db.read(p.read_bytes())==x
    with db.exclusive(p):
        with pytest.raises(FileExistsError):
            with db.exclusive(p):pass
    x["books"]["x"]=True
    with pytest.raises(ValueError):db.write(p,x)

@pytest.mark.parametrize("m",["TW","US"])
def test_download_adapter(m,monkeypatch):
    import requests
    code="AAPL" if m=="US" else "2330"
    class Response:
        def raise_for_status(self):pass
        def json(self):
            return {"chart":{"result":[{"meta":{"currency":"USD" if m=="US" else "TWD","symbol":code if m=="US" else "2330.TW","instrumentType":"EQUITY"},
                "timestamp":[int(pd.Timestamp("2026-12-14",tz="UTC").timestamp())],
                "indicators":{"adjclose":[{"adjclose":[101]}],"quote":[{"open":[100],"volume":[1e6],"close":[101]}]}}]}}
    monkeypatch.setattr(requests,"get",lambda *a,**k:Response())
    raw,err=dt.fetch_watch(m,code)
    out=dt.csv_feed(io.BytesIO(raw),m)
    assert not err and out.raw.at[pd.Timestamp("2026-12-14"),code]==101
    assert out.info[code]["sector"]!="未知"

def test_us_native():
    from tests.test_v34 import _bundle
    b,_=_bundle()
    f=dt.native_us(b)
    s=dm.run(f,20,now="2026-12-15 17:00")
    assert len(s["rows"])==40 and s["blocked"] and s["model"]=="價量"
    assert "SPY" not in f.raw and "SPY" in dt.native_us(b,True).raw

def test_ledger_export(tmp_path,demo):
    f=copy.deepcopy(demo);f.demo=False
    out=db.bundle([f],now="2026-12-15 17:00")
    db.write(tmp_path/"x.gz",out)
    saved=db.read((tmp_path/"x.gz").read_bytes())
    assert len(saved["books"])==3 and len(saved["journal"])==3
    out2=db.bundle([f],saved,now="2026-12-15 18:00")
    assert out2["journal"]==saved["journal"]


def test_next_open_stricter_than_gap(demo):
    f=copy.deepcopy(demo)
    i=120
    t=f.c.columns[0]
    f.o.at[f.c.index[i+1],t]=f.c[t].iloc[i]*1.015
    p=f.raw[t].iloc[i]
    a=dm.settle(f,i,5,[t],[t],50,{t:p*1.01})
    assert a["fills"]==0 and a["legs"][0]["net"]==0
    assert dm.settle(f,i,5,[t],[t],50,{t:p*1.02})["fills"]==1
    assert dm.settle(f,i,5,[t],[t],50,{}) is None

def test_no_stale_cap_after_breach(snap):
    z=copy.deepcopy(snap)
    z.update(demo=False,blocked=[])
    z["forward"]={**db.view([],z),"current_saved":True,"passed":True}
    z["history"]["passed"]=True
    a=dc.account("ABC,11,金融")
    r=dc.decide(z,a,now="2026-12-15 17:30")
    assert r["problems"] and not r["paper"] and not any(x["target_qty"] for x in r["rows"])

def test_prior_snapshot_is_readonly_fallback(demo):
    f=copy.deepcopy(demo);f.demo=False
    a=db.bundle([f],now="2026-12-15 17:00")
    f.failed=["XX"]
    b=db.bundle([f],a,now="2026-12-15 18:00")
    assert b["last_complete"]==a["books"] and all(s["blocked"] for s in b["books"].values())
    assert all(not dc.decide(s,now="2026-12-15 18:00")["paper"] for s in b["books"].values())
    assert all(not s["blocked"] for s in a["books"].values())

def test_no_carry_over_of_prior_flow():
    header="date,ticker,close,adj,open,amount,flows,known_at"
    row="2026-12-15,0012,100,100,99,12000000,222,2026-12-14T13:00+08:00"
    with pytest.raises(ValueError,match="籌碼"):
        dt.csv_feed(io.StringIO(header+"\n"+row),"TW")


def test_local_event_freeze_suppresses_position_only(snap):
    target=dc.decide(snap)["trial"][0]
    old=copy.deepcopy(snap)
    z=dc.decide(snap,dc.account(pauses=target+",待核對重大公告"))
    item=next(r for r in z["rows"] if r["ticker"]==target)
    assert z["alerts"] and item["trial_qty"]==item["target_qty"]==0
    assert target not in z["watch"] and any("重大事件暫停" in s for s in item["limits"])
    assert snap==old
    assert "2330" in dc.account(pauses="TSM,待核對財報")["paused"]

def test_local_event_freeze_etf():
    s=dm.run(dt.demonstration("TW_ETF").subset("成長型"),20)
    t=s["rows"][0]["ticker"]
    a=dc.account(funds=t+",2330,100,半導體",pauses="TSM,待核對財報")
    r=dc.decide(s,a)["rows"][0]
    assert r["trial_qty"]==0 and any("重大事件暫停" in k for k in r["limits"])

def test_same_policy_changes_include_prior_date(demo):
    f=copy.deepcopy(demo);f.demo=False
    log=[]
    for day in ("2026-12-14","2026-12-15"):
        tm=day+" 17:30"
        g=f.subset("個股",tm);s=dm.run(g,20,now=tm)
        v=db.finalize(g,s,log,tm)
    assert v["changes"]["date"]=="2026-12-14"
    assert set(v["changes"]["entered"])==set(log[1]["names"])-set(log[0]["names"])
    assert set(v["changes"]["left"])==set(log[0]["names"])-set(log[1]["names"])

def test_etf_comparable_universe():
    assert dt.category("TW","009804")==dt.category("TW","009803")==dt.category("TW","0050")
    assert dt.category("TW","00939")!=dt.category("TW","009804")

def test_broken_adjustments_are_not_raw_fallback(monkeypatch):
    import requests
    class Response:
        def raise_for_status(self):pass
        def json(self):
            return {"chart":{"result":[{"meta":{"currency":"USD","symbol":"TEST","instrumentType":"EQUITY"},
                "timestamp":[1797030000,1797289200],
                "indicators":{"adjclose":[{"adjclose":[101]}],"quote":[{"open":[100,100],"volume":[1e6,1e6],"close":[101,101]}]}}]}}
    def get(*a,**k):
        assert k["params"]["period2"]-k["params"]["period1"]>17*365*86400
        return Response()
    monkeypatch.setattr(requests,"get",get)
    with pytest.raises(ValueError,match="未取得"):
        dt.fetch_watch("US","TEST",18)

