"""Standalone unit tests. Artificial figures, never performance evidence."""
import datetime as dt
from tempfile import TemporaryDirectory
from rc20 import BASE,designs,ZERO,score,screen
from pathlib import Path
import csv, math

def must_fail(call):
    try:
        call()
    except (ValueError,KeyError):
        return
    raise AssertionError('invalid input accepted')

def check():
    count=0
    for h in BASE:
        g=dict(designs(h))
        assert len(g)==(27 if h=="long" else 81)
        assert len(dict(designs(h,"CK")))==9
        for key,row in g.items():
            w=row['coeff']
            assert abs(sum(map(abs,w.values()))-1)<1e-10 and w['f_size']<0
            assert row['core']>=.80-1e-9
            values={k:.5 if v>0 else -.5 for k,v in w.items()}
            val,terms,actual=score(h,key,values)
            assert abs(val-.5)<1e-10 and key==actual
            val,_,actual=score(h,key,values,['X','N'])
            assert actual.endswith("X0N0") and abs(val-.5)<1e-10
            count+=1
    must_fail(lambda:score('mid',ZERO,{}))
    must_fail(lambda:score('mid',ZERO,{k:float('nan') for k in g[ZERO]['coeff']}))
    must_fail(lambda:score('long','C0K0X1N0',{}))
    must_fail(lambda:score('short',ZERO,{},['C']))
    assert count==189
    with TemporaryDirectory() as d:
        src=Path(d)/"synthetic.csv"
        today=dt.date(2024,1,1)
        paths=['B0R','ETF']+list(dict(designs('mid','CK')))
        target='C1K1X0N0'
        labels="date fit_end h stage source audit_ok id base s15 s20 plus50 turnover".split()
        rows=[]
        def run(data):
            with src.open('w',newline='') as f:
                out=csv.writer(f)
                out.writerow(labels)
                out.writerows(data)
            return screen(src,'mid','CK','2025-12-31')
        for t in range(260):
            while today.weekday()>4:
                today+=dt.timedelta(days=1)
            for k in paths:
                r=.002*math.sin(t)+(.0002 if k==target else 0.)
                rows.append([today.isoformat(),'2023-12-29','mid','inner','PIT_REPLAY','1',k,
                             r,r-.00001,r-.00002,r-.00003,.01])
            today+=dt.timedelta(days=1)
        a=run(rows)
        assert a['action']=='TEST_OUTER_ONLY' and a['selected']==target
        assert a==run(rows[::-1])
        assert run(rows[:120*len(paths)])['action']=='TOO_SHORT'
        must_fail(lambda:run(rows[:-1]))
        must_fail(lambda:run(rows+[rows[-1]]))
        for col,value in [(0,'2026-01-01'),(1,'2024-01-01'),(2,'long'),(3,'outer'),
                          (4,'ACTUAL'),(5,'0'),(6,'bogus'),(7,-1),(8,.5),(9,float('nan')),(11,-1)]:
            first=rows[0].copy()
            first[col]=value
            must_fail(lambda:run([first]+rows[1:]))
        for i,row in enumerate(rows):
            row[7:11]=rows[i-i%len(paths)][7:11]
        assert run(rows)['action']=='KEEP_CONTROL'
    print("PASS: 189 candidate vectors, scoring, frozen paths, short/tied panels, and input rejection (synthetic tests only).")
if __name__=='__main__':
    check()
