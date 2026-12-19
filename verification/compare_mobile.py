"""Differential test over 24 deterministic price/factor configurations. No real trades."""
import json,sys,subprocess,tempfile
from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from kosto.daily_data import demonstration,csv_feed,LABELS
from kosto.daily_model import run
mobile=Path(sys.argv[1]) if len(sys.argv)>1 else root/"mobile/src"
n=0
with tempfile.TemporaryDirectory() as tmp:
    out=Path(tmp)
    runner=out/'check.mjs'
    runner.write_text((mobile/'constants.js').read_text()+'\n'+(mobile/'engine.js').read_text()+'''
import {readFileSync} from 'node:fs';
const s=process.argv[2];
const f=parseCSV(readFileSync(process.argv[3],"utf8"),s);
console.log(JSON.stringify(terms(s).map(h=>{
 const x=calculate(f,f.items[0].group,h);
 return {h,leaders:x.plan.picks,rows:x.rows.map(r=>[r.t,r.score]),T:x.T,blind:x.blind,table:x.table}
})))''')
    for s in LABELS:
        a=demonstration(s)
        a=a.subset(next(iter(a.info.values()))["group"])
        blocks=[]
        for t in a.c.columns[:8]:
            v=pd.DataFrame({"scope":s,"ticker":t,"sector":a.info[t]["sector"],"group":a.info[t]["group"],
                            "open":a.o[t]*a.raw[t]/a.c[t],"adj":a.c[t],"close":a.raw[t],"amount":a.amount[t],
                            "synthetic":1}).tail(800)
            v['date']=v.index.strftime('%Y-%m-%d')
            v['known_at']=v.date+('T09:30:00+08:00' if a.market=='TW' else 'T10:00:00-04:00')
            for k,V in a.extra.items():
                if k!="flows" or a.market=="TW":v[k]=V[t].reindex(v.index)
            blocks.append(v)
        df=pd.concat(blocks).sort_index()
        for is_rich in [False,True]:
            path=out/"test.csv"
            (df if is_rich else df.drop(columns=list(a.extra)+['known_at'],errors='ignore')).to_csv(path,index=False)
            src=csv_feed(path,s)
            res=json.loads(subprocess.check_output(["node",str(runner),s,str(path)]))
            for item in res:
                p=run(src,item['h'])
                assert item['T']==p['threshold'],(s,item['h'],'T')
                assert item['leaders']==p['leaders'],(s,item['h'],item['leaders'],p['leaders'])
                assert [t for t,v in item['rows']]==[r['ticker'] for r in p['rows']],(s,item['h'],item['rows'],[(r["ticker"],r["score"]) for r in p["rows"]])
                for (_,v),r in zip(item['rows'],p['rows']):
                    assert (v is None and r["score"] is None) or np.isclose(v,r['score'],atol=1e-8,rtol=0)
                for j,q in zip([item['blind']]+item['table'],[p['history']['test']]+p['history']['table']):
                    for k in ('n','unknown','empty','net','mean','stress','fill','maxdd','lower'):
                        assert (j[k] is None and q[k] is None) or np.isclose(j[k],q[k],atol=1e-8,rtol=0),(s,item["h"],k,j[k],q[k])
                n+=1
                print(s,p["model"],item["h"],'OK',flush=True)
print('Matched scenarios',n)
