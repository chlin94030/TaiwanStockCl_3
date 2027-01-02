"""Design-review regression examples, NOT a trading engine. Run: python -I contracts23.py PATH_TO_KOSTO_LAB
Designed to go red on 3.57.0. For revised schemas adapt field access, keep the semantic expectations and positive controls.
"""
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import unittest
import re
import numpy as np
import pandas as pd
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(sys.argv.pop(1)).resolve()))
from kosto import autopilot as ap, rc21_report as rp, rc21_walk as w, rc20_ledger as ledger
from kosto import pulse, slides, read, scorebook
from kosto.us import leaders

def market():
    z=np.zeros((5,8))
    return NS(R=z.copy(),GAP=z.copy(),pos=np.array([0]),buy=z==0,sell=z==0,
              px=np.full((1,8),50.),adv=np.full((1,8),50e6),vol=np.full((1,8),.02),
              br=np.zeros(5),bgap=np.zeros(5))

def gate(phases=5,pc=.01):
    test={"lo":.01,"mean":.02}
    q={"spaced":{"n":24},"vs_b":test,"vs_cm":test,"ic":test,"draw_b":{"positive":1.},"draw_eq":{"positive":1.}}
    model={"by":{"5":q},"year":{y:{"n":200,"ex":.01} for y in ('2019','2020','2021')},
           "account":{"wins":phases,"phases":phases,"mdd":.2,"mdd_0050":.2},"p_adj":{"vs_b":.01,"vs_cm":pc}}
    return rp.verdict(model,5,False)["ok"]

def review(same):
    line,ent="R22-B2","B0R.C2"
    fwd={"rows":[{"line":line,"h":"short","H":5,"spaced":52,"ci":{"lo":.01}}],
         "accounts":{k+"|short":{"mdd":-.12} for k in [line,"R21-B0R"]}}
    walk={"h":{"short":{"models":{ent:{"verdict":{"ok":True,"passed":8}}}}}}
    tracks={"A":{"windows":[{"selected":ent}],"enough":same},"B":{"windows":[{"selected":"CORE"}],"enough":True}}
    longrun={"nested":{"h":{"short":{"nested":tracks}}}}
    return ap.review(fwd,walk,longrun,{},"2027-01-01")["promote"]

def us(drop_etf=False,missing_open=False):
    c=pd.DataFrame({"AAA":[100.,100.,130.],"SPY":[100.]*3},index=pd.bdate_range("2023-01-03",periods=3))
    if drop_etf:
        c=c[["AAA"]]
    o=c.copy()
    if missing_open:
        o.iloc[2,0]=np.nan
    row={"date":"2023-01-03","pool":"SPX","view":"LEAD","names":["AAA"],"w":[1.]}
    return leaders.settle({"C":c,"O":o,"leaders_log":[row]},1)

class Review23(unittest.TestCase):
    def test_control_exitable_complete_seats(self):
        x=w.Fwd(market(),1e6,hs=(1,))
        self.assertTrue(np.isfinite(x.basket(0,np.arange(8))[0]))
        self.assertTrue((x.exit[0,0]==2).all())
    def test_control_us_open_is_observed(self):
        self.assertAlmostEqual(us().iloc[0]["net"],.2974013)
    def test_01_unexited_not_realized(self):
        m=market()
        m.sell[2:,0]=False
        x=w.Fwd(m,1e6,hs=(1,))
        self.assertFalse(np.isfinite(x.basket(0,np.arange(8))[0]))
    def test_03_selection_and_years_on_same_track(self):
        self.assertEqual(review(False),[])
    def test_03_no_promotion_without_spec_evidence(self):
        self.assertEqual(review(True),[])
    def test_04_reject_one_phase(self):
        self.assertFalse(gate(phases=1))
    def test_04_reject_one_missing_p(self):
        self.assertFalse(gate(pc=None))
    def test_06_same_score_has_same_rank(self):
        self.assertTrue(np.allclose(w._pct(np.ones(40)),.5))
    def test_06_constant_rho_not_identifiable(self):
        rho=scorebook.table([np.full(40,87.)],[np.zeros(40)]).get("rho")
        self.assertTrue(rho is None or not np.isfinite(rho))
    def test_07_no_duplicate_controls_when_feasible(self):
        idx=np.arange(48)
        bk,_=w.buckets(idx,np.ones(48,bool),np.repeat(np.arange(8),6),idx,idx)
        z=w.draws(np.random.default_rng(20261230),bk[[0,2,6,8,12,14,18,20]],1000)
        self.assertTrue(z.shape==(1000,8) and all(len(set(a))==8 for a in z))
    def test_10_open_above_budget(self):
        m=market()
        m.px[:]=124.
        m.GAP[1,0]=.05
        self.assertFalse(w.Fwd(m,1e6,cost=ledger.Cost(lot=1000),hs=(1,)).fill[0,0])
    def test_11_no_usable_exit(self):
        self.assertEqual(us(missing_open=True)["diff"].notna().sum(),0)
    def test_11_no_comparable_benchmark(self):
        self.assertEqual(us(drop_etf=True)["diff"].notna().sum(),0)
    def test_17_equal_flow(self):
        self.assertTrue(np.allclose(pulse.pct_rank(np.zeros((1,5))),.5))
    def test_19_unverified_gap_suppressed(self):
        v={"date":"2026-10-27","link":{"pred":{"gap":.002,"lo":-.003,"hi":.006,"tested":False}},
           "analysis":{"regime":["normal","正常"]},"picks":[],"movers":[]}
        self.assertNotIn("+0.2%",str(slides.build(v,market_only=True)))
    def test_20_axis_labels_distinct(self):
        v=read.window(pd.bdate_range("2025-01-01",periods=70),np.linspace(100,100.4,70))
        labels=re.findall(r"text-anchor='end'>([\d.,]+)</text>",read.chart(v))
        self.assertTrue(len(labels)>=2 and len(set(labels))==len(labels))
if __name__=="__main__":
    unittest.main(verbosity=2)

