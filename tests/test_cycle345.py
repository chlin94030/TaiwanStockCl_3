import unittest, tempfile
from pathlib import Path
from kosto import cycle as c
class Contract(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d=Path(self.tmp.name)/'session'
        self.v=c.demo(self.d)
        self.lk=self.d/'lock.json';self.rows=c.readrows(self.d/'paired.csv',c.COLS)
        self.out=self.d/'check'
    def go(self,end=None):
        c.writecsv(self.d/'test.csv',c.COLS,self.rows)
        r=c.evaluate(self.lk,self.d/'test.csv',end or self.rows[-1]['day'],self.out)
        self.assertFalse(r['live_enabled'])
        return r
    def blocked(self):
        with self.assertRaises(ValueError): self.go()
        self.assertEqual(c.load(self.out/'status.json')['status'],'BLOCK_DATA')
    def test_demo(self):
        self.assertEqual(self.v['status'],'PAPER_REVIEW')
        self.assertEqual(self.v['candidate_weights']['flows'],27)
        self.assertEqual(self.v['candidate_weights']['setup'],18)
        self.assertTrue(self.v['synthetic'])
        self.assertFalse(self.v['live_enabled'])
    def test_incomplete(self):
        self.rows=self.rows[:100]
        r=self.go();self.assertEqual(r['status'],'OBSERVE')
        self.assertNotIn('lower_daily_log',r)
    def test_duplicate_day(self):
        self.rows.insert(5,dict(self.rows[4]));self.blocked()
    def test_missing_session(self):
        del self.rows[14];self.blocked()
    def test_nonfinite(self):
        self.rows[5]['phase1']='nan';self.blocked()
    def test_stale(self):
        self.rows[14]['data_ok']='0';self.blocked()
    def test_execution(self):
        self.rows[14]['execution_ok']='0';self.blocked()
    def test_phase0_reconciliation(self):
        self.rows[2]['phase0']='.02';self.blocked()
    def test_guard(self):
        self.rows[33]['risk_ok']='0';self.assertEqual(self.go()['status'],'PAUSE_RISK')
    def test_drawdown(self):
        self.rows[9]['candidate']='-.25'
        self.rows[9]['phase0']=str(c.math.log1p(-.25)-c.math.log1p(float(self.rows[9]['incumbent'])))
        self.assertEqual(self.go()['status'],'PAUSE_RISK')
    def test_phase_tie(self):
        for r in self.rows:r['phase1']=r['phase2']='0'
        self.assertIn('robust_phases',self.go()['reasons'])
    def test_no_gain(self):
        for r in self.rows:r['candidate']=r['incumbent'];r['phase0']='0'
        self.assertEqual(self.go()['status'],'REJECT')
    def test_costs(self):
        for r in self.rows:r['candidate_2x']=r['incumbent_2x']
        self.assertIn('paired_stress',self.go()['reasons'])
    def test_pending(self):
        self.rows[-1]['pending_entries']='2'
        self.assertEqual(self.go()['status'],'INSUFFICIENT')
    def test_no_settled(self):
        for r in self.rows:r['matured_entries']='0'
        self.assertEqual(self.go()['status'],'INSUFFICIENT')
    def test_superseded(self):
        self.rows[-1]['lock_id']='mock';self.blocked()
    def test_idempotence(self):
        a=self.go();b=self.go();self.assertEqual(a,b)
        self.assertEqual(len(c.load(self.out/'history.json')),1)
    def test_past_rewrite(self):
        self.go(); self.rows[17]['benchmark']='0.001';self.blocked()
    def test_journal_rewrite(self):
        self.go()
        f=self.out/'history.json';log=c.load(f)
        log[0]['payload']['report']['status']='X';c.save(f,log);self.blocked()
    def test_future_calibration(self):
        cfg=c.load(self.d/'plan.json')
        p=self.d/'folds.csv'
        f=c.readrows(p,['start','end','available_at']+list(cfg['prior']))
        f[-1]['available_at']=cfg['frozen_at'];c.writecsv(p,list(f[0]),f)
        with self.assertRaises(ValueError):c.freeze(self.d/'plan.json',p,self.d/'new.json')
    def test_no_robust_signal(self):
        cfg=c.load(self.d/'plan.json');p=self.d/'folds.csv'
        f=c.readrows(p,['start','end','available_at']+list(cfg['prior']))
        for r in f:r['flows']='0'
        c.writecsv(p,list(f[0]),f)
        q=c.freeze(self.d/'plan.json',p,self.d/'new.json')
        self.assertFalse(q['body']['changed'])
if __name__=='__main__': unittest.main()

