import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';
import handler from '../worker/index.js';
const js=['constants','engine'].map(k=>readFileSync('src/'+k+'.js','utf8')).join('\n');
const mod=await import('data:text/javascript;base64,'+Buffer.from(js+'\nexport {names,terms,sample,calculate,forward,budget,clock,parseCSV,review}').toString('base64'));
const {names,terms,sample,calculate,forward,budget,clock,parseCSV,review}=mod;
const ext=n=>import('data:text/javascript;base64,'+Buffer.from(js+'\nexport {'+n+'}').toString('base64'));
const check=async(url,init)=>handler.fetch(new Request('https://local.invalid'+url,init));
const a={hold:"2330,6,半導體\nTSM,5,半導體\n0050,10,ETF,ETF",capital:1e6,reserve:20,limit:10,sector:35,per:4,pause:'TW01'};
const tests=[];
async function test(name,fn){try{await fn();tests.push(name);console.log('PASS',name)}catch(e){console.error('FAIL',name,e.message.substring(0,300));process.exit(1)}}
for(const s of Object.keys(names))for(const h of terms(s)){
 await test(s+'-'+h,()=>{
  const f=sample(s),R=calculate(f,f.items[0].group,h);
  assert.equal(R.rows.length,12);assert.equal(Object.values(R.w).reduce((a,b)=>a+b,0),100);
  assert.ok(R.plan.picks.length<=3);assert.throws(()=>forward(R,[],true));
  assert.ok(R.rows.every(r=>r.score>=0&&r.score<=100));
  const b=review(R,a);assert.ok(Array.from(b.checks.values()).every(r=>r.qty===0))
 })
}
await test('calendar',()=>{assert.equal(clock('TW',Date.parse('2027-02-02T10:30+08:00')).phase,'休市');assert.equal(clock('US',Date.parse('2026-11-27T13:10-05:00')).phase,'盤後')});
await test('overlap',()=>{const b=budget(a);assert.equal(b.company.get('2330'),11);assert.equal(b.unknown,10);assert.ok(b.alerts.length>1);assert.throws(()=>budget({...a,hold:'A,101,tech'}))});
await test('CSV validation',()=>{assert.throws(()=>parseCSV('id,ticker\n1,2','TW'));assert.throws(()=>parseCSV('date,ticker,open,close,adj,amount,pe,known_at\n2026-12-14,0050,1,1,1,1,1,2026-12-14T19:00+08:00','TW'),/未公開/)});
await test('frozen log and settlement',()=>{
 const f=sample('TW');f.demo=false;
 const p=structuredClone(f);p.items.forEach(x=>x.bars=x.bars.filter(b=>b.d<='2026-11-30'));
 const date=Date.parse('2026-11-30T19:00+08:00'),later=Date.parse('2026-12-15T19:00+08:00');
 const r=calculate(p,'個股',5,date);
 assert.equal(r.issues.length,0);
 const fw=forward(r,[],true,date);
 assert.equal(fw.log.length,1);assert.equal(forward(r,fw.log,true,date).log.length,1);
 assert.throws(()=>forward(r,fw.log,true,Date.parse('2026-12-01T10:00+08:00')));
 const r2=calculate(f,'個股',5,later),fw2=forward(r2,fw.log,true,later);
 assert.ok(fw2.log[0].result);assert.equal(fw2.log.length,2);assert.deepEqual(fw.log[0].plan,fw2.log[0].plan)
});
await test('manifest and icon',async()=>{assert.equal((await (await check('/manifest.webmanifest')).json()).display,'standalone');assert.equal((await check('/icon.png')).headers.get('content-type'),'image/png');assert.ok((await (await check('/')).text()).includes('apple-mobile-web-app-capable'))});
await test('price service guards',async()=>{
 assert.equal((await check('/api/close?s=TW&t=2330')).status,401);
 assert.equal((await check('/api/close?s=TW&t=abc',{headers:{'oai-authenticated-user-id':'test'}})).status,400);
 assert.equal((await check('/api/close',{method:'POST'})).status,405)
});
await test('price response vs malformed adjustment',async()=>{
 const init={headers:{'oai-authenticated-user-id':'test'}},dates=Array.from({length:125},(_,i)=>1735700000+86400*i);
 let wrong=false;
 const arr=dates.map(()=>100);
 const original=globalThis.fetch;
 try{
  globalThis.fetch=async()=>Response.json({chart:{result:[{timestamp:dates,meta:{symbol:'2330.TW',currency:'TWD',dataGranularity:'1d',instrumentType:'EQUITY'},indicators:{quote:[{close:arr,open:arr,volume:arr}],adjclose:[{adjclose:wrong?[1]:arr}]}}]}});
  const read=async()=> (await (await check('/api/close?s=TW&t=2330',init)).json()).items[0];
  assert.equal((await read()).bars.length,125);wrong=true;assert.equal((await read()).error,true)
 }finally{globalThis.fetch=original}
});
// ---------------- 3.47 P0 工項（KOSTO_346_Claude.md 第 8 節）：每項先重現再修
const P0=await import('./tests347.mjs');
await P0.run({test,ext,check,assert,mod});
await P0.runP003({test,ext,assert});
await P0.runP045({test,ext,check,assert});
await P0.runP006({test,ext,assert});
const V348=await import('./tests348.mjs');
await V348.run({test,ext,assert});
console.log(tests.length+' mobile checks passed')

