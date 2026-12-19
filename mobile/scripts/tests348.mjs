// 3.48 新增測試：個股現行細節 details-v1、多重確認、母池風度（只顯示、不進分數）。舊測試全部保留。
export async function run({test,ext,assert}){
 const {detailsV1,confirmV1,poolWind,calculate,sample}=await ext('detailsV1,confirmV1,poolWind,calculate,sample');
 const up=Array.from({length:121},(_,k)=>({c:100+.5*k,p:100+.5*k,o:100+.5*k-.2,a:k===120?3.5e8:1e8}));
 await test('3.48 details-v1 definitions (rising series)',()=>{
  const d=detailsV1(up,120);
  assert.equal(d.align,'多頭排列');assert.ok(d.tags.includes('創20日新高'));assert.equal(d.redk,121);assert.ok(d.tags.includes('連121紅K'));
  assert.ok(Math.abs(d.volr-3.5)<1e-12);assert.equal(d.pos60,1);assert.equal(d.rsi,100);assert.ok(Math.abs(d.hi20)<1e-12);
  assert.ok(Math.abs(d.stop7-up[120].p*.93)<1e-9);
 });
 await test('3.48 details-v1 flat series, short history, missing bar',()=>{
  const flat=Array.from({length:121},()=>({c:50,p:50,o:50,a:1e7}));
  const d=detailsV1(flat,120);
  assert.equal(d.pos60,.5);assert.equal(d.rsi,50);assert.equal(d.wind,'亂流');assert.equal(d.redk,0);
  assert.equal(detailsV1(up,100),null);
  const gap=up.slice();gap[60]=null;assert.equal(detailsV1(gap,120),null);
 });
 await test('3.48 multi-confirmation is display only',()=>{
  assert.deepEqual(confirmV1(null),{ok:false,miss:['資料不足']});
  assert.deepEqual(confirmV1({align:'空頭排列',wind:'無風',tags:['跌破月線']}).miss,['均線空頭排列','個股無風','跌破月線']);
  const f=sample('TW'),R=calculate(f,'個股',20);
  for(const r of R.rows)assert.equal(r.confirm!==null,R.plan.picks.includes(r.t));
  assert.ok(R.rows.every(r=>'detail' in r));
  assert.equal(R.wind.basis,'母池等權代理（非大盤）');assert.equal(R.wind.seq.length,15);
 });
}
