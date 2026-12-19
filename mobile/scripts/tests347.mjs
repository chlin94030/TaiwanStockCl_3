// 3.47 P0 工項測試。由 tests.mjs 呼叫；共用同一份 constants.js＋engine.js。
export async function run({test,ext,check,assert,mod}){
 const {clock,due}=await ext('clock,due');
 const at=(iso)=>Date.parse(iso);
 // ---- P0-02 交易時段：夏令切換、提前收盤、休市、交易曆外
 await test('P0-02 US DST and early close',()=>{
  assert.equal(clock('US',at('2026-03-06T20:30:00Z')).phase,'盤中');      // 15:30 EST
  assert.equal(clock('US',at('2026-03-06T21:00:00Z')).phase,'盤後');      // 16:00 EST
  assert.equal(clock('US',at('2026-03-09T19:59:00Z')).phase,'盤中');      // 15:59 EDT（3/8 起夏令）
  assert.equal(clock('US',at('2026-03-09T20:00:00Z')).phase,'盤後');      // 16:00 EDT
  assert.equal(clock('US',at('2026-11-02T20:59:00Z')).phase,'盤中');      // 11/1 起冬令，15:59 EST
  assert.equal(clock('US',at('2026-11-27T17:59:00Z')).phase,'盤中');      // 提前收盤日 12:59
  assert.equal(clock('US',at('2026-11-27T18:00:00Z')).phase,'盤後');      // 13:00 收盤
 });
 await test('P0-02 holidays and calendar edge',()=>{
  const c=clock('TW',at('2026-10-09T03:00:00Z'));
  assert.equal(c.phase,'休市');assert.equal(c.expected,'2026-10-08');
  const z=clock('TW',at('2028-03-01T03:00:00Z'));
  assert.equal(z.phase,'交易曆待補');assert.equal(z.expected,null);
  assert.equal(due('TW','2026-12-30',2),'2027-01-04');                         // 12/31 交易、1/1 休市
  assert.equal(due('TW','2027-12-28',5),null);                               // 2028 年交易曆未補 → 不能推到期日
 });
 // ---- P0-02 行情回應：限流、逾時、過舊、缺檔、錯碼、重複 → 不替換原完整名單
 const {acceptBars,assemble}=await ext('acceptBars,assemble');
 const days=[];for(let d=Date.parse('2026-05-04T00:00Z');days.length<130;d+=86400000){const s=new Date(d).toISOString().slice(0,10);if(clock('TW',Date.parse(s+'T06:00:00Z')).phase!=='休市'&&![0,6].includes(new Date(d).getUTCDay()))days.push(s)}
 const last=days.at(-1);
 const good=(code)=>({code,name:code,bars:days.map(d=>[d,100,101,101,5e7])});
 await test('P0-02 accept bars: stale, short, zero, error reasons',()=>{
  assert.equal(acceptBars('TW',good('2330'),last).ok,true);
  assert.match(acceptBars('TW',{...good('2330'),bars:good('2330').bars.slice(0,-1)},last).reason,/最新收盤/);
  assert.match(acceptBars('TW',{...good('2330'),bars:good('2330').bars.slice(-100)},last).reason,/121/);
  const z=good('2330');z.bars.at(-1)[4]=0;
  assert.match(acceptBars('TW',z,last).reason,/成交/);
  assert.match(acceptBars('TW',{code:'2330',error:true,reason:'限流'},last).reason,/限流/);
  assert.match(acceptBars('TW',{code:'2330',error:true},last).reason,/讀取失敗/);
 });
 await test('P0-02 assemble refuses partial, misordered or duplicated batches',()=>{
  const ids=['2330','2317','2454','2308','2303'];
  const ok=assemble('TW',ids,[ids.slice(0,4).map(good),[good('2303')]],last);
  assert.equal(ok.length,5);
  assert.throws(()=>assemble('TW',ids,[ids.slice(0,3).map(good),[good('2303')]],last),/不完整/);
  assert.throws(()=>assemble('TW',ids,[['2317','2330','2454','2308'].map(good),[good('2303')]],last),/代碼不符/);
  assert.throws(()=>assemble('TW',['2330','2330','2454'],[['2330','2330','2454'].map(good)],last),/重複/);
  assert.throws(()=>assemble('TW',ids,[[good('2330'),{code:'2317',error:true,reason:'限流'},good('2454'),good('2308')],[good('2303')]],last),/2317（限流）/);
 });
 await test('P0-02 service reports rate limit and timeout reasons',async()=>{
  const init={headers:{'oai-authenticated-user-id':'test'}},original=globalThis.fetch;
  try{
   globalThis.fetch=async()=>new Response('busy',{status:429});
   let r=await (await check('/api/close?s=TW&t=2330',init)).json();
   assert.equal(r.items[0].error,true);assert.equal(r.items[0].reason,'限流');
   globalThis.fetch=async()=>{throw Object.assign(new Error('t'),{name:'TimeoutError'})};
   r=await (await check('/api/close?s=TW&t=2330',init)).json();
   assert.equal(r.items[0].reason,'逾時');
   globalThis.fetch=async()=>Response.json({chart:{result:[{timestamp:[1],meta:{symbol:'2330.TW',currency:'USD',dataGranularity:'1d',instrumentType:'EQUITY'},indicators:{quote:[{close:[1],open:[1],volume:[1]}],adjclose:[{adjclose:[1]}]}}]}});
   r=await (await check('/api/close?s=TW&t=2330',init)).json();
   assert.equal(r.items[0].reason,'商品或幣別不符');
  }finally{globalThis.fetch=original}
 });
}

// ---- P0-03 逐欄可知時點、修訂、晚到、次日公告、臨時休市（行動匯入與桌面 kosto/pit.py 同一規則）
export async function runP003({test,ext,assert}){
 const {parseCSV,calculate,clock,trade,CLOSURES}=await ext('parseCSV,calculate,clock,trade,CLOSURES');
 const days=[];for(let d=Date.parse('2026-05-04T00:00Z');days.length<140;d+=86400000){const s=new Date(d).toISOString().slice(0,10);if(trade('TW',s))days.push(s)}
 const F=['sales','accel','margin','earnings','pe','pb','flows'];
 const head='date,ticker,open,close,adj,amount,sector,'+F.join(',')+','+F.map(k=>k+'_available_at').join(',');
 const mk=(over={})=>{
  const lines=[head];
  ['A1','A2','A3','A4'].forEach((t,j)=>days.forEach((d,i)=>{
   const p=100+i*.2+j;const vals=F.map(k=>k==='flows'?1e6*(j+1):k==='pe'?15+j:(j+1)/10);
   const av=F.map(k=>(over[t+'/'+d+'/'+k]??(d+(k==='flows'?'T15:00:00+08:00':'T09:00:00+08:00'))));
   lines.push([d,t,p,p,p,5e7,'x',...vals,...av].join(','))
  }));
  return lines.join('\n')
 };
 await test('P0-03 flows published after close move to next session',()=>{
  const f=parseCSV(mk(),'TW');
  assert.equal(f.pit,'per-column-v1');
  const a=f.items.find(x=>x.t==='A1').bars;
  assert.equal(a[0].flows,undefined);                    // 第一天 15:00 公布 → 當天收盤不知道
  assert.equal(a[1].flows,1e6);                          // 下一個交易日起可用
  assert.equal(a[0].sales,.1);                           // 09:00 公布 → 當天可用
 });
 await test('P0-03 one second after close is next session; revisions and expiry',()=>{
  const d0=days[10],d1=days[11];
  let f=parseCSV(mk({['A2/'+d0+'/sales']:d0+'T13:30:01+08:00'}),'TW');
  let b=f.items.find(x=>x.t==='A2').bars;
  assert.equal(b[10].sales,.2);                          // 前一天的值仍有效（10 日沒變）
  const h2=head+',sales_revision';
  const lines=mk().split('\n');lines[0]=h2;
  const out=[h2];for(const L of lines.slice(1)){const c=L.split(',');out.push(L+','+(c[1]==='A3'&&c[0]===d0?'2':'1'))}
  f=parseCSV(out.join('\n'),'TW');
  assert.equal(f.items.find(x=>x.t==='A3').bars[10].sales,.3);
  assert.throws(()=>parseCSV(mk({['A1/'+d0+'/pe']:d0+'T09:00:00'}),'TW'),/時區/);
  const noCol=mk().split('\n').map(L=>L.split(',').slice(0,-1).join(',')).join('\n');   // 少 flows_available_at
  assert.throws(()=>parseCSV(noCol,'TW'),/逐欄/);
 });
 await test('P0-03 single known_at cannot enter forward; per-column gets new key',()=>{
  const per=parseCSV(mk(),'TW');per.demo=false;
  const R=calculate(per,'個股',20,Date.parse(days.at(-1)+'T19:00:00+08:00'));
  assert.ok(!R.issues.some(x=>x.includes('逐欄')));assert.ok(R.key.includes('per-column-v1'));
  const legacy=['date,ticker,open,close,adj,amount,sector,'+F.join(',')+',known_at'];
  ['A1','A2','A3','A4'].forEach((t,j)=>days.forEach((d,i)=>{const p=100+i*.2+j;legacy.push([d,t,p,p,p,5e7,'x',...F.map(k=>k==='flows'?1e6:1),d+'T09:00:00+08:00'].join(','))}));
  const L=parseCSV(legacy.join('\n'),'TW');L.demo=false;
  const R2=calculate(L,'個股',20,Date.parse(days.at(-1)+'T19:00:00+08:00'));
  assert.ok(R2.issues.some(x=>x.includes('逐欄')));assert.ok(!R2.key.includes('per-column-v1'));
  assert.ok(R.meta&&R.meta.app==='3.48.0'&&R.meta.pit==='per-column-v1');
 });
 await test('P0-03 temporary closure (typhoon) blocks the day',()=>{
  CLOSURES.TW['2026-09-29']='颱風停市（測試）';
  try{
   assert.equal(trade('TW','2026-09-29'),false);
   assert.equal(clock('TW',Date.parse('2026-09-29T02:00:00Z')).phase,'休市');
  }finally{delete CLOSURES.TW['2026-09-29']}
  assert.equal(trade('TW','2026-09-29'),true);
 });
}

// ---- P0-04 帳號隔離（主畫面網頁 App 的本機資料）＋ P0-05 加密備份、匯入預覽、不覆寫
export async function runP045({test,ext,check,assert}){
 const {spaceKey,legacyKeys,makeBackup,openBackup,mergePreview,applyMerge}=await ext('spaceKey,legacyKeys,makeBackup,openBackup,mergePreview,applyMerge');
 await test('P0-04 whoami gives a stable pseudonymous space, 401 without login',async()=>{
  assert.equal((await check('/api/whoami')).status,401);
  const a=await (await check('/api/whoami',{headers:{'oai-authenticated-user-id':'alice'}})).json();
  const a2=await (await check('/api/whoami',{headers:{'oai-authenticated-user-id':'alice'}})).json();
  const b=await (await check('/api/whoami',{headers:{'oai-authenticated-user-id':'bob'}})).json();
  assert.match(a.space,/^u[0-9a-f]{16}$/);assert.equal(a.space,a2.space);assert.notEqual(a.space,b.space);
  assert.ok(!JSON.stringify(a).includes('alice'));
 });
 await test('P0-04 storage keys are separated per space and legacy keys are found',()=>{
  assert.equal(spaceKey('u0123456789abcdef','fav'),'kosto347:u0123456789abcdef:fav');
  assert.notEqual(spaceKey('ua','log:x'),spaceKey('ub','log:x'));
  assert.deepEqual(legacyKeys(['kosto346:fav','kosto347:ua:fav','other','kosto346:log:k']),['kosto346:fav','kosto346:log:k']);
 });
 const rec=(day,picks=['A'])=>({day,due:'2026-12-31',T:65,plan:{picks,pool:['A','B','C'],ref:[]},shadow:{picks:[],pool:[],ref:[]},at:day+'T11:00:00Z'});
 const mine={'log:K1':[rec('2026-12-01'),rec('2026-12-02')],'account:TW-user':{capital:1e6},fav:['TW/M/2330']};
 await test('P0-05 encrypted backup round trip; wrong password and tampering refused',async()=>{
  const blob=await makeBackup(mine,'correct horse',{space:'ua',iterations:2000,stamp:Date.parse('2026-12-16T12:00:00Z')});
  const txt=JSON.stringify(blob);assert.ok(!txt.includes('2026-12-01')&&!txt.includes('capital'));   // 內容已加密
  const back=await openBackup(blob,'correct horse');
  assert.deepEqual(back.entries,mine);assert.equal(back.space,'ua');
  await assert.rejects(()=>openBackup(blob,'wrong'),/密碼錯誤或檔案損壞/);
  const bad=structuredClone(blob);bad.data=bad.data.slice(0,-4)+(bad.data.at(-4)==='A'?'B':'A')+bad.data.slice(-3);
  await assert.rejects(()=>openBackup(bad,'correct horse'),/密碼錯誤或檔案損壞/);
  await assert.rejects(()=>openBackup({...blob,format:'x'},'correct horse'),/格式/);
 });
 await test('P0-05 merge preview never overwrites; re-import adds nothing; other space refused',()=>{
  const incoming={'log:K1':[rec('2026-12-01'),rec('2026-12-02',['B']),rec('2026-12-03')],'log:K2':[rec('2026-11-01')],'account:TW-user':{capital:5},fav:['x']};
  const p=mergePreview(mine,incoming,'ua','ua');
  assert.deepEqual(p.same.map(x=>x.day),['2026-12-01']);
  assert.deepEqual(p.conflict.map(x=>x.day),['2026-12-02']);                 // 同日不同內容 → 保留現有
  assert.deepEqual(p.add.map(x=>x.key+'/'+x.day).sort(),['log:K1/2026-12-03','log:K2/2026-11-01']);
  assert.deepEqual(p.keep,['account:TW-user','fav']);                        // 既有設定不覆寫
  const after=applyMerge(mine,p);
  assert.deepEqual(after['log:K1'],mine['log:K1']);                          // 正式帳本完全不變
  assert.deepEqual(after['imp:K1'].map(x=>x.day),['2026-12-03']);
  assert.ok(after['imp:K1'].every(x=>x.origin==='import'));
  const again=mergePreview(after,incoming,'ua','ua');
  assert.equal(again.add.length,0);                                          // 重匯不重複
  assert.throws(()=>mergePreview(mine,incoming,'ua','ub'),/不同帳號/);
  assert.equal(mergePreview(mine,incoming,'ua','local').add.length,2);       // 離線檔（無帳號）的備份可匯入，但一律標為匯入
 });
}
export async function runP006({test,ext,assert}){
 const {sample,calculate,terms}=await ext('sample,calculate,terms');
 await test('P0-06 scores quantized to 1e-9 (same as desktop)',()=>{
  for(const s of ['TW','US']){const f=sample(s),R=calculate(f,f.items[0].group,terms(s)[1]);
   for(const r of R.rows)if(r.score!=null)assert.ok(Math.abs(r.score*1e9-Math.round(r.score*1e9))<1e-3)}
 });
}
