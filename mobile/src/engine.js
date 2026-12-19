/* KOSTO Mobile 3.48.0. Closed-session calculations only. */
const names={TW:'台股',US:'美股',TW_ETF:'台股 ETF',US_ETF:'美股 ETF'};
const baskets={
 TW:['2330 2317 2454 2308 2303 2382 2881 2882 2412 2603 2344 2408','台積電 鴻海 聯發科 台達電 聯電 廣達 富邦金 國泰金 中華電 長榮 華邦電 南亞科','半導體 電子製造 半導體 電子零組件 半導體 電腦 金融 金融 電信 航運 半導體 半導體'],
 US:['AAPL MSFT NVDA AMZN META TSM AVGO AMD JPM COST XOM KO','Apple Microsoft NVIDIA Amazon Meta 台積電ADR Broadcom AMD JPMorgan Costco ExxonMobil Coca-Cola','科技 科技 半導體 消費 通訊 半導體 半導體 半導體 金融 消費 能源 消費'],
 TW_ETF:['0050 006208 00692 00850 00922 00923 009803 009804 0056 00878 00919 00939','元大台灣50 富邦台50 富邦公司治理 元大臺灣ESG 國泰台灣領袖50 群益台ESG低碳50 玉山市值動能50 聯邦台精彩50 元大高股息 國泰永續高股息 群益台灣精選高息 統一台灣高息動能','大型與廣泛市場 大型與廣泛市場 大型與廣泛市場 大型與廣泛市場 大型與廣泛市場 大型與廣泛市場 大型與廣泛市場 大型與廣泛市場 收益策略 收益策略 收益策略 收益策略'],
 US_ETF:['SPY VOO IVV VTI DIA RSP QQQ QQQM IVW VUG SCHD IWD IVE DVY','SPDR-S&P500 Vanguard-S&P500 iShares-S&P500 Vanguard-Total Dow-Jones S&P500-等權 Nasdaq-100 Nasdaq-100 S&P500-Growth Vanguard-Growth Dividend Russell-Value S&P500-Value Select-Dividend','廣泛市場 廣泛市場 廣泛市場 廣泛市場 廣泛市場 廣泛市場 成長風格 成長風格 成長風格 成長風格 價值與收益 價值與收益 價值與收益 價值與收益']
};
const finite=Number.isFinite,avg=a=>a.length?a.reduce((s,v)=>s+v,0)/a.length:null;
const std=a=>{if(a.length<2)return null;const m=avg(a);return Math.sqrt(a.reduce((s,v)=>s+(v-m)**2,0)/(a.length-1))};
const isTW=s=>s.startsWith('TW'),isETF=s=>s.endsWith('ETF'),money=s=>isTW(s)?'TWD':'USD';
const terms=s=>isETF(s)?[20,60,120]:[5,20,60],cost=s=>({TW:68,US:25,TW_ETF:48,US_ETF:20})[s];
function profile(s,t){
 const [ids,labels,classes]=baskets[s].map(x=>x.split(' ')),j=ids.indexOf(t);
 return {t,name:labels[j]||t,sector:isETF(s)?'ETF':classes[j]||'未知',group:isETF(s)?classes[j]||'待分類':'個股'}
}
function day(s,stamp=Date.now()){
 const zone=isTW(s)?'Asia/Taipei':'America/New_York';
 const p=Object.fromEntries(new Intl.DateTimeFormat('en-US',{timeZone:zone,year:'numeric',month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',second:'2-digit',hourCycle:'h23'}).formatToParts(new Date(stamp)).map(x=>[x.type,x.value]));
 return {date:p.year+'-'+p.month+'-'+p.day,mins:Number(p.hour)*60+Number(p.minute),secs:Number(p.hour)*3600+Number(p.minute)*60+Number(p.second),zone};
}
const offset=(d,n)=>new Date(Date.parse(d+'T00:00Z')+n*86400000).toISOString().slice(0,10);
const closeMin=(s,d)=>isTW(s)?810:EARLY.includes(d)?780:960;
function trade(s,d,strict=true){
 if(CLOSURES[s.slice(0,2)]?.[d])return false;           // 3.47 P0-03 臨時休市（颱風等交易所公告）
 const a=HOLIDAYS[s.slice(0,2)][d.slice(0,4)],wd=new Date(d+'T00:00Z').getUTCDay();
 return wd!==0&&wd!==6&&(a?!a.split(' ').includes(d.slice(5).replace('-','')):!strict)
}
function clock(s,stamp=Date.now()){
 const {date,mins}=day(s,stamp),tr=trade(s,date);
 if(!HOLIDAYS[s.slice(0,2)][date.slice(0,4)])return {date,phase:'交易曆待補',expected:null};
 const phase=!tr?'休市':mins<(isTW(s)?540:570)?'盤前':mins<closeMin(s,date)?'盤中':'盤後';
 let d=phase==='盤後'?date:offset(date,-1);
 for(let i=0;i<24;i++,d=offset(d,-1))if(trade(s,d))return {date,phase,expected:d};
 return {date,phase,expected:null}
}
function due(s,d,h){
 for(let i=0;i<550;i++){d=offset(d,1);if(trade(s,d)&&!--h)return d}return null
}
function prices(s,h){
 const ETF=isETF(s);
 return Object.fromEntries((ETF?['相對趨勢','下檔風險','流動性']:['趨勢','反轉與型態','穩定性','流動性']).map((k,i)=>[k,(ETF?{20:[50,25,25],60:[40,40,20],120:[30,50,20]}:{5:[30,25,25,20],20:[45,10,30,15],60:[45,0,40,15]})[h][i]]).filter(a=>a[1]>0))
}
const extra=['sales','accel','earnings','margin','pe','pb','flows','quality','tracking','spread'];
const APP='3.48.0',PIT='per-column-v1';
// 3.47 P0-03：交易所當地收盤時刻（毫秒）。與 kosto/pit.py 的 tz_localize(日期)+收盤分鐘相同。
function closeAt(s,d){
 const guess=Date.parse(d+'T00:00:00Z')+closeMin(s,d)*60000,t=day(s,guess);
 const wall=Date.parse(t.date+'T00:00:00Z')+t.secs*1000;
 return guess-(wall-guess)
}
// 逐欄可知時點：每個交易日收盤時已公布的最新值（先比期間、再比版本），超過 120 天過期。
function pointInTime(s,bars,events){
 const closes=bars.map(b=>closeAt(s,b.d));
 for(const field of new Set(events.map(e=>e.k))){
  const ev=events.filter(e=>e.k===field).sort((a,b)=>a.at-b.at);let k=0,best=null;
  bars.forEach((b,i)=>{
   const c=closes[i];
   while(k<ev.length&&ev[k].at<=c){const e=ev[k++];if(!best||e.pe>best.pe||e.pe===best.pe&&e.rev>=best.rev)best=e}
   if(best&&c-best.at<=120*86400000)b[field]=best.v
  })
 }
}
function parseCSV(txt,s){
 if(txt.length>16000000)throw Error('檔案過大。手機單檔限 16 MB。');
 const lines=[];let row=[],word='',q=false;
 txt=txt.replace(/^\uFEFF/,'')+'\n';
 for(let i=0;i<txt.length;i++){
  const c=txt[i];
  if(c==='"'){if(q&&txt[i+1]==='"'){word+='"';i++}else q=!q}
  else if(!q&&(c===','||c==='\n')){row.push(word.trim());word='';if(c==='\n'){if(row.some(Boolean))lines.push(row);row=[]}}
  else if(c!=='\r')word+=c;
 }
 const head=lines.shift()||[];
 if(q||new Set(head).size!==head.length||!['date','ticker','open','close','adj','amount'].every(k=>head.includes(k)))throw Error('請確認 CSV 欄位。需要 date、ticker、open、close、adj、amount。');
 const items=new Map(),unique=new Set(),now=clock(s),include=extra.filter(k=>head.includes(k));
 const perCol=include.some(k=>head.includes(k+'_available_at')),events=new Map(),seen=new Set();
 if(perCol&&!include.every(k=>head.includes(k+'_available_at')))throw Error('使用逐欄時點時，每個附加因子都要有 <欄位>_available_at。');
 let demo=false;
 for(const a of lines){
  if(a.length!==head.length)throw Error('列長與標題不符，請勿在數字使用千分位逗號。');
  const v=Object.fromEntries(head.map((k,i)=>[k,a[i]])),t=v.ticker.toUpperCase(),d=v.date;
  if(v.scope&&v.scope!==s)throw Error('請切換至檔案指定的市場。');
  if(!/^[A-Z0-9][A-Z0-9.-]{0,14}$/.test(t)||!/^\d{4}-\d\d-\d\d$/.test(d)||!finite(Date.parse(d))||offset(d,0)!==d||!trade(s,d,false)||d>now.date||unique.has(t+'/'+d))throw Error('代碼或日期異常、休市、未來日期或重複列。');
  unique.add(t+'/'+d);
  if(['1','true','yes'].includes(v.synthetic?.toLowerCase()))demo=true;
  if(now.expected&&d>now.expected)continue;
  if(!items.has(t)){
   if(items.size>=80)throw Error('手機版每次最多 80 檔。');
   const p=profile(s,t);items.set(t,{...p,name:v.name||p.name,sector:v.sector||p.sector,group:isETF(s)?v.group||p.group:'個股',bars:[]});
  }
  const f=items.get(t);
  if((isETF(s)&&v.group&&f.group!==v.group)||(v.sector&&f.sector!==v.sector))throw Error('同一代號的產業或分組前後不一致。');
  const b={d,o:+v.open,p:+v.close,c:+v.adj,a:+v.amount};
  if(![b.o,b.p,b.c].every(n=>finite(n)&&n>0)||!finite(b.a)||b.a<0||!v.amount)throw Error('請提供有效的原始價、還原價和成交額。');
  const used=include.filter(k=>v[k]!=='');
  if(perCol){
   for(const k of used){
    const at=v[k+'_available_at']||'',pe=v[k+'_period_end']||'',rev=v[k+'_revision']===undefined||v[k+'_revision']===''?1:+v[k+'_revision'];
    if(!/(Z|[+-]\d\d:\d\d)$/.test(at)||!finite(Date.parse(at)))throw Error(k+' 的可知時點需含時區（'+k+'_available_at）。');
    const ts=Date.parse(at),loc=day(s,ts).date,period=pe||loc;
    if(!/^\d{4}-\d\d-\d\d$/.test(period)||period>loc)throw Error(k+' 的期間結束晚於公布日，時點可疑。');
    if(!finite(+v[k])||!Number.isInteger(rev))throw Error('附加因子格式異常');
    const key=t+'/'+k+'/'+period+'/'+rev;if(seen.has(key))throw Error('同一檔同一欄同一期間同一版本重複。');seen.add(key);
    (events.get(t)||events.set(t,[]).get(t)).push({k,at:ts,pe:period,rev,v:+v[k]})
   }
  }else if(used.length){
   if(!/(Z|[+-]\d\d:\d\d)$/.test(v.known_at||'')||!finite(Date.parse(v.known_at)))throw Error('附加因子需要含時區的 known_at。');
   const st=day(s,Date.parse(v.known_at)),dt=(Date.parse(d)-Date.parse(st.date))/86400000,age=dt*1440+closeMin(s,d)-st.mins;
   if(age<0||age>120*1440||used.includes('flows')&&st.date!==d||age===0&&Date.parse(v.known_at)%60000!==0)throw Error('附加因子有未公開、過期或跨日的籌碼資料。');
   for(const k of used){if(!finite(+v[k]))throw Error('附加因子格式異常');b[k]=+v[k]}
  }
  f.bars.push(b);
 }
 if(items.size<3)throw Error('至少需要三檔同組的已收盤資料。');
 if(perCol)for(const [t,ev] of events){const it=items.get(t);if(!it)continue;it.bars.sort((a,b)=>a.d<b.d?-1:1);pointInTime(s,it.bars,ev)}
 return {s,source:demo?'示範 CSV':'自備 CSV',demo,fields:include,items:Array.from(items.values()),stamp:Date.now(),pit:perCol?PIT:''}
}
// ---- 3.47 P0-02：行情回應逐檔驗收（純函式，ui.js 與測試共用）。任一檔不合格就整批不替換。
function acceptBars(scope,a,expected){
 if(!a||a.error)return {ok:false,reason:a?.reason||'讀取失敗'};
 const raw=Array.isArray(a.bars)?a.bars:[];
 const bars=raw.filter(z=>z[0]<=expected&&trade(scope,z[0],false)).map(([d,o,p,c,v])=>({d,o,p,c,a:v}));
 const dropped=raw.filter(z=>z[0]<=expected).length-bars.length;
 if(bars.length<121)return {ok:false,reason:'歷史不足 121 日'};
 if(bars.at(-1).d!==expected)return {ok:false,reason:'未到最新收盤 '+expected};
 if(!(bars.at(-1).a>0))return {ok:false,reason:'末日無成交'};
 return {ok:true,bars,dropped}
}
function assemble(scope,ids,chunks,expected,size=4){
 const norm=t=>isTW(scope)?t.split('.')[0]:t.replace('.','-');
 if(new Set(ids.map(norm)).size!==ids.length)throw Error('代碼重複，未替換原名單。');
 const items=[],bad=[];
 ids.forEach((_,j)=>{if(j%size)return;
  const want=ids.slice(j,j+size),got=chunks[j/size];
  if(!Array.isArray(got)||got.length!==want.length)throw Error('行情回應不完整，未覆蓋。');
  got.forEach((a,k)=>{
   if(!a||a.code!==want[k])throw Error('行情代碼不符，未覆蓋。');
   const r=acceptBars(scope,a,expected);
   if(!r.ok){bad.push(a.code+'（'+r.reason+'）');return}
   const t=norm(a.code),pr=profile(scope,t);
   items.push({...pr,name:pr.name===t?(a.name||t):pr.name,bars:r.bars})
  })
 });
 if(bad.length)throw Error('資料未齊，未替換原名單：'+bad.join('、')+'。可稍後再試或改用 CSV。');
 return items
}
function sample(s){
 let seed=1234+baskets[s][0].length,rand=()=>{seed=seed*16807%2147483647;return seed/2147483647};
 const days=[];let d='2026-12-15';
 for(let i=0;days.length<800;i++,d=offset(d,-1))if(trade(s,d,false))days.unshift(d);
 const items=Array.from({length:12},(_,j)=>{
  let p=25+rand()*150;const t=s.replace('_','')+String(j+1).padStart(2,'0');
  const bars=days.map((d,i)=>{
   const o=p*(1+(rand()-.5)*.009);
   p*=1+(.0016-j*.00025)+.0006*Math.cos(i/7+j)+(rand()+rand()+rand()-1.5)*.028;
   return {d,o,p,c:p,a:8e7+(12-j)*3e7+rand()*1e8}
  });
  return {t,name:['雲河','星瀚','青禾','遠山','晴川','夏野','白帆','木星','澄海','松月','旭辰','和光'][j]+(isETF(s)?'指數':'實業'),sector:['半導體','金融','電子','消費'][j%4],group:isETF(s)?'示範股票型':'個股',bars}
 });
 return {s,demo:true,source:'虛擬示範',items,fields:[],stamp:null}
}
function organize(f,group){
 const s=f.s,items=f.items.filter(a=>a.group===group).slice().sort((a,b)=>a.t<b.t?-1:1);
 if(!items.length)throw Error('這個分類沒有資料。');
 const dates=Array.from(new Set(items.flatMap(x=>x.bars.map(b=>b.d)))).sort();
 if(dates.length<121)throw Error('至少需要 121 個完整收盤日。');
 const ix=new Map(dates.map((d,i)=>[d,i])),gaps=dates.map((d,i)=>i===0?0:(Date.parse(d)-Date.parse(dates[i-1]))/86400000>30?1:0);
 for(let i=1;i<dates.length;i++){
  if(!gaps[i])for(let d=offset(dates[i-1],1);d<dates[i];d=offset(d,1))if(trade(s,d)){gaps[i]=1;break}
 }
 const assets=items.map(a=>{let v=Array(dates.length).fill(null);for(const b of a.bars)v[ix.get(b.d)]=b;return {...a,v}});
 return {s,dates,assets,gaps,group}
}
function frame(data,h,i,w,rich){
 const {s,assets}=data,et=isETF(s),long=h>=(et?120:60);
 const rows=assets.map(({v,t,sector,name})=>{
  const b=v[i],r={t,name,sector,p:b?.p,score:null,signals:{},limits:[],path:v.slice(Math.max(0,i-89),i+1).map(a=>a?.c??null)};
  if(!b||v.slice(i-120,i+1).some(x=>!x)){r.limits.push('缺價或不足 121 日');return r}
  const C=n=>v[i-n].c,z=v.slice(i-19,i+1),p=C(0),rs=z.map((_,k)=>C(19-k)/C(20-k)-1);
  const adv=avg(z.map(x=>x.a)),vol=std(rs),ma=avg(z.map(x=>x.c)),ma60=avg(v.slice(i-59,i+1).map(x=>x.c));
  const ret=rs[19],top=Math.max(...v.slice(i-59,i+1).map(x=>x.c)),ceiling=ma*(1+Math.max(.035,Math.min(.095,2.5*vol)))*b.p/p;
  Object.assign(r,{ret,vol,adv,ma60:ma60*b.p/p,cap:Math.min(1.035*b.p,ceiling),bias:p/ma-1});
  if(b.a<=0||adv<(et?5e6:1e7)||isTW(s)&&!et&&b.p<10||Math.abs(ret)>=.40){r.limits.push('價格、流動性或變動異常');return r}
  const trend=[p/C(60)-1,long?C(20)/C(120)-1:p/C(20)-1],risk=[-vol,p/top-1];
  r.trend20=p/C(20)-1;r.ok=true;
  if(et){
   r.signals=rich?{'相對趨勢':trend,'持股品質':[b.quality],'下檔風險':risk,'追蹤與費用':[finite(b.tracking)?-Math.abs(b.tracking):null],'流動性與價差':[adv,finite(b.spread)?-Math.abs(b.spread):null]}:{'相對趨勢':trend,'下檔風險':risk,'流動性':[adv]};
  }else{
   r.signals={'趨勢':trend,'反轉與型態':[1-C(1)/C(6),ret],'穩定性':risk};
   if(!rich)r.signals['流動性']=[adv];
   else{
    const flows=a=>a.every(x=>finite(x.flows))&&avg(a.map(x=>x.a))>0?avg(a.map(x=>x.flows))/avg(a.map(x=>x.a)):null;
    Object.assign(r.signals,{'營收成長':[b.sales,b.accel],'獲利品質':[b.margin,b.earnings],'估值':[b.pe>0?1/b.pe:null,b.pb>0?1/b.pb:null],'籌碼':[flows(z.slice(-5)),flows(z.slice(0,15))]});
   }
  }
  if(b.p>ceiling)r.limits.push('超過追價上限');
  if(p<ma60)r.limits.push('跌破 60 日均線');
  if(vol>.055)r.limits.push('波動過高');
  if(Math.abs(ret)>=(isTW(s)?.095:.15))r.limits.push('單日變動過大');
  if(data.group==='待分類')r.limits.push('先核對 ETF 類別');
  return r
 });
 if(rich&&!et)for(const r of rows.filter(x=>x.ok)){
  const same=rows.filter(z=>z.ok&&z.sector===r.sector&&!['未知','NA','其他',''].includes(z.sector));
  r.signals['產業及跨市']=[same.length>=2?avg(same.map(z=>z.trend20)):null];
 }
 const keys=Object.keys(w);
 for(const r of rows.filter(x=>x.ok)){
  let total=50,cover=0,eq=50,count=0;r.parts={};
  for(const k of keys){
   const pts=r.signals[k].map((v,j)=>{
    const list=rows.map(y=>y.signals[k]?.[j]).filter(finite);
    return list.length<3||!finite(v)?null:(list.filter(a=>a<v).length+list.filter(a=>a===v).length/2)/list.length;
   });
   const q=pts.every(finite)?avg(pts):null;
   if(q!==null){count++;cover+=w[k];total+=(q-.5)*w[k];eq+=(q-.5)*100/keys.length}
   r.parts[k]=q===null?null:(q-.5)*w[k];
  }
  if(rich&&(et?['持股品質','追蹤與費用']:['營收成長','獲利品質']).some(k=>!finite(r.parts[k])))r.limits.push('缺關鍵因子');
  // 3.47 P0-06：分數取到小數第 9 位（與桌面版相同），剛好等於門檻或同分時兩端判斷一致。
  const q9=x=>Math.round(x*1e9)/1e9;
  r.cover=cover;if(cover>=80){r.score=q9(total);r.eq=count>=.8*keys.length?q9(eq):null}else r.limits.push('涵蓋不足 80%');
 }
 return rows.sort((a,b)=>(b.score??-1)-(a.score??-1))
}

function elect(rows,T,eq=false){
 const k=eq?'eq':'score';
 return rows.filter(r=>!r.limits.length&&finite(r[k])&&r[k]>=T)
   .sort((a,b)=>b[k]-a[k]||(a.t<b.t?-1:1)).slice(0,3).map(r=>r.t)
}
function signal(rows,T,eq=false){
 const picks=elect(rows,T,eq);
 return {picks,pool:rows.filter(r=>finite(r.score)).map(r=>r.t),ref:rows.filter(r=>picks.includes(r.t)).map(r=>[r.t,r.p,r.cap])}
}
function settle(D,h,i,plan){
 const {s,assets,dates,gaps}=D;
 if(i<0||i+h>=dates.length)return null;
 if(!plan.picks.length)return {empty:true,net:0};
 if(!plan.pool.length||gaps.slice(i+1,i+h+1).some(Boolean))return null;
 const bench=[],legs=[];let fills=0;
 for(const t of plan.pool){
  const v=assets.find(a=>a.t===t)?.v,a=v?.[i],o=v?.[i+1],b=v?.[i+h];
  if(!a||!o||!b||o.a<=0||b.a<=0)return null;
  const start=o.o*o.c/o.p,gap=start/a.c-1,g=b.c/start-1;
  if(!finite(g)||!finite(gap))return null;
  bench.push(g);
  if(plan.picks.includes(t)){
   const rec=plan.ref.find(z=>z[0]===t);
   if(!rec||Math.abs(a.p/rec[1]-1)>=.0001||!finite(rec[2]))return null;
   const yes=gap>(isTW(s)?-.09:-.15)&&gap<.035-1e-12&&(1+gap)*a.p<=rec[2]+1e-8;
   if(yes&&isTW(s)&&(!v[i+h-1]||b.c/v[i+h-1].c-1<=-.095))return null;
   if(yes)fills++;legs.push(yes?g-cost(s)/1e4:0)
  }
 }
 if(legs.length!==plan.picks.length)return null;
 const net=avg(legs),diff=net-avg(bench);
 return {net,diff,fills,legs:legs.length,stress:diff-fills/legs.length*cost(s)/1e4}
}
function summary(trades,min=12){
 const z=trades.filter(x=>x&&!x.empty),n=z.length,unknown=trades.filter(x=>!x).length,empty=trades.length-n-unknown;
 const d=z.map(t=>t.diff),net=avg(z.map(t=>t.net)),mean=avg(d),stress=avg(z.map(t=>t.stress)),lower=n>1?mean-2.6*std(d)/Math.sqrt(n):null;
 let nav=1,peak=1,maxdd=0,fills=0,orders=0;
 for(const t of z){nav*=1+t.net;peak=Math.max(peak,nav);maxdd=Math.min(maxdd,nav/peak-1);fills+=t.fills;orders+=t.legs}
 const fill=orders?fills/orders:null;
 return {n,unknown,empty,mean,net,stress,lower,maxdd:n?maxdd:null,fill,pass:n>=min&&!unknown&&net>0&&lower>0&&stress>0&&maxdd>=-.2&&fill>=.75}
}
function calculate(f,group,h,stamp=Date.now()){
 const {s}=f,D=organize(f,group),{dates,assets,gaps}=D,N=dates.length,et=isETF(s);
 if(!terms(s).includes(h))throw Error('持有期不符');
 const required=et?['quality','tracking','spread']:['sales','accel','margin','earnings','pe','pb',...(isTW(s)?['flows']:[])];
 const rich=required.every(k=>f.fields.includes(k));
 const rule=et?'股票型 ETF '+h+' 日':(isTW(s)?'台 ':'美 ')+h;
 const w=rich?Object.fromEntries(Object.entries(PRIOR[rule]).filter(k=>k[1]>0)):prices(s,h);
 const split=120+Math.floor((N-120)*.6),dev=[],test=[];
 for(let i=120;i<N-h;i+=h){
  if(i+h>=split&&i<split)continue;
  (i<split?dev:test).push([i,frame(D,h,i,w,rich)]);
 }
 const calc=(set,T,eq=false)=>summary(set.map(([i,r])=>settle(D,h,i,signal(r,T,eq))),set===dev?8:12);
 const table=[60,65,70,75,80].map(T=>({T,...calc(dev,T)}));
 const chosen=table.filter(a=>a.pass).sort((a,b)=>b.lower-a.lower||b.n-a.n)[0],T=chosen?.T??65;
 const blind=calc(test,T),eq=calc(test,T,true),rows=frame(D,h,N-1,w,rich),plan=signal(rows,T),shadow=signal(rows,T,true);
 const byT=new Map(assets.map(a=>[a.t,a]));                 // 3.48 details-v1：只顯示、不進分數
 for(const r of rows){r.detail=detailsV1(byT.get(r.t).v,N-1);r.confirm=plan.picks.includes(r.t)?confirmV1(r.detail):null}
 const asof=dates.at(-1),issues=[],cal=clock(s,stamp);
 if(f.demo)issues.push('示範情境，無真實交易訊號');
 if(!f.demo&&asof!==cal.expected)issues.push('資料日期不符最近完整收盤');
 if(gaps.slice(-120).some(Boolean))issues.push('近 121 日缺交易日');
 if(assets.some(a=>!a.v.at(-1)||!(a.v.at(-1).a>0)))issues.push('缺少收盤或無成交');
 if(plan.pool.length<3)issues.push('可評分標的不足三檔');
 if(group==='待分類')issues.push('ETF 類別待核對');
 if(rich&&!f.demo&&f.pit!==PIT)issues.push('附加因子時點未逐欄證明，不進驗效');
 // 規則識別碼：價量與舊多因子沿用 mobile-346（規則沒變、前瞻可延續）；逐欄時點是新規則，另起帳本。
 const key=JSON.stringify(['mobile-346',s,h,group,assets.map(a=>[a.t,a.sector]),w,cost(s),f.source,...(rich&&f.pit===PIT?[PIT]:[])]);
 const meta={app:APP,schema:2,policy:rich?(f.pit===PIT?PIT:'mobile-346'):'mobile-346',pit:rich?(f.pit||''):'',data_hash:f.hash||null,source:f.source,asof:dates.at(-1)};
 return {D,key,rows,w,rich,cal,T,h,asof,table,split:dates[split],blind,eq,plan,shadow,issues,meta,historyPass:!!chosen&&blind.pass,calibrated:!!chosen,wind:poolWind(D)}
}
function forward(R,list,record=false,stamp=Date.now()){
 const {s,dates}=R.D,cal=clock(s,stamp),d=due(s,R.asof,R.h);
 const log=list.map(k=>({...k}));let inserted=false;
 if(record){
  if(R.issues.length||cal.phase==='盤中'||cal.expected!==R.asof||!d)throw Error('須有完整、最新收盤資料及到期日曆，且在下次開盤前封存。');
  if(log.at(-1)?.day>R.asof)throw Error('無法覆蓋較新的資料。');
  if(!log.some(x=>x.day===R.asof)){
   log.push({day:R.asof,due:d,T:R.T,plan:R.plan,shadow:R.shadow,at:new Date(stamp).toISOString(),...(R.meta?{meta:R.meta}:{})});inserted=true;
  }
 }
 let late=0,pending=0,end='',paired=[];
 for(const e of log){
  if(!e.result&&e.due<=R.asof&&e.due<=cal.expected){
   const i=dates.indexOf(e.day);
   if(i>=0&&dates[i+R.h]===e.due){
    const a=settle(R.D,R.h,i,e.plan),b=settle(R.D,R.h,i,e.shadow);
    if(a&&b&&record)e.result={a,b}
   }
  }
  if(!e.result){pending++;if(e.due<=R.asof)late++;continue}
  if(e.day>=end){paired.push(e.result);end=e.due}
 }
 const actual=summary(paired.map(e=>e.a)),equal=summary(paired.map(e=>e.b)),diff=paired.map(e=>e.a.net-e.b.net);
 const leading=diff.length>=12&&[0,1,2].every(i=>avg(diff.slice(Math.floor(i*diff.length/3),Math.floor((i+1)*diff.length/3)))>0);
 return {log,pending,late,actual,equal,inserted,pass:actual.pass&&!late&&leading};
}
function equity(t){return ({TSM:'2330',UMC:'2303',ASX:'3711',GOOGL:'GOOG','BRK.B':'BRK-B','BRK.A':'BRK-B'})[t]||t}
function budget(a){
 const split=t=>t.trim().split(/\r?\n/).filter(x=>x.trim()).map(z=>z.split(/[,，]/).map(y=>y.trim()));
 const all=split(a.hold),stakes=new Map(),company=new Map(),sector=new Map(),alerts=[];
 let invested=0,unknown=0;
 const add=(m,k,v)=>m.set(k,(m.get(k)||0)+v);
 for(const line of all){
  const [id,amt,sec,typ]=line,t=id.toUpperCase(),u=equity(t);
  if(!/^[0-9A-Z][A-Z0-9.-]{0,14}$/.test(t)||!sec||!(+amt>0&&+amt<=100)||line.length>4||line.length===4&&typ.toUpperCase()!=='ETF'||stakes.has(t))throw Error('請核對代碼、正比重、產業與重複持股。基金第四欄填 ETF。');
  invested+=+amt;stakes.set(t,+amt);
  if(typ||/^00\d{2,}/.test(t)||baskets.US_ETF[0].split(' ').includes(t))unknown+=+amt;
  else {add(company,u,+amt);add(sector,sec,+amt)}
 }
 if(invested>100+1e-8||![a.reserve,a.limit,a.sector,a.per].every(x=>finite(x)&&x>=0&&x<=100)||a.capital<=0||!finite(a.capital)||a.capital>1e12)throw Error('請核對金額及風險比重，合計不得超過 100%。');
 for(const [k,v] of company)if(v>=a.limit)alerts.push(k+' 公司曝險 '+v.toFixed(1)+'% 已達上限');
 for(const [k,v] of sector)if(v>=a.sector)alerts.push(k+' 產業曝險 '+v.toFixed(1)+'% 已達上限');
 if(100-invested<a.reserve)alerts.push('現金低於保留額度');
 if(unknown>0)alerts.push('ETF '+unknown.toFixed(1)+'% 尚未穿透，按最大可能重疊扣額度');
 return {company,sector,stakes,unknown,alerts,invested,paused:a.pause.split(/[\s,，]+/).filter(Boolean).map(t=>equity(t.toUpperCase()))}
}
function review(R,a){
 const b=budget(a),{s}=R.D,checks=new Map();let free=Math.max(0,100-b.invested-a.reserve);
 for(const r of R.rows){
  const reasons=[...r.limits],u=equity(r.t),held=b.stakes.has(r.t);
  if(b.paused.includes(u))reasons.unshift('重大消息暫停');
  if(held){reasons.unshift('持有中，先複核');if(r.score==null||r.score<50||r.p<r.ma60)b.alerts.push(r.t+' 請檢視持有條件或缺價')}
  if(finite(r.score)&&r.score<R.T)reasons.push('低於觀察門檻');
  if(!reasons.length&&!R.plan.picks.includes(r.t))reasons.push('符合條件，未進前三');
  const room=Math.max(0,Math.min(free,a.per,a.limit-(b.company.get(u)||0)-b.unknown,a.sector-(b.sector.get(r.sector)||0)-b.unknown,(r.adv||0)*.1/a.capital));
  if(!room)reasons.push('資金、集中度或流動性限制');
  if(!isETF(s)&&['未知','NA','其他'].includes(r.sector))reasons.push('待核對產業');
  const visible=!reasons.length&&R.plan.picks.includes(r.t);
  if(isETF(s))reasons.push('ETF 成分待穿透，僅研究');
  const unit=(r.p||0)*(1+cost(s)/1e4);
  const qty=!reasons.length&&unit>0&&!R.issues.length&&!b.alerts.some(x=>x.includes('已達上限'))?Math.floor(a.capital*room/100/unit):0;
  if(qty){
   free-=qty*unit/a.capital*100;
   const amt=qty*r.p/a.capital*100;
   b.company.set(u,(b.company.get(u)||0)+amt);b.sector.set(r.sector,(b.sector.get(r.sector)||0)+amt)
  }
  checks.set(r.t,{held,reasons,qty,visible})
 }
 return {...b,checks,free,watch:R.rows.filter(r=>checks.get(r.t).visible).map(r=>r.t)}
}

// ---- 3.47 P0-04 本機資料依帳號分開。space＝伺服器由登入身分算出的假名（不含帳號本身）；離線檔為 local。
const PREFIX='kosto347:';
function spaceKey(space,k){return PREFIX+space+':'+k}
function legacyKeys(keys){return keys.filter(k=>k.startsWith('kosto346:'))}

// ---- 3.47 P0-05 加密備份（AES-GCM 256，PBKDF2-SHA256 導出金鑰）。只在本機加解密，不上傳。
const b64=u=>{let s='';const a=new Uint8Array(u);for(let i=0;i<a.length;i+=32768)s+=String.fromCharCode(...a.subarray(i,i+32768));return btoa(s)};
const unb64=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
async function backupKey(password,salt,iterations){
 if(!globalThis.crypto?.subtle)throw Error('此瀏覽器不支援加密（請用 Safari 或 Chrome 最新版）。');
 const base=await crypto.subtle.importKey('raw',new TextEncoder().encode(password),'PBKDF2',false,['deriveKey']);
 return crypto.subtle.deriveKey({name:'PBKDF2',hash:'SHA-256',salt,iterations},base,{name:'AES-GCM',length:256},false,['encrypt','decrypt'])
}
async function makeBackup(entries,password,{space='local',iterations=310000,stamp=Date.now()}={}){
 if(!password||password.length<8)throw Error('備份密碼至少 8 個字。');
 const salt=crypto.getRandomValues(new Uint8Array(16)),iv=crypto.getRandomValues(new Uint8Array(12));
 const plain=new TextEncoder().encode(JSON.stringify({space,created:new Date(stamp).toISOString(),app:APP,entries}));
 const data=await crypto.subtle.encrypt({name:'AES-GCM',iv},await backupKey(password,salt,iterations),plain);
 return {format:'kosto-backup',version:1,app:APP,created:new Date(stamp).toISOString(),cipher:'AES-GCM-256',
         kdf:{name:'PBKDF2',hash:'SHA-256',iterations,salt:b64(salt)},iv:b64(iv),data:b64(data)}
}
async function openBackup(obj,password){
 if(!obj||obj.format!=='kosto-backup'||obj.version!==1||obj.cipher!=='AES-GCM-256'||obj.kdf?.name!=='PBKDF2')throw Error('不是 KOSTO 備份格式，或版本不相容。');
 if(!(obj.kdf.iterations>=1000&&obj.kdf.iterations<=5e6))throw Error('備份格式異常。');
 let plain;
 try{plain=await crypto.subtle.decrypt({name:'AES-GCM',iv:unb64(obj.iv)},await backupKey(password,unb64(obj.kdf.salt),obj.kdf.iterations),unb64(obj.data))}
 catch{throw Error('密碼錯誤或檔案損壞，未做任何變更。')}
 const out=JSON.parse(new TextDecoder().decode(plain));
 if(!out||typeof out.entries!=='object')throw Error('備份內容不完整，未做任何變更。');
 return out
}
// 匯入預覽：正式帳本（log:）一律不覆寫；備份裡新的批次放到 imp:（匯入紀錄，不計成績）；其他設定只補沒有的。
function mergePreview(current,incoming,space,fromSpace){
 if(fromSpace!==space&&fromSpace!=='local')throw Error('這是不同帳號的備份，不能匯入或覆寫此帳號的資料。');
 const add=[],same=[],conflict=[],keep=[],fresh=[];
 const days=k=>new Map([...(current['log:'+k]||[]),...(current['imp:'+k]||[])].map(e=>[e.day,e]));
 const strip=({origin,imported,...e})=>e;
 for(const [k,v] of Object.entries(incoming)){
  if(k.startsWith('log:')||k.startsWith('imp:')){
   const id=k.slice(4),have=days(id);
   for(const e of v||[]){
    const old=have.get(e.day);
    if(!old)add.push({key:'log:'+id,day:e.day,rec:strip(e)});
    else if(JSON.stringify(strip(old))===JSON.stringify(strip(e)))same.push({key:'log:'+id,day:e.day});
    else conflict.push({key:'log:'+id,day:e.day});
   }
  }else if(k in current){if(JSON.stringify(current[k])!==JSON.stringify(v))keep.push(k)}
  else fresh.push(k);
 }
 const seen=new Set();
 return {add:add.filter(x=>{const z=x.key+'/'+x.day;if(seen.has(z))return false;seen.add(z);return true}),same,conflict,keep:keep.sort(),fresh,fromSpace,incoming}
}
function applyMerge(current,p){
 const out=structuredClone(current);
 for(const x of p.add){const k='imp:'+x.key.slice(4);(out[k]=out[k]||[]).push({...x.rec,origin:'import',imported:p.stamp||null});out[k].sort((a,b)=>a.day<b.day?-1:1)}
 for(const k of p.fresh)out[k]=structuredClone(p.incoming[k]);
 return out
}

// ---------------------------------------------------------------- 3.48 個股現行細節 details-v1（只顯示、不進分數；與 kosto/details.py 逐行對應）
const DETAIL_WINDOW=121,BEARISH=['跌破月線','爆量長黑'];
const sumL=a=>{let s=0;for(const x of a)s+=x;return s},meanL=a=>sumL(a)/a.length;
function emaL(xs,span){const a=2/(span+1),out=[xs[0]];for(let k=1;k<xs.length;k++)out.push(a*xs[k]+(1-a)*out[k-1]);return out}
function macdHist(xs){const e12=emaL(xs,12),e26=emaL(xs,26),dif=e12.map((p,k)=>p-e26[k]),dea=emaL(dif,9);return dif.map((p,k)=>p-dea[k])}
function rsi14(xs){
 const ch=[];for(let k=1;k<xs.length;k++)ch.push(xs[k]-xs[k-1]);
 let g=sumL(ch.slice(0,14).map(x=>Math.max(x,0)))/14,lo=sumL(ch.slice(0,14).map(x=>Math.max(-x,0)))/14;
 for(const x of ch.slice(14)){g=(g*13+Math.max(x,0))/14;lo=(lo*13+Math.max(-x,0))/14}
 if(lo===0)return g===0?50:100;
 return 100-100/(1+g/lo)
}
const windOf=(up,inc)=>up&&inc?'強風':up?'亂流':inc?'陣風':'無風';
function detailsV1(v,i){
 if(i<DETAIL_WINDOW-1)return null;
 const w=v.slice(i-DETAIL_WINDOW+1,i+1);
 if(w.some(b=>!b||!finite(b.c)||b.c<=0))return null;
 const c=w.map(b=>b.c),p=w.map(b=>b.p),o=w.map(b=>b.o),a=w.map(b=>b.a),n=DETAIL_WINDOW-1;
 if(!finite(p[n])||p[n]<=0)return null;
 const ratio=p[n]/c[n];
 const ma={};for(const k of [5,10,20,40,60])ma[k]=meanL(c.slice(n-k+1));
 const x=c[n];
 const align=x>ma[5]&&ma[5]>ma[10]&&ma[10]>ma[20]&&ma[20]>ma[60]?'多頭排列':x<ma[5]&&ma[5]<ma[10]&&ma[10]<ma[20]&&ma[20]<ma[60]?'空頭排列':'均線糾結';
 const hist=macdHist(c),wind=windOf(x>=ma[20],hist[n]>hist[n-1]);
 const last60=c.slice(n-59),lo60=Math.min(...last60),hi60=Math.max(...last60),pos60=hi60===lo60?.5:(x-lo60)/(hi60-lo60);
 const base=meanL(a.slice(n-5,n)),volr=base>0&&finite(a[n])?a[n]/base:null,ret=x/c[n-1]-1,ma20p=meanL(c.slice(n-20,n));
 let red=0;for(let k=n;k>=0;k--){if(finite(o[k])&&p[k]>o[k]*(1+1e-9))red++;else break}
 const tags=[];
 if(x>Math.max(...c.slice(n-20,n)))tags.push('創20日新高');
 if(x>=ma[20]&&c[n-1]<ma20p)tags.push('站上月線');else if(x<ma[20]&&c[n-1]>=ma20p)tags.push('跌破月線');
 if(volr!==null&&volr>=2&&ret>=.04)tags.push('爆量長紅');else if(volr!==null&&volr>=2&&ret<=-.04)tags.push('爆量長黑');
 if(red>=3)tags.push('連'+red+'紅K');
 return {ma5:ma[5]*ratio,ma10:ma[10]*ratio,ma20:ma[20]*ratio,ma60:ma[60]*ratio,align,power:100*(ma[5]-ma[40])/ma[40],wind,hist:hist[n],
  rsi:rsi14(c),pos60,volr,hi20:x/Math.max(...c.slice(n-19))-1,redk:red,tags,stop20:ma[20]*ratio,stop7:p[n]*.93}
}
function confirmV1(d){
 if(!d)return {ok:false,miss:['資料不足']};
 const miss=[];
 if(d.align==='空頭排列')miss.push('均線空頭排列');
 if(!['強風','陣風'].includes(d.wind))miss.push('個股'+d.wind);
 for(const t of d.tags)if(BEARISH.includes(t))miss.push(t);
 return {ok:!miss.length,miss}
}
function poolWind(D){
 const {dates,assets}=D,N=dates.length;
 if(N<40)return null;
 const idx=[1];
 for(let k=1;k<N;k++){
  const rs=[];
  for(const a of assets){const u=a.v[k],q=a.v[k-1];if(u&&q&&finite(u.c)&&finite(q.c)&&u.c>0&&q.c>0)rs.push(u.c/q.c-1)}
  idx.push(idx[k-1]*(1+(rs.length?sumL(rs)/rs.length:0)))
 }
 const hist=macdHist(idx),ma20=Array(N).fill(null);
 for(let k=19;k<N;k++)ma20[k]=meanL(idx.slice(k-19,k+1));
 const winds=idx.map((x,k)=>ma20[k]!==null&&k>=1?windOf(x>=ma20[k],hist[k]>hist[k-1]):'');
 const last=[];for(let k=Math.max(19,N-15);k<N;k++)last.push(k);
 const above=sumL(last.map(k=>idx[k]>=ma20[k]?1:0))/last.length,up=ma20[N-1]>=ma20[N-2];
 const cycle=above>=.6&&up?'強風循環':above<=.4&&!up?'無風循環':'循環交界';
 return {wind:winds[N-1],cycle,above,seq:last.map(k=>[dates[k],winds[k]]),index:idx[N-1],ma20:ma20[N-1],hist:hist[N-1],basis:'母池等權代理（非大盤）'}
}
