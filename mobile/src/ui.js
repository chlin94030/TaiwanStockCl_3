const $=s=>document.querySelector(s),root=$('#root'),sheet=$('#sheet');
const esc=x=>String(x??'').replace(/[<>&"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=(n,k=1)=>finite(n)?n.toLocaleString('zh-TW',{minimumFractionDigits:k,maximumFractionDigits:k}):'—',pct=x=>finite(x)?(x>0?'+':'')+fmt(x*100,2)+'%':'—';
const icons={今日:'M3 11 12 3 21 11V21H15V14H9V21H3Z',排名:'M3 19H21M5 15V11M12 15V4M19 15V8',組合:'M11 3A9 9 0 1 0 21 13H11ZM15 3V9H21A8 8 0 0 0 15 3Z',驗效:'M3 18 8 12 12 15 21 5M3 4V21H21',設定:'M4 6H12M17 6H20M4 12H7M12 12H20M4 18H12M17 18H20M17 6A2.5 2.5 0 1 1 12 6A2.5 2.5 0 1 1 17 6M12 12A2.5 2.5 0 1 1 7 12A2.5 2.5 0 1 1 12 12M17 18A2.5 2.5 0 1 1 12 18A2.5 2.5 0 1 1 17 18',資料:'M20 8A9 9 0 0 0 4 7L3 10M3 5V10H8M4 16A9 9 0 0 0 20 17L21 14M16 14H21V19',star:'M12 3 15 9 22 10 17 15 18 22 12 18 6 22 7 15 2 10 9 9Z',info:'M22 12A10 10 0 1 1 2 12A10 10 0 1 1 22 12M12 11V17M12 7V7.5',close:'M5 5 19 19M5 19 19 5',save:'M12 3V16M7 11 12 16 17 11M4 15V21H20V15'};
const icon=(k,on=false)=>'<svg width="20" height="20" viewBox="0 0 24 24" fill="'+(on?'currentColor':'none')+'" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true"><path d="'+icons[k]+'"/></svg>';
const logo='KOSTO';
const SHOW={'產業及跨市':'同業動能'},zh=k=>SHOW[k]||k;                      // 3.50.0 只改顯示：這一族實際只有同產業 20 日平均報酬；內部鍵不動，帳本才接得上
const UI='3.55.0',RULE='3.48.0',NATURE='研究試算，不是正式名單，也不是可新增部位';      // 3.51.0 介面與計分規則的版本一直看得到；匯出檔也帶著
const late=()=>!f.demo&&!!R.cal.expected&&R.asof<R.cal.expected;            // 3.50.0 資料過期：只供回顧，不給價位、不寫動作
const md=d=>String(d||'').slice(5).replace('-','/');
const line=(a,b)=>'<div class="line"><span>'+esc(a)+'</span><b>'+esc(b)+'</b></div>',kpi=(a,b)=>'<div class="metric panel"><small>'+esc(a)+'</small><b>'+esc(b)+'</b></div>';
const button=(id,label,kind='btn',attr='')=>'<button type="button" data-do="'+esc(id)+'" class="'+kind+'" '+attr+'>'+label+'</button>';
const note=(t,w=false)=>'<div class="hint '+(w?'caution':'')+'">'+esc(t)+'</div>',tag=(t,w=false)=>'<span class="tag '+(w?'wait':'')+'">'+esc(t)+'</span>';
const box=(heading,body,act='')=>'<section class="panel"><div class="sect"><h2>'+esc(heading)+'</h2>'+act+'</div><div class="boxlist">'+body+'</div></section>';
const tabs=(opts,active,k,css='')=>'<div class="tabs '+css+'">'+opts.map(([id,str])=>button(k+':'+id,esc(str),active===id?'selected':'','aria-pressed="'+(active===id)+'"')).join('')+'</div>';
const select=(id,options,active,label)=>'<select id="'+id+'" aria-label="'+esc(label)+'">'+options.map(x=>'<option value="'+esc(x)+'" '+(x===active?'selected':'')+'>'+esc(x)+'</option>').join('')+'</select>';
let SPACE='local',spaceNote='';                      // 3.47 P0-04：本機資料依帳號空間分開
const key=k=>spaceKey(SPACE,k);
const load=(k,d)=>{try{return JSON.parse(localStorage.getItem(key(k)))??d}catch{return d}};
const store=(k,v)=>{try{localStorage.setItem(key(k),JSON.stringify(v));return true}catch{return false}};
const remove=k=>{try{localStorage.removeItem(key(k))}catch{}};
let s='TW',h=20,group='',focus='',page='今日',filter='全部',query='',latest=0,drawID=0;
let f,R,P,F,acct,rawAccount,cache=new Map(),fav=[],requestBusy=false,detailId=null,legacyCount=0,pendingMerge=null;
const BASE_CLOSURES=structuredClone(CLOSURES);
function applyClosures(user){for(const m of ['TW','US'])CLOSURES[m]={...BASE_CLOSURES[m],...((user||{})[m]||{})}}
function spaceEntries(){
 const pre=spaceKey(SPACE,''),out={};
 try{for(const k of Object.keys(localStorage))if(k.startsWith(pre)){try{out[k.slice(pre.length)]=JSON.parse(localStorage.getItem(k))}catch{}}}catch{}
 return out
}
async function resolveSpace(){
 if(location.protocol==='file:')return 'local';
 try{
  const r=await fetch('/api/whoami',{cache:'no-store',signal:AbortSignal.timeout(5000)});
  if(r.ok){const j=await r.json();if(/^u[0-9a-f]{16}$/.test(j.space||''))return j.space}
  if(r.status===401)return 'guest';
 }catch{}
 return 'offline'
}
async function sha256hex(text){
 try{const h=await crypto.subtle.digest('SHA-256',new TextEncoder().encode(text));return [...new Uint8Array(h)].map(x=>x.toString(16).padStart(2,'0')).join('')}catch{return null}
}
const groups=a=>[...new Set(a.items.map(z=>z.group))];
const acctKey=()=>s.slice(0,2)+(f.demo?'-demo':'-user');
const initialAccount=()=>({capital:isTW(s)?1000000:30000,hold:'',reserve:20,limit:10,sector:35,per:4,pause:''});
function ledgerKey(){return 'log:'+R.key}
function planUpdate(){
 acct=load('account:'+acctKey(),initialAccount());
 try{rawAccount=budget(acct);P=review(R,acct)}catch{acct=initialAccount();rawAccount=budget(acct);P=review(R,acct)}
 F=forward(R,load(ledgerKey(),[]));
 if(!R.rows.some(x=>x.t===focus))focus=P.watch[0]||R.rows[0].t;
}
function ingest(feed,chosen='',term=h){
 const gp=groups(feed),g=gp.includes(chosen)?chosen:gp[0],n=terms(feed.s).includes(term)?term:terms(feed.s)[1];
 const next=calculate(feed,g,n);
 f=feed;s=f.s;h=n;group=g;R=next;focus='';cache.set(s,f);store('market',s);planUpdate()
}
function restore(){const real=load('feed:'+s,null);if(!real||real.demo)throw Error('此市場沒有已保存的日線。');ingest(real,'',h);sheet.close();page='今日';render()}
function enter(scope){
 let feed=cache.get(scope)||load('feed:'+scope,null)||sample(scope);
 const t=load('h:'+scope,terms(scope)[1]);
 try{ingest(feed,load('g:'+scope,''),t)}catch{ingest(sample(scope),'',t);notify('已儲存資料無法驗證，改用虛擬示範。')}
 query='';filter='全部';
}
function notify(t){
 const el=$('#toast');el.textContent=t;el.hidden=false;clearTimeout(latest);latest=setTimeout(()=>el.hidden=true,4300)
}
const modal=(name,body)=>{sheet.innerHTML='<div class="between barhead"><h2>'+esc(name)+'</h2>'+button('close',icon('close'),'icon','aria-label="關閉"')+'</div><div class="body stack">'+body+'<div id="err" role="alert"></div></div>';if(!sheet.open)sheet.showModal();sheet.scrollTop=0};
function fail(t){if(sheet.open&&$('#err')){$('#err').textContent=t;$('#err').scrollIntoView({block:'nearest'})}else notify(t)}
function chart(x,small=false){
 const v=x.path.slice(small?-30:-90),valid=v.filter(finite);
 if(valid.length<2)return '<small>無完整走勢</small>';
 const lo=Math.min(...valid),hi=Math.max(...valid),range=hi-lo||1,W=small?100:510,H=small?36:143,pad=small?3:8;
 const mapX=i=>(pad+(W-2*pad)*i/(v.length-1)).toFixed(1),mapY=z=>(H-pad-(H-pad*2)*(z-lo)/range).toFixed(1);
 let path='',part=false;
 v.forEach((z,i)=>{if(!finite(z)){part=false;return}path+=(part?'L':'M')+mapX(i)+' '+mapY(z);part=true});
 const color=small?(valid.at(-1)>=valid[0]?'var(--upc)':'var(--dnc)'):'var(--accent2)',id='c'+(++drawID);   // 3.48 紅漲綠跌；3.50.0 用版式變數
 const grid=small?'':[.15,.50,.85].map(a=>'<path d="M0 '+H*a+'H'+W+'" stroke="#c8e9dd" opacity=".16" stroke-dasharray="4 5"/>').join('');
 const area=!small&&v.length===valid.length?'<defs><linearGradient id="'+id+'" x2="0" y2="1"><stop stop-color="'+color+'" stop-opacity=".26"/><stop offset="1" stop-color="'+color+'" stop-opacity=".01"/></linearGradient></defs><path d="'+path+'L'+(W-pad)+' '+H+'L'+pad+' '+H+'Z" fill="url(#'+id+')"/>':'';
 const dot=!small&&part?'<circle cx="'+(W-pad)+'" cy="'+mapY(v.at(-1))+'" r="5" fill="#c5fae2" stroke="#204e45" stroke-width="2"/>':'';
 return '<svg role="img" aria-label="最近 '+v.length+' 日還原價走勢" viewBox="0 0 '+W+' '+H+'">'+grid+area+'<path d="'+path+'" stroke="'+color+'" stroke-width="'+(small?1.9:2.8)+'" stroke-linejoin="round" stroke-linecap="round" fill="none"/>'+dot+'</svg>'
}
// ---------------------------------------------------------------- 3.48 呈現：趨勢 K 線、個股現行細節、母池風度（只顯示、不進分數）
const WINDC={'強風':'#2552aa','亂流':'#8a5a00','陣風':'#4a6fd6','無風':'#586480'};         // 和桌面同色；紅綠只留給漲跌
const chip=(t,k='')=>'<span class="chip '+k+'">'+esc(t)+'</span>';
const windChip=(w,pre='')=>w?'<span class="chip solid" style="background:'+(WINDC[w]||'#64748b')+'">'+esc(pre+w)+'</span>':'';
function trendChart(t){                                 // 灰＝收盤、藍＝5 日線、墨＝40 日線；下方紅柱＝5 日線在 40 日線上方、綠柱＝下方
 const a=R.D.assets.find(x=>x.t===t);if(!a)return '';
 const v=a.v.slice(-130).map(b=>b?b.c:null);
 if(v.length<130||v.some(x=>!finite(x)))return chart(R.rows.find(r=>r.t===t));
 const ma=(k,i)=>avg(v.slice(i-k+1,i+1)),idx=[...Array(90).keys()].map(k=>k+40);
 const c=idx.map(i=>v[i]),m5=idx.map(i=>ma(5,i)),m40=idx.map(i=>ma(40,i)),pw=idx.map((i,k)=>100*(m5[k]-m40[k])/m40[k]);
 const all=[...c,...m5,...m40],lo=Math.min(...all),hi=Math.max(...all),range=hi-lo||1,W=510,H=150,top=6,band=26,ph=H-band-10;
 const X=k=>(6+(W-12)*k/89).toFixed(1),Y=z=>(top+(ph-top)*(1-(z-lo)/range)).toFixed(1);
 const line=(arr,col,w)=>'<path d="'+arr.map((z,k)=>(k?'L':'M')+X(k)+' '+Y(z)).join('')+'" style="stroke:'+col+'" stroke-width="'+w+'" fill="none" stroke-linejoin="round" stroke-linecap="round"/>';
 const pm=Math.max(...pw.map(Math.abs))||1,mid=H-band/2-2;
 const bars=pw.map((z,k)=>{const h=Math.max(1,Math.abs(z)/pm*(band/2-1));return '<rect x="'+(+X(k)-1.6).toFixed(1)+'" y="'+(z>=0?mid-h:mid).toFixed(1)+'" width="3.2" height="'+h.toFixed(1)+'" style="fill:'+(z>=0?'var(--upc)':'var(--dnc)')+'" opacity=".85"/>'}).join('');
 return '<svg role="img" aria-label="趨勢 K 線：近 90 日收盤、5 日線、40 日線與多空力道" viewBox="0 0 '+W+' '+H+'">'+line(c,'var(--muted)',1.6)+line(m40,'var(--strong)',2.6)+line(m5,'var(--accent2)',2.2)+
  '<circle cx="'+X(89)+'" cy="'+Y(c[89])+'" r="4.5" style="fill:'+(c[89]>=c[88]?'var(--upc)':'var(--dnc)')+'"/>'+bars+'</svg>'
}
function detailBits(r){
 const d=r.detail;if(!d)return '';
 const al={'多頭排列':'up','空頭排列':'dn'}[d.align]||'';
 const cf=r.confirm?(r.confirm.ok?chip('多重確認','up'):chip('待確認：'+r.confirm.miss.slice(0,2).join('、'))):'';
 return '<div class="chips">'+cf+windChip(d.wind,'個股')+chip(d.align,al)+d.tags.slice(0,3).map(t=>chip(t,BEARISH.includes(t)?'dn':'up')).join('')+'</div>'+
 '<div class="dgrid"><div>多空力道<b class="'+(d.power>0?'up':d.power<0?'down':'')+'">'+(d.power>0?'+':'')+fmt(d.power,1)+'</b></div><div>RSI(14)<b>'+fmt(d.rsi,0)+'</b></div><div>60日位置<b>'+fmt(d.pos60*100,0)+'%</b></div>'+
 '<div>量比<b>'+(finite(d.volr)?fmt(d.volr,2):'—')+'</b></div><div>距20日高<b>'+pct(d.hi20)+'</b></div><div>連續紅K<b>'+d.redk+'</b></div></div>'+
 (late()?'<div class="levels"><span>追價上限、停損參考：資料過期，暫停</span></div>':'<div class="levels"><span>月線 <b>'+fmt(d.ma20,2)+'</b></span><span>60日線 <b>'+fmt(d.ma60,2)+'</b></span><span>停損參考 <b>'+fmt(d.stop20,2)+'</b>／<b>'+fmt(d.stop7,2)+'</b></span></div>')
}
function windStrip(){
 const w=R.wind;if(!w)return '';
 const play=late()?'這是當時的風度，今天不適用。':{'強風':'強勢股可依規則找進場點，第 3 根以上紅 K 不追。','陣風':'線下但動能轉強，只做最強的。','亂流':'線上但動能轉弱，短線有賺先落袋。','無風':'線下且動能轉弱，新單先不進場。'}[w.wind]||'';
 return '<section class="panel wstrip"><span class="t">母池風度</span>'+windChip(w.wind)+chip(w.cycle,'gold')+'<span class="sq" aria-label="近 15 日風度">'+w.seq.map(([d,x])=>'<i title="'+esc(d+' '+x)+'" style="background:'+(WINDC[x]||'#334155')+'"></i>').join('')+'</span><small class="muted">'+esc(play)+'　'+esc(w.basis)+'，近 15 個交易日；只顯示，不改名單。</small></section>'
}
const favID=t=>s+'/'+(f.demo?'D':'M')+'/'+t;
const starred=t=>fav.includes(favID(t));
const star=t=>button('star:'+t,icon('star',starred(t)),'icon','aria-label="'+(starred(t)?'取消收藏':'加入收藏')+'" aria-pressed="'+starred(t)+'"');
const txtScore=r=>finite(r.score)?fmt(r.score):'—';
function why(r){
 const c=P.checks.get(r.t);
 if(!f.demo&&R.issues.length)return '資料待查';
 if(c.reasons.length)return c.reasons[0];
 if(R.issues.length&&!f.demo)return '資料待查';
 return f.demo?'示範入選':'優先研究'
}
function row(r){
 const i=R.rows.indexOf(r)+1;
 return button('detail:'+r.t,'<span class="idx">'+(finite(r.score)?String(i).padStart(2,'0'):'—')+'</span><span class="grow"><b>'+(starred(r.t)?'★ ':'')+esc(r.name)+'</b><small>'+(r.detail?'<i class="wdot" style="background:'+(WINDC[r.detail.wind]||'#64748b')+'"></i>':'')+esc(r.t)+' · '+esc(r.sector)+'</small><small class="fl">'+esc(faceLine(r))+'</small></span><span class="spark">'+chart(r,true)+'</span><span class="right"><b class="number">'+txtScore(r)+'</b><small class="'+(P.watch.includes(r.t)?'up':'')+'">'+esc(why(r).replace('符合條件，',''))+'</small></span>','rank '+(r.t===focus?'focus':''))
}
function hero(r,active=true){
 const days=R.D.dates,ip=R.rows.indexOf(r),q=P.checks.get(r.t);
 return '<section class="hero panel"><div class="between top"><span>'+esc(r.t)+'　'+esc(r.sector)+'</span>'+tag(why(r),!q.visible)+'</div><div class="between"><div class="grow"><h1 class="big">'+esc(r.name)+'</h1><div class="pxrow"><span class="px '+(r.ret<0?'down':r.ret>0?'up':'')+'">'+fmt(r.p,2)+'</span><span class="chg '+(r.ret<0?'down':r.ret>0?'up':'')+'">'+pct(r.ret)+'</span><small>'+money(s)+'</small></div></div><div class="score">'+txtScore(r)+'<small>研究分'+(finite(r.score)?' · #'+(ip+1):'')+'</small></div></div>'+faceTable(r)+'<div class="chart">'+trendChart(r.t)+'</div><div class="chartdates"><span>'+days.at(-90)+'</span><span class="legend2"><span><i style="background:var(--muted)"></i>收盤</span><span><i style="background:var(--accent2)"></i>5 日線</span><span><i style="background:var(--strong)"></i>40 日線</span></span><span>'+R.asof+'</span></div>'+'<div class="between foot"><div class="grow">'+(late()?md(R.asof)+' 的紀錄，只供回顧':(f.demo?'示範：':'')+'追價觀察上限　<b>'+fmt(r.cap,2)+'</b>')+'</div>'+star(r.t)+(active?button('detail:'+r.t,'看評分','text'):'')+'</div></section>'
}
// 3.52.0 和桌面同一套面向：這一面的因子在同一組裡的平均名次，換成贏過幾 %。只顯示，不改分數、不改名單
const FACES=[['技術面',['趨勢','相對趨勢','反轉與型態','產業及跨市']],['基本面',['營收成長','獲利品質','持股品質']],['籌碼面',['籌碼']],['估值',['估值']],['穩定度',['穩定性','下檔風險']],['流動性',['流動性','流動性與價差','追蹤與費用']]];
const FWORD={估值:['便宜','中段','偏貴'],穩定度:['平穩','中段','波動大'],流動性:['好','中段','差']};
const faceAvg=(r,ks)=>{const v=ks.filter(k=>finite(r.parts?.[k])&&R.w[k]>0),n=v.reduce((a,k)=>a+R.w[k],0);return n?v.reduce((a,k)=>a+r.parts[k]+R.w[k]/2,0)/n:null};
const faceHas=ks=>ks.some(k=>R.w[k]>0);
function facePos(r,ks){
 const x=faceAvg(r,ks);if(!finite(x))return null;
 const all=R.rows.map(y=>faceAvg(y,ks)).filter(finite);
 return all.length<3?null:Math.round(100*(all.filter(a=>a<x-1e-9).length+all.filter(a=>Math.abs(a-x)<=1e-9).length/2)/all.length)
}
const faceLevel=p=>p===null?'na':p>=70?'hi':p<40?'lo':'md';
const faceWord=(k,p)=>p===null?'沒有資料':(FWORD[k]||['前 30%','中段','後 40%'])[p>=70?0:p<40?2:1];
function faceSay(r,k){
 const g=(n,i)=>r.signals?.[n]?.[i],d=r.detail,out=[],up=(x,a,b)=>x>=0?a+' '+fmt(100*x,0)+'%':b+' '+fmt(-100*x,0)+'%';
 if(k==='技術面'){if(finite(r.trend20))out.push('20 日'+up(r.trend20,'漲','跌'));if(finite(d?.ma60))out.push(r.p>=d.ma60?'在 60 日線上':'跌破 60 日線');if(finite(d?.hi20))out.push(d.hi20>=-.0005?'創 20 日新高':'離 20 日高點 '+fmt(-100*d.hi20,0)+'%')}
 if(k==='基本面'){const a=g('營收成長',0),b=g('營收成長',1),e=g('獲利品質',1);if(finite(a))out.push('近三個月營收'+up(a,'年增','年減'));if(finite(b))out.push(b>0?'成長在加快':'成長在放慢');if(finite(e))out.push(e>0?'獲利上修':'獲利下修')}
 if(k==='籌碼面'){const a=g('籌碼',0);if(finite(a))out.push('法人近 5 日'+(a>=0?'買超':'賣超')+'占成交 '+fmt(Math.abs(100*a),1)+'%')}
 if(k==='估值'){const a=g('估值',0),b=g('估值',1);if(finite(a)&&a>0)out.push('本益比 '+fmt(1/a,1)+' 倍');if(finite(b)&&b>0)out.push('股價淨值比 '+fmt(1/b,2)+' 倍')}
 if(k==='穩定度'&&finite(r.vol))out.push('平均一天波動 '+fmt(100*r.vol,1)+'%');
 if(k==='流動性'&&finite(r.adv))out.push('一天成交 '+(isTW(s)?fmt(r.adv/1e8,1)+' 億元':fmt(r.adv/1e6,0)+' 百萬美元'));
 return out.join('；')||'—'
}
function faceLine(r){
 const m=FACES.slice(0,3).filter(([,ks])=>faceHas(ks)),on=m.filter(([,ks])=>facePos(r,ks)>=70).map(([k])=>k.replace('面',''));
 if(!m.length||!finite(r.score))return '';
 return on.length===3?'三面都在前 30%':on.length?on.join('、')+'在前 30%':m.length===1?m[0][0]+faceWord(m[0][0],facePos(r,m[0][1])):'沒有一面在前 30%'
}
function faceTable(r){
 if(!Object.keys(r.parts||{}).length)return '';
 const miss=FACES.slice(1,3).filter(([,ks])=>!faceHas(ks)).map(([k])=>k);
 return '<dl class="faces">'+FACES.filter(([,ks])=>faceHas(ks)).map(([k,ks])=>{const p=facePos(r,ks),l=faceLevel(p);return '<div class="'+l+'"><dt>'+k+'</dt><dd class="v"><span class="tg '+l+'">'+faceWord(k,p)+'</span><b>'+(p??'')+'</b></dd><dd>'+esc(faceSay(r,k))+'</dd></div>'}).join('')+'</dl>'+
 '<p class="tiny fn">數字＝在這一組 '+R.rows.filter(x=>finite(x.score)).length+' 檔裡贏過幾 %，不是上漲機率。'+(miss.length&&!isETF(s)?'這份資料只有價格和成交量，看不到'+miss.join('和')+'；要看請用桌面匯出的多因子 CSV。':'')+'</p>'
}
function how(){
 const date=R.asof,eligible=!R.issues.length&&R.cal.phase!=='盤中'&&!!due(s,date,h);
 return box('日結追蹤',line('最近完整收盤',R.cal.expected||'待核對')+line('收盤資料日',date)+line('前瞻已封存',F.log.length+' 批')+line('本次狀態',F.log.at(-1)?.day===date?'已有紀錄':eligible?'可封存':f.demo?'示範不計入':'尚不能封存')+
 (eligible?button('seal','封存本期並結算','btn primary wide'):'')+'<p class="tiny" style="margin-top:10px">只保存目前市場、類別和期間。請於下次開盤前操作，紀錄留在此裝置。</p>')
}
function home(){
 const r=R.rows.find(r=>r.t===focus)||R.rows[0],valid=R.rows.filter(r=>finite(r.ret)),u=valid.filter(r=>r.ret>0).length,d=valid.filter(r=>r.ret<0).length;
 const shown=R.rows.slice(0,5);
 const feel='<div class="segment"><i style="flex:'+u+'"></i><i style="flex:'+(valid.length-u-d)+'"></i><i style="flex:'+d+'"></i></div><div class="between legend"><span class="up">'+u+' 上漲</span><span>'+(valid.length-u-d)+' 平盤</span><span class="down">'+d+' 下跌</span></div>';
 const reason=P.alerts[0]||(R.issues.length&&!f.demo?R.issues.join('、'):P.watch.length?'優先研究　'+P.watch.join('、'):'本期沒有合適候選，保留現金。');
 return '<div class="columns"><div class="stack">'+hero(r)+windStrip()+'<div class="metrics">'+kpi('有效標的',R.plan.pool.length+' / '+R.rows.length)+kpi(R.calibrated?'歷史門檻':'觀察門檻',R.T)+kpi('優先研究',(R.issues.length&&!f.demo?0:P.watch.length)+' 檔')+'</div>'+note(reason,!!P.alerts.length||!!R.issues.length&&!f.demo)+
 box('名單廣度',feel+line('相對基準','可評分標的等權')+line('資料來源',f.source),button('nav:驗效','查驗效','text'))+'</div><div class="stack"><section class="panel"><div class="sect"><h2>研究分排行</h2>'+button('nav:排名','全部 '+R.rows.length+' 檔','text')+'</div>'+shown.map(row).join('')+'</section>'+how()+'</div></div>'
}
function listView(){
 const t=query.trim().toUpperCase(),v=R.rows.filter(a=>(a.t+' '+a.name+' '+a.sector).toUpperCase().includes(t)&&({'全部':true,'優先研究':P.watch.includes(a.t),'已收藏':starred(a.t),'已持有':P.checks.get(a.t).held,'等待':!P.watch.includes(a.t)})[filter]);
 return v.map(row).join('')||'<div class="blank">沒有符合條件的標的</div>'
}
function ranking(){
 return '<div class="columns"><section><div class="filters"><input type="search" id="q" aria-label="搜尋" class="grow" placeholder="代碼、名稱或產業" value="'+esc(query)+'">'+select('filter',['全部','優先研究','已收藏','已持有','等待'],filter,'篩選')+'</div><div class="panel" id="ranks">'+listView()+'</div></section><div class="stack">'+box('因子權重',Object.entries(R.w).map(([k,v])=>line(zh(k),v+'%')).join(''))+note('研究分是同市場同類別的相對位置。高分不等於上漲機率。每日名單先檢查成交額、波動、趨勢與追價限制。')+button('export','匯出目前排名 CSV','btn wide')+'</div></div>'
}
function details(t){
 const r=R.rows.find(a=>a.t===t);if(!r)return;
 detailId=t;focus=t;
 const c=P.checks.get(t),items=Object.entries(r.parts||{}).sort((a,b)=>(b[1]??-99)-(a[1]??-99));
 const parts=items.map(([k,z])=>{
  const v=z||0,width=Math.min(50,Math.abs(v)*2);
  return '<div class="contribution"><span>'+esc(zh(k))+'</span><div class="track"><i class="'+(v<0?'neg':'')+'" style="width:'+width+'%;left:'+(v<0?50-width:50)+'%"></i></div><b>'+(finite(z)?(z>0?'+':'')+fmt(z,2):'缺值')+'</b></div>'
 }).join('');
 modal('個別標的',hero(r,false)+detailBits(r)+note(c.reasons.join('、')|| (f.demo?'這是教學用虛擬公司，請勿據此交易。':R.issues[0]||'入選研究名單。請複核公告、委託價及投資組合限制。'),true)+
 (r.detail?'<h2>個股現行細節</h2><div>'+line('5／10／20／60 日線',[r.detail.ma5,r.detail.ma10,r.detail.ma20,r.detail.ma60].map(x=>fmt(x,2)).join('／'))+line('均線排列',r.detail.align)+line('個股風度',r.detail.wind+'（MACD 柱 '+(r.detail.hist>0?'+':'')+fmt(r.detail.hist,3)+'）')+line('多空力道（5 日線對 40 日線）',(r.detail.power>0?'+':'')+fmt(r.detail.power,2)+'%')+line('RSI(14)',fmt(r.detail.rsi,1))+line('60 日位置',fmt(r.detail.pos60*100,0)+'%')+line('量比（對前 5 日）',finite(r.detail.volr)?fmt(r.detail.volr,2):'—')+line('距 20 日高點',pct(r.detail.hi20))+line('連續紅 K',r.detail.redk+' 天')+line('線型',r.detail.tags.join('、')||'無')+line('停損參考：跌破月線／−7%',fmt(r.detail.stop20,2)+'／'+fmt(r.detail.stop7,2))+'</div><p class="tiny">只顯示，不進分數。停損參考只是價位線，驗效固定在第 '+h+' 個交易日收盤出場。手機只有收盤與開盤價，不計算 KD。</p>':'')+'<h2>分數從哪裡來</h2>'+parts+'<p class="tiny">以 50 分為中性，加減每一類因子貢獻。資料不足不視為正向訊號。</p><div>'+line('有效權重',finite(r.cover)?r.cover+'%':'—')+line('20 日線乖離',pct(r.bias))+line('20 日波動',pct(r.vol))+line('60 日均線',fmt(r.ma60,2))+line('20 日平均成交額',fmt(r.adv,0))+line('情境上限試算',c.qty+' 股')+'</div>'+button('pin:'+t,'在首頁顯示這一檔','btn secondary wide'))
}

const input=(name,label,val,max=100)=>'<label>'+label+'<input id="'+name+'" type="number" inputmode="decimal" min="0" max="'+max+'" step="any" required value="'+esc(val)+'"></label>';
function portfolio(){
 const b=rawAccount;
 const list=R.rows.filter(r=>R.plan.picks.includes(r.t)||b.stakes.has(r.t));
 return '<div class="columns"><div class="stack"><div class="metrics">'+kpi('持股比重',fmt(b.invested)+'%')+kpi('現金比重',fmt(100-b.invested)+'%')+kpi('保留現金',acct.reserve+'%')+'</div>'+
 (P.alerts.map(v=>note(v,true)).join('')||note(b.stakes.size?'未發現已知集中度超限。請核對未穿透的部位。':'還沒有填持股，目前用全現金情境試算。'))+box('公司與產業曝險',[...b.company].map(([k,v])=>line(k,fmt(v)+'%')).join('')+[...b.sector].map(([k,v])=>line('產業 · '+k,fmt(v)+'%')).join('')+line('未穿透 ETF',fmt(b.unknown)+'%'))+
 box('研究試算：你填的資金最多換算幾股',(list.map(r=>line(r.t+'　'+r.name,P.checks.get(r.t).qty?'試算 '+P.checks.get(r.t).qty+' 股':why(r))).join('')||line('候選','無'))+'<p class="small muted"><b>不是可新增部位。</b>能不能新增看桌面版的六關，這台裝置讀不到，一律當 0%。來回成本 '+cost(s)+' 基點，依名次扣預算。手機版不下單、不產生正式配置。ETF 成分不完整時不試算新增。</p>')+'</div>'+
 '<form id="asset" class="stack panel pad"><h2>持股與風險預算</h2><p class="small muted">'+money(s)+' 情境。'+(f.demo?'示範帳戶與正式資料分開。':'')+'只保存在此裝置，請勿輸入帳號及密碼。</p>'+input('capital','總資產（'+money(s)+'）',acct.capital,1e12)+
 '<label>持股，每行填代號、百分比、產業<textarea id="hold" placeholder="2330,6,半導體&#10;TSM,2,半導體&#10;0050,15,基金,ETF">'+esc(acct.hold)+'</textarea></label><small>請用逗號分隔，基金最後加 ,ETF。TSM 與 2330 等已知企業合併，未輸入的持股無法計入。</small><div class="grid2">'+input('reserve','保留現金 %',acct.reserve)+input('limit','單一企業 %',acct.limit)+input('sector','單一產業 %',acct.sector)+input('per','每檔新增上限 %',acct.per)+'</div><label>重大事件暫停代碼<input id="pause" placeholder="例：2330 2317" value="'+esc(acct.pause)+'"></label><div id="assetError" class="danger" role="alert"></div><button type="submit" class="btn primary">套用並儲存</button></form></div>'
}
function verifyPage(){
 const b=R.blind,x=F.actual;
 const rows=R.table.map(z=>'<tr><td>'+z.T+'</td><td>'+z.n+'</td><td>'+pct(z.mean)+'</td><td>'+pct(z.lower)+'</td><td>'+pct(z.stress)+'</td></tr>').join('');
 return '<div class="columns"><div class="stack">'+box('歷史保留期',line('保留期開始',R.split||'樣本不足')+line('有選股的非重疊批次',b.n)+line('費後平均超額',pct(b.mean))+line('等權因子版超額',pct(R.eq.mean))+line('雙倍成本超額',pct(b.stress))+line('成交比率',pct(b.fill))+line('批次端點最大回撤',pct(b.maxdd))+line('未結算 / 空手',b.unknown+' / '+b.empty)+line('結果',f.demo?'示範不採計':R.historyPass?'通過研究條件':'證據不足或未通過'))+
 box('怎麼選出門檻','<div class="scroll"><table><thead><tr><th>門檻</th><th>批次</th><th>平均超額</th><th>保守估值</th><th>雙倍成本</th></tr></thead><tbody>'+rows+'</tbody></table></div>'+line('採用',R.T+(R.calibrated?' · 開發期入選':' · 固定觀察值'))+'<p class="tiny">暖機 120 天後，前 60% 選門檻，後 40% 檢查。保守估值為平均超額減 2.6 倍標準誤。前段至少 8 批、後段至少 12 批才可能合格。</p>')+'</div><div class="stack">'+
 how()+box('每日前瞻驗效',line('已封存 / 未結算',F.log.length+' / '+F.pending)+line('逾期待查',F.late)+line('非重疊有選股批次',x.n+' / 至少 12')+line('平均費後超額',pct(x.mean))+line('等權因子版超額',pct(F.equal.mean))+line('狀態',F.late?'資料待查':F.pass?'可人工複核':'累積證據中')+
 F.log.slice(-4).reverse().map(k=>line(k.day,k.plan.picks.join('、')||'空手')).join('')+'<p class="tiny">本期最快需 '+12*h+' 個交易日。日誌存於本裝置，僅追蹤原始名單，不代表個人損益或可執行委託。</p>')+
 (load('imp:'+R.key,[]).length?box('匯入紀錄（不計成績）',line('批數',load('imp:'+R.key,[]).length)+load('imp:'+R.key,[]).slice(-3).reverse().map(k=>line(k.day,(k.plan?.picks||[]).join('、')||'空手')).join('')+'<p class="tiny">從備份檔匯入的紀錄無法證明當時沒有被修改，只供查閱，不列入前瞻驗效。</p>'):'')+
 note('次交易日開盤近似成交，第 '+h+' 日收盤退出。最多三檔等權，跳空越界保留現金。來回成本 '+cost(s)+' 基點，對照同組可評分標的等權毛報酬。未排除存活偏差與全部公司行動。')+'</div></div>'
}
function options(){
 const stand=!!(navigator.standalone||matchMedia('(display-mode: standalone)').matches);
 return '<div class="columns"><div class="stack">'+box('資料與設定',line('程式版本','計分 '+RULE+' · 介面 '+UI)+line('使用方式',stand?'主畫面網頁 App':location.protocol==='file:'?'本機檔案':'瀏覽器')+line('資料來源',f.source)+line('計分模式',R.rich?'多因子':'價量')+line('本次檔數',R.rows.length+' 檔')+line('當地交易階段',R.cal.phase)+line('資料收盤 / 應到',R.asof+' / '+(R.cal.expected||'未知'))+line('載入時間',f.stamp?new Date(f.stamp).toLocaleString('zh-TW'):'示範')+
 line('帳號空間',SPACE==='local'?'本機檔案（無帳號）':SPACE==='guest'?'未登入':'登入帳號 '+SPACE.slice(1,7)+(spaceNote?'（'+spaceNote+'）':''))+
 (f.prov?line('行情來源',f.prov.provider)+line('抓取時間 / 應到收盤',new Date(f.prov.fetched).toLocaleString('zh-TW')+' / '+f.prov.expected)+line('批次 / 檔數',f.prov.batches+' / '+f.prov.codes):'')+
 (f.hash?line('原始檔 SHA-256',f.hash.slice(0,16)+'…'):'')+(R.rich?line('附加因子時點',f.pit==='per-column-v1'?'逐欄證明':'未逐欄證明（不進驗效）'):'')+
 '<label style="margin-top:12px">外觀'+select('theme',['跟隨系統','深色','淺色'],({dark:'深色',light:'淺色'})[themePref()]||'跟隨系統','外觀')+'</label><div class="stack" style="margin-top:12px">'+button('data','更換資料與自選清單','btn primary')+button('guide','查看安裝與快速使用','btn')+button('demo','切回虛擬示範','btn')+'</div>')+
 box('本機檔案','<div class="stack">'+button('export','下載本期排名 CSV','btn')+button('log','下載本期前瞻紀錄 JSON','btn')+button('backup','加密備份全部本機資料','btn')+button('restore-backup','從備份還原（先預覽）','btn')+
 (legacyCount?button('legacy','發現 3.46 舊資料 '+legacyCount+' 項，檢視並匯入','btn secondary'):'')+button('reset','清除此裝置的 KOSTO 資料','btn danger')+'</div>')+
 box('臨時休市（颱風等）','<label>每行一筆：市場,日期,原因<textarea id="closures" placeholder="TW,2026-09-29,颱風停市">'+esc(Object.entries(load('closures',{})).flatMap(([m,o])=>Object.entries(o).map(([d,w])=>m+','+d+','+w)).join('\n'))+'</textarea></label>'+button('closures','套用臨時休市','btn')+'<p class="tiny">以交易所公告為準。已封存的紀錄不會改寫到期日，受影響的批次會列為待核。</p>')+'</div><div class="stack">'+box('資訊來源','<div class="stack"><p class="small">自選日線取自 Yahoo Finance，可能延遲或限流。僅用完整收盤，未接即時逐筆行情。上傳 CSV 只在此瀏覽器解析。重大消息不自動加分。</p><a href="https://www.twse.com.tw/" target="_blank" rel="noreferrer">臺灣證券交易所</a><a href="https://mops.twse.com.tw/" target="_blank" rel="noreferrer">公開資訊觀測站</a><a href="https://www.sec.gov/edgar/search/" target="_blank" rel="noreferrer">SEC EDGAR</a><a href="https://www.nyse.com/trade/hours-calendars" target="_blank" rel="noreferrer">NYSE 交易時段</a></div>')+
 note('價格、持股、收藏與本地研究紀錄不會自動同步到其他裝置。移除網站資料可能永久刪除紀錄，請先匯出。交易日曆未涵蓋的期間請人工複核。')+'</div></div>'
}
function render(){
 drawID=0;
 root.innerHTML='<header><div class="mark">'+logo+'<em>每日決策</em></div><nav class="nav" aria-label="主要功能">'+['今日','排名','組合','驗效','設定'].map(p=>button('nav:'+p,icon(p)+p,page===p?'selected':'','aria-pressed="'+(p===page)+'"')).join('')+'</nav><div class="row rightbar">'+button('guide',icon('info'),'icon','aria-label="安裝與使用說明"')+button('data',icon('資料')+'更新資料','btn primary')+'</div></header>'+
 '<div class="bar">'+tabs(Object.entries(names),s,'scope','markets')+tabs(terms(s).map(t=>[t,t+' 日']),h,'h')+'</div>'+
 (isETF(s)?'<div class="row" style="margin:0 0 13px"><label for="group" class="nowrap">比較類別</label>'+select('group',groups(f),group,'ETF 類別')+'</div>':'')+
 '<div class="banner '+(late()?'stop':!R.issues.length?'ok':'')+'"><span>'+(late()?'今日排名暫停：資料到 '+md(R.asof)+'，應該要有 '+md(R.cal.expected)+'。以下只供回顧':f.demo?'示範資料 · 虛擬走勢':R.issues.length?esc(R.issues.join('、')):esc(f.source)+' · '+(R.rich?'多因子':'價量'))+'　'+R.asof+' 收盤</span>'+button('data',f.demo?'載入日線':'檢查來源','text')+'</div>'+
 '<p class="vline"><b>研究試算</b>介面 '+UI+'・計分規則 '+RULE+'・和桌面的正式名單 B0 是兩套規則。這裡讀不到六關狀態，新增上限一律當 0%。</p>'+
 '<main>'+({'今日':home,'排名':ranking,'組合':portfolio,'驗效':verifyPage,'設定':options})[page]()+'</main><footer class="tiny">KOSTO 每日決策 · 規則 daily-345 · 研究與試算，未連接券商</footer>';
}
function guide(){
 modal('安裝與快速使用','<h3>在 iPhone 或 iPad 安裝</h3><ol><li>用 Safari 開啟私人網址，以有權限的帳號登入。</li><li>點「分享」，必要時先點「更多」或「檢視更多內容」。</li><li>選「加入主畫面」，開啟「打開為網頁 App」，再點「加入」。</li></ol>'+note('請從主畫面圖示打開後，再設定持股及日誌。每台裝置分開安裝。無須 Python 或 App Store。')+
 '<h3>每天怎麼用</h3><ol><li>選市場和期間，點「更新資料」載入收盤日線或 CSV。</li><li>先檢查收盤日。到「組合」填持股、曝險與公告暫停名單。</li><li>點排名看分數分解、追價上限及排除理由。星號可收藏。</li><li>收盤後至下次開盤前，到「驗效」按封存，日後使用相同清單再結算。</li></ol><p class="small muted">公開日線不保證可取得。此版僅供研究，無自動換股或下單。需要持續連線來登入與更新。</p>'+button('data','選擇資料來源','btn primary wide'))
}
function dataDialog(){
 const codes=load('codes:'+s,baskets[s][0]);
 modal(names[s]+' · 更新資料',(f.demo&&load('feed:'+s,null)?button('restore','回到本機上次日線','btn secondary wide'):'')+'<label>自選觀察池，3 至 16 檔<textarea id="codes" spellcheck="false">'+esc(codes)+'</textarea></label>'+
 '<p class="small muted">空格分隔。台股上櫃請加 .TWO。只傳送選擇的代碼至私人服務及 Yahoo Finance，取回最多 5 年日線。供應商可能延遲或拒絕連線。</p>'+
 (location.protocol==='file:'?note('本機檔案版支援 CSV 與示範。要下載公開行情，請改用私人網址。'):button('fetch',icon('資料')+'取得完整日線','btn primary wide'))+
 '<div id="message" role="status"></div><div class="between"><h3>從檔案讀入</h3>'+button('choose','選擇 CSV','btn secondary')+'</div><details><summary>檢視欄位格式</summary><p>UTF-8，需有 date、ticker、open、close、adj、amount。每檔至少 121 個收盤日，同類別至少三檔。ETF 提供 group。支援多因子欄位及含時區的 known_at。最多 80 檔，16 MB。</p></details>'+
 note('CSV 僅在本機解析。若資料更新失敗，保留上一份資料與原日期，請勿把示範價格當成真實報價。')+button('demo','使用虛擬示範','btn wide'))
}
function saveFeed(next){
 const prev=load('feed:'+next.s,null);

 if(!next.demo&&prev&&!prev.demo&&prev.source===next.source&&next.items.map(a=>a.t).sort().join(',')===prev.items.map(a=>a.t).sort().join(',')){
  const last=v=>v.items.map(x=>x.bars.reduce((a,b)=>a>b.d?a:b.d,'')).sort().at(-1);
  if(last(next)<last(prev))throw Error('日期比已存資料舊，未覆蓋原檔。')
 }
 const valid=groups(next).filter(g=>next.items.filter(i=>i.group===g).length>=3&&g!=='待分類');
 if(!valid.length)throw Error('同類標的不足三檔，或 ETF 未分類。請修正分組或清單。');
 ingest(next,valid.includes(group)?group:valid[0],h);
 page='今日';query='';filter='全部';sheet.close();render();
 const saved=next.demo||store('feed:'+s,next);
 if(!saved)remove('feed:'+s);
 notify(saved?'已載入 '+R.asof+' 收盤資料':'資料較大，僅限本次開啟使用。');
}
async function getBars(){
 if(requestBusy)return;
 const scope=s,ids=$('#codes').value.trim().toUpperCase().split(/[\s,，]+/).filter(Boolean);
 const norm=t=>isTW(scope)?t.split('.')[0]:t.replace('.','-');
 const cal=clock(scope);
 if(!cal.expected)throw Error('目前交易日曆尚未涵蓋此日期。');
 if(ids.length<3||ids.length>16||new Set(ids.map(norm)).size!==ids.length||!ids.every(t=>(isTW(s)?/^\d{4,6}[A-Z]?(?:\.TW|\.TWO)?$/:/^[A-Z][A-Z.-]{0,11}$/).test(t)))throw Error('請核對代號，限 3 至 16 個不同代碼。');
 const el=$('#message'),submit=sheet.querySelector('[data-do=fetch]'),chunks=[];requestBusy=true;submit.disabled=true;
 try{
  for(let j=0;j<ids.length;j+=4){
   if(!el.isConnected||!sheet.open||scope!==s)return;
   el.textContent='讀取日線 '+(j+1)+' 至 '+Math.min(ids.length,j+4)+' 檔…';
   const ct=new AbortController(),id=setTimeout(()=>ct.abort(),22000);
   try{
    const res=await fetch('/api/close?'+new URLSearchParams({s:scope,t:ids.slice(j,j+4).join(',')}),{cache:'no-store',signal:ct.signal});
    if(res.status===401)throw Error('尚未登入或登入已過期。請重新登入私人網址，或使用 CSV。');
    if(!res.ok)throw Error('無法存取行情（'+res.status+'）。原資料保留，可稍後再試或使用 CSV。');
    chunks.push((await res.json()).items);
   }finally{clearTimeout(id)}
  }
  if(!el.isConnected||!sheet.open||scope!==s)return;
  const items=assemble(scope,ids,chunks,cal.expected);
  if(items.some(x=>x.group==='待分類'))throw Error('自選 ETF 含未分類代碼，請以含 group 的 CSV 匯入。');
  const stamp=Date.now();
  saveFeed({s:scope,items,demo:false,source:'Yahoo 自選日線',fields:[],stamp,
            prov:{provider:'Yahoo Finance chart v8（公開日線，非即時）',fetched:new Date(stamp).toISOString(),expected:cal.expected,batches:chunks.length,codes:ids.length,license:'使用者須自行核對供應商條款'}});
  store('codes:'+scope,ids.join(' '));
 }finally{requestBusy=false;submit.disabled=false;el.textContent=''}
}
function download(body,file,mime){
 const a=document.createElement('a'),url=URL.createObjectURL(new Blob([body],{type:mime}));
 a.href=url;a.download=file;document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),20000)
}
function exportCSV(){
 const val=x=>'"'+String(x??'').replace(/^[\s]*[=+\-@]/,c=>"'"+c).replaceAll('"','""')+'"';
 const cols=[['收盤日','來源','市場','期間','名稱','代碼','分數','原始收盤','追價上限','狀態','資料截止','性質','計分規則','介面版本'],...R.rows.map(r=>[R.asof,f.source,s,h,r.name,r.t,txtScore(r),r.p,late()?'':r.cap,why(r),R.asof,NATURE,RULE,UI])];
 download('\uFEFF'+cols.map(a=>a.map(val).join(',')).join('\r\n'),'KOSTO_'+s+'_'+h+'d_'+R.asof+'.csv','text/csv;charset=utf-8')
}
function change(fn){try{fn()}catch(e){fail(e.message||'操作未完成，請重新檢查資料。')}}
document.addEventListener('click',e=>change(()=>{
 const el=e.target.closest('[data-do]');if(!el)return;
 const [k,v]=el.dataset.do.split(':');
 if($('#err'))$('#err').textContent='';
 if(k==='close'){sheet.close();return}
 if(k==='restore')return restore();
 if(k==='guide')return guide();
 if(k==='data')return dataDialog();
 if(k==='detail')return details(v);
 if(k==='choose'){$('#file').value='';$('#file').click();return}
 if(k==='fetch'){getBars().catch(e=>fail(e.name==='AbortError'?'讀取逾時，原資料保留。':e.message));return}
 if(k==='demo'){ingest(sample(s),'',h);sheet.close();page='今日';notify('目前是虛擬示範，先前儲存的日線仍保留。')}
 if(k==='nav'){page=v;window.scrollTo(0,0)}
 if(k==='pin'){focus=v;page='今日';sheet.close();window.scrollTo(0,0)}
 if(k==='scope'&&s!==v)enter(v);
 if(k==='h'&&h!==+v){ingest(f,group,+v);store('h:'+s,h)}
 if(k==='star'){
  fav=starred(v)?fav.filter(id=>id!==favID(v)):[...fav,favID(v)];
  const saved=store('fav',fav);if(sheet.open)details(v);else notify(saved?'收藏已更新':'收藏限本次開啟使用')
 }
 if(k==='seal'){
  if(f.demo)throw Error('示範不可封存。');
  const z=forward(R,load(ledgerKey(),[]),true);
  if(!store(ledgerKey(),z.log))throw Error('儲存失敗，請先備份日誌並確認裝置空間。');
  F=z;notify(z.inserted?'已封存本期名單':'已重查到期結果，同日不重複封存。')
 }
 if(k==='backup')return modal('加密備份',note('備份檔用你設定的密碼加密（AES-GCM），只在此裝置加密、不會上傳。忘記密碼就無法還原。')+'<label>備份密碼（至少 8 字）<input id="pw1" type="password" autocomplete="new-password"></label><label>再輸入一次<input id="pw2" type="password" autocomplete="new-password"></label>'+button('do-backup','產生加密備份','btn primary wide'));
 if(k==='do-backup'){
  const a=$('#pw1').value,b=$('#pw2').value;if(a!==b)throw Error('兩次密碼不同。');
  makeBackup(spaceEntries(),a,{space:SPACE}).then(obj=>{download(JSON.stringify(obj),'KOSTO_backup_'+(SPACE==='local'?'local':SPACE.slice(0,7))+'_'+new Date().toISOString().slice(0,10)+'.json','application/json');sheet.close();notify('已下載加密備份。請把檔案和密碼分開保存。')}).catch(e=>fail(e.message));return
 }
 if(k==='restore-backup')return modal('從備份還原',note('還原只會「新增」：正式前瞻紀錄不會被覆寫，備份裡的新批次放在「匯入紀錄」，不計成績。不同帳號的備份會被拒絕。')+'<label>備份密碼<input id="bpw" type="password" autocomplete="current-password"></label><label>選擇備份檔<input id="bfile" type="file" accept=".json,application/json"></label><div id="bpreview" class="stack"></div>');
 if(k==='merge'){
  if(!pendingMerge)throw Error('請重新選擇備份檔。');
  const before=spaceEntries(),after=applyMerge(before,pendingMerge);
  for(const [kk,v] of Object.entries(after))if(JSON.stringify(before[kk])!==JSON.stringify(v)&&!store(kk,v))throw Error('儲存空間不足，已停止匯入（已寫入的部分保持一致，可再次匯入補齊）。');
  const chk=spaceEntries(),n=Object.keys(chk).filter(z=>z.startsWith('imp:')).reduce((a,z)=>a+chk[z].length,0),m=Object.keys(chk).filter(z=>z.startsWith('log:')).reduce((a,z)=>a+chk[z].length,0);
  const ok=Object.keys(before).filter(z=>z.startsWith('log:')).every(z=>JSON.stringify(before[z])===JSON.stringify(chk[z]));
  pendingMerge=null;sheet.close();planUpdate();notify((ok?'還原後核對通過：':'核對異常：')+'正式紀錄 '+m+' 批未變、匯入紀錄共 '+n+' 批。')
 }
 if(k==='legacy'){
  const keys=legacyKeys(Object.keys(localStorage)),inc={};
  for(const z of keys){try{inc[z.slice('kosto346:'.length)]=JSON.parse(localStorage.getItem(z))}catch{}}
  const cur=spaceEntries(),direct=Object.keys(inc).filter(z=>z.startsWith('log:')&&!cur[z]);
  for(const z of direct){if(!store(z,inc[z]))throw Error('儲存空間不足，未刪除舊資料。');delete inc[z]}   // 同一裝置 3.46 自己封存的帳本：目前帳號沒有同一本時原樣搬過來
  const p=mergePreview(spaceEntries(),inc,SPACE,'local');p.stamp=new Date().toISOString();
  const after=applyMerge(spaceEntries(),p);for(const [kk,v] of Object.entries(after))if(!store(kk,v))throw Error('儲存空間不足，未刪除舊資料。');
  store('migrated346',new Date().toISOString());          // 3.46 原資料保留不刪（可退回 3.46 時讀取）；只記下已匯入，不再提示
  legacyCount=0;planUpdate();notify('已匯入 3.46 舊資料：帳本 '+direct.length+' 本原樣保留，其餘 '+p.add.length+' 批列為匯入紀錄。3.46 原資料仍保留。')
 }
 if(k==='closures'){
  const user={TW:{},US:{}};
  for(const L of $('#closures').value.split(/\r?\n/).map(x=>x.trim()).filter(Boolean)){
   const [m,d,...why]=L.split(/[,，]/).map(x=>x.trim());
   if(!['TW','US'].includes(m)||!/^\d{4}-\d\d-\d\d$/.test(d)||offset(d,0)!==d)throw Error('格式：TW,2026-09-29,颱風停市');
   user[m][d]=why.join(' ')||'臨時休市'
  }
  if(!store('closures',user))throw Error('無法儲存。');
  applyClosures(user);ingest(f,group,h);notify('已套用臨時休市。')
 }
 if(k==='export')return exportCSV();
 if(k==='log')return download(JSON.stringify({asof:R.asof,nature:NATURE,rule:RULE,ui:UI,market:s,period:h,group,key:R.key,records:F.log},null,2),'KOSTO_mobile_'+s+'_'+h+'d.json','application/json');
 if(k==='reset')return modal('清除本機資料',note('將清除本裝置此瀏覽器的持股、排名、收藏和所有前瞻紀錄，無法還原。',true)+button('erase','確認永久清除','btn danger wide')+button('close','取消','btn wide'));
 if(k==='erase'){                                         // 3.47 P0-04：清除全部帳號空間與 3.46 舊資料，不殘留前一帳號紀錄
  Object.keys(localStorage).filter(k=>k.startsWith('kosto346:')||k.startsWith('kosto347:')).forEach(k=>localStorage.removeItem(k));location.reload();return
 }
 render()
}));
document.addEventListener('input',e=>{if(e.target.id==='q'){query=e.target.value;$('#ranks').innerHTML=listView()}});
document.addEventListener('change',async e=>{
 try{
  if(e.target.id==='theme'){                          // 3.48 外觀：跟隨系統／深色／淺色（這台裝置的偏好，不分帳號）
   const v=({'深色':'dark','淺色':'light'})[e.target.value]||'';
   try{v?localStorage.setItem('kosto347:theme',v):localStorage.removeItem('kosto347:theme')}catch{}
   applyTheme(v);return
  }
  if(e.target.id==='file'&&e.target.files?.length){
   const file=e.target.files[0],scope=s;
   if(file.size>16000000)throw Error('檔案太大，請改用桌面版。');
   const text=await file.text();if(scope!==s||!sheet.open)return;
   const feed=parseCSV(text,s);feed.hash=await sha256hex(text);
   if(scope!==s||!sheet.open)return;
   saveFeed(feed)
  }
  if(e.target.id==='bfile'&&e.target.files?.length){
   const file=e.target.files[0];if(file.size>30000000)throw Error('備份檔太大。');
   let obj;try{obj=JSON.parse(await file.text())}catch{throw Error('不是 KOSTO 備份格式，未做任何變更。')}
   const back=await openBackup(obj,$('#bpw').value);
   const p=mergePreview(spaceEntries(),back.entries,SPACE,back.space||'local');p.stamp=new Date().toISOString();pendingMerge=p;
   $('#bpreview').innerHTML=line('備份建立',back.created||'—')+line('新增到匯入紀錄',p.add.length+' 批（不計成績）')+line('已相同',p.same.length+' 批')+line('同日不同內容',p.conflict.length+' 批（保留現有）')+line('新增設定',p.fresh.length+' 項')+line('保留現有設定',p.keep.length+' 項')+(p.add.length||p.fresh.length?button('merge','確認匯入','btn primary wide'):note('沒有需要匯入的內容。'));
  }
  if(e.target.id==='filter'){filter=e.target.value;$('#ranks').innerHTML=listView()}
  if(e.target.id==='group'){ingest(f,e.target.value,h);store('g:'+s,group);render()}
 }catch(err){fail(err.message);if(e.target.id==='group')e.target.value=group}
});
document.addEventListener('submit',e=>{
 e.preventDefault();if(e.target.id!=='asset')return;
 try{
  const next={hold:$('#hold').value,pause:$('#pause').value};
  for(const k of ['capital','reserve','limit','sector','per'])next[k]=+$('#'+k).value;
  budget(next);if(!store('account:'+acctKey(),next))throw Error('目前無法儲存，請確認瀏覽器權限。');
  planUpdate();render();window.scrollTo(0,0);notify('持股情境已更新')
 }catch(error){$('#assetError').textContent=error.message}
});
function recheck(){
 const c=clock(s);if(R&&(R.cal.expected!==c.expected||R.cal.phase!==c.phase)){
  if(sheet.open)sheet.close();const form=$('#asset');const draft=form?[...form.querySelectorAll('input,textarea')].map(el=>[el.id,el.value]):[];ingest(f,group,h);render();for(const [id,v] of draft)if($('#'+id))$('#'+id).value=v;notify('市場時段已變更，請核對新收盤。')
 }
}
document.addEventListener('visibilitychange',()=>{if(!document.hidden)recheck()});setInterval(recheck,60000);
function themePref(){try{return localStorage.getItem('kosto347:theme')||''}catch{return ''}}
function applyTheme(v=themePref()){if(v==='dark'||v==='light')document.documentElement.dataset.theme=v;else delete document.documentElement.dataset.theme}
async function boot(){
 applyTheme();
 let last=null;try{last=localStorage.getItem('kosto347:last')}catch{}
 let sp=await resolveSpace();
 if(sp==='offline'){sp=last&&/^u[0-9a-f]{16}$/.test(last)?last:'local';spaceNote='離線，沿用上次登入'}
 SPACE=sp;
 try{localStorage.setItem('kosto347:last',SPACE)}catch{}
 const switched=last&&/^u/.test(last)&&/^u/.test(SPACE)&&last!==SPACE;
 s=load('market','TW');if(!Object.hasOwn(names,s))s='TW';fav=load('fav',[]);applyClosures(load('closures',{}));
 try{legacyCount=load('migrated346',null)?0:legacyKeys(Object.keys(localStorage)).length}catch{}
 enter(s);render();
 if(switched)notify('已切換到另一個帳號：前一個帳號的本機資料不會顯示。');
 else if(legacyCount)notify('發現 3.46 舊資料，可到「設定」檢視並匯入。');
}
boot();
