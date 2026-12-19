// Only fixed public finance endpoints. No private holdings, journal or arbitrary URLs.
const baseHeaders={'X-Content-Type-Options':'nosniff','Cache-Control':'no-store','Referrer-Policy':'no-referrer','Permissions-Policy':'camera=(), microphone=(), geolocation=()'};
const send=(body,type,status=200)=>new Response(body,{status,headers:{...baseHeaders,'content-type':type}});
const json=(v,status=200)=>send(JSON.stringify(v),'application/json; charset=utf-8',status);
const providers=['query1.finance.yahoo.com','query2.finance.yahoo.com'];
async function requestBars(scope,code){
 const tw=scope.startsWith('TW'),etf=scope.endsWith('ETF'),sym=tw?(code.includes('.')?code:code+'.TW'):code.replace('.','-');
 const fmt=new Intl.DateTimeFormat('sv-SE',{timeZone:tw?'Asia/Taipei':'America/New_York',year:'numeric',month:'2-digit',day:'2-digit'});
 let reason='讀取失敗';                    // 3.47 P0-02：回報最後一個失敗原因（限流、逾時、商品不符、歷史不足），不回傳任何行情內容以外的資訊
 for(const host of providers){
  try{
   const r=await fetch('https://'+host+'/v8/finance/chart/'+encodeURIComponent(sym)+'?range=5y&interval=1d&includeAdjustedClose=true&events=div%2Csplit',
    {headers:{'Accept':'application/json','User-Agent':'Mozilla/5.0 (compatible; KostoResearch/3.48)'},signal:AbortSignal.timeout(7100),redirect:'error'});
   if(!r.ok){reason=r.status===429?'限流':r.status===404?'查無代碼':'來源錯誤 '+r.status;await r.body?.cancel();continue}
   const data=(await r.json()).chart?.result?.[0],m=data?.meta;
   if(!m||m.symbol?.toUpperCase()!==sym||m.currency!==(tw?'TWD':'USD')||m.instrumentType!==(etf?'ETF':'EQUITY')||m.dataGranularity!=='1d'){reason='商品或幣別不符';continue}
   const q=data.indicators?.quote?.[0],adj=data.indicators?.adjclose?.[0]?.adjclose,times=data.timestamp;
   if(!times||!q||!adj||adj.length!==times.length||times.length>2400){reason='還原價欄位異常';continue}
   const bars=new Map();
   times.forEach((x,j)=>{
    const o=q.open[j],p=q.close[j],c=adj[j],v=q.volume[j];
    if([o,p,c].every(x=>Number.isFinite(x)&&x>0)&&Number.isFinite(v)&&v>=0){
     const d=fmt.format(new Date(x*1000));
     bars.set(d,[d,o,p,c,Math.round(v*p)])
    }
   });
   if(bars.size>=121)return {code,name:(m.shortName||code).slice(0,60),bars:[...bars.values()].sort((a,b)=>a[0].localeCompare(b[0]))};
   reason='歷史不足 121 日';
  }catch(e){reason=e?.name==='TimeoutError'||e?.name==='AbortError'?'逾時':'連線失敗'}
 }
 return {code,error:true,reason}
}
export default {
 async fetch(req){
  const u=new URL(req.url),p=u.pathname;
  if(req.method!=='GET'&&req.method!=='HEAD')return json({error:'Method'},405);
  if(p==='/icon.png'||p==='/apple-touch-icon.png'||p==='/favicon.ico')return send(Uint8Array.from(atob(icon),c=>c.charCodeAt(0)),'image/png');
  if(p==='/manifest.webmanifest')return send(JSON.stringify(manifest),'application/manifest+json');
  if(p==='/api/whoami'){                 // 3.47 P0-04：只回傳由登入身分算出的假名空間，用來分開本機資料；不回傳帳號本身
   const id=req.headers.get('oai-authenticated-user-id');
   if(!id)return json({error:'未登入'},401);
   const h=new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode('kosto-space-v1|'+id)));
   return json({space:'u'+[...h.slice(0,8)].map(x=>x.toString(16).padStart(2,'0')).join('')});
  }
  if(p==='/api/close'){
   if(!req.headers.get('oai-authenticated-user-id'))return json({error:'請在私人網址登入後更新，亦可使用 CSV。'},401);
   const s=u.searchParams.get('s'),codes=(u.searchParams.get('t')||'').split(',');
   if(!['TW','TW_ETF','US','US_ETF'].includes(s)||codes.length<1||codes.length>4||!codes.every(t=>(s.startsWith('TW')?/^\d{4,6}[A-Z]?(?:\.TW|\.TWO)?$/:/^[A-Z][A-Z.-]{0,11}$/).test(t)))return json({error:'請核對市場與代碼'},400);
   return json({items:await Promise.all(codes.map(t=>requestBars(s,t))),stamp:Date.now()});
  }
  if(!['/','/index.html'].includes(p))return send('Not found','text/plain',404);
  return send(page,'text/html; charset=utf-8')
 }
};
