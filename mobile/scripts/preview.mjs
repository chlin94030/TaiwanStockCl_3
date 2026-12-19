// Local preview only. Production uses the Worker entry.
import {createServer} from "node:http";
const i=process.argv.indexOf('--port');
const port=Number(i>=0?process.argv[i+1]:process.env.PORT||5173);
createServer(async(req,res)=>{
 try{
  const entry=await import('../worker/index.js?time='+Date.now());
  const url=new URL(req.url,'http://localhost');
  const r=await entry.default.fetch(new Request(url,{method:req.method,headers:req.headers}));
  res.writeHead(r.status,Object.fromEntries(r.headers));res.end(new Uint8Array(await r.arrayBuffer()));
 }catch(e){res.writeHead(500);res.end('Preview unavailable')}
}).listen(port,'127.0.0.1',()=>console.log('Listening on '+port))

