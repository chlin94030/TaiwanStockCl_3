import {mkdirSync} from "node:fs";mkdirSync("worker",{recursive:true});
import {readFileSync,writeFileSync} from 'node:fs';
const src=name=>readFileSync('src/'+name,'utf8');
const app=['constants.js','engine.js','ui.js'].map(src).join('\n');
const icon=src('icon.txt').trim();
const manifest={id:'/',name:'KOSTO 每日決策',short_name:'KOSTO',lang:'zh-Hant',start_url:'/',scope:'/',display:'standalone',orientation:'any',background_color:'#ffffff',theme_color:'#ffffff',icons:[{src:'/icon.png',sizes:'512x512',type:'image/png',purpose:'any'}]};
const page=src('index.html').replace('/*STYLE*/',()=>src('style.css')).replace('/*APP*/',()=>app);
const worker=['const manifest='+JSON.stringify(manifest)+';', 'const icon='+JSON.stringify(icon)+';', 'const page='+JSON.stringify(page)+';',src('service.js')].join('\n');
writeFileSync('worker/index.js',worker);
if(process.argv[2])writeFileSync(process.argv[2],page.replace('<link rel="manifest" href="/manifest.webmanifest">','').replace('/icon.png','data:image/png;base64,'+icon));

