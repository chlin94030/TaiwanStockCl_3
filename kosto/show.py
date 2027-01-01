"""v3.57.0 開盤報簡報的播放器：一頁一件事，自動翻頁、可以朗讀（瀏覽器內建的中文語音，不連外、不上傳）。

輸入 kosto/slides.build() 的投影片，輸出一份完整 HTML（Streamlit 用 components.html 放進頁面）。
一開始是停著的：先看得到第一張，按播放才會動；系統設定「減少動態效果」時，不做進場動畫。"""
from __future__ import annotations

import html as _h
import json

esc = _h.escape
UP, DN, WARN, BLUE = "#ff8a86", "#5fd0a6", "#f0c36a", "#9db9f5"


def _col(t: str) -> str:
    return {"up": UP, "dn": DN, "warn": WARN}.get(t, "#fff")


def _pct(x: float, d: int = 1) -> str:
    return f"{100 * x:+.{d}f}%".replace("-", "−")


def viz(v: dict | None) -> str:
    if not v:
        return ""
    k = v["type"]
    if k == "bars":
        mx = max((abs(a) for _, a in v["rows"]), default=.01) or .01
        one = all(a >= 0 for _, a in v["rows"]) or all(a <= 0 for _, a in v["rows"])                # 全部同方向：基準線靠左，條才夠長
        li = "".join(f"<li style='--d:{i}'><b>{esc(n)}</b><i><u class='{'p' if a >= 0 else 'm'}' style='--w:{(100 if one else 50) * abs(a) / mx:.1f}%'></u></i><em>{_pct(a)}</em></li>" for i, (n, a) in enumerate(v["rows"]))
        return f"<ul class='bars{' one' if one else ''}'>{li}</ul>"
    if k == "tiles":
        return "<ul class='til'>" + "".join(f"<li style='--d:{i}'><span>{esc(a)}</span><b style='color:{_col(t)}'>{esc(b)}</b></li>" for i, (a, b, t) in enumerate(v["rows"][:4])) + "</ul>"
    if k == "range":
        g = v.get("gap") or 0.0
        lo, hi = (v.get("lo") if v.get("lo") is not None else g), (v.get("hi") if v.get("hi") is not None else g)
        m = .02 if max(abs(lo), abs(hi)) <= .019 else .04 if max(abs(lo), abs(hi)) <= .038 else .1
        X = lambda a: 50 + 50 * max(-1, min(1, a / m))                                  # noqa: E731
        tk = "".join(f"<s style='left:{X(t * m):.1f}%'><em>{'0' if t == 0 else _pct(t * m, 0)}</em></s>" for t in (-1, -.5, 0, .5, 1))
        return f"<div class='rng'><div class='ax'>{tk}<u style='left:{X(lo):.1f}%;width:{X(hi) - X(lo):.1f}%'></u><b class='{'p' if g >= 0 else 'm'}' style='left:{X(g):.1f}%'><span>{_pct(g)}</span></b></div><p>亮色帶是預估區間，圓點是中間值</p></div>"
    if k == "line":
        y = v["y"]
        lo, hi, w, h = min(y), max(y), 600, 190
        P = [(4 + (w - 14) * i / (len(y) - 1), 10 + (h - 24) * (hi - a) / ((hi - lo) or 1)) for i, a in enumerate(y)]
        d = "M" + " L".join(f"{a:.1f} {b:.1f}" for a, b in P)
        r = y[-1] / y[0] - 1
        c = UP if r >= 0 else DN
        return (f"<svg class='ln' viewBox='0 0 {w} {h}' role='img' aria-label='近 {len(y)} 個交易日 {_pct(r)}'><path d='{d} L{P[-1][0]:.1f} {h - 4} L4 {h - 4}Z' fill='{c}' opacity='.14'/><path class='dr' d='{d}' fill='none' stroke='{c}' stroke-width='3' stroke-linejoin='round' pathLength='1'/>"
                f"<circle cx='{P[-1][0]:.1f}' cy='{P[-1][1]:.1f}' r='5.5' fill='{c}'/></svg><p class='lg'><b style='color:{c}'>{_pct(r)}</b><span>近 {len(y)} 個交易日</span><span>最低 {lo:,.0f}</span><span>最高 {hi:,.0f}</span></p>")
    if k == "list":
        return "<ol class='nws'>" + "".join(f"<li style='--d:{i}'><span>{esc(a)}</span>{f'<em>{esc(b)}</em>' if b else ''}</li>" for i, (a, b) in enumerate(v["rows"])) + "</ol>"
    if k == "times":
        return "<ol class='tm'>" + "".join(f"<li style='--d:{i}'><b>{esc(a)}</b><span>{esc(b)}</span></li>" for i, (a, b) in enumerate(v["rows"])) + "</ol>"
    if k == "chips":
        return "<ul class='chp'>" + "".join(f"<li style='--d:{i}' class='{'' if kept else 'new'}'>{esc(a)}{'' if kept else '<em>新進</em>'}</li>" for i, (a, kept) in enumerate(v["rows"])) + "</ul>"
    return ""


def slide(s: dict, i: int, n: int) -> str:
    big = f"<div class='big' style='color:{_col(s.get('tone', ''))}'>{esc(s['big'])}</div>" if s.get("big") else ""
    pts = "".join(f"<li style='--d:{j}'>{esc(x)}</li>" for j, x in enumerate(s.get("pts") or []))
    return (f"<section class='sl{' on' if not i else ''}' aria-roledescription='投影片' aria-label='第 {i + 1} 張，共 {n} 張：{esc(s['title'])}' data-say='{esc(s.get('say') or '', quote=True)}'>"
            f"<div class='tx'><p class='kk'>{esc(s['kick'])}</p><h2>{esc(s['title'])}</h2>{big}{f'<ul class=pt>{pts}</ul>' if pts else ''}</div><div class='vz'>{viz(s.get('viz'))}</div></section>")


CSS = """
*{box-sizing:border-box;margin:0;padding:0} html,body{height:100%;background:transparent;font-family:'Archivo','Noto Sans TC','PingFang TC','Microsoft JhengHei',sans-serif;-webkit-font-smoothing:antialiased}
.st{position:relative;height:100%;border-radius:16px;overflow:hidden;color:#fff;background:radial-gradient(120% 90% at 88% 0%,#2a4d92 0%,rgba(42,77,146,0) 55%),linear-gradient(160deg,#0b1430 0%,#101d42 60%,#152a5c 100%);display:grid;grid-template-rows:auto 1fr auto}
.st::after{content:'';position:absolute;inset:7px;border:1px solid rgb(255 255 255/.13);border-radius:11px;pointer-events:none}
.pg{display:flex;gap:5px;padding:18px 24px 0;position:relative;z-index:2}.pg button{flex:1;height:22px;background:none;border:0;cursor:pointer;padding:9px 0}.pg i{display:block;height:3px;border-radius:2px;background:rgb(255 255 255/.2);overflow:hidden}.pg i::after{content:'';display:block;height:100%;width:var(--p,0%);background:#fff}
.bd{position:relative;min-height:0}.sl{position:absolute;inset:0;display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.12fr);gap:20px 46px;align-items:center;padding:10px 38px 8px;opacity:0;visibility:hidden;transition:opacity .35s ease,visibility 0s .35s}.sl.on{opacity:1;visibility:visible;transition:opacity .35s ease}
.kk{font-size:14px;color:rgb(255 255 255/.7);margin-bottom:8px;letter-spacing:.02em}h2{font-family:'Noto Serif TC','Songti TC',serif;font-size:36px;line-height:1.3;font-weight:700;letter-spacing:.01em;text-wrap:balance}.big{font-size:62px;font-weight:600;line-height:1.15;letter-spacing:-.03em;margin-top:6px;font-variant-numeric:tabular-nums}
.pt{list-style:none;margin-top:18px;display:grid;gap:9px}.pt li{font-size:17px;line-height:1.5;padding-left:16px;position:relative;color:rgb(255 255 255/.92)}.pt li::before{content:'';position:absolute;left:0;top:.62em;width:6px;height:6px;border-radius:50%;background:#9db9f5}
.vz{min-width:0}.bars{list-style:none;display:grid;gap:12px}.bars li{display:grid;grid-template-columns:104px minmax(0,1fr) 70px;gap:14px;align-items:center;font-size:16px}.bars b{font-weight:500;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.bars i{position:relative;height:18px;background:linear-gradient(90deg,transparent calc(50% - .75px),rgb(255 255 255/.4) 0 calc(50% + .75px),transparent 0)}.bars u{position:absolute;top:2px;bottom:2px;width:var(--w);border-radius:3px}.bars .p{left:50%;background:#ff8a86;transform-origin:left}.bars .m{right:50%;background:#5fd0a6;transform-origin:right}.bars em{font-style:normal;text-align:right;font-weight:600;font-variant-numeric:tabular-nums}
.rng{padding:46px 14px 0}.ax{position:relative;height:14px;border-radius:7px;background:rgb(255 255 255/.12);margin:0 12px}.ax u{position:absolute;top:0;bottom:0;border-radius:7px;background:#9db9f5;opacity:.55}.ax s{position:absolute;top:-5px;bottom:-5px;width:1px;background:rgb(255 255 255/.3);text-decoration:none}.ax s em{position:absolute;top:32px;left:0;transform:translateX(-50%);font-style:normal;font-size:13px;color:rgb(255 255 255/.65);white-space:nowrap}.ax b{position:absolute;top:50%;width:22px;height:22px;margin:-11px 0 0 -11px;border-radius:50%;border:3px solid #101d42;background:#ff8a86}.ax b.m{background:#5fd0a6}.ax b span{position:absolute;bottom:28px;left:50%;transform:translateX(-50%);font-size:20px;font-weight:600;white-space:nowrap}.rng p{margin-top:44px;font-size:13px;color:rgb(255 255 255/.62);text-align:center}
.ln{display:block;width:100%;height:auto}.lg{display:flex;flex-wrap:wrap;gap:4px 18px;align-items:baseline;margin-top:10px;font-size:14px;color:rgb(255 255 255/.7)}.lg b{font-size:20px;font-weight:600}
.til{list-style:none;display:grid;grid-template-columns:1fr 1fr;gap:12px}.til li{padding:16px 18px 15px;border-radius:12px;background:rgb(255 255 255/.07);border:1px solid rgb(255 255 255/.1)}.til span{display:block;font-size:14px;color:rgb(255 255 255/.7)}.til b{font-size:30px;font-weight:600;letter-spacing:-.02em;font-variant-numeric:tabular-nums}
.bars.one i{background:linear-gradient(90deg,rgb(255 255 255/.4) 0 1.5px,transparent 0)}.bars.one u{left:0;right:auto;transform-origin:left}
.nws,.tm{list-style:none;display:grid;gap:0}.nws li,.tm li{padding:13px 0;border-top:1px solid rgb(255 255 255/.16);font-size:18px;line-height:1.5}.nws li:first-child,.tm li:first-child{border-top:0}.nws em{display:block;font-style:normal;font-size:13px;color:rgb(255 255 255/.6)}.tm li{display:grid;grid-template-columns:72px minmax(0,1fr);gap:16px;align-items:baseline}.tm b{font-size:19px;font-weight:600;color:#9db9f5;font-variant-numeric:tabular-nums}
.chp{list-style:none;display:flex;flex-wrap:wrap;gap:10px}.chp li{padding:9px 15px;border-radius:9px;background:rgb(255 255 255/.1);font-size:17px;font-weight:500}.chp .new{background:rgb(157 185 245/.24)}.chp em{font-style:normal;font-size:12px;color:#9db9f5;margin-left:8px}
.ct{display:flex;align-items:center;gap:8px;padding:6px 24px 20px 34px;position:relative;z-index:2}.ct button{height:38px;min-width:38px;padding:0 13px;border-radius:9px;border:1px solid rgb(255 255 255/.26);background:rgb(255 255 255/.06);color:#fff;font:inherit;font-size:14px;cursor:pointer;display:inline-flex;align-items:center;gap:7px}.ct button.go{background:#fff;color:#101d42;border-color:#fff;font-weight:600;padding:0 17px}.ct button[aria-pressed=true]{background:rgb(157 185 245/.3)}.ct .nb{margin-left:auto;font-size:13px;color:rgb(255 255 255/.66);font-variant-numeric:tabular-nums}.ct svg{width:14px;height:14px;fill:currentColor}button:focus-visible{outline:2px solid #9db9f5;outline-offset:2px}
.on .pt li,.on .nws li,.on .tm li,.on .chp li,.on .til li,.on .bars li{animation:in .42s calc(.12s + var(--d)*.1s) both cubic-bezier(.2,.7,.3,1)}.on .bars u{animation:gr .6s calc(.2s + var(--d)*.1s) both cubic-bezier(.2,.7,.3,1)}.on .dr{stroke-dasharray:1;animation:dr 1.1s .15s both ease-out}@keyframes in{from{opacity:0;transform:translateY(9px)}}@keyframes gr{from{transform:scaleX(0)}}@keyframes dr{from{stroke-dashoffset:1}}
@media (max-width:640px){.pg{padding:14px 18px 0;gap:4px}.sl{grid-template-columns:1fr;grid-template-rows:auto 1fr;align-content:start;align-items:start;gap:16px;padding:12px 24px 4px}h2{font-size:27px}.big{font-size:50px;margin-top:2px}.pt{margin-top:12px;gap:6px}.pt li{font-size:15.5px}.vz{align-self:center;width:100%}.bars{gap:9px}.bars li{grid-template-columns:86px minmax(0,1fr) 60px;gap:10px;font-size:14.5px}.nws li,.tm li{font-size:16.5px;padding:11px 0}.rng{padding-top:40px}.ct{padding:4px 18px 18px 22px;gap:6px}.ct button{padding:0 11px}.chp li{font-size:15.5px;padding:8px 13px}.til{gap:9px}.til li{padding:11px 14px}.til b{font-size:24px}.ct .lb{display:none}}
@media (prefers-reduced-motion:reduce){.sl,.on *{animation:none !important;transition:none !important}}
"""

JS = """
const S=[...document.querySelectorAll('.sl')],P=[...document.querySelectorAll('.pg i')],go=document.querySelector('.go'),vo=document.querySelector('.vo'),nb=document.querySelector('.nb');
let i=0,on=false,say=false,t0=0,raf=0,el=0;const T=6500,syn=window.speechSynthesis;
const ic={p:'<svg viewBox="0 0 16 16"><path d="M4 2.5v11l9-5.5z"/></svg>',s:'<svg viewBox="0 0 16 16"><path d="M3.5 2.5h3v11h-3zM9.5 2.5h3v11h-3z"/></svg>'};
function draw(){S.forEach((x,k)=>{x.classList.toggle('on',k===i);x.setAttribute('aria-hidden',k!==i)});P.forEach((x,k)=>x.style.setProperty('--p',k<i?'100%':'0%'));nb.textContent=(i+1)+' / '+S.length;go.innerHTML=on?ic.s+'<span class=lb>暫停</span>':ic.p+'<span class=lb>'+(i===S.length-1?'重播':'播放')+'</span>';go.setAttribute('aria-label',on?'暫停':'播放')}
function voice(){const v=syn?syn.getVoices():[];return v.find(x=>/zh[-_]TW/i.test(x.lang))||v.find(x=>/^zh/i.test(x.lang))||null}
function speak(done){if(!syn)return false;syn.cancel();const u=new SpeechSynthesisUtterance(S[i].dataset.say.replace(/−/g,'負'));u.lang='zh-TW';const v=voice();if(v)u.voice=v;u.rate=1.02;u.onend=()=>done&&done();u.onerror=()=>{};syn.speak(u);return true}
function tick(n){if(!on)return;const k=Math.min(1,(n-t0)/T);P[i].style.setProperty('--p',(100*k)+'%');if(k>=1&&!(say&&syn&&syn.speaking)){next(true);return}raf=requestAnimationFrame(tick)}
function start(){t0=performance.now();cancelAnimationFrame(raf);if(on){if(say)speak();raf=requestAnimationFrame(tick)}}
function next(a){if(i<S.length-1){i++;draw();start()}else{on=false;if(!a){i=0}draw();if(syn)syn.cancel()}}
function to(k){i=Math.max(0,Math.min(S.length-1,k));draw();if(on)start();else if(syn)syn.cancel()}
go.onclick=()=>{on=!on;if(on&&i===S.length-1)i=0;draw();if(on)start();else{cancelAnimationFrame(raf);if(syn)syn.cancel()}};
if(!syn)vo.hidden=true;vo.onclick=()=>{say=!say;vo.setAttribute('aria-pressed',say);if(say){if(!on)go.click();else speak()}else if(syn)syn.cancel()};
document.querySelector('.pv').onclick=()=>to(i-1);document.querySelector('.nx').onclick=()=>to(i+1);document.querySelectorAll('.pg button').forEach((b,k)=>b.onclick=()=>to(k));
document.addEventListener('keydown',e=>{if(e.key==='ArrowRight')to(i+1);if(e.key==='ArrowLeft')to(i-1);if(e.key===' '&&e.target===document.body){e.preventDefault();go.click()}});
let x0=null;const bd=document.querySelector('.bd');bd.addEventListener('touchstart',e=>x0=e.touches[0].clientX,{passive:true});bd.addEventListener('touchend',e=>{if(x0===null)return;const d=e.changedTouches[0].clientX-x0;if(Math.abs(d)>40)to(i+(d<0?1:-1));x0=null});
draw();
"""


def player(slides: list[dict]) -> str:
    """整份播放器的 HTML；沒有投影片就回傳空字串。"""
    if not slides:
        return ""
    n = len(slides)
    pg = "".join(f"<button aria-label='第 {i + 1} 張：{esc(s['kick'])}'><i></i></button>" for i, s in enumerate(slides))
    return (f"<!DOCTYPE html><html lang='zh-Hant-TW'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><style>{CSS}</style></head><body><div class='st' role='region' aria-label='開盤報簡報'>"
            f"<div class='pg'>{pg}</div><div class='bd'>{''.join(slide(s, i, n) for i, s in enumerate(slides))}</div><div class='ct'><button class='pv' aria-label='上一張'>‹</button><button class='go'></button><button class='nx' aria-label='下一張'>›</button>"
            f"<button class='vo' aria-pressed='false'>朗讀</button><span class='nb'></span></div></div><script>{JS}</script></body></html>")


def dumps(slides: list[dict]) -> str:
    return json.dumps(slides, ensure_ascii=False)
