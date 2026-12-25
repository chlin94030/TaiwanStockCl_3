"""端到端實測（本機模擬行情伺服器＋真的 Streamlit 伺服器＋真的瀏覽器）。只用合成示範資料；時間用 libfaketime 撥到 2026-10-27 盤中。

    python verification/e2e_quotes.py --faketime /path/libfaketime.so.1 --out /tmp/e2e/out
情境
 1 正常：提示會亮、帶可亮秒數。   2 冷門（量不再增加）：60 秒後撤提示、120 秒後現價留空，來源仍算正常。
 3 來源被擋（403）、沒有備援：提示撤下、現價留空。   4 恢復。   5 伺服器整個被關掉：畫面上的提示在 20 秒內自己消失。
 6 回到前景：先撤下舊提示。   7 對原始紀錄跑獨立稽核。
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--faketime", required=True)
    ap.add_argument("--mock", default=str(ROOT / "verification" / "mock_market.py"))
    ap.add_argument("--out", default="/tmp/e2e/out")
    ap.add_argument("--python", default=sys.executable, help="裝有 streamlit 的 Python（playwright 可在另一個環境）")
    ap.add_argument("--port", type=int, default=8655)
    ap.add_argument("--start", default="2026-10-27 10:30:00")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "LD_PRELOAD": a.faketime, "FAKETIME": f"@{a.start}", "DONT_FAKE_MONOTONIC": "1", "FAKETIME_DONT_FAKE_MONOTONIC": "1", "TZ": "Asia/Taipei",
           "KOSTO_MIS_HOST": "http://127.0.0.1:8656", "KOSTO_MONITOR": "1", "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}
    for k in ("KOSTO_YAHOO", "KOSTO_CONTEXT"):
        env.pop(k, None)
    app = ROOT / "_e2e_app.py"
    s = (ROOT / "app.py").read_text(encoding="utf-8")
    m = re.search(r"st\.set_page_config\(.*?\)\n", s, re.S)
    app.write_text(s[:m.end()] + 'st.session_state.setdefault("demo", True)\n' + s[m.end():], encoding="utf-8")
    code = ("import json,sys;from kosto.bundle import Bundle;B=Bundle.load('artifacts/bundle.npz');"
            "import pandas as pd;C=pd.DataFrame(B.a['Q_C'].astype(float));C=C.where(C>0).ffill().iloc[-1];"
            "json.dump({str(t):round(float(C.iloc[j])*0.995,1) for j,t in enumerate(B.tickers) if C.iloc[j]>0},open(sys.argv[1],'w'))")
    subprocess.run([a.python, "-c", code, str(out / "px.json")], cwd=ROOT, check=True)
    mode = out / "mode"
    mode.write_text("ok")
    logs = ROOT / "logs" / "quotes"
    for f in logs.glob("quotes_2026-10-27.jsonl"):
        f.unlink()
    pe = {k: v for k, v in env.items() if k != "KOSTO_MONITOR"}
    mock = subprocess.Popen([sys.executable, a.mock, "8656", str(mode), str(out / "px.json")], env=pe)
    srv = subprocess.Popen([a.python, "-m", "streamlit", "run", str(app), "--server.port", str(a.port), "--server.headless", "true", "--browser.gatherUsageStats", "false"],
                           env=env, cwd=ROOT, stdout=open(out / "server.log", "w"), stderr=subprocess.STDOUT, preexec_fn=os.setsid)
    res = {}
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            br = p.chromium.launch()
            pg = br.new_page(viewport={"width": 1440, "height": 1200})
            for _ in range(60):
                try:
                    pg.goto(f"http://localhost:{a.port}/live", timeout=5000)
                    break
                except Exception:  # noqa: BLE001
                    time.sleep(1)

            def count():
                return pg.evaluate("""()=>{let on=0,off=0;document.querySelectorAll('.kqx').forEach(e=>{const t=e.querySelector('.off').textContent;if(!t.includes('提示')||!e.getClientRects().length)return;
                    getComputedStyle(e.querySelector('.on')).visibility==='visible'?on++:off++});
                    const w=[...document.querySelectorAll('.kq-muted')].filter(e=>e.getClientRects().length&&e.textContent.startsWith('暫停判斷')).length;
                    const b=[...document.querySelectorAll('.kq-sub')].filter(e=>e.getClientRects().length&&/現價暫停|近期無成交/.test(e.textContent)).length;
                    const both=[...document.querySelectorAll('.kqx')].filter(e=>getComputedStyle(e.querySelector('.on')).visibility==='visible'&&getComputedStyle(e.querySelector('.off')).visibility==='visible').length;
                    return {lit:on,expired:off,withheld:w,blank:b,both}}""")

            pg.evaluate("""()=>{window.__lag=[];const seen=new Set();setInterval(()=>{const n=Date.now()/1000;document.querySelectorAll('.kqx').forEach(e=>{
                const k=e.getAttribute('data-k');if(!seen.has(k)){seen.add(k);window.__lag.push(n-parseFloat(k))}})},50)}""")

            def wait(pred, sec, label, hold=0.0):
                """等到條件成立，並連續維持 hold 秒。"""
                t, since = time.time(), None
                c = count()
                while time.time() - t < sec:
                    c = count()
                    since = (since or time.time()) if pred(c) else None
                    if since and time.time() - since >= hold:
                        break
                    pg.wait_for_timeout(250)
                res[label] = {"ok": bool(since) and time.time() - since >= hold, "after_s": round((since or time.time()) - t, 1), "held_s": hold, **c}
                print(label, res[label], flush=True)
                pg.screenshot(path=str(out / f"{len(res)}.png"))
                return c
            wait(lambda c: c["lit"] > 3, 100, "1 正常：提示亮起")
            mode.write_text("thin")
            wait(lambda c: c["lit"] == 0 and c["withheld"] > 3, 110, "2a 冷門：60 秒後撤提示", 15)
            wait(lambda c: c["blank"] > 3 and c["lit"] == 0, 120, "2b 冷門：120 秒後現價留空", 5)
            mode.write_text("ok")
            wait(lambda c: c["lit"] > 3, 60, "2c 恢復成交")
            mode.write_text("blocked")
            wait(lambda c: c["lit"] == 0 and c["withheld"] > 3, 90, "3 來源被擋：提示撤下", 25)
            mode.write_text("ok")
            wait(lambda c: c["lit"] > 3, 120, "4 來源恢復")
            pg.evaluate("()=>{Object.defineProperty(document,'visibilityState',{configurable:true,get:()=>'visible'});document.dispatchEvent(new Event('visibilitychange'))}")
            pg.wait_for_timeout(50)
            c = count()
            res["6 回前景：先撤下舊提示"] = {"ok": c["lit"] == 0 and c["expired"] > 0, **c}
            print(res["6 回前景：先撤下舊提示"], flush=True)
            wait(lambda c: c["lit"] > 3, 60, "6b 下一次更新後重新亮")
            lag = pg.evaluate("()=>window.__lag")
            res["畫面延遲（相對最快一次）"] = {"ok": max(lag) - min(lag) < 2.0, "max_s": round(max(lag) - min(lag), 2), "n": len(lag)}
            print(res["畫面延遲（相對最快一次）"], flush=True)
            pg.evaluate("()=>{if(window.__kqxStop)window.__kqxStop()}")                # 連看門狗也停掉，只剩 CSS 計時
            os.killpg(srv.pid, signal.SIGKILL)
            wait(lambda c: c["lit"] == 0, 40, "5 伺服器中斷且沒有腳本：提示自己到期", 10)
            br.close()
    finally:
        for q in (srv, mock):
            try:
                os.killpg(q.pid, signal.SIGKILL) if q is srv else q.kill()
            except ProcessLookupError:
                pass
        app.unlink(missing_ok=True)
    lg = logs / "quotes_2026-10-27.jsonl"
    r = subprocess.run([sys.executable, "-I", str(ROOT / "verification" / "independent_audit.py"), str(lg), "--out", str(out / "audit.json")], capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-500:])
    res["7 獨立稽核"] = json.loads((out / "audit.json").read_text(encoding="utf-8"))
    (out / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    ok = all(v.get("ok", v.get("verdict") == "通過") for v in res.values())
    print("E2E", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
