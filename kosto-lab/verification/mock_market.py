"""本機模擬 MIS／富果伺服器（只供整合測試）。時間跟著 faketime 走；mode 檔案可即時切換情境。"""
import json, sys, time, math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
from datetime import datetime, timezone, timedelta
TPE = timezone(timedelta(hours=8)); MODE = sys.argv[2]; VOL = {}
class H(BaseHTTPRequestHandler):
    def log_message(self,*a): pass
    def send(self, code, body, ct="application/json"):
        b = body.encode(); self.send_response(code); self.send_header("Content-Type", ct); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        u = urlparse(self.path); mode = open(MODE).read().strip()
        if "getStockInfo" not in u.path: return self.send(200, "<html></html>", "text/html")
        if mode == "blocked": return self.send(403, "<html>blocked</html>", "text/html")
        now = time.time(); snap = math.floor(now/5)*5 - 1.0
        if mode == "frozen": snap = float(open(MODE+".t").read())
        t = datetime.fromtimestamp(snap, TPE); out=[]
        for ch in parse_qs(u.query).get("ex_ch",[""])[0].split("|"):
            code = ch.split("_",1)[1].split(".")[0]; base = float(PX.get(code, 100.0))
            vol = 1000 + int((snap % 86400)/5)
            vol = VOL[code] if mode == "thin" and code in VOL else vol
            VOL[code] = vol
            out.append({"c":code,"n":"模擬"+code,"z":f"{base:.2f}","y":f"{base:.2f}","o":f"{base:.2f}","h":f"{base:.2f}","l":f"{base:.2f}","v":str(vol),"u":f"{base*1.09:.2f}","w":f"{base*.91:.2f}",
                        "b":f"{base-.1:.2f}_{base-.2:.2f}_","a":f"{base+.1:.2f}_{base+.2:.2f}_","g":"10_20_","f":"11_22_","t":t.strftime("%H:%M:%S"),"d":t.strftime("%Y%m%d"),"tlong":str(int(snap*1000))})
        self.send(200, json.dumps({"msgArray":out,"rtcode":"0000"}))
PX = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else {}
ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
