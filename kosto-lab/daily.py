"""Build daily rankings and settle frozen picks. Only use local artifacts you trust."""
import argparse
from pathlib import Path
from io import BytesIO
from kosto.daily_data import native_tw,native_us,csv_feed,fetch_watch,DEFAULT
from kosto.daybook import bundle,read,write,exclusive
from kosto.bundle import Bundle

def local_feeds(market,path=None):
    if market=="TW":
        b=Bundle.load(path or "artifacts/bundle.npz")
        feeds=[native_tw(b)]
        if b.meta.get("etf_tickers") and "ETF_CLOSE" in b.a:feeds.append(native_tw(b,True))
    else:
        from kosto.us.engine import loads
        # Only your own pipeline's local artifact. Never accept a pickle uploaded by a visitor.
        b=loads(Path(path or "artifacts/us_bundle.pkl.gz").read_bytes())
        feeds=[native_us(b)]
        if b["etfs"]:feeds.append(native_us(b,True))
    return feeds

def save(feeds,dest,mode="auto",bp=None):
    fn=Path(dest)
    with exclusive(fn):
        old=read(fn.read_bytes()) if fn.exists() else None
        if old:
            prev={x["scope"] for x in old["books"].values()}
            if not prev.issubset({f.scope for f in feeds}):raise ValueError("缺少舊市場，請勿覆蓋其他市場或資料源")
        data=bundle(feeds,old,mode=mode,bp=bp)
        if old:
            before={r["key"]:r["asof"] for r in old["books"].values()}
            if any(before.get(k,"")>z["asof"] for k,z in data["books"].items()):raise ValueError("資料日期倒退")
        if not any(b["asof"]==b["expected"] for b in data["books"].values()):
            raise ValueError("無符合最新完整交易日的資料，保留原檔")
        write(fn,data)
    for b in data["books"].values():
        print(b["scope"],b["group"],b["asof"],b["h"],"日",b["score_count"],"檔",
              "／".join(b["blocked"]) or "收盤完成",b["forward"]["review"],b["snapshot_id"])
    for note in data["issues"]:print("注意",note)
    return data

def main():
    a=argparse.ArgumentParser(description="KOSTO 日結、排名、前瞻結算")
    a.add_argument("market",choices=["TW","US"])
    a.add_argument("--from-watch",action="store_true",help="下載觀察池的公開日線，僅價量")
    a.add_argument("--years",type=int,default=5,choices=[5,10,18],help="自選池歷史年數，長期驗效建議另試完整歷史")
    a.add_argument("--file",help="單一市場 CSV")
    a.add_argument("--etf",action="store_true",help="CSV 為 ETF")
    a.add_argument("--events",help="3.47：逐欄可知時點事件表（ticker,field,value,available_at,period_end,revision）；只能搭配 --file")
    a.add_argument("--dest",help="獨立的 .json.gz 輸出與歷史帳本")
    a.add_argument("--price-only",action="store_true")
    a.add_argument("--bp",type=float,help="來回成本，基點")
    args=a.parse_args()
    if args.from_watch and args.file:a.error("資料來源不能同時使用")
    if args.events and not args.file:a.error("--events 只能搭配 --file")
    if args.from_watch:
        import os
        os.environ.setdefault("KOSTO_YAHOO","1")              # 使用者在指令列明確要求下載觀察池日線
        feeds=[]
        for scope in (args.market,args.market+"_ETF"):
            src,bad=fetch_watch(scope,DEFAULT[scope],args.years)
            feeds.append(csv_feed(BytesIO(src),scope,"Yahoo Finance · 自選日線 "+str(args.years)+" 年",failed=bad))
        prefix="watch"
    elif args.file:
        scope=args.market+("_ETF" if args.etf else "")
        feeds=[csv_feed(args.file,scope)]
        if args.events:
            import pandas as pd
            from kosto.pit import attach
            feeds=[attach(feeds[0],pd.read_csv(args.events,dtype=str,keep_default_na=False))]
        prefix="import"
    else:
        feeds=local_feeds(args.market)
        prefix="daily"
    key=scope if args.file else args.market
    dest=args.dest or f"artifacts/{prefix}-{key}.json.gz"
    save(feeds,dest,"price" if args.price_only else "auto",args.bp)

if __name__=="__main__":main()
