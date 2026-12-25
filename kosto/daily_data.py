"""Local daily feeds. No account positions or tokens are sent to price providers."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from dataclasses import dataclass,field
import hashlib, io, re
import numpy as np
import pandas as pd
from .sessions import clock, local, trading, hours, CLOSED

LABELS={"TW":"台股","US":"美股","TW_ETF":"台股 ETF","US_ETF":"美股 ETF"}
DEFAULT={
"TW":"2330 2317 2454 2308 2303 3711 2382 3231 2357 2881 2882 2891 2886 2412 3045 2002 1301 1303 1216 2603 2609 2615 6505 2344 2408 3034 2379 2395 3008 2207 2912 4904",
"US":"AAPL MSFT NVDA GOOGL META AMZN TSLA AVGO AMD TSM QCOM ORCL MU ASML JPM BAC GS V MA BRK-B JNJ UNH LLY KO PEP COST WMT XOM CVX CAT GE HD",
"TW_ETF":"0050 006208 00692 00850 00922 00923 006204 0056 00878 00919 00713 00929 00939 00940 00918 009803 009804 00881 00891 00892 00894 00927",
"US_ETF":"SPY VOO IVV VTI DIA RSP QQQ QQQM IVW IWF VUG SCHD IWD IVE DVY SOXX SMH XLK XLF XLE XLV XLY XLP XLI XLU XLB XLRE XLC IEF TLT AGG BND TIP"}
TW_NAMES=dict(zip(DEFAULT["TW"].split(),"台積電 鴻海 聯發科 台達電 聯電 日月光投控 廣達 緯創 華碩 富邦金 國泰金 中信金 兆豐金 中華電 台灣大 中鋼 台塑 南亞 統一 長榮 陽明 萬海 台塑化 華邦電 南亞科 聯詠 瑞昱 研華 大立光 和泰車 統一超 遠傳".split()))

def category(m,t):
    groups = ({"台股大型與廣泛市場":"0050 006208 00692 00850 00922 00923 006204 009803 009804",
               "台股收益策略":"0056 00878 00919 00713 00929 00939 00940 00918",
               "台股科技主題":"00881 00891 00892 00894 00927"} if m=="TW" else
              {"美國廣泛市場":"SPY VOO IVV VTI DIA RSP","成長風格":"QQQ QQQM IVW IWF VUG",
               "價值與收益":"SCHD IWD IVE DVY","產業輪動":"XLK XLF XLE XLV XLY XLP XLI XLU XLB XLRE XLC",
               "科技主題":"HACK CIBR BUG SMH SOXX","美國債券":"IEF TLT AGG BND TIP",
               "海外市場":"EEM EFA VWO VEU","黃金":"GLD IAU"})
    return next((g for g,x in groups.items() if t in x.split()),"待分類")

@dataclass
class Feed:
    scope:str
    raw:pd.DataFrame
    c:pd.DataFrame
    o:pd.DataFrame
    amount:pd.DataFrame
    info:dict
    origin:str
    extra:dict=field(default_factory=dict)
    demo:bool=False
    failed:list=field(default_factory=list)
    stamp:str=""
    data_hash:str=""        # 3.47 P0-03：原始檔 SHA-256（匯入的 CSV／資料包），只記錄、不進策略識別碼
    pit:str=""              # 附加因子可知時點的證明方式：""＝未逐欄證明；per-column-v1；native-lag1
    events_hash:str=""      # 逐欄時點事件表的 SHA-256
    @property
    def market(self): return self.scope.split("_")[0]
    @property
    def etf(self): return self.scope.endswith("ETF")
    @property
    def asof(self): return str(self.c.index[-1].date())
    def subset(self,group=None, now=None):
        cols=[t for t in self.c if not self.etf or group is None or self.info.get(t,{}).get("group")==group]
        day=clock(self.market,now)["asof"]
        idx=self.c.index
        if not self.demo:
            if day: idx=idx[idx<=pd.Timestamp(day)]
            else: idx=idx[idx<local(self.market,now).tz_localize(None).normalize()]
        if not len(idx) or not cols:
            raise ValueError("選取範圍沒有已收盤的資料")
        def take(v):return v.reindex(index=idx,columns=cols).replace([np.inf,-np.inf],np.nan)
        return Feed(self.scope,*(take(v) for v in (self.raw,self.c,self.o,self.amount)),
                    {t:self.info[t] for t in cols}, self.origin,{k:take(v) for k,v in self.extra.items()},
                    self.demo,self.failed,self.stamp,self.data_hash,self.pit,self.events_hash)

def native_tw(b,etf=False):
    from .ta import adjust_factor
    from .etfscore import frame
    m,a=b.meta,b.a
    flags=dict(demo=bool(m.get("synthetic")),stamp=str(m.get("built","")))
    if etf:
        c,tb=frame(b)
        if c.empty or tb.empty or "ETF_CLOSE" not in a:
            raise ValueError("請使用新版台股資料包重建 ETF 的原始價量，舊還原淨值無法當作成交價")
        cols=[t for t in c if t in tb.index and pd.notna(tb.at[t,"cat"])]
        def val(key):return pd.DataFrame(a.get(key,np.nan),index=c.index,columns=c.columns)[cols].astype(float)
        raw=val("ETF_CLOSE")
        info={t:dict(name=str(tb.loc[t].get("name") or t),group=tb.at[t,"cat"],sector="ETF",board="TWSE") for t in cols}
        return Feed("TW_ETF",raw,c[cols].where(raw>0),val("ETF_OPEN")*c[cols]/raw,val("ETF_AMOUNT"),info,
                    "證交所 ETF 日報與配息資料",**flags)
    idx=pd.DatetimeIndex(m["q_days"]); cols=m["tickers"]
    def wide(key):return pd.DataFrame(a.get(key,np.nan),index=idx,columns=cols).astype(float)
    raw=wide("Q_C").where(wide("Q_C")>0)
    factor=adjust_factor(raw,wide("Q_RF"))
    amount=wide("DAY_AMT") if "DAY_AMT" in a else wide("Q_V")*raw*1000
    info={t:dict(name=m["names"][i] or t,sector=m["sectors"][i],board=m["boards"][i],group="個股") for i,t in enumerate(cols)}
    # 3.47 P0-03：三大法人與本益比／淨值比都在收盤後才公布 → 延到下一次訊號（滯後一個交易日，新規則 native-lag1）
    ext={"flows":((wide("Q_FI")+wide("Q_TR")+wide("Q_DL"))*raw*1000).shift(1),
         "pe":wide("Q_PE").shift(1),"pb":wide("Q_PB").shift(1)}
    for k,src in {"sales":"f_rev_yoy3","accel":"f_rev_accel","margin":"f_margin_chg","earnings":"f_eps_rev"}.items():
        if "DAY_"+src in a: ext[k]=wide("DAY_"+src)
    if "DAY_OK" in a:
        amount=amount.where(wide("DAY_OK")==1)
    return Feed("TW",raw,raw*factor,wide("Q_O")*factor,amount,info,"TWSE／TPEx 日資料與申報資料包",ext,**flags,pit="native-lag1")

def native_us(b,etf=False):
    cols=[t for t in b["etfs" if etf else "tickers"] if t in b["RAW"]]
    def val(k):return b[k][cols].astype(float)
    d=b["info"].fillna("").to_dict("index")
    info={t:dict(name=d.get(t,{}).get("zh") or d.get(t,{}).get("name_en") or t,
                 group=category("US",t) if etf else "個股",sector=d.get(t,{}).get("sector","未知"),board="US") for t in cols}
    return Feed("US_ETF" if etf else "US",val("RAW"),val("C"),val("O"),val("V")*val("RAW"),info,
                "美股日資料包 · Yahoo Finance",demo=bool(b.get("synthetic")),failed=list(b.get("fail",[])),stamp=b.get("built",""))

def _bytes(source):
    if hasattr(source,"getvalue"):b=source.getvalue()
    elif hasattr(source,"read"):b=source.read()
    else:b=Path(source).read_bytes()
    return b.encode("utf-8") if isinstance(b,str) else bytes(b)

def csv_feed(source,scope,origin="匯入日線",demo=False,failed=None):
    """Mandatory raw open/close, adjusted close and traded notional. One market per file.
    3.47：記錄原始檔 SHA-256；附加因子可用逐欄 <欄位>_available_at（含時區）證明可知時點（收盤後公布就延到下一次訊號）。"""
    blob=_bytes(source)
    v=pd.read_csv(io.BytesIO(blob),dtype=str,keep_default_na=False)
    need={"date","ticker","open","close","adj","amount"}
    if not need<=set(v):raise ValueError("缺少 "+", ".join(sorted(need-set(v))))
    if "scope" in v and not v.scope.eq(scope).all():raise ValueError("檔案市場與目前選擇不一致")
    if not len(v) or len(v)>1500000:raise ValueError("檔案無資料或過大")
    v["ticker"]=v.ticker.str.strip().str.upper()
    if not v.ticker.str.fullmatch(r"[A-Z0-9][A-Z0-9.-]{0,14}").all():raise ValueError("代號不合規")
    v["date"]=pd.to_datetime(v.date,format="%Y-%m-%d",errors="raise")
    if v.date.isna().any() or v.duplicated(["date","ticker"]).any():raise ValueError("日期無效或同一標的日期重複")
    m=scope.split("_")[0]
    if not demo and any(d.year in CLOSED[m] and not trading(m,d) for d in v.date.unique()):
        raise ValueError("資料包含休市日，請核對交易所、日期和時區")
    v=v.sort_values(["date","ticker"])
    if "synthetic" in v and v.synthetic.astype(str).str.lower().isin(["1","true","yes"]).any():demo=True
    def wide(k):
        x=pd.to_numeric(v[k].replace("",np.nan),errors="raise")
        if np.isinf(x).any() or ((x<=0) & x.notna()).any() and k in ("open","close","adj"):
            raise ValueError(k+" 需為有限正價格")
        if k=="amount" and (x<0).any():raise ValueError("成交額不能為負")
        return v.assign(value=x).pivot(index="date",columns="ticker",values="value").astype(float)
    raw,c,o,amt=[wide(k) for k in ("close","adj","open","amount")]
    extra={}; cols=[k for k in ("flows","sales","accel","earnings","margin","pe","pb","quality","tracking","spread") if k in v]
    per=[k for k in cols if f"{k}_available_at" in v]
    pit=""
    if per:
        from .pit import from_wide,as_known,POLICY
        ev=from_wide(v.assign(date=v.date.dt.strftime("%Y-%m-%d")),cols,m)
        dates=pd.DatetimeIndex(sorted(v.date.unique()))
        known=as_known(ev,dates,m,sorted(v.ticker.unique())) if len(ev) else {}
        for k in cols:
            extra[k]=known[k] if k in known else pd.DataFrame(np.nan,index=dates,columns=sorted(v.ticker.unique()))
        pit=POLICY
    elif cols:
        if "known_at" not in v:raise ValueError("附加因子須有含時區的 known_at，最晚為該日收盤")
        known=v.known_at.astype(str)
        used=v[cols].ne("").any(axis=1)
        if not known[used].str.contains(r"(?:Z|[+-]\d\d:\d\d)$").all():raise ValueError("known_at 缺時區")
        stamps=pd.to_datetime(known[used],utc=True,format="mixed",errors="raise").dt.tz_convert(local(m).tz).dt.tz_localize(None)
        cut=v.date[used]+pd.to_timedelta(v.date[used].map(lambda x: hours(m,x)[1]),unit="m")
        if ((stamps>cut)|(stamps<cut-pd.Timedelta(days=120))).any():raise ValueError("因子含未公開或過期資料")
        for k in cols:
            if k=="flows" and (stamps[v.loc[used,k].ne("")].dt.normalize()!=v.loc[used & v[k].ne(""),"date"]).any():
                raise ValueError("籌碼流量的可知日期必須與資料列相同")
            extra[k]=wide(k)
    info={}
    for x in v.drop_duplicates("ticker",keep="last").to_dict("records"):
        t=x["ticker"]
        info[t]=dict(name=x.get("name") or TW_NAMES.get(t,t),sector=x.get("sector") or "未知",board=x.get("board") or m,
                     group=(x.get("group") or category(m,t)) if scope.endswith("ETF") else "個股")
    if v.date.max()>local(m).tz_localize(None).normalize() and not demo:raise ValueError("含未來日期，請檢查時區")
    if per:
        extra={k:x.reindex(index=raw.index,columns=raw.columns) for k,x in extra.items()}
    return Feed(scope,raw,c,o*c/raw,amt,info,origin,extra,demo,failed or [],str(local(m).isoformat(timespec="seconds")),
                hashlib.sha256(blob).hexdigest(),pit)

def fetch_watch(scope,text,years=5):
    """Explicit watchlist, delayed public data only. Failures are never silently removed."""
    from .us.data import parse_daily,HOSTS,UA
    import requests
    m=scope.split("_")[0]
    codes=list(dict.fromkeys(re.split(r"[\s,，]+",text.upper().strip())))
    pattern=r"[0-9]{4,6}[A-Z]?(?:\.TW|\.TWO)?" if m=="TW" else r"[A-Z][A-Z.-]{0,11}"
    if not 1<=len(codes)<=80 or not all(re.fullmatch(pattern,z) for z in codes):
        raise ValueError("限 1 至 80 檔，台股用數字或代號.TWO，美股用英文字母，空格分隔")
    if len({t.split(".")[0] for t in codes})<len(codes) and m=="TW":raise ValueError("股票代碼重複")
    if years not in (5,10,18):raise ValueError("自選池歷史年數限 5、10 或 18 年")
    from .netsafe import guard
    guard("yahoo")
    end=local(m)
    duration={"range":"5y"} if years==5 else {"period1":int((end-pd.DateOffset(years=years)).timestamp()),"period2":int(end.timestamp())}
    def get(t):
        sym=(t if "." in t else t+".TW") if m=="TW" else t.replace(".","-")
        for endpoint in HOSTS:
            try:
                r=requests.get(endpoint+sym,params={**duration,"interval":"1d","includeAdjustedClose":"true","events":"div,split"},timeout=7,headers=UA)
                r.raise_for_status()
                pay=r.json()
                obj=pay["chart"]["result"][0]
                meta=obj["meta"]
                if not (meta.get("currency")==("TWD" if m=="TW" else "USD") and meta.get("symbol","").upper()==sym):continue
                if meta.get("instrumentType")!=("ETF" if "ETF" in scope else "EQUITY"):continue
                adjvals=((obj["indicators"].get("adjclose") or [{}])[0] or {}).get("adjclose") or []
                if not adjvals or len(adjvals)!=len(obj["timestamp"]):continue
                if meta.get("dataGranularity","1d")!="1d":continue
                df=parse_daily(pay).dropna(subset=["close","adj","open","volume"])
                if df.empty: continue
                code=t.split(".")[0] if m=="TW" else t
                df=df.assign(ticker=code,name=TW_NAMES.get(code) or meta.get("shortName",code),
                    amount=df.close*df.volume,scope=scope,board=("TPEX" if sym.endswith(".TWO") else "TWSE") if m=="TW" else "US")
                return df.rename_axis("date").reset_index()
            except (requests.RequestException,ValueError,TypeError,KeyError,IndexError):continue
        return None
    with ThreadPoolExecutor(max_workers=5) as pool:
        x=list(pool.map(get,codes))
    bad=[t for t,f in zip(codes,x) if f is None]
    if len(bad)==len(codes):raise ValueError("未取得符合市場、幣別及類別的日線，請改用 CSV 或完整資料包")
    frame=pd.concat([f for f in x if f is not None],ignore_index=True)
    if m=="TW":
        mapping=dict(zip(DEFAULT["TW"].split(),("半導體 電子製造 半導體 電子零組件 半導體 半導體 電腦 電腦 電腦 金融 金融 金融 金融 電信 電信 鋼鐵 塑膠 塑膠 食品 航運 航運 航運 油電燃氣 半導體 半導體 半導體 半導體 電腦 光電 汽車 零售 電信").split()))
    else:
        from .us.engine import universe_table
        mapping=universe_table(fetch=False,log=None)["sector"].to_dict()
        mapping.update({"BRK-B":"金融","TSM":"資訊科技","ASML":"資訊科技"})
    frame["sector"]=frame.ticker.map(mapping).fillna("未知")
    out=frame[["scope","date","ticker","name","board","sector","open","close","adj","amount"]].to_csv(index=False,date_format="%Y-%m-%d").encode("utf-8-sig")
    return out,bad

def demonstration(scope):
    """Reproducible artificial series, always segregated from the journal."""
    m=scope.split("_")[0]
    rng=np.random.default_rng(345)
    idx=pd.bdate_range("2023-01-03","2026-12-15")
    idx=pd.DatetimeIndex([d for d in idx if trading(m,d,False)])
    n=24
    group=["成長型","收益型"] if scope.endswith("ETF") else ["個股"]
    syms=[scope.replace("_","")+f"{i+1:02d}" for i in range(n)]
    r=rng.normal(.0002,.014,(len(idx),n))+np.linspace(.0016,-.0016,n)
    raw=pd.DataFrame(np.exp(r.cumsum(axis=0))*70,columns=syms,index=idx)
    amount=raw*0+3e8
    names=["雲河","旭辰","青禾","長嶺","橙石","遠山","夏野","初光","光澤","木星","墨海","澄海"]
    info={t:dict(name=names[i%12]+("基金" if "ETF" in scope else "實業")+("甲" if i<12 else "乙"),
              sector=["科技","金融","工業","消費"][i%4],group=group[i//12%len(group)],board=m) for i,t in enumerate(syms)}
    def noise(k):return pd.DataFrame(rng.normal(0,k,raw.shape),columns=syms,index=idx)
    extra=({"flows":noise(2e7),"sales":noise(.25),"accel":noise(.10),"margin":noise(.04),"earnings":noise(.03),
            "pe":20+noise(3),"pb":3+noise(.35)} if "ETF" not in scope else
           {"quality":noise(.2),"tracking":noise(.02).abs(),"spread":noise(.002).abs()})
    # 合成資料的附加因子由程式當天產生，可知時點＝該列收盤（by construction）；永遠是示範，不能發布或進正式驗效。
    return Feed(scope,raw,raw,raw.shift(1)*(1+noise(.003)),amount,info,"離線合成情境",extra,True,pit="synthetic-by-construction")

