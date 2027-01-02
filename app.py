"""KOSTO 量化選股 — Streamlit 前端（v1.8：卡片式選股、持股追蹤（何時賣）、基本面短評、自動研究說明）。

每日研究（資料下載、選股模型、回測）在 GitHub Actions 完成；本 App 讀取研究結果與看盤資料包，提供：
今日選股、盤中監控、國際盤（美股／日韓連動）、個股診斷、資金配置、操作指南，以及給進階使用者的「研究室」。
"""
from __future__ import annotations

import contextlib
import copy
import io
import os
import pickle
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# v3.48：預設回到 KOSTO 原導覽與樣式；ChatGPT 3.45 的每日決策是「選股 → 每日決策」一頁（計分與手機版相同）。
# 只想要單獨的每日決策頁：環境變數 KOSTO_DESK_ONLY=1。
if os.environ.get("KOSTO_DESK_ONLY") == "1":
    from kosto.desk import main as daily_main
    daily_main()
    st.stop()

from kosto import APP_NAME, __version__
from kosto import chain as chainlib
from kosto import freshness
from kosto import netsafe as NS
from kosto import qrebound as QR
from kosto import sync as SY
from kosto import vstatus as VS
from kosto import deck as DK
from kosto import keys as KY
from kosto import facets as FA
from kosto import openers as OPN
from kosto import plates as PL
from kosto import pricetag as PT
from kosto import road as RO
from kosto import intraday as IDY
from kosto import gauges as GA
from kosto import leash as LS
from kosto import lens as LX
from kosto import today as TD
from kosto import proof_view as PV
from kosto import read as RD
from kosto import linkage
from kosto import overnight as OVN
from kosto import plan as planlib
from kosto import ta
from kosto import techcard as TC
from kosto import vprofile as VP
from kosto import bigsmall as BSM
from kosto import isignal as ISG
from kosto import screens as SC
from kosto import screenview as SV
from kosto import priceview as PB
from kosto import ui
from kosto.bundle import Bundle, build_bundle
from kosto.compare import Daily, head_to_head, parse_external
from kosto.config import HORIZON_KEYS, STAGE_ZH, dump_yaml, load_config
from kosto.metrics import perf
from kosto.quotes import INDEX_CH, Quotes, channel, market_phase, now_tw
from kosto.remote import RESEARCH_TAG, asset_mark, dispatch, fetch_asset, latest_runs, release_info
from kosto.report import build_zip
from kosto.research import Research, Variant
from kosto.setup_page import (detect_repo, local_progress, local_running, on_streamlit_cloud, read_status,
                              render_add_workflow, render_progress, start_local_build, tail_log, workflow_present)
from kosto.universe import RULE_ZH, RULES

KY.install()                                                            # v3.57.0 灰色說明超過兩行就收成一行（全站同一個規矩，kosto/keys.py）
st.set_page_config(page_title="KOSTO 量化選股", page_icon=str(Path(__file__).resolve().parent / "static" / "icon.png"), layout="wide", initial_sidebar_state="collapsed")
def _is_dark() -> bool:
    """設定檔有指定主題（.streamlit/config.toml 的 theme.base）→ 以設定檔為準（此時 st.context.theme 回報的是
    作業系統偏好、不是畫面實際主題）；沒有設定檔 → 跟隨使用者的系統／選單設定。"""
    try:
        base = st.get_option("theme.base")
        if base in ("light", "dark"):
            return base == "dark"
    except Exception:  # noqa: BLE001
        pass
    try:
        t = st.context.theme.type
        if t in ("light", "dark"):
            return t == "dark"
    except Exception:  # noqa: BLE001
        pass
    return False


DARK = _is_dark()


def _is_mobile() -> bool:
    """v2.2 手機版面：依瀏覽器 User-Agent 判斷（手機縮短圖表、減少預設指標；版面本身另由 CSS 依螢幕寬度調整）。"""
    try:
        ua = (st.context.headers or {}).get("User-Agent", "") or ""
    except Exception:  # noqa: BLE001
        return False
    return any(k in ua for k in ("iPhone", "Android", "Mobile", "iPod")) and "iPad" not in ua


IS_MOBILE = _is_mobile()
st.logo(str(Path(__file__).resolve().parent / "static" / ("wordmark_dark.svg" if DARK else "wordmark.svg")), size="small")      # v3.52.0 識別放進選單列，省下一整排刊頭
st.markdown(ui.css(DARK), unsafe_allow_html=True)
from kosto.paper import PAPER_CSS as _PAPER_CSS  # noqa: E402
st.markdown(f"<style>{_PAPER_CSS}</style>", unsafe_allow_html=True)    # v3.33 開盤報（編輯式版面）

HZ = {"short": "短線", "mid": "中線", "long": "長線"}
HZ_SUB = {"short": "每週調整・持有約 1–4 週", "mid": "每週換 1/4 資金・持有約 1–2 個月", "long": "每 4 週換 1/3 資金・持有約 3 個月"}
HZ_STYLE = {"short": "強勢動能＋營收成長（每週檢查）", "mid": "強勢動能＋營收成長", "long": "產業領先股＋長期趨勢"}
MODES = {"精簡因子(v1.2 中長線預設)": "sparse", "KOSTO 最佳化(λ下限)": "opt", "純數據(無科斯托蘭尼)": "data", "只用科斯托蘭尼因子": "kpure", "先驗權重(不最佳化)": "prior"}
EXPO = {"none": "不調整(全持股)", "soft": "溫和(A3 60%、B1 50%、B2 40%)", "strict": "嚴格(A3 30%、B1/B2 0%)"}
BOARD_ZH = {"TWSE": "上市", "TPEX": "上櫃"}


def secret(key, default=""):
    try:
        return str(st.secrets.get(key, os.getenv(key, default))).strip()
    except Exception:  # noqa: BLE001
        return os.getenv(key, default).strip()


for _k in ("KOSTO_YAHOO", "KOSTO_MONITOR", "KOSTO_FUGLE_RPM"):            # v3.49.6 Secrets 與環境變數同一套（來源開關、監測、額度）
    if secret(_k):
        os.environ[_k] = secret(_k)
TOKEN = secret("GITHUB_TOKEN") or None
REPO, REPO_HOW = detect_repo(secret("GITHUB_REPO"), st.query_params.get("repo", ""))
CLOUD = on_streamlit_cloud()


@st.cache_data(ttl=300, show_spinner=False)
def cached_status(repo, token):
    return read_status(repo, token)


@st.cache_data(ttl=120, show_spinner=False)
def cached_workflow_present(repo, token):
    return workflow_present(repo, token)


@st.cache_resource(show_spinner=False)
def _stamp_box() -> dict:
    return {}


@st.cache_data(ttl=120, show_spinner=False)
def research_stamp(repo, token):
    """現在 GitHub 上是哪一份研究結果。v3.56.0：資料包和結果檔兩個一起看（先傳完一個就讀，會拿到新資料配舊名單）；
    查不到就沿用上一次的，不換成別種寫法，免得同一份資料重複下載。"""
    box = _stamp_box()
    m = [asset_mark(repo, RESEARCH_TAG, n, token) for n in ("bundle.npz", "results.pkl")]
    if all(m):
        box[repo] = "|".join(m)
    elif not box.get(repo):
        box[repo] = (read_status(repo, token).get("research") or {}).get("built", "")
    return box[repo]


# ------------------------------------------------------------------ loaders
@st.cache_resource(show_spinner="下載每日研究資料（約 50~90 MB，第一次較久）…", max_entries=1)
def load_github(repo, token, stamp):
    B = Bundle.load(io.BytesIO(fetch_asset(repo, RESEARCH_TAG, "bundle.npz", token)))
    try:
        res = pickle.loads(fetch_asset(repo, RESEARCH_TAG, "results.pkl", token))
    except Exception as e:  # noqa: BLE001
        res = {"res": None, "error": f"{type(e).__name__}: {str(e)[:80]}"}
    return B, res


@st.cache_resource(show_spinner="讀取本機資料…", max_entries=1)
def load_local(stamp):
    B = Bundle.load("artifacts/bundle.npz")
    res = None
    if Path("artifacts/results.pkl").is_file():
        try:
            with open("artifacts/results.pkl", "rb") as f:
                res = pickle.load(f)
        except Exception as e:  # noqa: BLE001                             v3.49.9 結果檔寫到一半斷電、下載不完整：以前整個 App 紅字
            res = {"res": None, "error": f"{type(e).__name__}: {str(e)[:80]}"}
    return B, res


@st.cache_resource(show_spinner="產生合成示範資料（約 20 秒）…", max_entries=1, ttl=2 * 3600)   # v3.40：示範資料 2 小時沒人用就釋放
def load_demo(n=320):
    from kosto.panel import build_panel
    from kosto.sources.synthetic import write_demo
    from kosto.store import Store
    d = Path(tempfile.mkdtemp(prefix="kosto_demo_"))
    stt = Store(d)
    write_demo(stt, n, 11, world=True)                                 # v3.31 示範也有合成美股（台美連動頁有東西可看）
    cfg = load_config(overrides={"data": {"dir": str(d)}})
    B = build_bundle(build_panel(stt), cfg, log=lambda *a: None)
    return B, None


def effective_config(res) -> dict:
    """設定檔＋每日研究自動晉級後的冠軍設定（與 GitHub 當天選股用的完全相同）。"""
    from kosto import tournament
    return tournament.apply(load_config(), ((res or {}).get("auto") or {}).get("champions"))


@st.cache_resource(max_entries=1)                                       # v3.40：只留目前這一份資料的研究物件（舊的連同舊資料一起釋放）
def research_obj(bundle_id: str, _B: Bundle, _cfg: dict):
    r = Research(_B, _cfg)
    r.max_views = 3                                                      # 母池快取最多 3 個（每個約 50 MB）；App 只用到 2～3 個
    return r


def setup_page():
    """Shown until real research results exist: progress of the first build + what to do."""
    st.title("KOSTO 量化選股｜系統建置中")
    if not CLOUD:
        st.subheader("本機模式（資料下載到這台電腦）")
        prog = local_progress()
        running = local_running()
        prog["stage"] = "downloading" if running else ""
        render_progress(st, prog, "", True)
        if running:
            st.info("背景下載中。可以關掉這個網頁，但**電腦請保持開機、不要睡眠**。完成後會自動做研究。")
            st.code(tail_log() or "（啟動中…）", language="text")
            if st.button("重新整理進度", width="stretch"):
                st.rerun()
        else:
            st.write("第一次需要從 2017 年下載全市場資料，約 6~8 小時（可以分好幾次，中斷後再按一次會接著下載）。")
            if st.button("▶ 開始／繼續建立資料", type="primary", width="stretch"):
                start_local_build()
                time.sleep(2)
                st.rerun()
    elif REPO:
        st.subheader("GitHub 正在自動建立資料庫")
        st.caption(f"Repo：{REPO}（{REPO_HOW}）")
        status = cached_status(REPO, TOKEN)
        if not status or status.get("stage") == "not_started":
            if cached_workflow_present(REPO, TOKEN) is False:
                render_add_workflow(st, REPO)
            else:
                st.info("尚未收到第一次執行的結果。上傳程式後約 1~10 分鐘會自動開始。")
                st.markdown(f"""若超過 15 分鐘仍沒有進度：打開 [Actions 頁面](https://github.com/{REPO}/actions)，
若出現綠色按鈕「I understand my workflows, go ahead and enable them」請按下；
然後點左側「Kosto Lab 全自動流程」→ 右側「Run workflow」→ 綠色「Run workflow」。""")
        else:
            render_progress(st, status, REPO, False)
            st.info("這段期間不需要做任何事，GitHub 會自己一輪接一輪下載，完成後自動產生研究與報告。")
        if st.button("重新整理進度", width="stretch"):
            st.cache_data.clear()
            st.rerun()
    else:
        st.warning("找不到您的 GitHub repo 名稱。")
        val = st.text_input("請輸入 GitHub 帳號/repo（例如 my-account/kosto-lab）")
        if val and st.button("確定"):
            st.query_params["repo"] = val.strip()
            st.rerun()
        st.caption("輸入後請把瀏覽器網址加入書籤（網址會記住 repo）。")
    st.divider()
    if st.button("先用示範資料體驗操作（合成資料）", width="stretch"):
        st.session_state["demo"] = True
        st.rerun()
    st.stop()


def data_day(b=None) -> pd.Timestamp:
    """v3.49.2：研究資料包的最後交易日（資料日）。換股（訊號）日每 5 個交易日一次，最多比資料日早 4 天，
    3.49.1 以前用換股日判斷「每日研究停了」，資料其實是新的也會亮紅燈並自動補跑 GitHub。"""
    b = b if b is not None else B
    try:
        return pd.Timestamp(b.days[-1])
    except Exception:  # noqa: BLE001
        return pd.Timestamp(b.sig_dates[-1])


def get_source():
    demo = st.session_state.get("demo", False)
    B = res = None
    src = ""
    if not demo:
        if REPO:
            try:
                stamp = research_stamp(REPO, TOKEN)
                if stamp:
                    B, res = load_github(REPO, TOKEN, stamp)
                    src = "GitHub 每日研究"
            except Exception as e:  # noqa: BLE001
                st.sidebar.caption(f"雲端結果讀取失敗：{e}")
        if B is None and Path("artifacts/bundle.npz").is_file():
            try:
                B, res = load_local(Path("artifacts/bundle.npz").stat().st_mtime)
                src = "本機研究"
            except Exception as e:  # noqa: BLE001
                st.error(f"本機的研究資料檔讀不出來（{type(e).__name__}），可能是上次更新中斷。請重新執行一次更新；你的帳本和設定不受影響。")
        if B is None:
            setup_page()
    if B is None:
        B, res = load_demo()
        src = "示範（合成資料）"
    bad = (res or {}).get("error") if isinstance(res, dict) else None
    if bad:
        st.warning(f"每日研究的結果檔讀不出來（{bad}）。現在的名單是用資料包臨時算的，沒有歷史驗證、前瞻紀錄與停用線，先不要拿來下單；下一次每日研究會自動補上。")
    st.sidebar.markdown(f"**KOSTO 量化選股** v{__version__}")
    st.sidebar.write(f"資料來源：{src}")
    st.sidebar.write(f"資料至 **{data_day(B).date()}**｜{len(B.tickers)} 檔")
    st.sidebar.caption(f"研究更新：{B.meta.get('built')}")
    if demo:
        if st.sidebar.button("回到正式資料"):
            st.session_state["demo"] = False
            st.rerun()
    elif B.meta.get("synthetic"):
        st.sidebar.warning("目前為合成資料，數字不代表真實台股")
    if not CLOUD and src == "本機研究":
        if local_running():
            st.sidebar.info("背景更新中…")
        elif st.sidebar.button("更新到最新交易日（背景）"):
            start_local_build()
            st.rerun()
    if st.sidebar.button("重新載入最新研究", width="stretch"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()
    return B, (res or {}).get("res") if isinstance(res, dict) and "res" in res else res


B, RES = get_source()
BID = B.meta.get("built", "") + str(len(B.tickers))
try:                                                                     # v3.40 記憶體看門狗（kosto/memwatch.py）
    from kosto import memwatch as MW
    if MW.bundle_changed(BID, "demo" if B.meta.get("synthetic") else "real"):
        MW.clean(st.cache_data.clear)                                    # 研究資料換新 → 舊資料算出來的結果都用不到了
    elif MW.should_clean(MW.rss_mb(), MW.limit_mb()):
        MW.clean(st.cache_data.clear)                                    # 記憶體偏高 → 清掉可以重算的快取（已下載的資料保留）
except Exception:  # noqa: BLE001
    pass
CFG0 = effective_config(RES)
R = research_obj(BID, B, CFG0)
if R.B is not B:                                                         # 同一個資料版本但重新下載了一份 → 研究物件跟著換（舊的才能釋放）
    research_obj.clear()
    R = research_obj(BID, B, CFG0)


def _retire(objs):
    """v3.40 退休舊資料：清空舊 Bundle、舊研究物件的矩陣、舊研究結果——還開著舊頁面的分頁不會再把它們留在記憶體裡。"""
    b, res, r = objs
    if b is not None:
        b.meta["_stale"] = True
        b.a.clear()
    if r is not None:
        for k in ("_views", "_ics", "_sched"):
            getattr(r, k, {}).clear()
    if isinstance(res, dict):
        res.clear()


try:
    if MW.adopt("demo" if B.meta.get("synthetic") else "real", (B, RES, R)):
        import threading
        _t = threading.Timer(MW.RETIRE_DELAY + 5, MW.retire_due, args=(_retire,))   # 沒有人在用 App 時也會按時退休舊資料
        _t.daemon = True
        _t.start()
    MW.retire_due(_retire)
except Exception:  # noqa: BLE001
    pass


def stale_guard():
    """自動更新的區塊（fragment）用的還是舊資料（資料已經換新、舊的已退休）→ 整頁重新整理。"""
    if B.meta.get("_stale"):
        st.rerun()
TIDX = {t: j for j, t in enumerate(B.tickers)}
NAMES, BOARDS = B.meta["names"], B.meta.get("boards", [""] * len(B.tickers))
SECTORS = [chainlib.industry(t, s) for t, s in zip(B.tickers, B.meta["sectors"])]      # v3.57.0 資料來源寫「電子工業」的，改寫半導體、電腦週邊、印刷電路板…，看集中度才有意義
HAS_Q = "Q_C" in B.a and "q_days" in B.meta
FIDX = {f: k for k, f in enumerate(B.factors)}


# ================================================================== shared helpers
@st.cache_data(show_spinner=False, max_entries=64)
def cached_latest(bid, h, rule, size, vkey):
    R.cfg = CFG0
    return R.latest(h, rule, size, Variant(*vkey))


@st.cache_data(show_spinner=False, max_entries=64)
def cached_factor_table(bid, h, rule, size, vkey):
    R.cfg = CFG0
    lt = cached_latest(bid, h, rule, size, vkey)
    return R.factor_table(h, rule, size, lt["weights"])


def vkey(v):
    """v3.49.2：快取鍵＝Variant 的全部欄位。3.49.1 以前只放前 5 個欄位（名稱、模式、λ、水位、閘門），
    cached_latest 用 Variant(*vkey) 重建時把 k、tmin、趨勢錨、成長假說、V24 假說、標籤期間都還原成預設值——
    因子頁與驗證報告「因子健康」顯示的權重是另一個模型（只有精簡因子＋15% 疊加），不是正式模型。"""
    import dataclasses as _dc
    return tuple(getattr(v, f.name) for f in _dc.fields(v))


def default_choice(h):
    if RES and h in RES.get("horizons", {}):
        hb = RES["horizons"][h]
        c = hb["chosen"]
        return hb["chosen_pool"]["rule"], hb["chosen_pool"]["size"], Variant(
            c["variant"], c["mode"], c["lam"], c["exposure"], c["gates"], k=int(c.get("k", 5)), tmin=float(c.get("tmin", 1.0)),
            kK=int(c.get("kK", 0)), lamK=float(c.get("lamK", 0.0)), weighting=c.get("weighting"),
            anchor=float(c.get("anchor", 0.0)), growth_blend=float(c.get("growth_blend", 0.0)),
            hyp_blend=float(c.get("hyp_blend", 0.0)), hypothesis=c.get("hypothesis"), label_h=c.get("label_h"))
    return "KOSTO", 300, Variant("KOSTO λ=0.40 水位=soft", "opt", 0.40, "soft", True)


@st.cache_data(show_spinner=False, max_entries=2)
def chain_all(bid):
    return {t: chainlib.label(t, s) for t, s in zip(B.tickers, B.meta["sectors"])}


CH = chain_all(BID)


def hblock(h):
    return RES["horizons"].get(h) if RES and "horizons" in RES else None


def latest(h):
    hb = hblock(h)
    if hb:
        return hb["latest"]
    rule, size, v = default_choice(h)
    with st.spinner("計算今日名單…"):
        return cached_latest(BID, h, rule, size, vkey(v))


def prev_picks(h) -> list[str]:
    hb = hblock(h)
    if not hb or "tranches" not in hb:
        return []
    nt = max(1, CFG0["horizons"][h]["days"] // CFG0["research"]["signal_step"])
    tr = hb["tranches"]
    row = tr[tr["i"] == len(B.sig_dates) - 1 - nt]
    return list(row.iloc[0]["picks"]) if len(row) else []


@st.cache_data(show_spinner="計算全市場排名…", max_entries=8)
def ranks(bid, h) -> pd.DataFrame:
    rule, size, v = default_choice(h)
    R.cfg = CFG0
    return R.rank_table(h, rule, size, v).set_index("ticker")


@st.cache_data(show_spinner=False, max_entries=240)
def raw_frame(bid, j):
    return ta.stock_frame(B, j)


@st.cache_data(show_spinner=False, max_entries=240)
def ind_frame(bid, j, period="D", adj: bool = False):
    """adj＝True（v3.43）：還原權息後再算指標（K 線預設、技術面卡、型態）；交易計畫仍用原始價格。"""
    raw = raw_frame(bid, j)
    return ta.indicators(ta.resample(ta.adjust(raw) if adj else raw, period))


@st.cache_data(show_spinner=False, max_entries=240)
def chips(bid, j):
    return planlib.chip_summary(raw_frame(bid, j))


def plan_of(j, h):
    return planlib.trade_plan(ind_frame(BID, j, "D"), h) if HAS_Q else None


def exec_day() -> str:
    """名單的執行日：研究資料日之後的交易日＝今天（例：11/06 名單、11/09 盤中看 → 今天開盤）；否則下一個交易日。v3.50.0 國定假日不算。"""
    from kosto import sessions as SS
    now = pd.Timestamp.now(tz="Asia/Taipei").tz_localize(None)
    if now.normalize() > RDAY.normalize() and SS.is_open(now):
        return f"今天 {now:%m/%d}"
    return f"下個交易日 {SS.next_open(max(now.normalize(), RDAY.normalize())):%m/%d}"


def plan_today(j, h, bq=None):
    """v2.3.2 交易計畫以「前一個交易日收盤」為基準：研究資料就是前一個交易日時原樣使用；
    今天有新報價、且證交所參考價與計畫收盤不同（除權息、或研究資料落後）→ 依參考價等比例換算（plan.rebase）。"""
    pl = plan_of(j, h)
    if pl is not None and bq and bq.get("live") and ui.ok(bq.get("prev")):
        pl = planlib.rebase(pl, bq["prev"])
    return pl


def last_close(j):
    """研究資料最後一天的收盤與漲跌幅。v2.3.2：有參考價（Q_RF）時用「收盤÷參考價」，除權息日不會顯示成假跌幅。"""
    df = raw_frame(BID, j)
    if len(df) >= 1 and "ref" in df and ui.ok(df["ref"].iloc[-1]) and df["ref"].iloc[-1] > 0:
        return float(df["close"].iloc[-1]), float(df["close"].iloc[-1] / df["ref"].iloc[-1] - 1)
    if len(df) >= 2:
        return float(df["close"].iloc[-1]), float(df["close"].iloc[-1] / df["close"].iloc[-2] - 1)
    if len(df) == 1:
        return float(df["close"].iloc[-1]), np.nan
    return float(B.a["CLOSE"][-1, j]), np.nan


def chain_html(t, themes=True) -> str:
    c = CH.get(t, {})
    out = ui.tag(c.get("group", ""), "gold") if c.get("group") else ""
    if c.get("segment"):
        out += f"<span class='sub'>{ui.esc(c['segment'])}</span>"
    if themes and c.get("themes"):
        out += " " + "".join(ui.tag(x, "g") for x in c["themes"][:3])
    return out


def stock_cell(t) -> str:
    j = TIDX[t]
    return f"<span class='cd'>{t}</span><span class='nm'>{ui.esc(NAMES[j])}</span>" \
           f"<span class='sub'> {BOARD_ZH.get(BOARDS[j], '')}</span>"


def clean_reason(s: str) -> str:
    """'相對0050強度(120日)(+0.097)' → '相對0050強度'。"""
    import re
    return re.sub(r"[（(][^）)]*[）)]", "", s).strip()


@st.cache_resource
def qclient():
    return Quotes()


FUGLE_KEY = secret("FUGLE_API_KEY") or None


@st.cache_resource
def quote_hub():
    """v3.29 全 App 共用的證交所即時報價（kosto/quotehub.py）：頁面只登記代號＋讀快取；背景執行緒守證交所限流
    （每 6 秒最多 2 個請求、每次 80 檔），被擋時退避並沿用快取——不再整片退回 20 分鐘前的 Yahoo 分時。"""
    from kosto import rawlog
    from kosto.feeds import make_feeds
    from kosto.quotehub import QuoteHub
    log = rawlog.RawLog() if rawlog.enabled() else None                  # v3.49.6 原始封包與畫面紀錄（KOSTO_MONITOR=1 才開，只存本機）
    qclient().raw = log.raw if log else None
    alts = make_feeds(FUGLE_KEY, secret("KOSTO_FEEDS") or None)
    for a in alts:
        a.raw = log.raw if log else None
    hub = QuoteHub(qclient().get_batch, live_fn=lambda: market_phase() in ("盤中", "盤前試撮"), alts=alts, rawlog=log)
    hub.start()
    return hub


def no_yahoo(text: str) -> str:
    """v3.49.6 沒有 Yahoo 資料時的說明：來源沒開啟就直說，不要叫人稍後重新整理。"""
    return text if NS.source_ok("yahoo") else "這裡的資料來自 Yahoo，目前沒有開啟（系統狀態 → 資料來源授權）。"


def my_holdings() -> list[str]:
    """使用者自己填的持股代號（網址參數與這次瀏覽填的張數；只在這個瀏覽器工作階段，不寫檔）。"""
    out = list(holdings_param()) if "holdings_param" in globals() else []
    out += [k[8:] for k, v in st.session_state.items() if isinstance(k, str) and k.startswith("kq_lots_") and v]
    return list(dict.fromkeys(t for t in out if t in TIDX))


def seal_quote_plan(hub) -> None:
    """v3.49.6 把「持股＋三個期間最新名單」（最多 16 檔）交給背景執行緒；交易日 08:00–09:00 自動封存成當日預定清單，之後不能改。"""
    if hub.rawlog is None:
        return
    ts = list(dict.fromkeys(my_holdings() + [p["ticker"] for h in ("mid", "short", "long") for p in latest(h)["picks"]]))
    hub.propose([channel(t, BOARDS[TIDX[t]]) for t in ts if t in TIDX])


def quote_gate(bq) -> dict:
    return IDY.gate(bq, market_phase())


def log_lit(t, bq, where: str, ttl: float) -> None:
    """提示亮起就留一筆（開監測時），供 verification/independent_audit.py 事後重算。"""
    hub = quote_hub()
    if hub.rawlog is not None:
        hub.rawlog.write("screen", ticker=str(t), where=where, state="review", ttl=round(ttl, 3), px=bq.get("px"), trade_ts=bq.get("trade_ts"),
                         vendor_ts=bq.get("vendor_ts"), recv_age=bq.get("recv_age"), feed=bq.get("feed"))


def prompt(t, inner: str, bq, where: str = "") -> str:
    """即時買進提示：合格才亮、到期自己熄滅、亮過就留紀錄。"""
    g = quote_gate(bq)
    if g["mode"] == "plan":
        return inner
    if g["mode"] == "hold":
        return f"<span class='kq-muted'>暫停判斷：{ui.esc(g['why'])}</span>"
    log_lit(t, bq, where, g["ttl"])
    return ui.expiring(inner, g["ttl"], "提示已到期，等下一筆報價")


def live_price(bq, etf: bool = False) -> str:
    """盤中現價：成交滿 120 秒就在瀏覽器端自己撤下，不必等重新整理。"""
    x = ui.price(bq["px"], etf) if etf else ui.price(bq["px"])
    if market_phase() != "盤中" or not ui.ok(bq.get("px")) or bq.get("px_ttl") is None or bq.get("verdict") in ("closed", None):
        return x
    return ui.expiring(x, IDY.left(bq["px_ttl"], bq), "現價暫停")


def live_quotes(chs: tuple, focus: int = 0):
    """(報價表, 說明)。v3.29：讀 QuoteHub 快取（age＝幾秒前更新）；第一次要到的代號同步補一次（仍守限流）。
    v3.49.4：證交所停住時由 QuoteHub 的備援來源（富果、Yahoo 奇摩、Yahoo 分時）補，每檔取有效年齡最新的一筆、標明來源。"""
    hub = quote_hub()
    seal_quote_plan(hub)
    if focus and len(chs) <= 40:
        hub.request(list(chs), focus=focus)
    if len(chs) <= 160:
        hub.fill(list(chs), wait=2.5)
    else:                                       # v3.30 大量代號（產業鏈 500 檔、熱力圖 300 檔）：最多等 1 秒，其餘由背景補，畫面先出來
        hub.fill(list(chs), wait=1.0)
    df = hub.get(list(chs))
    h = hub.health()
    err = ""
    if h["blocked_for"] > 0:
        err = (f"證交所暫時擋住即時報價（{h['blocked_for']:.0f} 秒後重試），先用"
               + (f" {h['ok_age']:.0f} 秒前" if h.get("ok_age") is not None else "最近") + "的報價")
    if len(df) and "feed" in df and market_phase() in ("盤中", "盤前試撮"):   # v3.49.4 哪些代號改用備援來源、有多新
        from kosto.feeds import FEED_ZH
        alt = df[df["feed"] != "twse"]
        if len(alt):
            parts = [f"{len(g)} 檔用{FEED_ZH.get(f, f)}（約 {g['age'].median():.0f} 秒前）" for f, g in alt.groupby("feed")]
            err = (err + "；" if err else "證交所沒有新報價；") + "、".join(parts)
        n_br = int((df["tier"] == "browse").sum()) if "tier" in df else 0
        if n_br:
            err += f"；{n_br} 檔超出備援容量（保證 16 檔），只顯示、不給提示"
        old = df[(df["age"] > 600)]
        if len(old):
            err += f"；{len(old)} 檔報價已超過 10 分鐘（{old['age'].max() / 60:.0f} 分前），請以券商報價為準"
    return df, err


def quotes_for(tickers) -> tuple[pd.DataFrame, str]:
    """備援容量有限時的優先序（quotehub.request）：1 持股、2 單看一檔的個股頁、3 名單（16 檔以內）；大量代號不佔保證名額。"""
    tickers = list(tickers)
    focus = 2 if len(tickers) == 1 else 3 if len(tickers) <= 16 else 0
    held = set(my_holdings())
    own = tuple(channel(t, BOARDS[TIDX[t]]) for t in tickers if t in TIDX and t in held)
    if own and len(tickers) <= 160:
        quote_hub().request(own, focus=1)
    chs = tuple(channel(t, BOARDS[TIDX[t]]) for t in tickers if t in TIDX)
    df, err = live_quotes(chs, focus)
    return (df.set_index("ticker") if len(df) else pd.DataFrame()), err


def is_live_time():
    return market_phase() in ("盤中", "盤前試撮")


RDAY = pd.Timestamp(B.meta["q_days"][-1]) if HAS_Q else data_day(B)     # 研究資料（收盤價）的日期；v3.49.3：沒有行情檔時用資料日（不是換股日）


def now_quote(t, d=None, q=None) -> dict:
    """v2.3.1 所有頁面共用的現價：證交所即時 → 今天的分時 → 研究資料收盤（標日期）。見 intraday.best_quote。"""
    j = TIDX[t]
    close, ch = last_close(j)
    df = raw_frame(BID, j)
    rd = df.index[-1] if len(df) else RDAY                     # 這檔最後有收盤的日期（暫停交易的股票可能比研究資料日舊）
    row = q.loc[t].to_dict() if q is not None and len(q) and t in q.index else None
    bq = IDY.best_quote(row, d, close, ch, rd, etf=False)
    if bq["live"] and market_phase() == "盤前試撮":            # 8:30–9:00 是試撮，不是成交
        bq["label"] = "盤前試撮"
    if bq["live"] and research_stale():                       # v3.49.5（RC12 p.1）：研究資料過期 → 停止新增操作提示
        bq["live"] = False
        bq.setdefault("verdict_why", []).append("研究資料過期，名單可能不是最新")
    return bq


def front_gate() -> dict:
    """v3.49.7 首頁與選股頁共用的使用狀態：可研究／僅觀察／資料不足＋最主要的一個原因。"""
    from kosto import frontpage as FP
    ph = market_phase()
    qok, qwhy, av, lastt = None, "", None, None
    if ph == "盤中":
        h = quote_hub().health()
        age = h.get("best_age", h.get("ok_age"))
        qok, qwhy = (age is not None and age <= 20), ("即時報價還沒連上" if age is None else f"最新報價是 {age:.0f} 秒前")
        av = h.get("fresh_share")
        lastt = f"{pd.Timestamp(h['last_trade_ts'], unit='s', tz='UTC').tz_convert('Asia/Taipei'):%H:%M:%S}" if h.get("last_trade_ts") else None
    ds = (RES or {}).get("data_status") or {}
    try:
        exp = freshness.final_day(now_tpe().tz_localize(None))
    except Exception:  # noqa: BLE001
        exp = None
    s_ = FP.status(data_day(B), exp, ph, None if not ds else bool(ds.get("final", ds.get("complete", True))) or not ds.get("late"), str(ds.get("text", ""))[:60], qok, qwhy)
    if s_["mode"] == "review" and model_cap() <= 0:                       # v3.50.0 「可以複核」＝資料是新的「而且」模型過了檢查點；上限 0% 時報價再新也只供觀察
        s_ = {**s_, "mode": "observe", "zh": "只觀察", "why": "資料與報價都合格；模型還沒過檢查點或還沒有核准，因模型新增的部位上限是 0%"}
    if s_["mode"] != "stop" and data_wait():                              # v3.56.0 今天已收盤、資料整理中：昨天的定版照常看得到，但用昨天收盤算的價位一律收起來
        s_ = {**s_, "mode": "wait", "zh": "只觀察", "why": f"{now_tpe():%m/%d} 的資料整理中，23:00 後定版；下面是 {data_day(B):%m/%d} 的定版"}
    return {**FP.gate(s_, ((RES or {}).get("r349") or {}).get("watch"), lastt, av), "phase": ph}


def data_wait() -> bool:
    """v3.56.0 今天已經收盤、研究資料還在整理（手上是前一個交易日的定版）。過了隔天 00:30 還沒有，才算落後。"""
    try:
        return freshness.stage(now_tpe(), data_day(B)) == "wait"
    except Exception:  # noqa: BLE001
        return False


COVER_HEAD = {"wait": "只供觀察", "stop": "今日排名暫停", "observe": "只供觀察", "review": "可以複核"}      # v3.50.0 只陳述狀態，不下指令（兩份審查都要求）


def paused() -> bool:
    """v3.50.0 今日排名是不是暫停（資料過期、契約沒過）。暫停時全站不給價位、不寫買賣動作，只能回顧當時的名單（RC16 T12）。"""
    try:
        return front_gate()["mode"] in ("stop", "wait")
    except Exception:  # noqa: BLE001                                     v3.56.0 判斷不出來就當作暫停（以前當作沒事，價位會照舊顯示）
        return True


def pause_word() -> str:
    """收起價位時的說明：是真的落後，還是今天的還在整理。"""
    return f"{now_tpe():%m/%d} 的資料整理中（23:00 後定版），這是 {data_day(B):%m/%d} 的定版。" if data_wait() else "資料過期，今日排名暫停。"


def data_state() -> tuple:
    """（研究資料過期了嗎, 這份資料定版了嗎）；不知道＝None，不猜。"""
    try:
        stale = data_day(B).date() < pd.Timestamp(freshness.final_day(now_tpe().tz_localize(None))).date()
    except Exception:  # noqa: BLE001
        stale = None
    ds = (RES or {}).get("data_status") or {}
    return stale, (bool(ds.get("final", ds.get("complete"))) if ds else None)


@st.cache_data(ttl=60, show_spinner=False)
def signoffs() -> list:
    """config/signoff.yaml 的人工核准（一分鐘讀一次）。"""
    from kosto import loop as LP_
    return LP_.load_signoff()


def cap_state() -> dict:
    """v3.51.0 {期間: kosto.capgate.gate() 的結果}：證據上限、同意的試行、此刻可新增、擋住的原因。
    全站「因模型可以新增多少」只讀這裡；首頁、個股、配置、開盤報、離線版、下載檔不會各說各話。"""
    from kosto import capgate as CG
    v = (RES or {}).get("verdicts") or {}
    stale, final = data_state()
    today, sign, ss = str(now_tpe().date()), signoffs(), st.session_state
    base = {"stale": stale, "final": final, "signoff": sign, "today": today, "fills": ss.get("kq_fill_state")}
    out = {}
    for h in CG.H:
        x = (v.get("rows") or {}).get(h) or {}
        out[h] = CG.gate(h, CG.row_evidence(v, h), x.get("kill"), {**base, "robust": x.get("robust"), "account": CG.account(sign, h, today, ss.get("kq_stress_room"), ss.get("kq_tradable"))})
    return out


def model_cap(h: str = "mid") -> float:
    """v3.50.0 起全站唯一的「因模型新增的部位上限」；v3.51.0 改讀 cap_state()：證據、核准、資料、停用線、帳戶全部過了才大於 0，而且各期間各自取得資格。"""
    return float((cap_state().get(h) or {}).get("addable") or 0)


def cap_text() -> str:
    """現在可以新增多少、差哪一關。上限 0% 時不寫 0050 該放幾成：模型沒有證據，不等於建議把錢全放 0050。"""
    c = model_cap()
    if c <= 0:
        gap = (cap_state().get("mid") or {}).get("gap") or "還沒有前瞻紀錄"
        return f"<b>模型目前不新增部位。</b>既有持倉沒有調整；0050 只拿來比較。還差：{ui.esc(gap)}"
    g = cap_state()["mid"]
    return f"因模型最多可以新增 <b>{c:.0%}</b>（來源：{ui.esc(g['source'])}；卡在{ui.esc(g['binding'])}）；其他部分不在模型範圍"


def entry_text(code: str, pl, mode: str = "live", h: str | None = None) -> str:
    """名單每一檔「現在的價位」。v3.50.0：模型還沒過檢查點（上限 0%）只描述位置，不寫買賣動作；不是盤中就不判斷，只給參考區間。"""
    if pl is None:
        return "沒有報價或技術資料，不判斷。"
    lo, hi, ch, al = (ui.price(x) for x in (pl.buy_low, pl.buy_high, pl.chase, pl.alert))
    if mode != "live":
        return f"開盤後才判斷。參考買進區 {lo}～{hi}、追價上限 {ch}（依前一收盤）。"
    if (model_cap(h) if h else model_cap()) > 0:                          # v3.51.0 各期間各自取得資格
        return planlib.entry_advice(code, pl)
    return {"buy": f"在參考買進區 {lo}～{hi} 裡面。", "dip": f"回到拉回買點（{lo} 以下）。", "wait": f"高於追價上限 {ch}；參考買進區 {lo}～{hi}。", "warn": f"跌破警戒價 {al}。",
            "lock": "漲停鎖住，買不到。", "hold": "在續抱門檻內，但不是名單成員。"}.get(code, "沒有報價，不判斷。")


PAPER_ZH = {"可進場": "在參考區", "可進場（小量）": "略高於參考區", "拉回買點": "回到拉回區", "等拉回": "高於參考區", "漲停不追": "漲停", "續抱（不新買）": "續抱門檻內",
            "適合（買進區內）": "在參考區", "便宜（拉回買點）": "回到拉回區", "略高・可小量": "略高於參考區", "偏高・等拉回": "高於參考區"}


def pos_zh(txt: str, h: str | None = None) -> str:
    """v3.50.0 價位狀態的字：模型還沒過檢查點時，把「可進場」「適合」這類動作換成位置。"""
    t = str(txt)
    if (model_cap(h) if h else model_cap()) > 0:
        return t
    head, sep, tail = t.partition("・短線過熱")
    return PAPER_ZH.get(head, head) + sep + tail


def act_text(t: str) -> str:
    """v3.50.0 盤勢判斷的一句話（「狀態：動作」）。資料過期＝只留狀態並註明日期；資料是新的但模型還沒過檢查點＝註明只供參考。"""
    if paused():
        return f"{data_day(B):%m/%d} 當時：{str(t).split('：')[0]}"
    return str(t) if model_cap() > 0 else f"{str(t).split('：')[0]}（模型待證，只寫狀態）"


def next_run_text() -> str:
    """下一次處理是什麼時候：交易日 15:13 起每 30 分鐘檢查，23:00 後定版。"""
    from kosto import loop as LP_
    now = now_tpe().tz_localize(None) if getattr(now_tpe(), "tzinfo", None) else now_tpe()
    d = str(now.date()) if LP_.is_trading(now.date()) and now.hour < 23 else LP_.next_trading(now.date())
    d = pd.Timestamp(d)
    if d.date() == now.date() and now.hour * 60 + now.minute >= 15 * 60 + 13:                      # v3.56.0 晚上十點還寫「15:13 起」看不懂
        return "證交所公布就自動更新，23:00 後定版"
    return f"{d:%m/%d}（{'一二三四五六日'[d.weekday()]}）收盤後自動更新，23:00 後定版"


@st.cache_data(show_spinner=False, max_entries=2)
def leash_table(bid) -> dict:
    """v3.50.0 每一檔的還原價離 240 日均線多遠；上市不滿 240 日＝None（不用較短的均線冒充）。"""
    Rr = np.nan_to_num(np.asarray(B.a["R"][-(LS.N + 5):], float))
    if len(Rr) < LS.N:
        return {}
    px = np.cumprod(1 + Rr, axis=0)
    d = px[-1] / px[-LS.N:].mean(0) - 1
    age = np.asarray(B.a["X_AGE"][-1], int) if "X_AGE" in B.a else np.full(len(d), 10**6)
    return {t: (float(x) if a >= LS.N and np.isfinite(x) else None) for t, x, a in zip(B.tickers, d, age)}


def leash_of(t: str) -> float | None:
    return leash_table(BID).get(str(t))


def taiex_dev() -> float | None:
    try:
        return LS.deviation(index_series())
    except Exception:  # noqa: BLE001
        return None


def gauges_now() -> tuple[dict, dict]:
    """（資料品質 DQ, 模型信心 MC）。兩個分開，不相加。"""
    from kosto import loop as LP_
    ch = ((RES or {}).get("auto") or {}).get("seals") or []
    try:
        stale = bool(LP_.stale_status(ch, pd.Timestamp.now(tz="Asia/Taipei"))["stale"]) if ch else None
    except Exception:  # noqa: BLE001
        stale = None
    try:
        exp = freshness.final_day(now_tpe().tz_localize(None))
    except Exception:  # noqa: BLE001
        exp = None
    q = GA.dq(data_day(B), exp, B.meta.get("data_dates"), (RES or {}).get("data_status"), stale, (RES or {}).get("vault"), B.meta.get("data_quality"), GA.offsite(), bool(B.meta.get("synthetic")))
    return q, GA.mc((((RES or {}).get("verdicts") or {}).get("rows") or {}).get("mid"))


def index_series() -> np.ndarray:
    """加權指數收盤（資料包最近 500 個交易日）；沒有就用研究用的每日指數。"""
    if "Q_TAIEX" in B.a:
        x = np.asarray(B.a["Q_TAIEX"], float)
        if np.isfinite(x).sum() >= 250:
            return x[np.isfinite(x)]
    return np.asarray(B.a["Q_TAIEX"], float) if "Q_TAIEX" in B.a else np.array([])


def today_status():
    """v3.58.0 第一屏：今天能不能照模型加碼、三個會卡住的實數（驗過幾份、連續帳、最大產業）、一個動作。名單放在下面。"""
    s, day, now, h = front_gate(), data_day(B), now_tpe(), st.session_state.get("fq_h") or "mid"
    lt, zh = latest(h), HZ[h].split("(")[0].split("（")[0]
    trade = s.get("last_trade") or (f"{day:%m/%d} 13:30 收盤" if s["phase"] != "盤中" else "還沒有合格成交")
    meta = ["示範資料，數字沒有投資意義" if B.meta.get("synthetic") else "", f"研究資料到 {day:%m/%d} 收盤", f"最後有效成交 {trade}", f"20 秒內更新的報價 {s['avail']:.0%}" if s.get("avail") is not None else "", f"名單 {pd.Timestamp(lt['date']):%m/%d}" if lt.get("date") else ""]
    seed, sealed = seal_of(lt)
    rs = safe_value(board_rows, h) or []
    if s["mode"] == "stop":                                              # 先說資料停在哪一天，再說原因、下一次、回顧入口
        lag = max(0, len(_lag_days(day)))
        why = s["why"].split("，")[-1] if s["why"].startswith("研究資料只到") else s["why"]
        title = TD.title(0.0, True, False, f"{day:%m/%d}")
        sub = (f"{ui.esc(why)}" + (f"，落後 {lag} 個交易日" if lag else "") + "。過期的資料不排名、不給價位，不要用這份名單新增部位。"
               f"下一次：{ui.esc(next_run_text())}。<a href='./picks' target='_self'>回顧 {day:%m/%d} 當時的名單</a>　<a href='./health' target='_self'>看系統狀態</a>")
    else:
        g = safe_value(lambda: cap_state().get(h)) or {}
        title = TD.title(float(g.get("addable") or 0), False, s["mode"] == "wait")
        sub = f"{ui.esc(s['why'])}。" if s["mode"] == "wait" else f"{ui.esc(zh)}還差：{ui.esc(g.get('gap') or '還沒有前瞻紀錄')}。只供研究。" if not g.get("addable") else f"{ui.esc(zh)}最多 {g['addable']:.0%}，卡在{ui.esc(g.get('binding') or '')}。"
    st.markdown(DK.head(meta, title, sub, (), "" if s["mode"] == "stop" else seed, sealed, s["mode"] == "stop", hero_three(h, True) if s["mode"] == "stop" else decide_box(h)), unsafe_allow_html=True)


def decide_box(h: str) -> str:
    """首頁第一張卡的右半：三個數字、看名單、卡在哪一關。"""
    g = safe_value(lambda: cap_state().get(h)) or {}
    ev = g.get("ev") or {}
    v = ((safe_value(live_data, BID) or {}).get("nav") or {}).get(h) or {}
    pr = LC.net_pair(v)
    x = safe_value(exposure_of, safe_value(trio_rows) or {})
    top = (x or {}).get("sector")
    return (f"<div class='td-w'><div class='td-3'>{TD.proof(int(ev.get('n') or 0), int(ev.get('need') or TD.NEED))}{TD.result(100 * (pr[0] - pr[1]) if pr and ui.ok(pr[1]) else None, int(v.get('days') or 0))}"
            f"{TD.crowd(top[0], top[1] / max(x["invested"], 1e-9)) if top else TD.crowd('', None)}</div><div class='td-f'>{TD.actions(h)}{TD.gates(g.get('steps') or [])}</div></div>")


def hero_three(h: str, late: bool = False) -> str:
    """v3.56.0 頁首右邊的三格圖：因模型可新增多少、幾天後換名單、今天的資料走到哪裡。"""
    return LX.three(safe_value(lambda: LX.money(cap_state().get(h))) or "", safe_value(cycle_tile, h) or "", safe_value(flow_tile, late) or "")


def cycle_tile(h: str) -> str:
    """換名單倒數：每 5 個交易日換一次；從名單日算到最近一個已收盤的交易日。"""
    from kosto import loop as LP_
    n = 5
    d0, now = pd.Timestamp(latest(h).get("date")), pd.Timestamp(now_tpe()).tz_localize(None)
    end = now.normalize() if now.hour >= 14 else now.normalize() - pd.Timedelta(days=1)
    k = min(n, len(LP_.trading_days(str((d0 + pd.Timedelta(days=1)).date()), str(end.date()))) if end > d0 else 0)
    nx = str(d0.date())
    for _ in range(n):
        nx = LP_.next_trading(nx)
    x = pd.Timestamp(nx)
    return LX.cycle(k, n, f"{x:%m/%d}（{'一二三四五六日'[x.weekday()]}）", x.date() == now.date(), x.date() < now.date())


def flow_tile(late: bool = False) -> str:
    dd = B.meta.get("data_dates") or {}
    seal = str((safe_value(seal_info) or {}).get("official") or "")
    return LX.flow(freshness.steps(now_tpe(), data_day(B), {"institutional": dd.get("institutional"), "margin": dd.get("margin")}, seal), late)


def seal_info() -> dict:
    from kosto import sealtime as ST
    return ST.seal_status(RES) if RES else {}


@st.cache_data(show_spinner=False, max_entries=2)
def bench_curve(bid) -> pd.Series:
    """0050 還原報酬的指數（最近 200 個交易日），走勢圖上的灰線用。"""
    r = np.nan_to_num(np.asarray(B.a["BENCH"], float)[-200:])
    return pd.Series(np.cumprod(1 + r), index=pd.DatetimeIndex(B.days)[-len(r):])


@st.cache_data(show_spinner=False, max_entries=6)
def pool_score_table(bid, h: str, stamp: str) -> dict:
    return FA.pool_scores(B, latest(h).get("weights") or {}, *pool_of(h))


def score_card(h: str) -> str:
    """v3.57.0「87 分是什麼意思」：同池分布、名單在哪裡、以前同樣分數的股票後來怎樣。"""
    rs = safe_value(board_rows, h) or []
    pk = [(str(r["name"] or r["t"]), LX.s100(r.get("pts"))) for r in rs]
    al = safe_value(pool_score_table, BID, h, str(latest(h).get("date"))) or {}
    bk = ((((RES or {}).get("rc20") or {}).get("today") or {}).get("book") or {}).get(h)
    return LX.card("這個分數代表什麼", "", RD.meaning(list(al.values()), [q for q in pk if q[1] is not None], bk, H_DAYS[h], HZ[h].split("(")[0].split("（")[0]))


TRIO = {"現在的名單": None, "同產業最多 2 檔": {"short": "R22-B2", "mid": "R22-B2", "long": "R22-B2"}, "三個期間分工": {"short": "R22-S", "mid": "R23-M", "long": "R22-L"}, "追強勢＋等拉回": {"short": "R22-SM", "mid": "R22-M", "long": "R22-LP"}}
TRIO_WHY = {"現在的名單": "圓圈裡是名次，越大占的資金越多。名單很像，是因為三個期間看的東西很像。",
            "同產業最多 2 檔": "分數不變，同產業最多 2 檔。真實歷史 2021–26：每年少賺 1～2 點，跌得淺 0～4 點。研究線。",
            "三個期間分工": "真實歷史 2021–26（0050 每年 22%、最深跌 34%）：長線 34%、跌 27%，2016–18 也贏；中線 39%、跌 32%；短線 −5%，成本太高，不要用。研究線。",
            "追強勢＋等拉回": "你的想法。真實歷史：短線追最強每年 −13%、最深跌 82%；長線等拉回 21%，比直接買少 12 點。兩個都不建議。研究線。"}


def trio_rows(kind: str = "現在的名單") -> dict:
    """三個期間的名單：{期間: [{t, name, sector, rank, w}]}。kind 不是現在的名單時，讀每日研究裡封存的研究線。"""
    ln, out = TRIO.get(kind), {}
    if ln is None:
        for h in ("short", "mid", "long"):
            out[h] = [{"t": it["t"], "name": NAMES[it["j"]], "sector": SECTORS[it["j"]], "rank": it["n"], "w": it["w"]} for it in pick_items(h, latest(h))] if latest(h).get("picks") else []
        return out
    rw = (((RES or {}).get("rc20") or {}).get("today") or {}).get("rows") or {}
    for h, k in ln.items():
        x = (rw.get(k) or {}).get(h) or {}
        out[h] = [{"t": t, "name": NAMES[TIDX[t]], "sector": SECTORS[TIDX[t]], "rank": i, "w": w} for i, (t, w) in enumerate(zip(x.get("picks") or [], x.get("w") or []), 1) if t in TIDX]
    return out


def exposure_of(rows: dict) -> dict | None:
    """三份名單平分資金合成一個帳戶：最大一檔、最大產業、近 120 日扣掉 0050 以後一起漲跌的最大一群、等效檔數（kosto/whole.py）。"""
    from kosto import whole as XP
    from kosto.ta import adj_close
    L3 = {q: [(r["t"], r["w"]) for r in rs] for q, rs in (rows or {}).items() if rs}
    if not L3:
        return None
    ts = sorted({t for q in L3.values() for t, _ in q})
    clu = None
    try:
        A = np.asarray(adj_close(B), float)[-121:][:, [TIDX[t] for t in ts]]
        if len(A) == 121:
            clu = XP.groups(XP.resid_corr(A[1:] / A[:-1] - 1, np.asarray(B.a["BENCH"], float)[-120:]), ts)
    except Exception:  # noqa: BLE001
        pass
    return XP.combine(L3, sector={t: SECTORS[TIDX[t]] for t in ts}, clusters=clu)


def exposure_box(rows: dict) -> str:
    from kosto import whole as XP
    return XP.html(exposure_of(rows), {t: NAMES[j] for t, j in TIDX.items()})


def trio_section(key: str = "home"):
    """v3.57.0 三份名單放在一起：重複幾檔、集中在哪個產業；可以切換「同產業最多 2 檔」與分工的研究線。"""
    have = [k for k in TRIO if sum(bool(v) for v in trio_rows(k).values()) >= 2]
    if not have:
        return
    with st.container(key=f"kq_trio_{key}"):
        st.markdown("<div class='rd-tt' role='heading' aria-level='2'>短、中、長線放在一起看：這幾檔像不像</div>", unsafe_allow_html=True)
        k = (st.segmented_control("名單規則", have, default=have[0], key=f"trio_{key}", label_visibility="collapsed") or have[0]) if len(have) > 1 else have[0]
        ln = TRIO[k]
        from kosto import rc20_daily as D20
        wt = {h: (latest(h).get("weights") or {}) if ln is None or ln[h] == "R22-B2" else D20.fixed_weights(ln[h]).get(h) or {} for h in H_DAYS}
        rw = trio_rows(k)
        st.markdown(f"{RD.matrix(rw, H_DAYS, wt)}{safe_value(exposure_box, rw) or ''}<p class='nt keep'>{TRIO_WHY[k]}</p>", unsafe_allow_html=True)


def glance(h: str):
    """名單的四張圖：分數代表什麼、分數和風險、三份名單放在一起、這幾檔的共同點。"""
    rs = safe_value(board_rows, h) or []
    if len(rs) < 3:
        return
    safe_block("三份名單", trio_section, "g")
    bn = PT.swing(np.asarray(B.a["BENCH"], float), H_DAYS[h]).get("bad")
    a = f"<div class='cq2'>{PV.two(LX.plane(rs, H_DAYS[h], bn, 560, 452, 13), LX.plane(rs, H_DAYS[h], bn, 340, 320, 13))}</div>"      # 平板這一格只有一半寬，改用窄的那張
    st.markdown(LX.folds([("這個分數代表什麼", "不是勝率；以前同樣分數的股票後來怎樣", safe_value(score_card, h) or ""), ("分數和風險放在一起看", "越左上越好", LX.card("分數和風險放在一起看", "越左上越好", a))]), unsafe_allow_html=True)


def record_line(h: str) -> str:
    """上線以來的實績一句話（RC18 8.2：手機第一屏就要看到）：到期名單扣成本後和 0050 的差、紙上帳戶和 0050 的差。沒有就不寫。"""
    d = safe_value(live_data, BID) or {}
    n, v = (d.get("lists") or {}).get(h) or {}, (d.get("nav") or {}).get(h) or {}
    pr = LC.net_pair(v)
    out = [f"到期名單平均 <b>{DK.sg(100 * n['m_net'], 2)}</b>"] if n.get("comparable") and ui.ok(n.get("m_net")) else []
    out += [f"紙上帳戶 <b>{DK.sg(100 * (pr[0] - pr[1]))}</b>"] if pr and ui.ok(pr[1]) else []
    return f"上線 {int(v.get('days') or 0)} 個交易日，扣成本後和 0050 相比，{'、'.join(out)} 個百分點。" if out else ""


def seal_of(lt: dict) -> tuple[str, bool]:
    """（名單雜湊, 這份名單開盤前有沒有正式封存）。封存章的圖案由雜湊畫出來。"""
    from kosto import sealtime as ST
    if not lt.get("picks"):
        return "", False
    tk = [str(p["ticker"]) for p in lt["picks"]]
    e = next((x for x in reversed(((RES or {}).get("auto") or {}).get("picks_log") or []) if str(x.get("date")) == str(lt.get("date")) and [str(t) for t in x.get("picks") or []] == tk), None)
    q = safe_value(ST.seal_status, RES) if RES and lt.get("date") else None
    if e:                                                                # 用封存紀錄的雜湊（3.51.0 以前沒存就現算）；畫面上的名單和封存的不是同一份時，不能寫「正式封存」
        return str(e.get("hash") or ST.digest(e)), bool(e.get("sealed") and q and q.get("list") == str(lt["date"]))
    return ST.digest({"date": lt.get("date"), "h": "", "days": 0, "picks": tk, "w": [p.get("w") or 0 for p in lt["picks"]]}), False


def cockpit() -> str:
    """第一屏的四格：能不能加買、大盤、上線以來的成績、接下來。"""
    return DK.tiles([x for x in (safe_value(f) for f in (tile_market, tile_live, tile_when, tile_auto)) if x]) + (safe_value(tile_next) or "")


def tile_when() -> str:
    """幾天後換名單、今天的資料走到哪裡（v3.58.0 從頁首移到這裡，頁首只留會影響決定的數字）。"""
    h = st.session_state.get("fq_h") or "mid"
    a = (safe_value(cycle_tile, h) or "") + (safe_value(flow_tile) or "")
    return DK.tile("換名單與資料", f"<div class='td-v'>{a}</div>", "系統狀態", "./health") if a else ""


def tile_auto() -> str:
    from kosto import autopilot_page as AO
    return DK.tile("自動驗效", AO.tile(remote_json("autopilot.json"), now_tpe()), "細節", "./autopilot")


def tile_history() -> str:
    """還沒有上線以後的成績時，先放真的跑過的歷史：最近一年，一天一條線。"""
    from kosto import history_page as HP
    r = HP.real()
    if not r:
        return ""
    z = r["h"]["mid"]
    v = [x for x in z["ticks"]["v"] if x is not None][-243:]
    b0 = next((x for x in (r.get("b0") or {}).get("rows") or [] if "中線" in x["name"]), None)
    t = f"<p>現行模型近三年 {100 * b0['3y_ret']:+.0f}%，0050 {100 * b0['3y_b']:+.0f}%（到 {r['b0']['asof'][5:].replace('-', '/')}）</p>" if b0 else ""
    return DK.tile("過去一年，每天照著買", f"<div class='pv-hs'><b>{100 * sum(x > 0 for x in v) / len(v):.0f}%<small>的日子贏 0050（歷史模型 {HP.VER}）</small></b>{PV.tick_strip(v)}{t}</div>", "歷史驗效", "./history")


def tile_gate() -> str:
    return DK.tile("現在能不能加買", DK.gates(cap_state().get("mid")), "六道關卡", "./validate")


def tile_market() -> str:
    """大盤一格：指數、半年走勢、離年線、站上季線的家數比例、外資 5 日、融資 10 日。"""
    tx, ix, (df, _), kv = taiex_now(), index_series(), market_frame(BID), []
    b = float(np.asarray(B.a["MKT_DAILY"], float)[-1][-1])
    b = b if np.isfinite(b) and 0 <= b <= 1 else None
    if "foreign" in df and df["foreign"].notna().any():
        f5 = float(df["foreign"].tail(5).sum())
        kv.append(("外資 5 日", f"<span style='color:{ui.color_of(f5)}'>{f5:+,.0f} 億</span>"))
    if "mlots" in df and len(df) > 11 and ui.ok(df["mlots"].iloc[-1]) and ui.ok(df["mlots"].iloc[-11]):
        kv.append(("融資 10 日", f"{df['mlots'].iloc[-1] / df['mlots'].iloc[-11] - 1:+.1%}"))
    tq = tx_quote(f"{now_tw():%Y%m%d%H%M}")
    if tq and ui.ok(tq.get("last")):
        kv.append((f"台指期{tq['session']}", SY.quote_txt(tq['last'], tq['chg'], 0)))
    return DK.tile("大盤", LX.market(tx["px"], ui.chg(tx["chg"], px=tx["px"], digits=0), ix[-120:], taiex_dev(), b, kv), "盤勢", "./insight") if tx else ""


def tile_live() -> str:
    """上線以來照名單操作、扣成本的報酬，和同期 0050 比。"""
    nv = (live_data(BID) or {}).get("nav") or {}
    rows = [(HZ[h].split("(")[0].split("（")[0], *LC.net_pair(nv[h])) for h in ("short", "mid", "long") if LC.net_pair(nv.get(h))]
    days = max((int(nv[h].get("days") or 0) for h in nv if isinstance(nv.get(h), dict)), default=0)
    t = ((live_data(BID) or {}).get("_navs") or {}).get("mid")
    crv = DK.race(np.cumprod(1 + t["net"].to_numpy(float)) - 1, (1 - LC.BUY_0050) * np.cumprod(1 + t["b"].to_numpy(float)) - 1) if t is not None and len(t) >= 10 else ""
    return DK.tile("上線以來的成績（扣成本）", DK.perf(rows, days, crv, "中線"), "驗證", "./validate") if rows else tile_history()      # v3.55.0 還沒有成績就放真實歷史，不留白


def tile_next(n: int = 4) -> str:
    """接下來三週的大事，一行：美國數據與休市、營收公布期限。"""
    now = pd.Timestamp(now_tpe())
    xs = [(pd.Timestamp(e["t"]).tz_convert("Asia/Taipei"), e["name"] + (f" {pd.Timestamp(e['t']).tz_convert('Asia/Taipei'):%H:%M}" if e["kind"] in ("fomc", "cpi", "nfp") else "")) for e in EVT.upcoming(now, 28, 1)]
    from kosto import note as NT
    ev = NT.next_events(B, now.tz_localize(None).normalize(), "")
    xs.append((pd.Timestamp(ev["rev_due"]).tz_localize("Asia/Taipei"), f"{ev['rev_ym'] % 100} 月營收公布截止"))
    d0 = now.normalize()
    return DK.strip([(f"{t.month}/{t.day}", x, (t.normalize() - d0).days) for t, x in sorted(xs, key=lambda q: q[0])[:n]])


def _lag_days(day) -> list[str]:
    """資料日之後、到今天應有資料日為止，中間少了哪幾個交易日。"""
    from kosto import loop as LP_
    try:
        exp = freshness.final_day(now_tpe().tz_localize(None))
        return LP_.trading_days(pd.Timestamp(day) + pd.Timedelta(days=1), exp)
    except Exception:  # noqa: BLE001
        return []


def sheet_rows(h: str = "mid") -> tuple[list[dict], dict]:
    """名單照片用的列：[{t, name, sector, w}]，順序＝名次。"""
    lt = latest(h)
    if not lt.get("picks"):
        return [], lt
    wt = {it["t"]: it.get("w") for it in pick_items(h, lt)}
    out = []
    for p in lt["picks"]:
        j = TIDX.get(p["ticker"])
        out.append({"t": p["ticker"], "name": NAMES[j] if j is not None else p.get("name", ""), "sector": SECTORS[j] if j is not None else "", "w": wt.get(p["ticker"]), "d": leash_of(p["ticker"]),
                    "why": "、".join(clean_reason(q) for q in (p.get("reasons") or [])[:3])})
    return out, lt


def next_check() -> str:
    """下一次檢查新資料的時間（短版）：交易日 15:13 起每 30 分鐘一次，23:00 後定版。"""
    from kosto import loop as LP_
    now = pd.Timestamp(now_tpe()).tz_localize(None)
    if LP_.is_trading(now.date()) and now.strftime("%H:%M") >= "15:13" and now.hour < 23:
        return "30 分鐘內"
    d = pd.Timestamp(now.date() if LP_.is_trading(now.date()) and now.hour < 15 else LP_.next_trading(now.date()))
    return f"{d:%m/%d} 15:13"


def answer_cells() -> tuple[list, bool]:
    """v3.51.0 第一眼（RC17 8.3）：狀態、今日研究幾檔、新增上限、卡在哪一關；過期改成資料截至、暫停排名、下次檢查。回傳（[(小字, 大字, 連結, 樣式)], 是否暫停）。"""
    s, cs = front_gate(), cap_state()
    add, stop = f"{max((x['addable'] for x in cs.values()), default=0):.0%}", (cs.get("mid") or {}).get("stop") or "六關都過"
    if s["mode"] == "stop":
        return [("排名", "暫停", "./health", "p"), ("資料截至", f"{data_day(B):%m/%d}", "./health", ""), ("新增上限", add, "./validate", ""), ("下次檢查", next_check(), "./health", "")], True
    return [("狀態", COVER_HEAD[s["mode"]], "./health", "k"), ("今日研究", f"{len(latest('mid').get('picks') or [])} 檔", "./picks", ""), ("新增上限", add, "./validate", ""), ("卡在", stop, "./validate", "p" if add == "0%" else "")], False


H_DAYS = {"short": 5, "mid": 20, "long": 60}
H_ZH2 = {"short": "短", "mid": "中", "long": "長"}


def why_section():
    """v3.49.7 第二屏「為什麼選它」：台股／美股／ETF × 5／20／60 日；每列名次、續抱或新入、最大正負因子、同源標示，點開看原始值與來源。"""
    from kosto import frontpage as FP
    with st.container(key="kq_bar"):                                      # v3.52.0 市場、持有天數、圖例同一列
        c1, c2, c3 = st.columns([1, 1, 3.4], vertical_alignment="center")
    mk = c1.segmented_control("市場", ["台股", "美股", "ETF"], default="台股", key="fq_mk", label_visibility="collapsed") or "台股"
    h = c2.segmented_control("持有天數", list(H_DAYS), format_func=lambda x: f"{H_ZH2[x]} {H_DAYS[x]} 日", default="mid", key="fq_h", label_visibility="collapsed") or "mid"
    if mk == "美股":
        rows = FP.us_reference(UE.research())
        f = lambda x: "–" if x is None else f"{x:+.2f}"                                          # noqa: E731
        st.markdown("<div class='kq-warn'>美股個股沒有任何一條參考線通過驗證，因此這裡不列名單。</div>"
                    + ui.table(["持有", "參考組合", "2004–2021", "2022–2024", "2025–2026/11", "判定"], [[f"{r['H']} 日", r["model"], f(r["dev"]), f(r["val"]), f(r["blind"]), "通過" if r["passed"] else "未過"] for r in rows], left=(0, 1)),
                    unsafe_allow_html=True)
        st.caption("數字是對 SPY（含息）的年化差，單位百分點。某一段比較好不代表有效；要看美股個股資料請到「美股選股」，那裡的排名只供參考。")
        return
    if mk == "ETF":
        tb = pd.DataFrame(B.meta.get("etf_table") or [])
        if tb.empty:
            st.info("資料包裡沒有 ETF 指標。")
            return
        g = [FP.etf_group(r) for r in tb.to_dict("records")]
        tb["組"] = ["・".join(x) for x in g]
        pick = st.selectbox("先選同一組再比較", sorted(tb["組"].unique()), key="fq_etf")
        x = tb[tb["組"] == pick].sort_values("成交額", ascending=False).head(12)
        nz = lambda r, k: ui.pct(r.get(k), 1, color=True) if ui.ok(r.get(k)) else "–"            # noqa: E731
        st.markdown(ui.table(["ETF", "1 年總報酬", "3 年年化", "最大回撤", "和 0050 相關", "日成交（億）"],
                             [[f"{ui.esc(r['ticker'])} {ui.esc(r['name'])}", nz(r, "1年"), nz(r, "3年"), nz(r, "最大回撤"), f"{r['相關0050']:.2f}" if ui.ok(r.get("相關0050")) else "–", f"{r['成交額']:.1f}" if ui.ok(r.get("成交額")) else "–"] for r in x.to_dict("records")],
                             left=(0,)), unsafe_allow_html=True)
        st.caption("總報酬已含配息、也已扣基金內扣費用，不再另外扣一次；配息率不能代替報酬。追蹤差異、買賣價差、折溢價、前幾大持股集中度在「ETF」頁分開列，沒有資料的欄位留空。")
        return
    list_board(h, legend=False, top=3)                                     # v3.58.0 先看三檔，其餘收起來；另外兩張圖收成一行，點了才開
    safe_block("分數與風險", glance, h)


def pool_of(h: str) -> tuple[str, int]:
    """這個期間選股用的母池；還沒有每日研究結果（示範模式）就用設定檔的。"""
    cp = (hblock(h) or {}).get("chosen_pool") or {}
    if not cp.get("rule"):
        r0, s0, _ = default_choice(h)
        return r0, int(s0)
    return cp["rule"], int(cp["size"])


def main_facets(lt: dict) -> list[str]:
    """「哪幾面在前 30%」只算模型真的有給係數的面向（正式中線的籌碼係數是 0，不列）；名單、個股、比較用同一組。"""
    s = FA.share(lt.get("weights") or {})
    return [k for k in FA.MAIN if s.get(k, 0) > 1e-6] or list(FA.MAIN)


@st.cache_data(show_spinner="整理名單與理由…", max_entries=6)
def facet_board(bid, h: str, stamp: str, review: bool) -> list[dict]:
    """名單總表的列：五個面向、理由、要注意的事、價格走勢、模型給分、什麼情況算看錯。review＝資料過期，不放價位。"""
    from kosto import briefs as BR
    from kosto import frontpage as FP
    x = _note_setup(h)
    if not x:
        return []
    lt, rule, size, bv, hold = x
    rs, ex = FA.rows(B, lt, rule, size, SECTORS, NAMES), {r["ticker"]: r for r in FP.explain(B, lt, rule, size)}
    mv, wt = BR.moves([r["t"] for r in rs], prev_picks(h)), {it["t"]: it.get("w") for it in pick_items(h, lt)}
    on = main_facets(lt)
    return [{**r, **_note_card(r["j"], ex[r["t"]], bv, len(rs), hold, h, review), "mv": mv.get(r["t"], ""), "w": wt.get(r["t"]), "pts": FA.points(ex[r["t"]]["detail"]), "line": FA.verdict_line(r["pos"], on)} for r in rs]


@st.cache_data(show_spinner="把同一套規則套回每一個換股日…", max_entries=1)
def facet_proof(bid) -> dict:
    """五個面向在歷史上有沒有用：三個期間 27 個比較一起校正（kosto/facets）。每日研究算好的直接用，沒有才現算。"""
    fp = (RES or {}).get("facet_proof")
    if fp and fp.get("h"):
        return fp
    return FA.pack({h: FA.history(B, h, *pool_of(h)) for h in ("short", "mid", "long")})


def proof_rows(h: str) -> dict:
    """{面向: 校正後的一列}，給名單總表與個股診斷。"""
    r = (safe_value(facet_proof, BID) or {}).get("rows") or {}
    return {k: r.get(f"{h}|{k}") for k in FA.FACETS}


def board_rows(h: str) -> list[dict]:
    return facet_board(BID, h, str(latest(h).get("date")), paused())


def board_kw(h: str) -> dict:
    stamp = str(((RES or {}).get("auto") or {}).get("generated") or (RES or {}).get("generated") or "")
    return dict(share=FA.share(latest(h).get("weights") or {}), proof=proof_rows(h), pool=FA.pool_word(pool_of(h)[0]), days=H_DAYS[h], asof=f"{data_day(B):%m/%d}", cost=round_trip_cost(),
                evidence=evidence_text(h), worst=safe_value(worst_list, BID, h, stamp) or "", day=f"{data_day(B):%m/%d} " if paused() else "")


def also_in(h: str) -> dict:
    """{代號: [(期間, 分數)]}：這一檔同時在哪幾張名單（v3.58.0 首頁與名單頁用）。"""
    out: dict = {}
    for q in H_DAYS:
        tb = safe_value(pool_score_table, BID, q, str(latest(q).get("date"))) or {}
        for p in latest(q).get("picks") or []:
            out.setdefault(str(p["ticker"]), []).append((HZ[q].split("(")[0].split("（")[0], float(tb.get(str(p["ticker"])) or 0)))
    return out


def list_board(h: str, legend: bool = True, top: int = 0):
    """v3.52.0 名單總表（取代照片、加分扣分圖、選股卡與研究短評）：一檔一列，分數從哪幾面來、理由、要注意什麼；點開看細節。"""
    from kosto import frontpage as FP
    rs = board_rows(h)
    if not rs:
        st.info("今天沒有符合條件的標的。空手也是一種結果，不會硬湊。")
        return
    pair = {"short": "mid", "mid": "short"}.get(h) if FP.same_config(CFG0) else None      # 短線和中線用同一組分數：同一檔出現兩次，不代表多一個理由
    oth, mine = {p["ticker"] for p in latest(pair).get("picks") or []} if pair else set(), set(held_tickers())
    zh = HZ[pair].split("(")[0].split("（")[0] if pair else ""
    kw = {k: v for k, v in board_kw(h).items() if k != "proof"}
    al = safe_value(also_in, h) or {}
    st.markdown(LX.board([{**r, "held": r["t"] in mine, "other": r["t"] in oth, "also": al.get(str(r["t"]))} for r in rs], other_zh=zh, top=top, **kw), unsafe_allow_html=True)


def proof_section(h: str):
    """每一面的份量與可信度：模型占多少分、歷史上有沒有用、在前 30% 的那一群有沒有比較好。"""
    x = safe_value(facet_proof, BID) or {}
    st.markdown(LX.card("前 30% 的那一群，過去有沒有比較好", "同一套規則套回以前每一個換股日", LX.proof((x.get("h") or {}).get(h) or {}, HZ[h].split("(")[0].split("（")[0], H_DAYS[h], x)), unsafe_allow_html=True)


def _note_setup(h: str):
    """研究短評共用：（最新名單, 母池規則, 規模, 0050 近 60 日年化波動, 續抱門檻）；資料包沒有報價陣列就回 None。"""
    lt, hb = latest(h), hblock(h)
    cp = (hb or {}).get("chosen_pool") or {}
    if not cp.get("rule"):
        r0, s0, _ = default_choice(h)
        cp = {"rule": r0, "size": s0}
    if not lt.get("picks") or "Q_C" not in B.a:
        return None
    k = len(lt["picks"])
    bv = float(pd.Series(np.asarray(B.a["BENCH"], float)).iloc[-60:].std() * np.sqrt(245))
    return lt, cp["rule"], int(cp["size"]), bv, int(round(k * float(CFG0["horizons"][h].get("hysteresis", 2.0))))


def _note_card(j: int, r: dict, bv: float, k: int, hold: int, h: str = "mid", review: bool = False) -> dict:
    """名單總表與個股診斷共用的細節欄位：收盤、走勢、模型給分、什麼情況算看錯、下一個公布日、價位參考（資料過期時不給）。"""
    from kosto import note as NT
    x = NT.numbers(B, j)
    w = NT.write({**x, "bvol": bv}, r, k, hold, NT.next_events(B, data_day(B), r["ticker"]))
    (close, ch), pl = last_close(j), None if review else plan_of(j, h)
    win = RD.window(B.meta["q_days"][-len(x["spark"]):], x["spark"], bench_curve(BID)) if "q_days" in B.meta else None      # v3.57.0 有刻度的 60 日圖
    return {"px": ui.price(close), "chg": ui.chg(ch, px=close), "pct": float(ch) if ui.ok(ch) else None, "spark": x["spark"][-61:], "win": win, "detail": r["detail"], "missing": r["n_missing"], "state": r["state"], "thesis": w["thesis"], "wrong": w["wrong"], "next": w["next"],
            "tag": safe_value(PT.of, B, j, H_DAYS[h], float(CFG0["research"]["capital"])), "chart": PL.note_mini(x), "levels": tuple(ui.price(v) for v in (pl.buy_low, pl.buy_high, pl.chase, pl.alert)) if pl is not None else None}


def stock_note(t: str, h: str = "mid"):
    """個股診斷最上面的五個面向：和名單總表同一套（v3.52.0）。名單內說理由，名單外說它輸在哪裡、什麼情況會改看法。"""
    from kosto import frontpage as FP
    s = _note_setup(h)
    if not s:
        return
    lt, rule, size, bv, hold = s
    k = len(lt["picks"])
    hit = next((r for r in FP.explain(B, lt, rule, size) if r["ticker"] == t), None)
    if hit is None:
        rk = ranks(BID, h)
        hit = FP.explain(B, {**lt, "picks": [{"ticker": t}]}, rule, size)[0]
        q = rk.loc[t] if t in rk.index else None
        hit = {**hit, "state": "未入選", "rank": int(q["rank"]) if q is not None and pd.notna(q["rank"]) else 0, "why": clean_reason(str(q["why"])) if q is not None and pd.isna(q["rank"]) and str(q["why"] or "") else ""}
        if hit["rank"] and hit["rank"] <= k:                                                             # 名次夠前面但被風控或續抱規則擋下：不寫「排不進去」
            hit["state"] = "名次夠、被規則擋下"
    r = FA.stocks(B, [TIDX[t]], rule, size, SECTORS, NAMES)[0]
    r = {**r, **_note_card(TIDX[t], hit, bv, k, hold, h, paused()), "rank": hit["rank"] or "–", "mv": hit["state"], "held": t in held_tickers(), "pts": FA.points(hit["detail"]), "line": FA.verdict_line(r["pos"], main_facets(lt))}
    st.markdown(DK.single(r, **board_kw(h)), unsafe_allow_html=True)


def risk_section():
    """v3.49.7 第三屏「買了要承擔什麼」：可用額、既有持股與 ETF 穿透後的集中度、成本、可成交量、買不到的最壞情況；費後超額、絕對損益、最大回撤同列。"""
    from kosto import exposure as X
    from kosto import frontpage as FP
    st.markdown(ui.section("買了要承擔什麼", "用你輸入的金額試算；輸入只留在這個畫面，不會儲存或上傳"), unsafe_allow_html=True)
    h = st.session_state.get("fq_h") or "mid"
    lt = latest(h)
    c1, c2, c3 = st.columns(3)
    nav = c1.number_input("帳戶淨值（元）", 50_000, 1_000_000_000, 1_000_000, 50_000, key="fq_nav")
    amt = c2.number_input("這一批要試算的金額（元）", 0, 1_000_000_000, 50_000, 10_000, key="fq_amt")
    due = c3.number_input("待交割與未成交買單（元）", 0, 1_000_000_000, 0, 10_000, key="fq_due")
    txt = st.text_area("既有持股（每行：代號,市值；沒有就留空）", key="fq_hold", height=90, placeholder="0050,300000\n2330,100000")
    held, bad = [], []
    for ln in txt.splitlines():
        if not ln.strip():
            continue
        a = [q.strip() for q in ln.replace("，", ",").split(",")]
        try:
            held.append({"ticker": a[0], "value": float(a[1].replace("_", "")), "h": "既有", "etf": a[0].startswith("00")})
        except (IndexError, ValueError):
            bad.append(ln)
    if bad:
        st.warning("看不懂這幾行：" + "、".join(bad[:3]))
    ps = [p for p in lt.get("picks") or [] if p["ticker"] in TIDX]
    from kosto.replay import linear_weights
    w = linear_weights(len(ps))
    adv = {p["ticker"]: float(B.a["CAP"][-1, TIDX[p["ticker"]]]) for p in ps}
    items = [{"ticker": p["ticker"], "w": x, "adv": adv[p["ticker"]]} for p, x in zip(ps, w)]
    groups = {t: CH.get(t, {}).get("group", SECTORS[j]) for t, j in TIDX.items()}
    etf = {"0050": FP.approx_0050(B)}
    cash = max(0.0, nav - sum(x["value"] for x in held))
    if ps and amt > 0:
        c = FP.costs(items, amt)
        g = X.gate([{"ticker": x["ticker"], "value": amt * x["w"], "h": H_DAYS[h]} for x in items], nav, cash, held, settle_due=due, etf=etf, groups=groups)
        ok = {o["ticker"]: o for o in g["orders"]}
        cut = [o for o in g["orders"] if o["why"]]
        cg = cap_state().get(h) or {}                                    # v3.51.0（RC17 8.3）：不能做的原因放在金額上面，不要先給數字再說不行
        no = ([f"模型此刻不新增部位：停在「{cg['stop']}」，{cg['gap']}。下面的金額只是試算"] if cg.get("stop") else []) + [f"{NAMES[TIDX[o['ticker']]]}：{o['why']}，最多 {o['ok']:,.0f} 元" for o in cut] + list(g["after"]["warnings"][:4])
        if no:
            st.markdown("<div class='kq-no2'><b>先看這幾件不行的</b><ul>" + "".join(f"<li>{ui.esc(x)}</li>" for x in no) + "</ul></div>", unsafe_allow_html=True)
        st.markdown(ui.cards([("可用現金", f"{max(0, cash - due):,.0f}", "淨值 − 既有持股 − 待交割與未成交"), ("來回成本", f"{c['cost']:,.0f} 元", f"約 {c['rate']:.2%}；{c['min_fee_n']} 檔碰到最低手續費"),
                              ("買完後最大單一公司", f"{g['after']['company'][0]['total']:.1%}" if g["after"]["company"] else "–", (ui.esc(g["after"]["company"][0]["ticker"]) + "，含 0050 穿透（近似）") if g["after"]["company"] else ""),
                              ("最大供應鏈", f"{g['after']['chain'][0]['total']:.1%}" if g["after"]["chain"] else "–", ui.esc(g["after"]["chain"][0]["chain"]) if g["after"]["chain"] else "")]), unsafe_allow_html=True)
        st.markdown(ui.table(["代號", "限制原因", "帳戶上限內", "試算金額", "來回成本", "占 20 日均量"],
                             [[f"{r['ticker']} {ui.esc(NAMES[TIDX[r['ticker']]])}", ui.esc(ok[r["ticker"]]["why"] or ("無" if r["capacity"] == "足夠" else r["capacity"])), f"{ok[r['ticker']]['ok']:,.0f}", f"{r['amount']:,.0f}", f"{r['rate']:.2%}" if r["rate"] is not None else "–",
                               f"{r['adv_share']:.3%}" if r["adv_share"] is not None else "容量未知"] for r in c["rows"]], left=(0, 1)), unsafe_allow_html=True)
        st.markdown(f"<div class='kq-muted'>{ui.esc(c['worst_unfilled']['text'])}。" + (f"有 {len(cut)} 檔超過上限，已標出最多能買多少，砍掉的部分留現金。" if cut else "") + "</div>", unsafe_allow_html=True)
    pf = FP.performance((RES or {}).get("books"), h)
    if pf["ok"]:
        p2 = lambda x: "–" if x is None else f"{x:+.2%}"                                        # noqa: E731
        st.markdown(ui.table([f"封存名單（{H_DAYS[h]} 日）", "費後對數超額", "絕對損益", "最大回撤", "最差 5% 日均", "同期 0050", "同曝險 0050"],
                             [[f"{pf['days']} 個交易日・{pf['grade']}", p2(pf["excess"]), f"{pf['net']:+,.0f} 元（{p2(pf['ret'])}）", f"{p2(pf['mdd'])}（0050 {p2(pf['bench_mdd'])}）", p2(pf["es5"]), p2(pf["bench"]), p2(pf["matched"])]], left=(0,)), unsafe_allow_html=True)
        st.caption("用每天封存的名單和真實開盤價重算的試算，不是成交。" + ("沒有匯入券商成交，因此沒有個人實績。" if pf["real"] == "缺件" else ""))
    else:
        st.markdown(f"<div class='kq-muted'>{ui.esc(pf['text'])}</div>", unsafe_allow_html=True)


def same_signal_note() -> str:
    """v3.49.6：短線與中線同一套設定與標籤（母池也相同時權重逐位元相同），不能當成兩個互相印證的訊號。"""
    from kosto import frontpage as FP
    if not FP.same_config(CFG0):
        return ""
    o = FP.same_signal(((RES or {}).get("auto") or {}).get("picks_log") or [])
    tail = f"；上線以來 {o['days']} 天，兩份名單平均重疊 {o['mean']:.0%}" if o["days"] >= 5 else ""
    return ("<div class='kq-muted' style='margin:2px 0 8px'>短線和中線用同一套模型設定與訓練標籤，主要差在換股與續抱規則" + tail
            + "。同一檔同時出現在兩份名單，不代表多一個理由買它；兩者擇一操作。</div>")


def sens_note(log: list) -> None:
    """v3.51.0（RC17 4.2）同一批到期名單換個起點、拿掉一份，結論會不會變。只當敏感度，不能拿來挑最好的一組。"""
    from kosto import forward
    from kosto.frontpage import H_ZH
    try:
        x = forward.seat_sensitivity(B, [e for e in log if not e.get("late")])
    except Exception:  # noqa: BLE001
        x = {}
    if not x:
        return
    p = lambda v: "–" if v is None else f"{v:+.2%}"                                              # noqa: E731
    st.markdown(ui.table(["期間", "可比份數", "平均費後超額", "換不同起點，不重疊平均", "會不會變號", "拿掉任何一份的範圍"],
                         [[H_ZH[h], str(q["n"]), p(q["mean"]), f"{p(min(s['mean'] for s in q['shifts']))}～{p(max(s['mean'] for s in q['shifts']))}" if q["shifts"] else "–", "會" if q["flip"] else "不會",
                           f"{p(q['drop_lo'])}～{p(q['drop_hi'])}" if q["drop_lo"] is not None else "–"] for h, q in x.items()], left=(0,)), unsafe_allow_html=True)
    st.caption("「不重疊」要從某一天開始數；換一個起點就是另一組名單。如果換起點會變號，代表現在的正負號還不可靠。這張表只說明不確定有多大，不用來挑起點。")


def structure_section():
    """v3.49.5（RC12 p.4–6）：前瞻份數分列、價格動能集中度、有效檔數、短中線名單重疊、20 日領先是否靠少數大漲日。只做診斷。"""
    from kosto import forward
    from kosto import structure as SX
    st.markdown(ui.section("前瞻樣本對帳與模型結構", "正式統計只用封存且到期的不重疊區間；名目權重不等於風險分散"), unsafe_allow_html=True)
    log = ((RES or {}).get("auto") or {}).get("picks_log") or []
    chain = ((RES or {}).get("auto") or {}).get("seals")
    fc = forward.formal_counts(B, log, chain=chain) if chain else forward.formal_counts(B, log)
    if len(fc):
        fc = fc.astype(str).replace({fc.columns[0]: HZ})
        st.markdown(ui.table(list(fc.columns), fc.values.tolist(), left=(0,)), unsafe_allow_html=True)
        st.caption("每日名單會重疊持有期，不能當成獨立證據。最右邊那一欄才能當放行依據：封存時間能證明早於開盤、每一席都結清、行情可比、互不重疊；其餘只能算描述。")
        sens_note(log)
    w8 = SX.seat_weights(8)
    fixed = {"t_rs120": 0.1892, "t_mom120x20": 0.1241, "t_high252": 0.0987, "t_lowidio": 0.0720, "f_rev_rel": 0.15,
             "f_rev_accel": 0.0274, "f_rev_yoy3": 0.0219, "f_eps_yoy": 0.0192}
    fixed_l = {"t_rs120": 0.3124, "t_mom120x20": 0.1445, "t_high252": 0.0956, "f_rev_rel": 0.15}
    cs, cl = SX.concentration(fixed, 0.2975), SX.concentration(fixed_l, 0.2975)
    ov = SX.list_overlap(log, "short", "mid")
    st.markdown(ui.cards([("價格動能（短／中線固定部分）", f"{cs['momentum_fixed']:.2%}", f"估計部分全投同類時名目上緣 {cs['upper_if_estimated_all_momentum']:.2%}"),
                          ("價格動能（長線固定部分）", f"{cl['momentum_fixed']:.2%}", f"名目上緣 {cl['upper_if_estimated_all_momentum']:.2%}"),
                          ("八檔有效檔數", f"{SX.effective_n(w8):.2f} 檔", f"兩兩相關 0.7 時約 {SX.effective_n(w8, 0.7):.2f} 個獨立部位；前三席 {w8[:3].sum():.2%}"),
                          ("短線 × 中線名單重疊", "–" if ov["overlap_mean"] is None else f"{ov['overlap_mean']:.0%}",
                           f"{ov['days']} 天；位置加權重疊 " + ("–" if ov["weight_overlap_mean"] is None else f"{ov['weight_overlap_mean']:.0%}"))]),
                unsafe_allow_html=True)
    from kosto import governance as GV                                   # v3.49.6 實測相關、2³ 消融、名目權重、檢定力
    from kosto.frontpage import H_ZH
    rows = []
    for h in HZ:
        ts = [p["ticker"] for p in latest(h)["picks"] if p["ticker"] in TIDX]
        if len(ts) > 1 and "R" in B.a:
            c = GV.realized_corr(np.asarray(B.a["R"][-60:, [TIDX[t] for t in ts]], float), SX.seat_weights(len(ts)))
            g = pd.Series([CH.get(t, {}).get("group", SECTORS[TIDX[t]]) for t in ts]).value_counts()
            if c["rho"] is not None:
                rows.append([H_ZH[h], str(c["n"]), f"{c['rho']:.2f}", f"{c['eff']:.1f}", f"{c['top3_risk']:.0%}", f"{ui.esc(str(g.index[0]))} {int(g.iloc[0])} 檔"])
    if rows:
        st.markdown(ui.table(["名單", "檔數", "近 60 日平均相關", "有效賭注數", "前三檔風險占比", "最集中族群"], rows, left=(0, 5)), unsafe_allow_html=True)
        st.caption("有效賭注數＝相關矩陣主成分的熵；八檔同漲同跌時會接近 1。用實際報酬算，不是假設相關 0.7。")
    ab = pd.DataFrame(GV.ablation_table(CFG0))
    ab = ab[ab["期間"].isin(["mid", "long"])]
    st.markdown(ui.table(["期間", "版本", "資料估計", "成長／趨勢錨", "價格假說", "營收疊加"],
                         [[H_ZH[r["期間"]] + ("（短線相同）" if r["期間"] == "mid" else ""), r["版本"], *[f"{r[k]:.2%}" for k in ("S", "X", "P", "O")]] for _, r in ab.iterrows()], left=(0, 1)),
                unsafe_allow_html=True)
    st.caption("拿掉一層＝把它的混合比例設成 0，其餘依原比例放大。影子線 W21、ABL-O、ABL-G 各只拿掉一層；W18 拿掉價格假說與成長／趨勢錨。")
    for h, x in ((RES or {}).get("factorial") or {}).items():
        sh = x["shapley"]
        st.caption(f"{H_ZH.get(h, h)}歷史歸因（年化費後對數超額，8 種組合各跑一次）：成長／趨勢錨 {sh['X']:+.1%}、價格假說 {sh['P']:+.1%}、營收疊加 {sh['O']:+.1%}，合計 {x['total']:+.1%}。"
                   "這是看過的歷史，不是前瞻證據。")
    pw, p2 = GV.power_sim(), GV.power_sim(1470, .5, .05)                   # v3.49.7：實際統計量＋Holm 的模擬，不用常態近似
    if pw and p2:
        st.caption(f"檢定力（用正式的 QS 統計量與 Holm 規則模擬，三條線相關 0.5、缺 5% 的日子）：觀察 735 個交易日，真實年化資訊比率 1.0 的模型只有 {pw['ir1.0']['h1_only']:.0%} 機率被證實、1.5 是 {pw['ir1.5']['h1_only']:.0%}；"
                   f"觀察 1,470 日分別是 {p2['ir1.0']['h1_only']:.0%}、{p2['ir1.5']['h1_only']:.0%}。短期內「還沒被證實」是正常狀態，也不能因此把三條線縮成一條。")
    al = {r["p_neg"]: r for r in GV.alarm_table((0.5, 0.8))}
    st.caption(f"月排序相關的警戒很遲鈍：就算每月有八成機率是負的，第一個完整 12 個月視窗亮燈的機會也只有 {al[.8]['first_window']:.0%}；連看 12 個滾動視窗要 {al[.8]['months_any']} 個月。沒亮燈不代表模型還有效。")
    try:
        ser = tw_navs(BID).get("mid")
        if ser:
            s_nav, b_nav = ser[0], ser[1]
            rel = (s_nav.pct_change() - b_nav.reindex(s_nav.index).pct_change()).dropna()
            dd = SX.day_dependence(rel, 5)
            if dd.get("n"):
                st.caption(f"中線回測對 0050 的每日相對報酬：整段累積 {dd['cum']:+.1%}；抹平最佳 5 日後 {dd['cum_without_best']:+.1%}"
                           + ("（翻負：超額主要來自少數大漲日）" if dd["sign_flips"] else "") + f"；最佳 5 日：{'、'.join(dd['best_days'])}。")
    except Exception:  # noqa: BLE001
        pass


def evidence_section():
    from kosto import evidence as EV
    from kosto import evidence_page as EP
    from kosto.research import Research

    from kosto import b1b as B1

    def compute():
        r = RES or {"protocol": {"last_date": str(B.sig_dates[-1].date())}, "horizons": {h: {"chosen_pool": dict(zip(("rule", "size"), default_choice(h)[:2])), "days": CFG0["horizons"][h]["days"], "latest": latest(h)} for h in HZ}}
        X = Research(B, CFG0, log=lambda *_: None)
        out = {"evidence": EV.run_all(X, r)}
        if B1.available(B):
            out["b1b"] = B1.run(X, r)
        st.session_state["ev_local"] = out
        return out
    EP.render({**(RES or {}), **(st.session_state.get("ev_local") or {})}, compute)


@st.cache_data(ttl=600, show_spinner=False, max_entries=4)
def gapcast_score(bid) -> dict:
    """v3.49.8 開盤前封存 × 實際開盤（kosto.gapcast）；沒有封存檔＝空。"""
    import json

    from kosto import gapcast
    s = []
    if REPO:
        try:
            s = json.loads(fetch_asset(REPO, RESEARCH_TAG, "gapcast.json", TOKEN).decode("utf-8"))
        except Exception:  # noqa: BLE001
            s = []
    p = Path("artifacts") / "gapcast.json"
    if not s and p.is_file():
        s = json.loads(p.read_text(encoding="utf-8"))
    return gapcast.score(s, B) if s else {}


def govern_section():
    from kosto import govern_page as GP
    try:
        g = gapcast_score(BID)
    except Exception:  # noqa: BLE001
        g = {}
    GP.render({**(RES or {}), "_gates": cap_state()}, g)                 # 和首頁同一份六關狀態；不傳就會各說各話


def evidence_legend() -> str:
    """v3.49.5（RC12：相對排名、一般開盤試算、個人可成交結果須視覺分離）。"""
    return ("<div class='kq-flags' style='margin:2px 0 10px'>"
            "<span class='kq-tag'>研究排名＝相對強弱，不是成交結果</span>"
            "<span class='kq-tag gold'>回測與前瞻＝一般開盤價試算（比例成本），未含個人低消、買不到、延賣</span>"
            "<span class='kq-tag g'>個人結果＝只看「研究室 → 實績閉環 → 實帳」匯入的成交</span>"
            "<span class='kq-tag'>盤中現價：成交 ≤60 秒且收件 ≤20 秒才給人工複核；逾 120 秒留空</span></div>")


def research_stale() -> bool:
    """研究資料比應有的交易日落後 1 個交易日以上（用台股交易日曆）。"""
    try:
        from kosto import loop as _LP
        exp = pd.Timestamp(freshness.final_day(now_tpe().tz_localize(None)))
        return len(_LP.trading_days(str((data_day(B) + pd.Timedelta(days=1)).date()), str(exp.date()))) >= 1 if data_day(B) < exp else False
    except Exception:  # noqa: BLE001
        return False


def quote_tags(bq) -> str:
    """現價旁的小標籤：漲停／跌停、委買價／委賣價、分時（可能延遲）、MM/DD 收盤。"""
    out = ""
    if bq.get("lock") == "up":
        out += f"<span class='kq-lock up'>漲停</span>"
    elif bq.get("lock") == "down":
        out += f"<span class='kq-lock dn'>跌停</span>"
    if bq.get("label"):
        out += (f"<span class='kq-sub' style='display:block;font-size:12px;font-weight:400;line-height:1.3'>"
                f"{ui.esc(bq['label'])}</span>")
    sl = IDY.source_line(bq) if ui.ok(bq.get("px")) else ""         # 現價留空時上面已寫最後成交時間，不重複；v3.14 報價來源、時間、是否過期
    if sl:
        col = ";color:#8a5a00" if bq.get("stale_min") else ""
        out += (f"<span class='kq-sub' style='display:block;font-size:12px;font-weight:400;line-height:1.3{col}'>"
                f"{ui.esc(sl)}</span>")
    return out


K = int(CFG0["horizons"]["mid"].get("top_k") or CFG0["research"]["top_k"])


def KH(h) -> int:
    """各期間持股檔數（自動晉級可能讓短、中、長線不同）。"""
    return int(CFG0["horizons"][h].get("top_k") or CFG0["research"]["top_k"])


# ================================================================== 國際盤（美股／日韓／匯率）
WORLD_ORDER = ["SOX", "IXIC", "NQF", "ESF", "TSM", "VIX", "N225", "KS11", "TWD"]
WORLD_SUB = {"SOX": "台股電子最相關", "IXIC": "科技股大盤", "NQF": "近 24 小時交易，台股盤中可看", "ESF": "近 24 小時交易",
             "TSM": "1 ADR = 5 股 2330", "VIX": "> 30 恐慌", "N225": "8:00 開盤（早台股 1 小時）", "KS11": "8:00 開盤（早台股 1 小時）",
             "TWD": "數字變小＝台幣升值"}


@st.cache_data(ttl=60, show_spinner=False)
def world_live() -> pd.DataFrame:
    from kosto.sources import world as W
    try:
        return W.quote(WORLD_ORDER)
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


def world_tile_chart(di, spark) -> str:
    """國際盤小卡的圖：有分時用分時（平盤虛線）；沒有就用近 1 月收盤（期初虛線）。"""
    if di is not None:
        html = ui.intraday_mini(di, h=38, labels=False)
        if html:
            return html
    return ui.trend_mini(spark, h=36, labels=False) if spark else ""


def world_snapshot() -> dict:
    """{key: {price, chg, time, spark, live}}；即時抓不到時用研究資料（前一個美股交易日收盤）。"""
    out = {}
    q = world_live()
    for r in q.to_dict("records") if len(q) else []:
        out[r["key"]] = {"price": r["price"], "chg": r["chg"], "time": f"{r['time']:%m/%d %H:%M}", "spark": r["spark"], "live": True,
                         "bar_date": r["bar_date"]}
    W = linkage._world(B)
    for k in W.columns:
        if k in out:
            continue
        s = W[k].dropna()
        s = s[s.diff().fillna(1) != 0] if len(s) > 2 else s       # 去掉對齊造成的重複值
        if len(s) >= 2:
            out[k] = {"price": float(s.iloc[-1]), "chg": float(s.iloc[-1] / s.iloc[-2] - 1), "time": "最近收盤",
                      "spark": s.tail(22).tolist(), "live": False}
    return out


@st.cache_data(show_spinner=False, max_entries=2)
def link_stats(bid) -> dict:
    if RES and RES.get("world") and len(RES["world"].get("overnight", [])):
        return RES["world"]
    return linkage.summary(B)


def overnight_read(sox_chg: float) -> tuple[str, dict, str]:
    """把最近一個美股交易日的費半漲跌，對照歷史上台股大型股隔日的平均表現 → (級距, 統計, 建議)。"""
    ov = link_stats(BID).get("overnight")
    if ov is None or not len(ov) or not ui.ok(sox_chg):
        return "", {}, ""
    k = int(np.searchsorted(linkage.BUCKETS, sox_chg, side="left")) - 1
    k = int(np.clip(k, 0, len(linkage.BUCKET_ZH) - 1))
    lab = linkage.BUCKET_ZH[k]
    row = ov[ov["級距"].astype(str) == lab]
    row = row.iloc[0].to_dict() if len(row) else {}
    if not row:
        return lab, {}, ""
    g, oc, ge, oce = row["台股開盤跳空"], row["開盤到收盤"], row["電子股跳空"], row["電子股盤中"]
    stat = (f"歷史 {int(row['天數'])} 次：台股大型股平均開盤 {ui.pct(g, 2)}（電子 {ui.pct(ge, 2)}），"
            f"開盤→收盤 {ui.pct(oc, 2)}（電子 {ui.pct(oce, 2)}），隔一日 {ui.pct(row['隔一日'], 2)}")
    if k == 0:
        adv = "美股重挫的影響幾乎都在開盤一次反映，盤中平均小幅收斂 → 不要在開盤恐慌賣出；名單上的新買進照常掛在買進區（回測：改收盤買反而較差）。"
    elif k == 4:
        adv = "美股大漲隔天台股開高、盤中平均回落 → 開盤不追價，新買進掛在買進區或等開盤 30 分鐘後分批（回測差異約 +0.5%/年，屬小幅優化）。"
    elif k == 3:
        adv = "開高後盤中平均小幅回落 → 不追開盤，掛買進區即可。"
    elif k == 1:
        adv = "開盤小跌、盤中仍偏弱 → 新買進不必搶開盤，盤中回到買進區分批。"
    else:
        adv = "美股平穩，照計畫執行。"
    if paused():                                                          # v3.50.0 過期時只留歷史統計，不給動作
        adv = "名單暫停；這裡只看歷史統計，不給動作。"
    elif model_cap() <= 0:                                                # 模型待證：只說歷史上會怎樣，不說要怎麼買
        adv = {0: "歷史上影響幾乎都在開盤一次反映，盤中平均小幅收斂；開盤恐慌賣出通常不划算。", 1: "歷史上開盤小跌、盤中仍偏弱。", 2: "美股平穩，歷史上隔天沒有明顯方向。",
               3: "歷史上開高以後，盤中平均小幅回落。", 4: "歷史上開高以後，盤中平均回落；追開盤價通常比較貴。"}[k]
    return lab, {"stat": stat, **row}, adv


@st.cache_data(ttl=600, show_spinner=False)
def world_live_state() -> dict:
    """v2.2.2 最新美股收盤的國際狀態（Yahoo 日線，免金鑰）：週末／盤前打開 App 時，用週五（前一晚）的美股收盤，
    不必等下一次每日研究。欄位與 linkage.world_state 相同（SOX、SOX_ma100、SOX_vs_ma100、SOX_d20、VIX、KS11_d20、TWD_d20）。"""
    from concurrent.futures import ThreadPoolExecutor

    import requests
    from kosto.sources import world as W
    tzs = {"SOX": "America/New_York", "VIX": "America/Chicago", "KS11": "Asia/Seoul", "TWD": "Europe/London"}

    def get(k):
        try:
            NS.guard("yahoo")
            r = requests.get(W.YAHOO + requests.utils.quote(W.SYMBOLS[k], safe=""), params={"range": "1y", "interval": "1d"},
                             headers=W.UA, timeout=6)
            r.raise_for_status()
            m = r.json()["chart"]["result"][0]
            c = pd.Series((m.get("indicators") or {}).get("quote", [{}])[0].get("close") or [],
                          index=pd.to_datetime(m.get("timestamp") or [], unit="s", utc=True), dtype=float).dropna()
            return k, c
        except Exception:  # noqa: BLE001
            return k, pd.Series(dtype=float)
    out = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        for k, c in ex.map(get, list(tzs)):
            if len(c) < 25:
                continue
            out[k] = float(c.iloc[-1])
            out[f"{k}_d1"] = float(c.iloc[-1] / c.iloc[-2] - 1)
            out[f"{k}_d20"] = float(c.iloc[-1] / c.iloc[-21] - 1)
            if k == "SOX":
                out["us_date"] = str(c.index[-1].tz_convert(tzs[k]).date())
                ma = c.rolling(100, min_periods=80).mean()
                if np.isfinite(ma.iloc[-1]):
                    out["SOX_ma100"] = float(ma.iloc[-1])
                    out["SOX_vs_ma100"] = out["SOX"] / out["SOX_ma100"] - 1
    return out if "us_date" in out else {}


def world_state_now() -> dict:
    """研究時的國際狀態，若 Yahoo 已有更新的美股收盤（例如週五晚上 → 週一開盤前）就改用最新的；src＝live／research。"""
    st_ = dict(link_stats(BID).get("state") or {})
    st_["src"] = "research"
    lv = world_live_state()
    if lv and lv.get("us_date", "") >= str(st_.get("date", ""))[:10]:
        st_.update(lv)
        st_["src"] = "live"
        risk = []
        if ui.ok(st_.get("SOX_vs_ma100")) and st_["SOX_vs_ma100"] < 0:
            risk.append("費半跌破百日線")
        if ui.ok(st_.get("VIX")) and st_["VIX"] > 30:
            risk.append("VIX > 30")
        st_["risk"] = risk
    return st_


def world_label(stt: dict) -> str:
    if stt.get("src") == "live":
        return f"{pd.Timestamp(stt['us_date']):%m/%d}（{'一二三四五六日'[pd.Timestamp(stt['us_date']).weekday()]}）美股收盤"
    return "研究時資料"


def risk_light() -> tuple[str, str, list[str]]:
    st_ = world_state_now()
    snap = world_snapshot()
    risk = list(st_.get("risk") or [])
    vix = snap.get("VIX", {}).get("price", st_.get("VIX"))
    if ui.ok(vix) and vix > 30 and "VIX > 30" not in risk:
        risk.append("VIX > 30")
    lvl = "red" if len(risk) >= 2 else ("amber" if risk else "green")
    txt = {"green": "美股環境正常", "amber": "美股轉弱，留意風險", "red": "美股高風險"}[lvl]
    return lvl, txt, risk


USD_KEYS = ("TSM", "NVDA", "TWD", "UMC", "ASX")


def wdig(k, px) -> int:
    """v3.30 國際盤漲跌點的小數位：個股 ADR／匯率兩位；指數萬點以上整數、其餘一位。"""
    if k in USD_KEYS or not ui.ok(px):
        return 2
    return 0 if float(px) >= 10000 else (1 if float(px) >= 100 else 2)


def wchg(k, d) -> str:
    """國際盤（v3.38 統一列法）：價格 ▲漲跌點 (漲跌幅%)；沒有價格時只顯示幅度。"""
    d = d or {}
    return ui.quote(d.get("price"), d.get("chg"), digits=wdig(k, d.get("price")))


@st.cache_data(ttl=30, show_spinner=False, max_entries=4)
def tx_quote(_slot: str) -> dict | None:
    """v3.38 台指期近月（期交所 MIS；日盤／夜盤自動切換；30 秒快取）。"""
    from kosto import taifex as TF
    try:
        return TF.quote(now_tw().tz_localize(None))
    except Exception:  # noqa: BLE001
        return None


def tx_item(cls: str = "kq-item") -> str:
    """一個 bar 項目：台指期 夜盤 22,950 ▲85 (0.37%)。"""
    q = tx_quote(f"{now_tw():%Y%m%d%H%M}")
    if not q or not ui.ok(q.get("last")):
        return ""
    stale = "（延遲）" if (q.get("stale") or 0) > 300 else ""
    return (f"<span class='{cls}'>台指期<span class='kq-sub'>{ui.esc(q['session'])}{stale}</span>"
            f"<b>{ui.quote(q['last'], q['chg'], digits=0)}</b></span>")


def world_strip() -> str:
    """頁首下方的國際盤小條（費半、那指期、台積電ADR、燈號）。"""
    snap = world_snapshot()
    if not snap:
        return ""
    items = []
    ti = tx_item()
    if ti:
        items.append(ti)
    for k, lab in (("SOX", "費半"), ("NQF", "那指期"), ("TSM", "台積ADR"), ("N225", "日經"), ("KS11", "韓股")):
        if k in snap:
            hide = " kq-hide-m" if k in ("N225", "KS11") else ""
            items.append(f"<span class='kq-item{hide}'>{lab}<b>{wchg(k, snap[k])}</b></span>")
    lvl, txt, _ = risk_light()
    return ("<div class='kq-bar' style='padding:7px 14px;margin-top:-4px'>" + "".join(items) + ui.light(lvl, txt) + "</div>")


# ================================================================== header
@st.cache_data(ttl=180, show_spinner=False)
def actions_runs(repo, token):
    try:
        runs = latest_runs(repo, token, 30)                    # v3.28：只看每日流程；排程檢查變多 → 多抓幾筆
        NS.record("github", True)
    except Exception as e:  # noqa: BLE001
        NS.record("github", False, 0, f"{type(e).__name__}: {e}")
        return []
    return [r for r in runs if "全自動" in (r.get("name") or "") or "pipeline" in (r.get("name") or "").lower()] or runs


def data_status() -> tuple[str, str, str, str]:
    """(燈號, 文字, 連結, 滑鼠提示)。v3.34.1：任何意外都只讓燈號變黃，不讓整個 App 掛掉。"""
    try:
        return _data_status()
    except Exception:  # noqa: BLE001
        return "amber", f"資料到 {data_day(B):%m/%d}（更新狀態暫時無法判斷）", "", ""


def _data_status() -> tuple[str, str, str, str]:
    """(燈號, 文字, 連結, 滑鼠提示)：見 kosto/freshness.py。v3.28：看「正在執行」或「最近一次真正的更新」，不看只檢查就結束的那幾次。"""
    runs = actions_runs(REPO, TOKEN) if REPO else []
    run = freshness.pick_run(runs)
    now = pd.Timestamp.now(tz="Asia/Taipei")
    lvl, txt, url = freshness.status(now, data_day(B), run, runs)        # v3.49.2：用資料日，不用每 5 日一次的換股日
    dd = B.meta.get("data_dates") or {}
    if lvl == "green" and dd.get("margin") and dd.get("price"):          # v3.26：依時間說明融資券什麼時候補上、為什麼還沒有
        txt += freshness.margin_note(now, dd["price"], dd["margin"], bool(run and run.get("status") in freshness.RUNNING))
    return lvl, txt, url, freshness.run_desc(run)


TOKEN_HOWTO = """GitHub 的排程常延遲或被略過。設定 **GITHUB_TOKEN** 後：打開 App 時如果發現「該更新卻沒在跑」，App 會**自動**請 GitHub 開始，
頁首也會出現「立即更新」按鈕，GitHub 查詢次數也不會被限制。

1. GitHub 右上角頭像 → **Settings** → 最下面 **Developer settings** → **Personal access tokens → Fine-grained tokens** → **Generate new token**。
2. Repository access 選 **Only select repositories** → 只勾 `{repo}`；Expiration 可選 1 年。
3. Permissions → Repository permissions：**Actions：Read and write**、**Contents：Read-only**（Metadata 會自動是 Read-only）→ Generate，複製那串字。
4. Streamlit（share.streamlit.io）→ 這個 App 的 **⋮ → Settings → Secrets**，加一行：`GITHUB_TOKEN = "剛剛複製的字"` → Save（App 會自動重啟）。

這個權杖只能操作這一個 repo 的自動流程與讀取程式，不能動你的其他 repo；不想用了到 GitHub 刪掉即可。"""


@st.cache_resource
def _dispatch_box() -> dict:
    """v3.28 全部使用者共用：上一次 App 自動補跑的時間（避免很多人同時打開時重複啟動）。"""
    return {"t": None, "why": ""}


def auto_dispatch(lvl: str, txt: str):
    """v3.28 App 自動補跑：有 GITHUB_TOKEN、資料該更新卻沒在跑（freshness.should_dispatch）→ 請 GitHub 開始（帶 check＝先檢查），45 分鐘內最多一次。"""
    if not (TOKEN and REPO):
        return
    now = pd.Timestamp.now(tz="Asia/Taipei")
    dd = B.meta.get("data_dates") or {}
    margin_late = bool(dd.get("margin") and dd.get("price") and dd["margin"] < dd["price"])
    from kosto.sealtime import seal_need
    ok, why = freshness.should_dispatch(now, data_day(B), actions_runs(REPO, TOKEN), margin_late, seal_need(((RES or {}).get("auto") or {}).get("seals"), now))   # v3.49.2：換股日落後不是資料落後；v3.52.0：沒有正式封存也要補跑
    box = _dispatch_box()
    if not ok or (box["t"] is not None and (now - box["t"]).total_seconds() < 45 * 60):
        return
    box["t"], box["why"] = now, why
    for ref in ("main", "master"):
        for inputs in ({"mode": "auto", "check": "true"}, {"mode": "auto"}):         # 舊版流程檔沒有 check → 退回
            try:
                dispatch(REPO, "pipeline.yml", TOKEN, ref=ref, inputs=inputs)
                actions_runs.clear()
                st.toast(f"{why} → 已自動請 GitHub 開始更新（名單約 30～60 分鐘先出）")
                return
            except Exception as e:  # noqa: BLE001
                if "Unexpected inputs" not in str(e) and "check" not in str(e):
                    break


def update_now_row():
    """資料落後時：有 GITHUB_TOKEN → 「立即更新」按鈕；沒有 → 告訴使用者到 GitHub 按 Run workflow。"""
    if not REPO:
        return
    link = f"https://github.com/{REPO}/actions/workflows/pipeline.yml"
    if TOKEN:
        if st.session_state.get("kq_dispatched"):
            st.markdown("<div class='kq-muted'>已啟動自動更新，約 30～60 分鐘完成；完成後重新整理頁面即可。</div>",
                        unsafe_allow_html=True)
            return
        c1, c2 = st.columns([1, 4], vertical_alignment="center")
        if c1.button("立即更新", key="kq_update_now", type="primary"):
            err = None
            for ref in ("main", "master"):
                try:
                    dispatch(REPO, "pipeline.yml", TOKEN, ref=ref, inputs={"mode": "auto"})
                    err = None
                    break
                except Exception as e:  # noqa: BLE001
                    err = e
            if err is None:
                st.session_state["kq_dispatched"] = True
                actions_runs.clear()
                st.toast("已啟動 GitHub 自動更新（約 30～60 分鐘）")
            else:
                c2.warning(f"啟動失敗：{err}。請改到 GitHub 手動執行。")
        c2.markdown(f"<div class='kq-muted'>或到 <a href='{link}' target='_blank'>GitHub Actions</a> 按「Run workflow」。</div>",
                    unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='kq-muted'>手動更新：到 <a href='{link}' target='_blank'>GitHub Actions</a> → 右側「Run workflow」→ 綠色「Run workflow」，"
                    "名單約 30～60 分鐘先出（GitHub 也會每 30 分鐘自動檢查一次）。</div>", unsafe_allow_html=True)
        with st.expander("讓 App 自己補跑（設定一次就好）"):
            st.markdown(TOKEN_HOWTO.format(repo=REPO))


def taiex_now() -> dict:
    out = {}
    if "Q_TAIEX" in B.a and "q_days" in B.meta:
        tx = pd.Series(B.a["Q_TAIEX"], index=pd.DatetimeIndex(B.meta["q_days"])).dropna()
        if len(tx) >= 2:
            out = {"px": float(tx.iloc[-1]), "chg": float(tx.iloc[-1] / tx.iloc[-2] - 1), "date": tx.index[-1], "live": False}
    ph = market_phase()
    if ph in ("盤前試撮", "盤中", "盤後"):
        # v2.5 頁首與「加權指數｜今日走勢」用同一份資料（分時＋證交所最新價合併），不會一個 43,236、一個 43,444
        d = taiex_intraday()
        if d is not None and (not out or pd.Timestamp(d["date"]) > out["date"]) and d["prev"] > 0:
            return {"px": float(d["last"]), "chg": float(d["last"] / d["prev"] - 1), "live": True,
                    "date": pd.Timestamp(d["date"]), "time": f"{d['time']:%H:%M}", "delayed": not d.get("live_point")}
        q, _ = live_quotes((INDEX_CH["加權指數"],))
        if len(q) and ui.ok(q["price"].iloc[0]):
            out = {"px": float(q["price"].iloc[0]), "chg": float(q["chg"].iloc[0]), "live": True,
                   "date": pd.Timestamp.now(tz="Asia/Taipei").normalize().tz_localize(None), "time": q["time"].iloc[0]}
    return out


# ================================================================== v2.1.1 當日分時走勢（平盤線、紅漲綠跌）
def _tw_live() -> bool:
    return market_phase() in ("盤中", "盤前試撮")


def _slot(fast: bool) -> str:
    """快取時間槽：盤中每分鐘更新，其他時間每 10 分鐘。"""
    now = pd.Timestamp.now(tz="Asia/Taipei")
    return f"{now:%Y%m%d%H%M}" if fast else f"{now:%Y%m%d%H}{now.minute // 10}"


@st.cache_data(ttl=1800, show_spinner=False, max_entries=64)
def intraday_raw(syms: tuple, slot: str, interval: str = "2m") -> dict:
    try:
        return IDY.fetch_many(list(syms), interval)
    except Exception:  # noqa: BLE001
        return {}


def tw_intraday(tickers, interval: str = "2m") -> dict:
    """台股個股分時（Yahoo）＋盤中以證交所即時價補最新一點、以官方昨收為平盤。"""
    tk = [t for t in dict.fromkeys(tickers) if t in TIDX]
    if not tk:
        return {}
    sym = {t: IDY.yahoo_symbol(t, BOARDS[TIDX[t]]) for t in tk}
    live = _tw_live()
    raw = intraday_raw(tuple(sorted(set(sym.values()))), _slot(live), interval)
    out = {t: raw.get(s) for t, s in sym.items()}
    if live:
        from kosto.quotehub import merge_track
        q, _ = quotes_for(tk)
        hub = quote_hub()
        for t in tk:
            out[t] = merge_track(out[t], hub.track(channel(t, BOARDS[TIDX[t]])))      # v3.29：補上 Yahoo 延遲的那 20 分鐘
            if len(q) and t in q.index:
                out[t] = IDY.merge_live(out[t], q.loc[t].to_dict())
    return {t: IDY.snap_ticks(d) for t, d in out.items() if d is not None and len(d["v"]) >= 2}


def taiex_intraday() -> dict | None:
    live = _tw_live()
    d = intraday_raw((IDY.TAIEX,), _slot(live), "1m").get(IDY.TAIEX)
    if live:
        from kosto.quotehub import merge_track
        q, _ = live_quotes((INDEX_CH["加權指數"],))
        d = merge_track(d, quote_hub().track(INDEX_CH["加權指數"]))
        if len(q):
            d = IDY.merge_live(d, q.iloc[0].to_dict())
    return d if d is not None and len(d["v"]) >= 2 else None


def world_intraday(keys) -> dict:
    """國際指數／期貨／個股的最近一個交易時段分時（美股晚上盤中每分鐘更新）。"""
    from kosto.sources import world as W
    sym = {k: W.SYMBOLS[k] for k in keys if k in W.SYMBOLS}
    raw = intraday_raw(tuple(sorted(set(sym.values()))), _slot(True), "5m")
    return {k: raw[s] for k, s in sym.items() if s in raw and len(raw[s]["v"]) >= 2}


def intraday_title(d) -> str:
    r = d["last"] / d["prev"] - 1 if d["prev"] else np.nan
    return (f"{IDY.status(d)} <b>{ui.chg(r, px=d['last'], prev=d['prev'])}</b>" if ui.ok(r) else IDY.status(d))   # 個股卡片：依股價級距


def intraday_stats(d, digits: int = 2, unit: str = "") -> str:
    """分時圖上方的數字列：現價、漲跌點與幅度、開高低、振幅、平盤、時間。"""
    f = (lambda x: ui.num(x, digits)) if digits is not None else ui.price
    diff = d["last"] - d["prev"]
    r = diff / d["prev"]
    c = ui.color_of(r)
    arrow = "▲" if diff > 0 else ("▼" if diff < 0 else "")
    amp = (d["high"] - d["low"]) / d["prev"]
    return (f"<div class='kq-istat'><span class='big' style='color:{c}'>{f(d['last'])}</span>"
            f"<span style='color:{c};font-weight:600'>{arrow}{f(abs(diff))}（{r * 100:+.2f}%）</span>"
            f"<span>開 <b>{f(d['open'])}</b></span><span>高 <b style='color:{ui.color_of(d['high'] - d['prev'])}'>{f(d['high'])}</b></span>"
            f"<span>低 <b style='color:{ui.color_of(d['low'] - d['prev'])}'>{f(d['low'])}</b></span>"
            f"<span>振幅 <b>{amp * 100:.2f}%</b></span><span>平盤 <b>{f(d['prev'])}</b></span>"
            f"<span>{ui.esc(IDY.status(d))}{unit}</span></div>")


def intraday_chart(d, key: str, height: int = 250, digits: int = 2, volume: bool = True, snap: bool = False, events=None, vwap=None):
    from kosto.charts import intraday_figure
    st.plotly_chart(intraday_figure(d, height=height, dark=DARK, digits=digits, volume=volume, snap=snap, events=events, vwap=vwap),
                    width="stretch", theme=None, key=key, config={"displaylogo": False, "displayModeBar": False, "scrollZoom": False})


def intraday_events(t: str, d, q=None) -> list:
    """v3.43 盤中即時訊號（第一次成立的時間）。q＝證交所即時報價表（有的話用它的累計量）。"""
    if d is None or t not in TIDX:
        return []
    try:
        lv = ISG.levels(raw_frame(BID, TIDX[t]), d.get("date"), d.get("prev"))
        lvol = None
        if q is not None and len(q) and t in q.index and "volume" in q.columns:
            lvol = float(q.loc[t, "volume"]) if ui.ok(q.loc[t, "volume"]) else None
        return ISG.events(d, lv, lvol)
    except Exception:  # noqa: BLE001
        return []


def mini_digits(name, d):
    """小分時列的漲跌點小數位：台股個股（名稱以代號開頭）依股價級距，指數／期貨萬點以上整數。"""
    if str(name)[:4].isdigit():
        return None
    return 0 if d['last'] >= 10000 else 2


def mini_rows(rows) -> str:
    """[(名稱, 分時資料, 補充)] → 一列一檔的小分時圖清單。"""
    out = []
    for name, d, extra in rows:
        if d is None:
            continue
        r = d["last"] / d["prev"] - 1
        out.append(f"<div class='kq-imini'><span class='n' title='{ui.esc(name)}'>{ui.esc(name)}</span>"
                   f"<span class='g'>{ui.intraday_mini(d, h=30, labels=False)}</span>"
                   f"<span class='c'>{ui.chg(r, px=d['last'], prev=d['prev'], digits=mini_digits(name, d))}</span></div>"
                   + (f"<div class='kq-muted' style='margin:-4px 0 4px'>{extra}</div>" if extra else ""))
    return "".join(out)


PAUSE_NOTE = {                                                           # v3.50.0 資料過期時，每一頁各說清楚「這一頁還能看什麼、不能做什麼」
    "score": "以下是當時的名次，只供回顧；今天不排名、不給追價上限。", "rebound": "以下是當時通過三道門檻的股票，只供回顧。", "screens": "線型是用當時的收盤算的，今天可能已經不成立。",
    "stock": "走勢、籌碼與估值都是當時的數字；今天不排名、不給價位。", "alloc": "股數用當時的收盤價換算，只能試算，不要照著下單。", "etf": "總報酬、配息與排名都算到當時為止。",
    "live": "買進區與警戒價是用當時的資料算的，已經停用；這裡只看即時漲跌。", "insight": "盤勢燈號、環境卡與分批計畫都是當時的判斷，今天不適用。", "market": "三大法人、融資與漲跌家數都是當時的數字。",
    "world": "沒有即時來源的項目是當時的收盤；開盤前判讀只留歷史統計。", "chain": "族群強弱算到當時為止；即時欄位要等來源開啟。"}
YAHOO_PAGES = {"home", "daily", "sync", "flash", "live", "insight", "market", "world", "chain", "us", "stock"}      # v3.50.0 用得到分時或國際行情的頁面才提醒


def safe_value(fn, *a):
    """開版上的數字是加分項：算不出來就不放，不讓頁首出錯。"""
    try:
        return fn(*a)
    except Exception:  # noqa: BLE001
        return None


def page_head(k: str) -> tuple[str | None, str | None]:
    """要跟著資料狀態改寫的標題與前言（沒有就用 openers 的原文）。"""
    d = data_day(B)
    if k == "picks":
        return f"{d:%m/%d} 的名單", (f"{pause_word()}這份是 {d:%m/%d} 收盤後選出的，只供回顧；價位收在第四章「價位回顧」。" if paused() else None)
    if k == "score" and paused():
        return None, f"{pause_word()}這裡是 {d:%m/%d} 的名次。基本面、營收、籌碼、技術、國際連動分族計分；沒有通過歷史留出測試，只排名次，不寫勝率。"
    return None, None


def page_number(k: str) -> tuple[str, str, str] | None:
    """v3.50.0 每一頁最重要的一個數字：（數字, 單位, 說明）。難看的數字一樣放最大；沒有可靠來源就回傳 None。"""
    now, d = now_tpe(), data_day(B)
    v = cap_state().get("mid") or {}
    if k == "daily":
        return f"{now:%m/%d}", f"星期{'一二三四五六日'[now.weekday()]}", "今天這一份"
    if k == "sync":
        return "24", "小時", "台北與紐約，攤在同一條時間軸上"
    if k == "live":
        from kosto import loop as LP_
        if market_phase() != "盤中":
            nx = pd.Timestamp(LP_.next_trading(now.date()) if not (LP_.is_trading(now.date()) and now.hour < 9) else now.date())
            return f"{nx:%m/%d}", "09:00", "下一次開盤"
        return f"{now:%H:%M}", "", "盤中；只看成交時間夠新的價格"
    if k in ("market", "insight"):
        if k == "insight":
            x = np.asarray(B.a["MKT_DAILY"], float)[-1][-1]
            return (f"{x:.0%}", "", f"{d:%m/%d} 站在季線上的家數比例") if np.isfinite(x) and 0 <= x <= 1 else None
        x = taiex_dev()
        return (f"{x:+.1%}", "", f"加權指數離 240 日均線（{d:%m/%d} 收盤）") if x is not None else None
    if k == "world":
        q = world_snapshot().get("VIX") or {}
        return (f"{q['price']:.1f}", "", "恐慌指數 VIX，25 以上算緊張") if q.get("price") else None
    if k == "chain":
        from kosto import supply as SU
        return str(len(SU.SUBGROUPS)), "個族群", "從材料到整櫃伺服器"
    if k == "picks":
        n = len(latest("mid").get("picks") or [])
        return str(n), "檔", "中線名單" + ("（已暫停）" if paused() and not data_wait() else "")
    if k == "score":
        from kosto import composite as CM
        n = sum(len(x) for x in CM.family_index(B, "mid").values())
        return str(n), "個因子", f"分 {len(CM.family_index(B, 'mid'))} 族；沒有通過歷史留出測試"
    if k == "screens":
        return str(len(SC.SCREENS)), "種", "線型與策略，每一種都附全市場回測"
    if k == "rebound":
        x = rebound_data(BID, True, True)["funnel"]
        return str(int(x.get("drop_q_g_b", 0))), "檔", f"{d:%m/%d} 收盤同時跨過每一道門檻"
    if k == "stock":
        return f"{int(np.asarray(B.a['TRADE'][-1], bool).sum()):,}", "檔", f"{d:%m/%d} 有成交、可以查的股票"
    if k == "us":
        return None                                                    # v3.57.0 數字改放重點列（page_keys）
    if k == "etf":
        return str(len(B.meta.get("etf_table") or [])), "檔", "有資料可以比的 ETF"
    if k == "alloc":
        return (f"{v['addable']:.0%}", "", "此刻可以因為模型而新增的部位") if v else None
    if k == "validate":
        return (f"{v['ev']['n']}/{v['ev']['need']}", "", "中線不重疊的到期名單；滿了才判斷") if v else None
    if k == "arena":
        z = ((RES or {}).get("rc20") or {}).get("h") or {}
        return (f"{sum(x['tried'] for x in z.values()):,}", "種", "三個期間一共試過；全部留下紀錄，包括沒過的") if z else None
    if k == "history":
        from kosto import history_page as HP
        w = remote_json("rc21.json")
        if w and not w.get("synthetic"):
            return f"{w['signal_days']:,}", "天", "每一個交易日都重選過一次"
        return f"{HP.real().get('trading_days', 0):,}", "天", "真的跑過的歷史，逐日算過"
    if k == "autopilot":
        cs = (remote_json("autopilot.json") or {}).get("checks") or []
        return (f"{sum(c['ok'] for c in cs)}/{len(cs)}", "項", "該有的東西都在") if cs else None
    if k == "health":
        n = len(_lag_days(d))
        return str(n), "個交易日", "研究資料落後" if n else "研究資料是最新的"
    if k == "lab":
        return str(len(_registry_lines())), "條", "現行登錄的試驗線，全部計入多重比較"
    if k == "guide":
        return "4", "個時段", "收盤後、開盤前、盤中、定期檢查"
    return None


def page_keys(k: str) -> list[tuple]:
    """v3.57.0 每一頁最上面的三個重點：（大字, 一句話[, 連結, 等級]）。只寫這一頁算得出來的事實；拿不到就少一格，不補話。"""
    pp = lambda v, d=1: DK.sg(100 * v, d)                                                            # noqa: E731
    lv = lambda v: "up" if v > 0 else "dn" if v < 0 else ""                                          # noqa: E731
    if k in ("market", "insight"):
        x, b, (df, _) = taiex_dev(), float(np.asarray(B.a["MKT_DAILY"], float)[-1][-1]), market_frame(BID)
        out = [(RD.pct(x), "加權指數離一年平均線", "", lv(x))] if x is not None else []
        if np.isfinite(b) and 0 <= b <= 1:
            out.append((f"{b:.0%}", "的股票站在季線上；過半算健康", "", "" if b >= .5 else "hot"))
        if k == "insight":                                                # 外資與融資下面的卡片就有，不重複
            return out
        if "foreign" in df and df["foreign"].notna().any():
            f5 = float(df["foreign"].tail(5).sum())
            out.append((f"{f5:+,.0f}<small>億</small>".replace("-", "−"), "外資近 5 日買賣超", "", lv(f5)))
        if "mlots" in df and len(df) > 11 and ui.ok(df["mlots"].iloc[-1]) and ui.ok(df["mlots"].iloc[-11]):
            m = df["mlots"].iloc[-1] / df["mlots"].iloc[-11] - 1
            out.append((RD.pct(m), "融資 10 日增減；大增代表散戶追價", "", "hot" if m > .05 else ""))
        return out
    if k == "world":
        s = world_snapshot()
        return [(RD.pct(s[q]["chg"], 2), f"{zh}，{w}", "", lv(s[q]["chg"])) for q, zh, w in (("SOX", "費半", "和台灣電子股最同步"), ("NQF", "那指期", "現在還在動的那一個"), ("TSM", "台積電 ADR", "隔天台積電開盤的參考")) if q in s and ui.ok(s[q].get("chg"))]
    if k == "score":
        return [("只排名次", "比誰高誰低，不是勝率"), ("沒通過", "歷史留出測試沒過，正式名單不用它", "./validate", "hot"), ("兩套規則", "和今日選股的分數不能直接比", "./picks")]
    if k == "rebound":
        n = int(rebound_data(BID, True, True)["funnel"].get("drop_q_g_b", 0))
        return [(f"{n}<small>檔</small>", "今天三個條件都過"), ("品質", "會賺錢、營收沒衰退"), ("跌深＋反彈", "跌得夠多，而且已經從低點往上")]
    if k == "us":
        from kosto.us import leaders as LD
        r = LD.research()
        return [("先看 ETF", "主力放標普 500 或那斯達克 100，最省事也最難輸"), (f"{r.get('passed', 0)}／{r.get('tests', 0)}", "種挑個股的規則贏過指數", "", "hot"), ("想挑個股", "從標普 500、那斯達克 200、費半的龍頭裡挑")]
    if k == "etf":
        t = pd.DataFrame(B.meta.get("etf_table") or [])
        out = []
        if len(t) and "1年" in t:
            x = t[t["1年"].notna()]
            q, z = x.sort_values("1年").iloc[-1], x[x["ticker"].astype(str) == "0050"]
            out = [(RD.pct(float(q["1年"]), 0), f"近一年總報酬最高：{ui.esc(q['ticker'])} {ui.esc(q['name'])}", "", "up")]
            if len(z):
                out.append((RD.pct(float(z["1年"].iloc[0]), 0), "同期 0050，拿來當標準", "", lv(float(z["1年"].iloc[0]))))
        return out + [("總報酬", "配息已經算進去；配息率高不等於賺得多")]
    if k == "alloc":
        g = cap_state().get("mid") or {}
        return [(f"{g.get('addable', 0):.0%}", f"此刻能因為模型多買多少；卡在{ui.esc(g.get('stop') or '六關都過')}", "./validate", "" if g.get("addable") else "hot"), (f"{100 * round_trip_cost():.2f}%", "買進再賣出一次的成本"), ("零股", "金額不夠一張時，換算成幾股")]
    if k == "validate":
        out, nv = [], (live_data(BID) or {}).get("lists") or {}
        for h in ("short", "mid", "long"):
            n, g = nv.get(h) or {}, (cap_state().get(h) or {}).get("ev") or {}
            zh = HZ[h].split("(")[0].split("（")[0]
            out.append((f"{pp(n['m_net'])}<small>點</small>" if n.get("comparable") and ui.ok(n.get("m_net")) else "待證", f"{zh}到期名單平均比 0050（扣成本），不重疊 {g.get('n', 0)}／{g.get('need', 12)} 份", "", ""))
        return out
    if k == "arena":
        z = (RES or {}).get("rc20") or {}
        v = z.get("verdict") or {}
        ok_ = sum(1 for x in v.values() if x.get("action") != "KEEP_CONTROL")
        return [(f"{ok_}／{len(v)}", "個期間有新組合通過；沒通過就維持現行模型"), (f"{sum(x.get('tried', 0) for x in (z.get('h') or {}).values()):,}<small>種</small>", "試過的組合，沒過的也留著"), ("扣成本", "手續費、稅、滑價、買不到都算進去")] if v else []
    if k == "health":
        n, now = len(_lag_days(data_day(B))), now_tpe()
        s = seal_info() if RES else {}
        return [("最新" if not n else f"落後 {n} 天", f"研究資料到 {data_day(B):%m/%d}", "", "hot" if n else ""), (str(s.get("official") or "–")[5:].replace("-", "/") or "–", "最近一次開盤前正式封存"), (next_check(), "下一次檢查新資料")]
    if k == "lab":
        return [("證據都在這裡", "回測、因子、報告、成交對帳"), (f"{len(_registry_lines())}<small>條</small>", "正在記錄的試驗線，沒過的不刪"), ("給想查細節的人", "平常看總覽和今日選股就夠了", "./home")]
    if k == "screens":
        rw, ct = (screens_stats() or {}).get("rows") or {}, (screens_latest(BID) or {}).get("counts") or {}
        if not rw:
            return []
        good = sorted((q for q in rw if SV.word(rw[q])[1] == "ok"), key=lambda q: -abs(rw[q].get("ex20") or 0))
        hot = max(ct, key=ct.get) if ct else ""
        return [(f"{len(good)}／{len(rw)}", "種過去兩年說得準；其餘多半像擲硬幣", "", "" if good else "hot"), *([(ui.esc(SV.name(good[0])), f"說得最準的一種，今天 {ct.get(good[0], 0)} 檔符合", f"./screens?k={good[0]}")] if good else []),
                *([(f"{ct[hot]}<small>檔</small>", f"今天最多股票符合的是「{ui.esc(SV.name(hot))}」", f"./screens?k={hot}")] if hot else [])]
    if k == "chain":
        rs = (pulse_data(BID) or {}).get("rows") or []
        if not rs:
            return []
        jump = lambda r: (r["path"][-2] or 99) - r["path"][-1] if len(r["path"]) > 1 and r["path"][-1] else -99                 # noqa: E731
        up, co = max(rs, key=jump), rs[-1]
        return [(ui.esc(HV_short(rs[0]["name"])), f"現在最熱，熱度 {rs[0]['heat']:.0f}，滿分 100", f"./chain?f={rs[0]['id']}"), (ui.esc(HV_short(up["name"])), f"這週名次跳最多：第 {up['path'][-2]} 名到第 {up['path'][-1]} 名" if jump(up) > 0 else "這週名次沒有大變動", f"./chain?f={up['id']}"),
                (ui.esc(HV_short(co["name"])), f"現在最冷，{len(rs)} 群裡最後一名", f"./chain?f={co['id']}")]
    if k == "guide":
        return [("收盤後", "看名單換了誰、為什麼", "./picks"), ("開盤前", "看開盤報：美股、可能怎麼開", "./daily"), ("盤中", "只看價位，不改名單", "./live")]
    if k == "flash":
        e = EVT.next_event(now_tpe()) or {}
        return [("1%", "指數 10 分鐘內動這麼多才提醒"), ("2%", "算重大，會排在最前面", "", "hot")] + ([(f"{pd.Timestamp(e['t']).tz_convert('Asia/Taipei'):%m/%d %H:%M}", f"下一件大事：{ui.esc(e['name'])}")] if e.get("t") is not None else [])
    if k == "live":
        return [("20 秒", "超過就不算即時，價格自動撤下"), ("只看位置", "在買進區、太高、還是跌破"), ("不改名單", "盤中不重新選股", "./picks")]
    if k == "sync":
        return [("同一條時間", "台股、夜盤、美股期貨都換成台北時間"), ("誰先動", "看美股期貨有沒有領先"), ("差多少", "漲跌都用前一次收盤當起點")]
    return []


def HV_short(x: str) -> str:
    from kosto import hotview as HV
    return HV.short(x, 10)


def _registry_lines() -> list[dict]:
    from kosto import loop as LP_
    return [r for r in LP_.load_registry() if r.get("counts_toward_N") and r.get("kind") == "line"]


def header(world: bool = True):
    """頁首：加權指數、研究資料日與更新燈號、國際盤。v3.26：盤中與試撮時段自動更新（只重畫頁首；v3.29 每 15 秒）。"""
    live = market_phase() in ("盤中", "盤前試撮")

    @st.fragment(run_every=15 if live else None)
    def bar():
        stale_guard()
        st.markdown(header_html(world), unsafe_allow_html=True)
    bar()
    cur = globals().get("CUR_PAGE", "home") or "home"
    if cur in OPN.PAGES and cur != "picks":                              # v3.52.0 一行頁名＋一句話＋一個數字；首頁與今日選股直接寫結論（today_status、picks_head）
        nv = safe_value(page_number, cur)
        ti, le = safe_value(page_head, cur) or (None, None)
        st.markdown(OPN.html(cur, num=LS.number(*nv) if nv else "", title=ti, lead=le, dept=zone_of(cur)) + KY.strip(safe_value(page_keys, cur) or []), unsafe_allow_html=True)
    if cur in PAUSE_NOTE and paused():
        st.markdown(f"<div class='kq-pause'><b>{f'{now_tpe():%m/%d} 的資料整理中，這是 {data_day(B):%m/%d} 的定版' if data_wait() else f'資料截至 {data_day(B):%m/%d}'}</b><span>{PAUSE_NOTE[cur]}</span></div>", unsafe_allow_html=True)
    if cur != "home":
        header_tail(cur, live)


def header_tail(cur: str, live: bool = False):
    """頁首的次要列：資料來源授權提醒（只在真的用到的頁面）、快訊列與顯示設定、每日研究沒更新時的補救。v3.50.0 首頁放在封面之後。"""
    if live:                                                            # v3.49.6 提示到期看門狗：回到前景、離線、逾時都先撤下
        import streamlit.components.v1 as components
        components.html(ui.EXPIRY_JS, height=0)
    if cur in YAHOO_PAGES and (cur != "home" or live) and not NS.source_ok("yahoo") and not st.session_state.get("kq_src_hide"):      # v3.56.0 首頁只有盤中打開價位區時才提醒
        st.markdown("<div class='kq-muted keep' style='margin:-2px 0 8px'>美股與國際行情還沒開啟（來源 Yahoo）。<a href='./health' target='_self'>到系統狀態開啟</a></div>", unsafe_allow_html=True)      # v3.57.0 縮成一句
    with st.container(key="kq_fl" if cur not in ("home", "health", "guide") else "kq_fl0"):       # v3.51.0 手機只在首頁常駐；其他頁有急漲急跌才出現，把第一屏留給內容
        flash_header()                                                  # v3.33 即時快訊列＋顯示設定
    lvl, txt, url, tip = data_status()
    late_margin = lvl == "green" and ("還沒補上" in txt or "待補" in txt)
    auto_dispatch(lvl, txt)                                             # v3.28：有權杖時，該更新卻沒在跑 → 自動請 GitHub 開始
    if lvl == "red" or late_margin:
        update_now_row()
    if lvl != "green" and REPO:
        rr = [r for r in freshness.run_rows(actions_runs(REPO, TOKEN))]
        if rr:
            with st.expander("最近幾次自動更新（研究資料為什麼還沒更新？）"):
                lr = (cached_status(REPO, TOKEN) or {}).get("last_run")
                if lr:
                    st.markdown(f"<div class='kq-muted'><b>上一次真正的更新</b>：{ui.esc(freshness.timing_text(lr))}</div>", unsafe_allow_html=True)
                real = [r for r in rr if not (r["result"] == "成功" and r["minutes"] is not None and r["minutes"] < 4)]
                n_chk = len(rr) - len(real)
                rows = [[ui.esc(r["start"]), ui.esc(r["event"]),
                         f"<b style='color:{ui.BULL if r['result'] == '成功' else ui.BEAR if r['result'] == '失敗' else 'inherit'}'>{ui.esc(r['result'])}</b>",
                         f"{r['minutes']} 分" if r["minutes"] is not None else "–",
                         f"<a href='{ui.esc(r['url'])}' target='_blank' rel='noopener'>看細節</a>" if r["url"] else ""] for r in real[:10]]
                st.markdown(ui.table(["開始（台北）", "觸發", "結果", "耗時", "GitHub"], rows, left=(0, 1)), unsafe_allow_html=True)
                st.caption((f"另有 {n_chk} 次排程檢查（沒有新資料或已有更新在跑，1 分鐘內結束）。" if n_chk else "")
                           + "每個交易日 15:13 起每 30 分鐘檢查（21:07 起每 20 分鐘），有新資料才真正更新；名單算完先發布，選用研究之後再補。"
                           "這裡完全沒有 15:13 之後的紀錄＝GitHub 沒有觸發排程（設定 GITHUB_TOKEN 後 App 會自動補跑）。"
                           "連續「失敗」：點「看細節」→ 紅色 ✗ 的步驟看錯誤訊息；「成功」但資料日沒前進：多半是資料源（證交所）當天沒有給資料。")


def seal_badge(res: dict | None = None) -> str:
    """v3.49.3 時點來源徽章（同儕審查建議）：這份結果是 23:00 後的正式封存，還是收盤後的試算（不進驗效）。"""
    res = RES if res is None else res
    try:
        lp = (res or {}).get("loop") or {}
        sl = lp.get("seal") or {}
        day = str(sl.get("data_asof") or "")[5:].replace("-", "/")
        if lp.get("role") in ("official", "official_partial") and sl.get("kind") == "sealed_2300":
            tip = "台北 23:00 後資料定版的那一次每日研究，已寫入封存鏈" + ("（資料不完整）" if lp.get("role") == "official_partial" else "")
            return f"<span class='kq-src ok' title='{tip}'>● 正式封存 {ui.esc(day)}</span>"
        if sl:
            return ("<span class='kq-src prev' title='收盤後、23:00 前的結果；之後可能再更新，不列入前瞻驗效'>"
                    f"◐ 收盤試算 {ui.esc(day)}・不進驗效</span>")
    except Exception:  # noqa: BLE001
        pass
    return ""


def header_html(world: bool = True) -> str:
    ph = market_phase()
    now = pd.Timestamp.now(tz="Asia/Taipei")
    tx = taiex_now()
    wk = "一二三四五六日"[now.weekday()]
    html = ["<div class='kq-bar kq-top'>"                                  # v3.52.0 識別移到選單列（st.logo），刊頭只留一行行情
            # v3.51.0 手機刊頭固定五件事（RC17 8.3）：市場、時間、資料日、來源、狀態；狀態在下面的四格裡，不再重複
            + f"<div class='kq-meta'><b>台股</b><span>{now:%m/%d}（{wk}）{ph} {now:%H:%M}</span><span>資料 <b>{data_day(B):%m/%d}</b></span>" + ("<span class='kq-pill bad'>示範資料</span>" if B.meta.get("synthetic") else "<span>證交所／櫃買</span>") + "</div><div class='kq-tick'>"]
    if tx:
        tag = (("延遲" if tx.get("delayed") and ph == "盤中" else "即時") if ph in ("盤中", "盤前試撮") else "今日收盤") \
            if tx.get("live") else "" if pd.Timestamp(tx["date"]).date() == pd.Timestamp(data_day(B)).date() else f"{tx['date']:%m/%d} 收盤"          # 旁邊就是研究資料日，同一天不重複寫
        html.append(f"<span class='kq-item'>加權<b>{tx['px']:,.0f}</b> {ui.chg(tx['chg'], px=tx['px'], digits=0)}" + (f" <span class='kq-sub'>{tag}</span>" if tag else "") + "</span>")
    lvl, txt, url, tip = data_status()
    st_html = ui.light(lvl, txt)
    if url:
        st_html = (f"<a href='{url}' target='_blank' rel='noopener' title='{ui.esc(tip)}' style='text-decoration:none'>"
                   f"{st_html}</a>")
    _sg = pd.Timestamp(B.sig_dates[-1])
    html.append(f"<span class='kq-item'>研究資料日<b>{data_day(B):%m/%d}</b>"
                + (f"<span class='kq-sub'>（名單 {_sg:%m/%d}）</span>" if _sg < data_day(B) else "") + "</span>")
    try:                                                                  # v3.50.0 第一眼只給一個狀態；其他燈號收進「狀態細節」（RC16 T12）
        _g = front_gate()
        html.append(f"<a class='kq-st {_g['mode']}' href='./health' target='_self' title='{ui.esc(_g['why'])}'>{COVER_HEAD[_g['mode']]}</a>")
    except Exception:  # noqa: BLE001
        pass
    more, at = [(f"<span class='kq-small'>{st_html}</span> " + seal_badge())], len(html)
    html.append("")                                                       # 狀態細節的位置：緊跟在唯一的狀態後面
    try:                                                                  # v3.49.1：正式封存停滯 → 頂端提示（點進實績閉環）
        _chain = ((RES or {}).get("auto") or {}).get("seals") or []
        if _chain:
            from kosto import loop as _LP
            _stl = _LP.stale_status(_chain, now)
            if _stl["stale"]:
                more.append(f"<a href='./lab?tab=loop' target='_self' style='text-decoration:none'><span class='kq-pill bad'>"
                            f"資料停滯：{ui.esc(_stl['expected'])} 尚無正式封存</span></a>")
    except Exception:  # noqa: BLE001
        pass
    if world:
        snap = world_snapshot()
        ti = tx_item("kq-item kq-hide-m")                               # v3.38 台指期（日盤／夜盤）
        if ti:
            html.append(ti)
        for k, lab in (("SOX", "費半"), ("NQF", "那指期"), ("TSM", "台積ADR")):
            if k in snap:
                html.append(f"<span class='kq-item kq-hide-m'>{lab}<b>{wchg(k, snap[k])}</b></span>")   # v3.38 統一列法：價格 ▲點 (%)
        rl, rt, _ = risk_light()
        more.append(f"<span class='kq-small'>{ui.light(rl, rt)}</span>")
    if ph in ("盤中", "盤前試撮"):                                       # v3.29 報價是不是即時（幾秒前更新、有沒有被證交所擋）
        from kosto.quotehub import status_text
        ql, qt = status_text(quote_hub().health(), True)
        if qt:
            html.append(f"<span class='kq-small'>{ui.light(ql, qt)}</span>")
    html.append(f"<span class='kq-pill{' y' if ph in ('盤中', '盤前試撮') else ''}' style='margin-left:auto'>{ph} {now:%H:%M}</span>")
    if B.meta.get("synthetic"):
        html.append("<span class='kq-pill bad'>示範資料</span>")
    html[at] = "<details class='kq-more'><summary>狀態細節</summary><div>" + "".join(f"<div>{x}</div>" for x in more if x) + "</div></details>"
    html.append("</div>" + (safe_value(phone_answer) or "") + "</div>")
    return "".join(html) + quick_nav() + tab_bar()


def phone_answer() -> str:
    """手機刊頭下的四格答案（寬度 ≤760px 才顯示）。看盤、國際盤這類和名單無關的頁面不放。"""
    cur = globals().get("CUR_PAGE", "home") or "home"
    return RO.answer(*answer_cells()) if zone_of(cur) in ("總覽", "找標的", "持有", "驗效") and cur not in ("home", "picks") else ""      # v3.52.0 這兩頁的頁首已經有同樣的四格


QNAV = [("home", "總覽"), ("daily", "開盤報"), ("picks", "今日選股"), ("score", "評分"), ("screens", "線型"), ("rebound", "反彈"), ("stock", "個股"), ("us", "美股"),
        ("sync", "台美同步"), ("flash", "快訊"), ("live", "盤中"), ("insight", "盤勢"), ("market", "大盤"), ("world", "國際"), ("chain", "產業鏈"),
        ("etf", "ETF"), ("alloc", "配置"), ("validate", "驗證"), ("history", "歷史"), ("autopilot", "自動"), ("arena", "競爭"), ("health", "系統"), ("lab", "研究室"), ("guide", "指南")]      # v3.49.9 純文字，不用表情符號


TABBAR = [("home", "總覽"), ("picks", "找標的"), ("alloc", "持有"), ("validate", "驗效"), ("market", "資料")]      # v3.50.0 手機底部＝五區（RC16 T14）
ZONES = {"總覽": ("home", "daily"), "找標的": ("picks", "stock", "score", "screens", "rebound", "us", "chain"), "持有": ("alloc", "etf", "live"), "驗效": ("validate", "history", "autopilot", "arena", "lab"),
         "資料": ("market", "insight", "world", "sync", "flash", "health", "guide")}


def zone_of(k: str) -> str:
    return next((z for z, ks in ZONES.items() if k in ks), "總覽")


def five_zones(groups: dict) -> dict:
    """把每一頁重新分到五區；頁面本身與網址都不變。漏分的頁面放到最後一區，不會不見。"""
    by = {(p.url_path or "home"): p for ps in groups.values() for p in ps}
    out = {z: [by.pop(k) for k in ks if k in by] for z, ks in ZONES.items()}
    out["資料"] += list(by.values())
    return out


def tab_bar() -> str:
    """v3.33 手機底部分頁列（寬度 ≤760px 才顯示，像 App 一樣固定在螢幕下方）。"""
    cur = zone_of(globals().get("CUR_PAGE", "home") or "home")
    return ("<nav class='kq-tabbar'>" + "".join(
        f"<a class='{'on' if zone_of(k) == cur else ''}' href='./{'' if k == 'home' else k}' target='_self'><i>{PL.icon(k)}</i><span>{nm}</span></a>"
        for k, nm in TABBAR) + "</nav>")


def quick_nav() -> str:
    """v2.2.2 手機／平板快速切換頁面（寬度 ≤1100px 才顯示；電腦用上方選單）：可左右滑動，目前頁面反白。"""
    cur = globals().get("CUR_PAGE", "home") or "home"
    z, name = zone_of(cur), dict(QNAV)
    first = {v[0]: k for k, v in ZONES.items()}
    return ("<nav class='kq-qnav z'>" + "".join(f"<a class='{'on' if nm == z else ''}' href='./{'' if k == 'home' else k}' target='_self'>{nm}</a>" for k, nm in first.items()) + "</nav>"
            "<nav class='kq-qnav'>" + "".join(f"<a class='{'on' if k == cur else ''}' href='./{'' if k == 'home' else k}' target='_self'>{name[k]}</a>" for k in ZONES[z]) + "</nav>")      # v3.50.0 平板第一列五區、第二列這一區的頁面；手機的五區在底部


# ================================================================== stock view (chart + plan + chips)
MA_OPTS = {5: "週線 5", 10: "10日", 20: "月線 20", 40: "中期 40", 60: "季線 60", 120: "半年線 120", 240: "年線 240"}
IND_OPTS = {"boll": "布林通道", "volume": "成交量", "power": "多空力道", "kd": "KD", "macd": "MACD", "inst": "三大法人", "margin": "融資券",
            "holders": "大戶持股"}
RANGE = {"3個月": 66, "6個月": 130, "1年": 250, "2年": 500}
PERIOD = {"D": "日K", "W": "週K", "M": "月K"}


def rev_bars(rv: pd.DataFrame, n=13) -> str:
    """近 13 個月營收柱狀圖（紅＝年增、綠＝年減）。"""
    if rv is None or not len(rv):
        return ""
    r = rv.tail(n)
    mx = float(r["rev"].max()) or 1.0
    W, H, bw = 330, 84, 330 / len(r)
    bars = []
    for k, (per, x) in enumerate(r.iterrows()):
        hh = max(2.0, float(x["rev"]) / mx * (H - 24))
        col = ui.UP if ui.ok(x["yoy"]) and x["yoy"] > 0 else (ui.DOWN if ui.ok(x["yoy"]) else ui.FLAT)
        bars.append(f"<rect x='{k * bw + 2.5:.1f}' y='{H - 19 - hh:.1f}' width='{bw - 5:.1f}' height='{hh:.1f}' rx='2.5' fill='{col}' "
                    f"fill-opacity='.82'><title>{per.year}/{per.month:02d} {x['rev']:,.1f} 億 年增 {x['yoy'] if ui.ok(x['yoy']) else 0:+.0%}</title></rect>")
        if k in (0, len(r) - 1) or per.month == 1 and 1 < k < len(r) - 2:
            bars.append(f"<text x='{2.5 if k == 0 else W - 2.5 if k == len(r) - 1 else k * bw + bw / 2:.1f}' y='{H - 3}' font-size='12.5' fill='currentColor' "
                        f"text-anchor='{'start' if k == 0 else 'end' if k == len(r) - 1 else 'middle'}'>{f'{per.year} 年 1 月' if per.month == 1 and 1 < k < len(r) - 2 else f'{per.month} 月'}</text>")
    return (f"<div class='kq-muted' style='margin:6px 0 2px'>近 {len(r)} 個月營收（紅＝年增、綠＝年減）</div>"
            f"<svg viewBox='0 0 {W} {H}' role='img' aria-label='近 {len(r)} 個月營收' style='display:block;width:100%;max-width:440px;height:auto;color:var(--muted)'>{''.join(bars)}</svg>")


def brief_html(j) -> str:
    from kosto import brief as brieflib
    try:
        b = brieflib.brief(B, j)
    except Exception:  # noqa: BLE001
        return ""
    out = f"<div style='margin-bottom:6px'>{ui.tone_badge(b['tone'])} <b style='color:var(--strong)'>{ui.esc(b['title'])}</b></div>"
    lines = [f"<span style='color:var(--accent)'>＋</span> {ui.esc(x)}" for x in b["good"]] + \
            [f"<span style='color:var(--warn)'>－</span> {ui.esc(x)}" for x in b["bad"]]
    if lines:
        out += "<div style='font-size:13px;line-height:1.75'>" + "<br>".join(lines) + "</div>"
    out += rev_bars(b["rev"])
    lk = "　".join(f"<a href='{u}' target='_blank' rel='noopener'>{ui.esc(n)}</a>"
                  for n, u in brieflib.links(B.tickers[j], BOARDS[j], CH.get(B.tickers[j])))
    out += (f"<div class='kq-muted' style='margin-top:6px'>以上由月營收、每季財報、估值自動整理；"
            f"法說會展望與新聞請看：{lk}</div>")
    return out


def fundamentals_html(j) -> str:
    if "LATEST_RAW" not in B.a:
        return ""
    raw = B.a["LATEST_RAW"][j]

    def g(f):
        k = FIDX.get(f)
        return float(raw[k]) if k is not None and np.isfinite(raw[k]) else np.nan
    ep, bp, dy, roe = g("f_ep"), g("f_bp"), g("f_dy"), g("f_roe")
    yoy, yoy3, hi, eps = g("f_rev_yoy"), g("f_rev_yoy3"), g("f_rev_high"), g("f_eps_yoy")
    rows = [("本益比", f"{1/ep:.1f}" if ep > 0 else ("虧損" if ui.ok(ep) else "–")),
            ("股價淨值比", f"{1/bp:.2f}" if bp > 0 else "–"),
            ("殖利率", f"{dy:.2f}%" if ui.ok(dy) else "–"),
            ("ROE(推估)", ui.pct(roe, 1, sign=False) if ui.ok(roe) else "–"),
            ("月營收年增", ui.pct(yoy, 1, color=True)), ("近3月營收年增", ui.pct(yoy3, 1, color=True)),
            ("EPS 年增", ui.pct(eps, 0, color=True)),
            ("營收動能", "近 3 月創兩年新高" if ui.ok(hi) and hi >= 0.999 else (f"為兩年高點的 {hi:.0%}" if ui.ok(hi) else "–"))]
    beta = g("g_us_beta")
    if ui.ok(beta):
        rows.append(("對美股費半連動 β", f"{beta:.2f}（費半漲跌 1%，此股隔日平均 {beta:+.2f}%）"))
    return ui.kv(rows)


def plan_html(p, h) -> str:
    if p is None:
        return "<span class='kq-muted'>看盤資料包尚未產生（下次每日更新後提供）</span>"
    rows = [("參考買進區" if model_cap(h if h in ("short", "mid", "long") else "mid") <= 0 else "建議買進區", f"{ui.price(p.buy_low)} ～ {ui.price(p.buy_high)}", "var(--ok)"),
            ("追價上限", ui.price(p.chase), "var(--warn)"),
            ("警戒價", ui.price(p.alert), "var(--bad)"),
            ("支撐／壓力", f"{ui.price(p.support)} ／ {ui.price(p.resist)}", "var(--text)"),
            ("RSI／月線乖離", f"{p.rsi:.0f} ／ {ui.pct(p.bias20, 1)}" if ui.ok(p.rsi) else "–", "var(--text)")]
    out = "".join(f"<div style='display:flex;justify-content:space-between;padding:4px 0;border-bottom:1px dashed var(--line)'>"
                  f"<span class='kq-muted'>{a}</span><span class='kq-mono' style='color:{c}'>{b}</span></div>" for a, b, c in rows)
    if ui.ok(getattr(p, "base_from", np.nan)):
        out += (f"<div style='margin-top:6px;color:var(--warn);font-size:12.5px'>已依今日參考價 {ui.price(p.close)} 換算"
                f"（研究資料收盤 {ui.price(p.base_from)}；除權息或研究資料不是前一個交易日）</div>")
    if p.hot:
        out += "<div style='margin-top:6px;color:var(--warn);font-size:12.5px'>短線過熱：只用小部位分批，避免一次追滿</div>"
    out += (f"<div class='kq-muted' style='margin-top:6px'>出場：{HZ[h]}依模型{planlib.CHECK_EVERY[h]}檢查；"
            f"跌出前 {BUF(h)} 名才賣（不設固定停損、讓獲利奔跑）。跌破警戒價時重新檢視基本面與籌碼。</div>")
    return out


def chips_html(c) -> str:
    if not c or c.get("table") is None:
        return "<span class='kq-muted'>無籌碼資料</span>"
    t = c["table"]
    rows = [[ui.esc(r["法人"]), ui.lots_fmt(r["今日(張)"]), ui.lots_fmt(r["近5日(張)"]), ui.lots_fmt(r["近20日(張)"]),
             (f"{'買' if r['連續'] > 0 else '賣'}{abs(r['連續'])}日" if r["連續"] else "–")] for _, r in t.iterrows()]
    out = ui.table(["法人", "今日", "近5日", "近20日", "連續"], rows, left=(0,))
    extra = []
    if ui.ok(c.get("mbal")):
        extra.append(f"融資餘額 {c['mbal']:,.0f} 張")
    if ui.ok(c.get("sbal")):
        extra.append(f"融券餘額 {c['sbal']:,.0f} 張")
    if ui.ok(c.get("usage")):
        extra.append(f"融資使用率 {c['usage']:.1%}")
    if ui.ok(c.get("m20")):
        extra.append(f"融資20日 {ui.pct(c['m20'], 1)}")
    if ui.ok(c.get("short_ratio")):
        extra.append(f"券資比 {c['short_ratio']:.1%}")
    if ui.ok(c.get("big400")):
        ch = c.get("big400_ch")
        extra.append(f"大戶≥400張 {c['big400']:.1f}%" + (f"（週 {ch:+.1f}pp）" if ui.ok(ch) else ""))
    if ui.ok(c.get("conc20")):
        extra.append(f"法人20日集中度 {c['conc20']:+.0%}")
    out += f"<div class='kq-muted' style='margin:8px 0 4px'>{'｜'.join(extra)}</div>" if extra else ""
    out += f"<div style='margin-top:6px'>{ui.tone_badge(c['tone'])}</div>" + ui.bullets([ui.esc(x) for x in c["lines"]])
    return out


# ================================================================== v2.1 同族群比較、國際同業
@st.cache_data(show_spinner=False, max_entries=2)
def world_frame(bid) -> pd.DataFrame:
    keys = B.meta.get("world_keys") or []
    if "WORLD" not in B.a or not keys:
        return pd.DataFrame()
    return pd.DataFrame(B.a["WORLD"].astype(float), index=B.days, columns=keys)


def _seg_of(t):
    lab = CH.get(t) or {}
    return lab.get("segment") or lab.get("group") or "其他"


@st.cache_data(show_spinner=False, max_entries=2)
def seg_members(bid) -> dict:
    out = {}
    for k, t in enumerate(B.tickers):
        out.setdefault(_seg_of(t), []).append(k)
    return out


def _ret_n(arr, n):
    a = arr[np.isfinite(arr)]
    return float(a[-1] / a[-1 - n] - 1) if len(a) > n and a[-1 - n] > 0 else np.nan


def group_members(j) -> tuple[str, list]:
    """同族群成員（細產業 → 不足時用主題 → 再不足用產業鏈族群），依市值取前 10，本股排第一或在內。"""
    from kosto import peers as peerslib
    t = B.tickers[j]
    seg = _seg_of(t)
    mem = seg_members(BID).get(seg, [])
    th = peerslib.themes_for(CH.get(t) or {})
    if len(mem) < 4 and th:                                       # 細產業太少 → 用主題（例：記憶體＝DRAM、Flash、模組、控制 IC…）
        name, _, pat = next(x for x in peerslib.THEMES if x[0] == th[0][0])
        mem = [TIDX[x] for x in peerslib.tw_members(pat, CH) if x in TIDX]
        seg = f"{name}（主題）"
    if len(mem) < 3:                                              # 仍太少 → 用產業鏈族群
        g = (CH.get(t) or {}).get("group")
        mem = [k for k, x in enumerate(B.tickers) if (CH.get(x) or {}).get("group") == g]
        seg = g or seg
    cap = B.a["CAP"][-1] if "CAP" in B.a else np.zeros(len(B.tickers))
    mem = sorted(set(mem), key=lambda k: -np.nan_to_num(cap[k]))[:10]
    if j not in mem:
        mem = [j] + mem[:9]
    return seg, mem


@st.cache_data(show_spinner=False, max_entries=2)
def adj_closes(bid) -> np.ndarray:
    """v3.50.0 還原權息的收盤（最新一天等於原始收盤）：所有跨日漲跌幅都用這個。"""
    return ta.adj_close(B)


def group_compare_html(j) -> tuple[str, str]:
    from kosto import brief as brieflib
    seg, mem = group_members(j)
    C = adj_closes(BID) if "Q_C" in B.a else None
    rows, mrows = [], []
    for k in mem:
        c = C[:, k].astype(float) if C is not None else np.array([])
        fs = brieflib.fin_summary(B, k)
        rv = brieflib.revenue_frame(B, k)
        y3 = float(rv["rev"].iloc[-3:].sum() / rv["rev"].iloc[-15:-12].sum() - 1) if len(rv) >= 15 and rv["rev"].iloc[-15:-12].sum() > 0 else np.nan
        pe = float(B.a["Q_PE"][-1, k]) if "Q_PE" in B.a and np.isfinite(B.a["Q_PE"][-1, k]) and B.a["Q_PE"][-1, k] > 0 else np.nan
        gm, gml = fs.get("gm", np.nan), fs.get("gm_ly", np.nan)
        dgm = (gm - gml) if ui.ok(gm) and ui.ok(gml) else np.nan
        nm = (f"<b style='white-space:nowrap'>{B.tickers[k]} {ui.esc(NAMES[k])}</b>" if k == j
              else f"<span style='white-space:nowrap'>{B.tickers[k]} {ui.esc(NAMES[k])}</span>")
        r1, r5, r20 = _ret_n(c, 1), _ret_n(c, 5), _ret_n(c, 20)
        rows.append([nm, ui.pct(r1, 1, color=True), ui.pct(r5, 1, color=True), ui.pct(r20, 1, color=True),
                     f"{pe:.1f}" if ui.ok(pe) else "–", ui.pct(y3, 0, color=True),
                     f"{fs['eps_ttm']:.2f}" if ui.ok(fs.get("eps_ttm")) else "–",
                     ui.pct(gm, 1, sign=False) + (f"<span class='kq-muted'> {dgm * 100:+.1f}</span>" if ui.ok(dgm) else ""),
                     ui.pct(fs.get("om"), 1, sign=False)])
        pe_s = f"{pe:.1f}" if ui.ok(pe) else "–"
        eps_s = f"{fs['eps_ttm']:.2f}" if ui.ok(fs.get("eps_ttm")) else "–"
        mrows.append([f"{nm}<span class='sub' style='display:block'>本益比 {pe_s}｜EPS {eps_s}｜毛利 {ui.pct(gm, 0, sign=False)}</span>",
                      ui.pct(r1, 1, color=True), ui.pct(r20, 1, color=True), ui.pct(y3, 0, color=True)])
    q = next((brieflib.fin_summary(B, k).get("q") for k in mem if brieflib.fin_summary(B, k)), None)
    head = ["股票", "1日", "5日", "20日", "本益比", "營收年增", "EPS", "毛利率", "營益率"]
    html = ui.resp(ui.table(head, rows, left=(0,)), ui.table(["股票", "1日", "20日", "營收年增"], mrows, left=(0,)))   # 手機：精簡 4 欄表
    if "FIN_Q" not in B.a:
        html += "<div class='kq-muted'>每季財報（EPS、毛利率）會在下一次每日更新後提供。</div>"
    else:
        html += ("<div class='kq-muted' style='margin-top:4px'>營收年增＝近 3 個月合計對去年同期；EPS＝近四季合計；"
                 f"毛利率、營益率＝{ui.esc(q or '最新一季')}單季，灰字為較去年同季增減（百分點）。</div>")
    return seg, html


def peers_html(j) -> str:
    from kosto import peers as peerslib
    lab = CH.get(B.tickers[j]) or {}
    th = peerslib.themes_for(lab)
    W = world_frame(BID)
    keys = [k for k in peerslib.peers_for(lab) if k in W and W[k].notna().sum() > 60]
    if not keys:
        return ("<span class='kq-muted'>" + ("國際同業資料將在下一次每日更新後提供（第一次會補 10 年歷史）。" if th else "此族群沒有明確對應的國際同業。")
                + "</span>")
    r = pd.Series(B.a["R"][:, j].astype(float), index=B.days)
    rows, mrows = [], []
    for k in keys:
        s = W[k].dropna()
        x = s.pct_change().where(lambda v: v.abs() < 0.3)
        z = pd.concat([r, x], axis=1).dropna().tail(250)
        cor = float(z.iloc[:, 0].corr(z.iloc[:, 1])) if len(z) > 60 else np.nan
        a = s.to_numpy()
        r1, r5, r20 = _ret_n(a, 1), _ret_n(a, 5), _ret_n(a, 20)
        rows.append([ui.esc(peerslib.name_of(k)), ui.pct(r1, 1, color=True), ui.pct(r5, 1, color=True), ui.pct(r20, 1, color=True),
                     f"{cor:.2f}" if ui.ok(cor) else "–"])
        mrows.append(ui.mcard(f"<span class='nm'>{ui.esc(peerslib.name_of(k))}</span>", ui.pct(r1, 1, color=True),
                              f"5日 {ui.pct(r5, 1, color=True)}｜20日 {ui.pct(r20, 1, color=True)}", f"連動係數 {cor:.2f}" if ui.ok(cor) else ""))
    out = (f"<div class='kq-muted' style='margin-bottom:4px'>主題：{ui.esc('、'.join(n for n, _ in th))}｜"
           f"資料至 {W.index[-1]:%m/%d}（美股＝前一晚）</div>")
    out += ui.resp(ui.table(["同業", "1日", "5日", "20日", "連動(近一年)"], rows, left=(0,)), "".join(mrows))
    out += ("<div class='kq-muted' style='margin-top:4px'>連動＝近一年此股日報酬與同業（前一晚）報酬的相關係數；"
            "研究顯示同業的消息多半在台股<b>開盤就反映完</b>，適合當開盤前參考，不適合追價（見國際盤「連動研究」）。</div>")
    return out


def _px_digits(x) -> int:
    return 2 if ui.ok(x) and float(x) < 50 else (1 if ui.ok(x) and float(x) < 500 else 0)


def stock_today(j, key: str = "sv"):
    """個股今日走勢（分時＋量）與同族群今日走勢（每列以平盤為中線）。"""
    t = B.tickers[j]
    seg, mem = group_members(j)
    peers = [B.tickers[k] for k in mem if k != j][:7]
    intr = tw_intraday([t] + peers)
    d = intr.get(t)
    i1, i2 = st.columns([1.75, 1])
    with i1:
        st.markdown(f"<div class='kq-h' style='margin:8px 0 4px'><span class='t'>今日走勢｜{ui.esc(NAMES[j])}</span>"
                    "<span class='s'>分時｜虛線＝平盤（昨收），線在上方紅、下方綠；灰線＝均價；▲▼◆＝盤中訊號；下方為每 2 分鐘成交量（張）</span></div>",
                    unsafe_allow_html=True)
        if d is None:
            st.markdown(f"<div class='kq-muted'>{no_yahoo('分時資料暫時無法取得（Yahoo Finance），請稍後重新整理；下方 K 線不受影響。')}</div>",
                        unsafe_allow_html=True)
        else:
            st.markdown(intraday_stats(d, None), unsafe_allow_html=True)
            q_, _ = quotes_for([t]) if _tw_live() else (None, "")
            evs = intraday_events(t, d, q_)
            intraday_chart(d, key=f"{key}_intra_{t}", height=230 if IS_MOBILE else 260, digits=_px_digits(d["prev"]), volume=True,
                           snap=True, events=evs, vwap=ISG.vwap(d))
            st.markdown(f"<div class='kq-panel' style='padding:8px 10px'>{ISG.timeline_html(evs)}</div>", unsafe_allow_html=True)
    rows = [(f"{x} {NAMES[TIDX[x]]}", intr.get(x), "") for x in peers if x in TIDX]
    body = mini_rows(rows)
    up = sum(1 for _, x, _ in rows if x is not None and x["last"] > x["prev"])
    dn = sum(1 for _, x, _ in rows if x is not None and x["last"] < x["prev"])
    note = (f"<div class='kq-muted' style='margin-top:6px'>同族群 {up} 漲 {dn} 跌" + ("，與本股同向" if d is not None and (
        (d["last"] > d["prev"] and up > dn) or (d["last"] < d["prev"] and dn > up)) else "") + "。族群共漲共跌多半在開盤就反映（見國際盤「連動研究」）。</div>"
            if body else "")
    i2.markdown(ui.panel(f"同族群今日走勢｜{seg}", (body or "<div class='kq-muted'>分時資料暫時無法取得。</div>") + note),
                unsafe_allow_html=True)


# ================================================================== v3.42 技術面總結卡・分價量・大戶散戶買賣超
@st.cache_resource(show_spinner="回測技術訊號（全市場近 2 年，只算一次）…", max_entries=1)
def tech_stats_calc(bid):
    try:
        return TC.signal_stats(B)
    except Exception:  # noqa: BLE001
        return {}


def tech_stats() -> dict:
    """每日研究有算就用研究的（RES["techsig"]），沒有才在 App 裡算一次（分批計算，尖峰約 100 MB，算完就釋放）。"""
    ts = (RES or {}).get("techsig")
    if ts and ts.get("signals"):
        return ts
    return tech_stats_calc(BID) if HAS_Q else {}


@st.cache_data(show_spinner=False, max_entries=2)
def strategy_sets(bid: str) -> dict:
    """v3.43 個股出現在哪些選股策略名單（跌深反彈績優股、投信擁擠＝主動式 ETF／基金重倉）。模型名單另外即時查。"""
    out = {"rebound": set(), "crowd": set()}
    try:
        out["rebound"] = {x["ticker"] for x in QR.latest(B, 30, True, use_outlook=True)}
    except Exception:  # noqa: BLE001
        pass
    try:
        from kosto import crowd as CW
        out["crowd"] = {x["ticker"] for x in CW.latest_crowded(B, 30)}
    except Exception:  # noqa: BLE001
        pass
    return out


def strategy_tags(t: str) -> list:
    """[(標籤, 樣式, 說明)]：今日短中長線名單、續抱門檻內、跌深反彈績優股、投信擁擠。"""
    tags = []
    for h in HZ:
        try:
            if t in [p["ticker"] for p in latest(h)["picks"]]:
                tags.append((f"{HZ[h]}名單", "up", "今天的模型名單"))
                continue
            rk = ranks(BID, h)
            if t in rk.index and ui.ok(rk.loc[t, "rank"]) and rk.loc[t, "rank"] <= BUF(h):
                tags.append((f"{HZ[h]}續抱區", "warn", "排名在續抱門檻內"))
        except Exception:  # noqa: BLE001
            continue
    ss = strategy_sets(BID)
    if t in ss.get("rebound", set()):
        tags.append(("跌深反彈績優股", "up", "績優 × 跌深 × 開始反彈"))
    if t in ss.get("crowd", set()):
        tags.append(("投信擁擠（主動式 ETF 重倉）", "warn", "大跌時跌更多的風險（v3.24 研究）"))
    try:                                                                 # v3.44 線型選股（盤後）
        for k in (screens_latest(BID).get("by_stock") or {}).get(t, []):
            nm, sd, _, desc = SC.SCREENS[k]
            tags.append((nm, "up" if sd == "bull" else "dn", desc))
    except Exception:  # noqa: BLE001
        pass
    return tags


def same_screen_html(j) -> str:
    """v3.44「與 X 同條件個股」：和這檔出現在同一個線型的其他股票（每個線型最多 8 檔）。"""
    t = B.tickers[j]
    L = screens_latest(BID)
    ks = (L.get("by_stock") or {}).get(t, [])
    if not ks:
        return ""
    out = []
    for k in ks[:4]:
        nm, sd, _, _ = SC.SCREENS[k]
        ms = [m for m in L["members"].get(k, []) if m["ticker"] != t][:8]
        if not ms:
            continue
        cells = []
        for m in ms:
            jj = TIDX.get(m["ticker"])
            if jj is None:
                continue
            lv = TC.trend_level(m.get("power"))
            cells.append(f"<a class='kq-tt' href='./stock?s={m['ticker']}' target='_self' style='text-decoration:none;margin:2px'>"
                         f"{ui.esc(NAMES[jj])} <span style='color:{ui.color_of(m.get('r1'))}'>{ui.pct(m.get('r1'), 1)}</span> "
                         f"{TC.trend_bars(lv, w=22, h=12)}</a>")
        out.append(f"<div style='margin:3px 0'><span class='kq-tt {'up' if sd == 'bull' else 'dn'}'>{ui.esc(nm)}</span> "
                   f"<span class='kq-muted'>同條件 {len(L['members'].get(k, [])) - 1} 檔：</span>{''.join(cells)}</div>")
    if not out:
        return ""
    return ui.panel(f"與 {ui.esc(NAMES[j])} 同條件的個股（盤後線型，{ui.esc(L.get('date', ''))}）",
                    "".join(out) + "<div class='kq-muted'>數字＝最新一天漲跌、小格＝趨勢強弱；點名稱看個股。線型定義與回測見「線型選股」頁。</div>")


def short_trend_html(j, s_: dict | None, evs: list | None = None, d=None) -> str:
    """v3.43 短線趨勢卡（參考看盤 App 的 AI 摘要，但用固定規則整理，不是生成新聞）：偏多／偏空／中性＋3 個重點。"""
    t = B.tickers[j]
    if not s_:
        return ""
    c = CH.get(t, {})
    close, ch = last_close(j)
    when = f"資料到 {RDAY:%m/%d}"
    if d is not None and ui.ok(d.get("last")) and ui.ok(d.get("prev")) and d["prev"] > 0:
        ch = d["last"] / d["prev"] - 1                                  # 盤中／今天收盤：用今天的漲跌
        when = f"今天 {pd.Timestamp(d.get('time', d['t'][-1])):%H:%M}（技術與籌碼資料到 {RDAY:%m/%d}）"
    ck = chips(BID, j) or {}
    score = (1 if s_["score"] >= 3 else -1 if s_["score"] <= -3 else 0) + (1 if ck.get("score", 0) >= 2 else -1 if ck.get("score", 0) <= -2 else 0) \
        + (1 if ui.ok(s_.get("power")) and s_["power"] > 0 else -1 if ui.ok(s_.get("power")) else 0)
    lab = "偏多" if score >= 2 else "偏空" if score <= -2 else "中性"
    theme = (c.get("themes") or [c.get("group") or SECTORS[j]])[0]
    verb = "上漲" if ui.ok(ch) and ch > 0.003 else ("下跌" if ui.ok(ch) and ch < -0.003 else "平盤整理")
    head = f"{NAMES[j]}（{t}）{verb}{(' ' + ui.pct(ch, 2)) if ui.ok(ch) else ''}，{theme}"
    pst = TC.POWER_STATE.get(s_.get("power_state", ""), ("", ""))[0]
    b1 = (f"股價{'站上' if s_['bias20'] > 0 else '跌破'}月線、{'站上' if s_['bias60'] > 0 else '跌破'}季線（均線{s_['align']}），"
          f"多空力道 {s_['power']:+.1f}（{pst}）" if ui.ok(s_.get("bias20")) and ui.ok(s_.get("bias60")) and ui.ok(s_.get("power")) else
          f"技術面{s_['tone']}")
    cl = ck.get("lines") or []
    b2 = ("籌碼：" + "；".join(cl[:2])) if cl else "籌碼：法人與融資沒有明顯方向"
    if evs:
        ok_ = [e["label"] for e in evs if e.get("valid")]
        b3 = f"今天盤中成立 {len(evs)} 個訊號" + (f"，仍有效：{'、'.join(ok_[-3:])}" if ok_ else "，目前都已失效")
    elif s_.get("patterns"):
        dt, nm, bull = s_["patterns"][0]
        b3 = f"近期 K 線型態：{nm}（{pd.Timestamp(dt):%m/%d}，{'偏多' if bull else '偏空'}）"
    elif s_.get("rev"):
        b3 = "反轉訊號：" + ("、".join(s_["bottom"] if s_["rev"] == "bottom" else s_["top"]))
    else:
        b3 = f"位於 60 日區間的 {s_['pos60'] * 100:.0f}%（{'低檔' if s_['pos60'] < 0.25 else '高檔' if s_['pos60'] > 0.8 else '中段'}）" if ui.ok(s_.get("pos60")) else ""
    tags = strategy_tags(t)
    tg = "".join(f"<span class='kq-tt {k}' title='{ui.esc(d)}'>{ui.esc(n)}</span> " for n, k, d in tags)
    return (f"<div class='kq-tc'><div><div class='hd'><span class='t'>短線趨勢</span>{ui.tone_badge(lab)}<span>{ui.esc(head)}</span>"
            f"<span class='kq-muted'>{ui.esc(when)}</span></div>"
            + ui.bullets([ui.esc(b1), ui.esc(b2)] + ([ui.esc(b3)] if b3 else []))
            + (f"<div style='margin-top:4px'><span class='kq-muted'>所在選股策略：</span>{tg}</div>" if tg else
               "<div class='kq-muted' style='margin-top:4px'>所在選股策略：目前不在任何名單或線型</div>")
            + "<div class='kq-muted' style='margin-top:4px'>用固定規則整理公開資料，不進模型分數。</div></div></div>")


def tech_card(j, name: str = "") -> None:
    try:
        s_ = TC.summary(ind_frame(BID, j, "D", True))
    except Exception:  # noqa: BLE001
        s_ = None
    if not s_:
        return
    ts = tech_stats()
    st.markdown(TC.card_html(s_, ts, name), unsafe_allow_html=True)
    if ts and ts.get("signals"):
        with st.expander("這些技術訊號到底有沒有用？（全市場近 2 年回測）"):
            st.markdown(ui.table(["訊號", "方向", "次數", "5 日超額", "20 日超額", "20 日勝率", "t 值", "判讀"],
                                 TC.stats_table_rows(ts), left=(0, 7)), unsafe_allow_html=True)
            st.caption(f"期間 {ts.get('from', '')}～{ts.get('to', '')}；股票池＝20 日均量 ≥ {ts.get('min_lots', TC.MIN_LOTS)} 張；"
                       "訊號出現的隔天開盤買、持有 5／20 個交易日，扣掉同一天全池平均（超額）；t 值依日期分群計算，|t| ≥ 2 才算有統計意義。"
                       "偏多訊號要「超額為正且 t ≥ 2」、偏空訊號要「超額為負且 t ≤ −2」才標「有參考價值」。這些都是參考，不會改變模型的選股。")


@st.cache_data(ttl=20, show_spinner=False, max_entries=8)
def fugle_volumes(t: str, slot: str):
    from kosto.quotes import FUGLE
    return VP.fetch_fugle(t, FUGLE_KEY, FUGLE) if FUGLE_KEY else None


def vp_section(j, key: str = "sv") -> None:
    """分價量：近 1～12 個月（日 K 估算）＋今日（富果真實內外盤；沒有金鑰用分時估算）。"""
    t = B.tickers[j]
    st.markdown(ui.section("分價量｜哪個價位成交最多",
                           "大量成交區＝支撐或壓力；現價上方的量越多＝套牢越重。右側橫條＝每個價位的成交量"), unsafe_allow_html=True)
    opts = list(VP.PERIODS) + ["今日"]
    sel = st.segmented_control("分價量期間", opts, default="3個月", key=f"{key}_vp", label_visibility="collapsed") or "3個月"
    raw = raw_frame(BID, j)
    close = float(raw["close"].iloc[-1]) if len(raw) else np.nan
    tk = ta.tick(close) if ui.ok(close) else None
    prof, fig = None, None
    if sel == "今日":
        d = tw_intraday([t]).get(t)
        if FUGLE_KEY:
            prof = VP.from_fugle(fugle_volumes(t, _slot(True)), d["last"] if d else close)
        if prof is None:
            prof = VP.from_intraday(d, ta.tick(d["last"]) if d else tk)
        if prof is not None:
            from kosto.charts import vp_figure
            fig = vp_figure(None, prof, height=330 if IS_MOBILE else 380, dark=DARK)
    else:
        n = VP.PERIODS[sel]
        prof = VP.from_daily(raw, n, 36 if IS_MOBILE else 44, tk)
        if prof is not None:
            from kosto.charts import vp_figure
            fig = vp_figure(ind_frame(BID, j, "D"), prof, bars=n, height=360 if IS_MOBILE else 430, dark=DARK)
    if prof is None or fig is None:
        st.markdown("<div class='kq-muted'>" + ("今天還沒有分時資料（開盤後才有），可以先看 1～12 個月的分價量。" if sel == "今日"
                                               else "資料不足，無法計算分價量。") + "</div>", unsafe_allow_html=True)
        return
    ab = prof.get("above", np.nan)
    chips_ = (f"<div class='kq-vp'><span>最大量價位 POC <b>{ui.price(prof['poc'])}</b></span>"
              f"<span>大量成交區（70%） <b>{ui.price(prof['val'])}～{ui.price(prof['vah'])}</b></span>"
              f"<span>現價 <b>{ui.price(prof['close'])}</b></span>"
              + (f"<span>現價上方的量（套牢） <b>{ab * 100:.0f}%</b></span>" if ui.ok(ab) else "")
              + (f"<span>外盤占比 <b>{prof['buy_share'] * 100:.0f}%</b></span>" if ui.ok(prof.get("buy_share")) else "")
              + f"<span>{ui.evidence('ref')}</span></div>")
    st.markdown(chips_, unsafe_allow_html=True)
    st.plotly_chart(fig, width="stretch", theme=None, key=f"{key}_vpfig_{sel}", config={"displaylogo": False, "displayModeBar": False})
    rd = VP.read(prof)
    if rd:
        st.markdown("<div class='kq-muted'>" + "<br>".join(ui.esc(x) for x in rd) + "</div>", unsafe_allow_html=True)
    tail = ("" if prof["src"] != "intraday" or FUGLE_KEY else
            "　想看真實的外盤／內盤分價量，可以在 Streamlit 的 Secrets 設定自己的 FUGLE_API_KEY（富果行情 API）。")
    st.caption(prof["note"] + "。黃色虛線＝POC，淡黃色帶＝70% 成交量所在的價值區，白色點線＝現價。" + tail)


@st.cache_resource(max_entries=1)
def trade_book():
    return BSM.TradeBook(max_symbols=4)


def _intraday_side(d, freq: str = "10min") -> pd.DataFrame:
    """沒有金鑰：用分時 K 線估算每 10 分鐘的主動買賣淨量（tick rule；分不出大小單）。"""
    if not d or len(d.get("v", [])) < 3:
        return pd.DataFrame()
    px = np.asarray(d["v"], float)
    vol = np.nan_to_num(np.asarray(d.get("vol", np.zeros_like(px)), float)) / 1000      # Yahoo 分時量是股數 → 張
    side = np.sign(np.diff(np.r_[px[0], px]))
    for i in range(1, len(side)):
        if side[i] == 0:
            side[i] = side[i - 1]
    s_ = pd.Series(side * vol, index=pd.DatetimeIndex(d["t"]))
    out = s_.resample(freq).sum().to_frame("net")
    return out[out["net"] != 0]


def bigsmall_section(j, key: str = "sv") -> None:
    t = B.tickers[j]
    st.markdown(ui.section("大戶／散戶買賣超", "即時＝逐筆大小單（富果）；每日＝法人 vs 融資；每週＝集保大戶 vs 散戶"), unsafe_allow_html=True)
    from kosto.charts import bigsmall_figure
    tb1, tb2, tb3 = st.tabs(["即時（逐筆大小單）", "每日（法人 vs 融資）", "每週（集保大戶 vs 散戶）"])
    raw = raw_frame(BID, j)
    h_ = 240 if IS_MOBILE else 270
    with tb1:
        if not FUGLE_KEY:
            d = tw_intraday([t]).get(t)
            df_ = _intraday_side(d)
            st.markdown("<div class='kq-warn'>逐筆的大單／小單需要<b>逐筆成交資料</b>（每一筆的價格、張數、當下買賣一價）。"
                        "證交所免費的即時報價只有約 5 秒一次的快照，分不出單筆大小；在 Streamlit 的 Secrets 加上自己的 "
                        "<code>FUGLE_API_KEY</code>（富果行情 API，到富果開發者網站申請）後，這裡就會出現每 5 分鐘的大單／小單淨買 bar 圖。"
                        "下面先用分時 K 線估算「主動買賣」（分不出大小單）。</div>", unsafe_allow_html=True)
            if len(df_):
                fig = bigsmall_figure(df_, {"net": ("主動買賣淨量（估算）", "#2552aa")}, height=h_, dark=DARK)
                fig.update_traces(marker_color=np.where(df_["net"] >= 0, ui.UP, ui.DOWN).tolist(), selector=dict(type="bar"))
                st.plotly_chart(fig, width="stretch", theme=None, key=f"{key}_bs_est", config={"displaylogo": False, "displayModeBar": False})
                st.caption("每 10 分鐘：價格比上一分鐘高的量算主動買、低的算主動賣（tick rule 估算，Yahoo 分時可能延遲約 20 分鐘）。")
            else:
                st.markdown("<div class='kq-muted'>今天還沒有分時資料。</div>", unsafe_allow_html=True)
        else:
            c1, c2 = st.columns([1.2, 2])
            big_lbl = c1.segmented_control("大單門檻（單筆成交金額）", list(BSM.BIG_CHOICES), default="300萬", key=f"{key}_bsbig") or "300萬"
            live = _tw_live()

            @st.fragment(run_every=30 if live else None)
            def live_bs():
                stale_guard()
                from kosto.quotes import FUGLE
                day = f"{pd.Timestamp.now(tz='Asia/Taipei'):%Y-%m-%d}"
                bk = trade_book().update(t, BSM.fugle_page_fn(t, FUGLE_KEY, FUGLE), day, max_pages=6 if live else 30)
                df_ = BSM.frame_from_arrays(bk["arrs"])
                if df_.empty:
                    st.markdown("<div class='kq-muted'>富果還沒有今天的逐筆成交" + (f"（{ui.esc(bk['err'])}）" if bk.get("err") else "")
                                + "。</div>", unsafe_allow_html=True)
                    return
                dd = BSM.classify(df_, BSM.BIG_CHOICES[big_lbl])
                tt = BSM.totals(dd)
                bu = BSM.buckets(dd, "5min")
                yi = lambda x: f"{x / 1e8:+.2f} 億"          # noqa: E731
                st.markdown("<div class='kq-bs'>" + "".join(
                    ui.kpi(nm, f"<span style='color:{ui.color_of(tt[c]['net'])}'>{tt[c]['net']:+,.0f}</span><small> 張</small>",
                           f"{yi(tt[c]['net_amt'])}｜買 {tt[c]['buy']:,.0f}／賣 {tt[c]['sell']:,.0f}")
                    for c, nm in (("big", f"大單淨買（≥{big_lbl}）"), ("mid", "中單淨買"), ("small", "小單淨買（<50萬）")))
                    + ui.kpi("大單占成交量", f"{tt['big_share'] * 100:.0f}%" if ui.ok(tt.get("big_share")) else "–",
                             f"{tt['first']:%H:%M}～{tt['last']:%H:%M}｜{len(dd):,} 筆" + ("" if bk.get("done") else "（補抓中）"))
                    + "</div>", unsafe_allow_html=True)
                fig = bigsmall_figure(bu, {"big_net": ("大單（大戶）", "#ba7f14"), "small_net": ("小單（散戶）", "#2552aa"),
                                           "mid_net": ("中單", "var(--faint)")}, height=h_ + 20, dark=DARK, cumulative="big_net")
                st.plotly_chart(fig, width="stretch", theme=None, key=f"{key}_bs_live", config={"displaylogo": False, "displayModeBar": False})
                rd = BSM.read(tt)
                if rd:
                    st.markdown("<div class='kq-muted'>" + "".join(ui.esc(x) for x in rd) + "</div>", unsafe_allow_html=True)
                st.caption("富果逐筆成交：價格 ≥ 賣一＝主動買（外盤）、≤ 買一＝主動賣（內盤），中間價用 tick rule。單筆金額分大／中／小單；"
                           "台股逐筆沒有身分別，「大單＝大戶、小單＝散戶」是慣用近似（大戶也會拆單）。黃線＝大單淨買累計（左軸）。"
                           + (f"買賣同價或交叉、無法判定內外盤的有 {tt['unknown_vol']:,.0f} 張，沒有算進任何一邊。" if tt.get("unknown_vol") else "")
                           + (f"｜{ui.esc(bk['err'])}" if bk.get("err") else "") + (f"｜盤中每 30 秒更新" if live else ""))
            live_bs()
    with tb2:
        dp = BSM.daily_proxy(raw, 20)
        if dp.empty:
            st.markdown("<div class='kq-muted'>沒有法人／融資資料。</div>", unsafe_allow_html=True)
        else:
            cols = {"inst": ("三大法人合計", "#2552aa"), "margin": ("融資增減（散戶指標）", "#d0602a")}
            st.plotly_chart(bigsmall_figure(dp, cols, height=h_, dark=DARK), width="stretch", theme=None, key=f"{key}_bs_day",
                            config={"displaylogo": False, "displayModeBar": False})
            miss = int(dp["inst"].tail(5).isna().sum())
            i5 = float(dp["inst"].tail(5).sum(min_count=1))
            m5 = float(dp["margin"].tail(5).sum()) if "margin" in dp else np.nan
            txt = ("近 5 日沒有法人資料，無法確認" if not ui.ok(i5) else f"近 5 日法人合計 {i5:+,.0f} 張" + (f"（其中 {miss} 日沒有資料）" if miss else "")) + (f"、融資 {m5:+,.0f} 張" if ui.ok(m5) else "")
            if ui.ok(m5) and ui.ok(i5) and not miss:
                txt += ("（法人買、融資減 → 籌碼由散戶流向法人，偏多）" if i5 > 0 and m5 < 0 else
                        "（法人賣、融資增 → 散戶接手，偏空）" if i5 < 0 and m5 > 0 else "")
            st.markdown(f"<div class='kq-muted'>{ui.esc(txt)}。每日收盤後更新（證交所／櫃買中心）。</div>", unsafe_allow_html=True)
    with tb3:
        wk = BSM.weekly_holders(raw, 12)
        if wk.empty:
            st.markdown("<div class='kq-muted'>沒有集保股權分散資料（每週五公布）。</div>", unsafe_allow_html=True)
        else:
            cols = {"big": ("大戶 ≥400 張", "#ba7f14"), "retail": ("散戶 <50 張", "var(--faint)")}
            st.plotly_chart(bigsmall_figure(wk, cols, height=h_, dark=DARK, unit="百分點"), width="stretch", theme=None,
                            key=f"{key}_bs_wk", config={"displaylogo": False, "displayModeBar": False})
            st.markdown(f"<div class='kq-muted'>{ui.esc(BSM.weekly_read(wk))}持股比例的週變化（百分點），集保每週公布一次。</div>",
                        unsafe_allow_html=True)


def stock_view(j, h="mid", key="sv", review: bool = False):
    t = B.tickers[j]
    c = CH.get(t, {})
    close, ch = last_close(j)
    live_html = ""
    bq = None
    if market_phase() in ("盤前試撮", "盤中", "盤後"):                 # 收盤後到晚上研究更新前也顯示今天的收盤
        q, _ = quotes_for([t])
        bq = now_quote(t, tw_intraday([t]).get(t), q)
        if bq["live"]:
            nm = {"bid": "委買", "ask": "委賣", "yahoo": "分時"}.get(bq["src"], "即時" if is_live_time() else "今日收盤")
            tm = q.loc[t, "time"] if bq["src"] not in ("yahoo",) and t in q.index else "可能延遲 20 分"
            lock = {"up": " <span class='kq-lock up'>漲停</span>", "down": " <span class='kq-lock dn'>跌停</span>"}.get(bq["lock"], "")
            live_html = (f"<span class='kq-item'>{nm}<b>{live_price(bq)}</b> {ui.chg(bq['chg'], px=bq['px'])}{lock}"
                         f" <span class='kq-muted'>{ui.esc(tm)}</span></span>")
    themes = "".join(ui.tag(x, "g") for x in c.get("themes", []))
    who = f"<span class='kq-item'>{BOARD_ZH.get(BOARDS[j], '')}</span><span>{ui.tag(c.get('group', SECTORS[j]), 'gold')}<span class='kq-muted'> {ui.esc(c.get('segment', ''))}</span> {themes}</span>"
    st.markdown(f"<div class='kq-bar'>{who}{live_html}</div>" if key == "diag" else                # v3.52.0 個股頁最上面已經有名稱和收盤價，這裡只留市場、族群與盤中價
                f"<div class='kq-bar'><span style='font-size:20px;font-weight:700;color:var(--strong)'>{ui.esc(NAMES[j])}</span>"
                f"<span class='kq-mono' style='color:var(--accent);font-size:18px'>{t}</span>"
                f"<span class='kq-item'>{BOARD_ZH.get(BOARDS[j], '')}</span>"
                f"<span class='kq-item'>{RDAY:%m/%d} 收盤<b>{ui.price(close)}</b> {ui.chg(ch, px=close)}</span>{live_html}"
                f"<span>{ui.tag(c.get('group', SECTORS[j]), 'gold')}<span class='kq-muted'> {ui.esc(c.get('segment', ''))}</span> {themes}</span>"
                "</div>", unsafe_allow_html=True)
    if not HAS_Q:
        st.info("看盤資料包（K 線、籌碼）會在更新到 v1.6 後的第一次每日研究產生，約 1 小時後重新整理即可。")
        return
    try:                                                                 # v3.43 短線趨勢卡＋所在選股策略
        d0 = tw_intraday([t]).get(t) if market_phase() in ("盤前試撮", "盤中", "盤後") else None
        q0, _ = quotes_for([t]) if _tw_live() else (None, "")
        ev0 = intraday_events(t, d0, q0) if d0 is not None and d0.get("date") == now_tpe().date() else []
        st.markdown(short_trend_html(j, TC.summary(ind_frame(BID, j, "D", True)), ev0,
                                     d0 if d0 is not None and d0.get("date") == now_tpe().date() else None), unsafe_allow_html=True)
    except Exception:  # noqa: BLE001
        pass
    p = plan_today(j, h, bq)
    c1, c2, c3 = st.columns([1.05, 1.25, 1])
    if paused() and not review:                                         # v3.50.0 資料過期：價位停用，圖上也不畫買進區與警戒價
        p = None
        c1.markdown(ui.panel("交易計畫", f"<div class='kq-muted'>{pause_word()}不給買進區、追價上限與警戒價，等下一次每日研究。</div>"), unsafe_allow_html=True)
    else:
        c1.markdown(ui.panel(f"交易計畫（{HZ[h]}）" + ("・回顧" if review else ""), plan_html(p, h)), unsafe_allow_html=True)
    c2.markdown(ui.panel("籌碼動向｜三大法人・融資券・大戶", chips_html(chips(BID, j))), unsafe_allow_html=True)
    c3.markdown(ui.panel("基本面快照與短評", brief_html(j) + "<div style='margin-top:8px'></div>" + fundamentals_html(j)),
                unsafe_allow_html=True)
    try:
        sc_html = stock_comp_html(t)                                   # v3.44 綜合分
        if sc_html:
            st.markdown(sc_html, unsafe_allow_html=True)
    except Exception:  # noqa: BLE001
        pass
    tech_card(j, NAMES[j])                                          # v3.42 技術面總結卡
    try:
        ss_html = same_screen_html(j)                                  # v3.44 同條件個股
        if ss_html:
            st.markdown(ss_html, unsafe_allow_html=True)
    except Exception:  # noqa: BLE001
        pass
    stock_today(j, key)
    nw1, nw2 = st.columns([1.6, 1])
    from urllib.parse import quote as _q
    gq = f"https://news.google.com/search?q={_q(NAMES[j] + ' ' + t)}&hl=zh-TW&gl=TW&ceid=TW:zh-Hant"
    nw1.markdown(ui.panel(f"最新新聞｜{ui.esc(NAMES[j])}（Google 新聞，近 3 天）", headlines_html(
        news_headlines(f"{NAMES[j]} {t}", 6, 3),
        empty=f"目前抓不到新聞（網路或來源暫時無法連線），可直接開 <a href='{gq}' target='_blank' rel='noopener'>Google 新聞搜尋</a>。")),
        unsafe_allow_html=True)
    nw2.markdown(ui.panel("今天的重大訊息", material_html([t])), unsafe_allow_html=True)
    st.markdown(ui.section("在產業鏈的哪一格", "") + chain_position_html(t), unsafe_allow_html=True)
    eg = stock_egg_html(j)
    if eg:
        st.markdown(ui.panel(f"科斯托蘭尼雞蛋階段｜{ui.esc(NAMES[j])}", eg), unsafe_allow_html=True)
    g1, g2 = st.columns([1.6, 1])
    seg, grp_html = group_compare_html(j)
    g1.markdown(ui.panel(f"同族群比較｜{seg}", grp_html), unsafe_allow_html=True)
    g2.markdown(ui.panel("國際同業｜美股為前一晚收盤", peers_html(j)), unsafe_allow_html=True)
    per, rng, mas, inds = chart_controls(key, [5, 20, 60], IND_OPTS, ["boll", "volume", "power", "kd", "macd"], 1)
    from kosto.charts import kline
    t1, t2 = st.columns(2)
    adj = t1.toggle("還原權息（除權息缺口補回，均線與型態才不會失真；現價不變）", value=True, key=f"{key}_adj")
    simple = t2.toggle("趨勢 K 線（只留 5MA、40MA＋多空力道，一眼看方向）", value=False, key=f"{key}_simple")
    ind = ind_frame(BID, j, per, adj)
    bars = max(20, RANGE[rng] // {"D": 1, "W": 5, "M": 21}[per])
    if simple:                                     # v3.44 一堆指標收成一條線：5MA（短期）、40MA（中期）＋下方多空力道柱
        mas, inds = [5, 40], ["volume", "power"]
    pn = [x for x in inds if x != "boll"]
    fig = kline(ind, dark=DARK, mas=tuple(mas), boll="boll" in inds, panels=pn,
                plan=p if per == "D" else None, bars=bars, height=(300 + 95 * len(pn)) if IS_MOBILE else None,
                crosses=TC.cross_points(ind, bars), exdiv=TC.ex_dates(ind_frame(BID, j, "D"), days=bars * {"D": 1, "W": 5, "M": 21}[per]))
    if IS_MOBILE:                                  # 觸控：單指拖曳用來捲動頁面，不要拖動圖表
        fig.update_layout(dragmode=False)
    st.plotly_chart(fig, width="stretch", theme=None, key=f"{key}_fig",
                    config={"displaylogo": False, "scrollZoom": not IS_MOBILE, "displayModeBar": not IS_MOBILE,
                            "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]})
    st.caption("圖上藍線＝買進區上緣、青點線＝拉回買點、橘虛線＝追價上限、紅虛線＝警戒價；KD／MACD 副圖的紅▲＝黃金交叉、綠▼＝死亡交叉；"
               "主圖紅框／綠框＝K 線型態（偏多／偏空）、黃色「除」＝除權息日；多空力道＝5MA 比 40MA 高（紅柱）或低（綠柱）幾 %，柱子由綠轉紅＝趨勢轉強（空翻多）。"
               "大戶持股為集保每週資料。券商分點「主力進出」要付費資料（證交所的分點查詢有驗證碼），本系統以下方的大戶／散戶買賣超呈現主力動向。")
    from kosto import ta as _TA
    for m_ in _TA.big_moves(raw_frame(BID, j)):                       # v3.51.0 面額變更、大幅減資：說明價格為什麼跳，請人核對
        st.info(f"{m_['day']} 的參考價是前一天收盤的 {m_['f']:.2f} 倍，多半是面額變更、減資或分割。" + ("還原價已照參考價換算，請用公開資訊觀測站核對。" if m_["used"] else "差太多，沒有拿來換算；圖上的跳空不是真的漲跌。"))
    try:
        vp_section(j, key)                                          # v3.42 分價量
    except Exception as e:  # noqa: BLE001
        st.caption(f"分價量暫時無法顯示：{type(e).__name__}")
    try:
        bigsmall_section(j, key)                                    # v3.42 大戶／散戶買賣超
    except Exception as e:  # noqa: BLE001
        st.caption(f"大戶／散戶買賣超暫時無法顯示：{type(e).__name__}")


# ================================================================== page: 今日選股
def phase_stats(h):
    t = (RES or {}).get("phases")
    if t is None or not len(t):
        return None
    from kosto.phases import summary
    sm = summary(t)
    return sm.loc[h].to_dict() if h in sm.index and sm.loc[h, "起點數"] >= 3 else None


def BUF(h) -> int:
    """續抱門檻：排名在前 round(K×續抱倍數) 名內就不賣（與回測相同）。"""
    return max(KH(h), int(round(KH(h) * float(CFG0["horizons"][h]["hysteresis"]))))


def pick_items(h, lt) -> list[dict]:
    out, prev = [], set(prev_picks(h))
    for n, p in enumerate(lt["picks"], 1):
        t = p["ticker"]
        if t not in TIDX:
            continue
        j = TIDX[t]
        close, ch = last_close(j)
        out.append({"n": n, "t": t, "j": j, "h": h, "close": close, "ch": ch, "pl": plan_of(j, h), "cs": chips(BID, j) if HAS_Q else {},
                    "kept": bool(p.get("kept") or (t in prev)), "missing": list(p.get("missing") or []),
                    "reasons": "、".join(clean_reason(x) for x in p.get("reasons", [])[:3])})
    ws = planlib.stock_weights(len(out), h, CFG0["horizons"][h].get("weighting"))        # v3.0 名次加權：與回測相同的資金比重
    for it, w_ in zip(out, ws):
        it["w"] = float(w_)
    return out


CARD_CHART = {"today": "今日分時", "m1": "近 1 月", "m3": "近 3 月"}


def card_chart(j, mode: str, d=None) -> str:
    """選股卡片的走勢圖：今日分時（平盤虛線、紅漲綠跌）或近 1／3 月（期初價虛線）；分時取不到時改顯示近 3 月。"""
    if mode == "today" and d is not None:
        html = ui.intraday_mini(d, title=intraday_title(d))
        if html:
            return html
        mode = "m3"
    if not HAS_Q:
        return ""
    n = 21 if mode == "m1" else 63
    df = raw_frame(BID, j)
    lab = {"m1": "近1月", "m3": "近3月"}.get(mode, "近3月")
    return ui.trend_mini(df["close"].tail(n + 1).tolist(), period=lab) if len(df) > 5 else ""


def pick_card(it, mode: str = "m3", d=None, q=None) -> str:
    t, j, pl = it["t"], it["j"], it["pl"]
    c = CH.get(t, {})
    zero = model_cap(it.get("h") or "mid") <= 0
    status = ui.badge("續留" if zero else "續抱", "#0e1a33") if it["kept"] else ui.badge("新進" + ("" if zero else "・今天買" if exec_day().startswith("今天") else "・下個交易日買"), "#2552aa")
    tone = ui.tone_badge(it["cs"].get("tone", "中性")) if it["cs"] else ""
    # v2.3.1 現價：證交所即時 → 今天的分時 → 研究資料收盤（標日期）；漲跌停另外標示
    bq = IDY.best_quote(q.loc[t].to_dict() if q is not None and len(q) and t in q.index else None, d, it["close"], it["ch"], RDAY)
    px, ch = bq["px"], bq["chg"]
    if pl is not None and bq["live"] and ui.ok(bq.get("prev")):
        pl = planlib.rebase(pl, bq["prev"])
    when = (IDY.status(d) if d is not None and bq["src"] != "close" and d["date"] > RDAY.date() else
            ("盤中" if bq["live"] else "")) or bq["label"]
    if bq["src"] in ("bid", "ask"):
        when += "・" + bq["label"]
    lock = {"up": "<span class='kq-lock up'>漲停</span>", "down": "<span class='kq-lock dn'>跌停</span>"}.get(bq["lock"], "")
    tag = (lock + "<span class='kq-sub' style='display:block;font-size:12px;font-weight:400'>" + ui.esc(when) + "</span>") if (when or lock) else ""
    lad = ui.ladder(px, pl.buy_low, pl.buy_high, pl.chase, pl.alert, compact=True) if pl else ""
    # v3.14（同儕評審第 5 章）：「模型排名」（值不值得買）與「價格適合度」（現在這個價位適不適合進場）分開標示
    _, fit_txt, fit_col = planlib.price_fit(px, pl, px if bq.get("lock") == "up" else np.nan)
    fit_txt = pos_zh(fit_txt, it.get("h") or "mid")
    lad += (f"<div class='kq-fit' style='font-size:12px;margin:2px 0 4px'><span class='kq-sub'>模型排名</span> <b>第 {it['n']} 名</b>{ui.evidence('tested')}"
            f"<span class='kq-sub'>｜價格適合度</span> "
            + prompt(t, f"<b style='color:{fit_col}'>{ui.esc(fit_txt)}</b>", bq, "名單卡") + f"{ui.evidence('ref')}</div>")
    rb = risk_badge(t)                                                 # v3.17 急跌風險、近 5 日跌停
    if rb:
        lad += f"<div style='margin:0 0 4px'>{rb}</div>"
    if it.get("missing"):                                          # v3.15 缺值透明（評審二 2.8）
        lad += (f"<div style='font-size:12px;color:#8a5a00;margin:0 0 4px'>缺值：{ui.esc('、'.join(it['missing'][:3]))}"
                "（排名時當成中性）</div>")
    themes = "".join(ui.tag(x, "g") for x in c.get("themes", [])[:2])
    return (f"<div class='kq-pcard'><div class='hd'><div><span class='rk'>{it['n']}</span><span class='kq-cd'>{t}</span>"
            f"<span class='nm'>{ui.esc(NAMES[j])}</span><span class='kq-sub'> {BOARD_ZH.get(BOARDS[j], '')}</span></div>"
            f"<div class='px'>{live_price(bq)}<small>{ui.chg(ch, px=px)}</small>{tag}</div></div>"
            f"<div class='grp'>{ui.tag(c.get('group', SECTORS[j]), 'gold')}<span class='kq-sub'>{ui.esc(c.get('segment', ''))}</span>{themes}</div>"
            f"<div class='sp'>{card_chart(j, mode, d)}</div>{lad}"
            f"<div class='ft'>{status} {tone}" + (f"<span class='kq-tag' title='名次加權：分數越高放越多（與回測相同）；這是名單內的權重，不是建議部位'>占名單 {it['w'] * 100:.1f}%</span>"
                                                    if it.get("w") else "") + f"<span class='why'>{ui.esc(it['reasons'])}</span></div></div>")


def render_picks(items, mode: str = "m3") -> str:
    tks = [it["t"] for it in items]
    ph = market_phase()
    # 交易日盤中／盤後（研究資料還沒更新前）：不論圖表選哪一種，價格都用今天的，避免顯示前一個交易日的漲跌
    intr = tw_intraday(tks) if mode == "today" or ph in ("盤前試撮", "盤中", "盤後") else {}
    q = quotes_for(tks)[0] if _tw_live() else None
    return concentration_html(items) + "<div class='kq-grid'>" + "".join(pick_card(it, mode, intr.get(it["t"]), q) for it in items) + "</div>"


def concentration_html(items) -> str:
    """v3.14 組合集中度（同儕評審 1.4）：最大單檔、有效檔數、最大族群。"""
    if not items or not all(it.get("w") for it in items):
        return ""
    cc = planlib.concentration([it["w"] for it in items], [CH.get(it["t"], {}).get("group", SECTORS[it["j"]]) for it in items])
    if not cc:
        return ""
    warn = cc["top_group_w"] >= 0.5
    sty = " style='color:#8a5a00'" if warn else ""
    return (f"<div class='kq-muted' style='margin:2px 0 6px;font-size:12.5px'>組合集中度：最大單檔 {cc['top_w']:.1%}｜有效檔數 {cc['eff_n']:.1f}／{cc['n']}"
            f"｜{cc['n_groups']} 個族群，最多的是 <b{sty}>{ui.esc(cc['top_group'])}</b>"
            f" {cc['top_group_n']} 檔、占名單 {cc['top_group_w']:.0%}" + ("（同族群過半，波動會一起放大）" if warn else "") + "</div>")


@st.cache_data(show_spinner=False, max_entries=8)
def holdings_of(bid, h) -> list[dict]:
    hb = hblock(h)
    if hb and hb.get("holdings") is not None:
        return hb["holdings"]
    rule, size, v = default_choice(h)
    R.cfg = CFG0
    tr = hb["tranches"] if hb else None
    try:
        return R.holdings(h, rule, size, v, tr, latest(h))
    except Exception:  # noqa: BLE001
        return []


def rank_trail(hist) -> str:
    xs = [x for x in hist if ui.ok(x)]
    if not xs:
        return "–"
    parts = [str(int(x)) if ui.ok(x) else "–" for x in hist[-5:]]
    return "→".join(parts)


def picks_mix_html(its) -> str:
    """v3.30 名單的資金分配：個股比重、族群比重兩個圓餅（SVG，手機也清楚）。"""
    ws = [(it["t"], NAMES[it["j"]], float(it.get("w") or 0)) for it in its]
    if not ws or sum(w for *_, w in ws) <= 0:
        return ""
    a = pie_html([f"{t} {n}" for t, n, _ in ws], [w for *_, w in ws], f"{len(ws)} 檔")
    grp: dict = {}
    for it, (_, _, w) in zip(its, ws):
        g = CH.get(it["t"], {}).get("group") or SECTORS[it["j"]]
        grp[g] = grp.get(g, 0.0) + w
    gs = sorted(grp.items(), key=lambda kv: -kv[1])
    b = pie_html([g for g, _ in gs], [w for _, w in gs], f"{len(gs)} 族群")
    return ("<div class='kq-panel' style='display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:10px 24px'>"
            f"<div><h4>名單怎麼加權（依名次）</h4>{a}</div><div><h4>族群分布（集中度）</h4>{b}</div></div>")


def holdings_return_chart(h):
    """v3.30 持股追蹤：每一檔從買進到現在的報酬（橫條，紅賺綠賠）。"""
    from kosto.charts import hbars
    try:
        hold = [x for x in holdings_of(BID, h) if x["ticker"] in TIDX and ui.ok(x.get("ret"))]
    except Exception:  # noqa: BLE001
        return
    if not hold:
        return
    hold = sorted(hold, key=lambda x: -x["ret"])
    st.plotly_chart(hbars([f"{x['ticker']} {NAMES[TIDX[x['ticker']]]}" for x in hold], [x["ret"] for x in hold],
                          height=max(160, 26 * len(hold) + 30), dark=DARK), width="stretch", theme=None, key=f"hold_ret_{h}",
                    config={"displaylogo": False, "displayModeBar": False})


def holdings_board(h, lt) -> str:
    """持股追蹤：模型目前持有哪些股票、何時檢查、預計續抱或賣出。"""
    rows, cards_, n = [], [], {"exit": 0, "watch": 0, "keep": 0}
    buf = BUF(h)
    now_set = [p["ticker"] for p in lt["picks"]]
    sold = [t for t in prev_picks(h) if t not in now_set and t in TIDX]
    style = {"exit": ("預計賣出", "#9c1854"), "watch": ("觀察", "#8a5a00"), "keep": ("續抱", "#0e1a33"), "sold": (f"{exec_day().split(' ')[0]}開盤賣出", "#9c1854")}
    hold = holdings_of(BID, h)
    held = {x["ticker"] for x in hold}
    for t in sold:
        if t in held:
            continue                                       # 其他份資金仍持有 → 併入下方該股那一列
        rows.append(("sold", t, "–", np.nan, "–", "今天（本期換股）", f"本期換出：排名已跌出前 {buf} 名或不符合條件"))
    for x in hold:
        if x["ticker"] not in TIDX:
            continue
        n[x["status"]] += 1
        if x["ticker"] in sold:
            x = dict(x, why=f"本期這份資金已換出（{exec_day().split(' ')[0]}開盤賣出）；其餘 {x['slots']} 份待各自檢查日。{x['why']}")
        entry = f"{x['entry_day'] or x['entry_signal'] or '–'}" + (f"<br><span class='kq-sub'>@{ui.price(x['entry_price'])}</span>"
                                                                    if ui.ok(x.get("entry_price")) else "")
        share = f"<br><span class='kq-sub'>持有 {x['slots']}/{x['nt']} 份資金</span>" if x["nt"] > 1 else ""
        rows.append((x["status"], x["ticker"], entry, x.get("ret"), rank_trail(x.get("rank_hist", [])),
                     f"約 {x['next_check']}{share}", x["why"]))
    trs, mc = [], []
    for status, t, entry, ret, trail, nxt, why in rows:
        j = TIDX[t]
        lab, col = style[status]
        trs.append([stock_cell(t), entry, ui.pct(ret, 1, color=True) if ui.ok(ret) else "–", f"<span class='kq-mono'>{trail}</span>",
                    nxt, f"{ui.badge(lab, col)}<div class='kq-sub' style='margin-top:3px;white-space:normal'>{ui.esc(why)}</div>"])
        mc.append(ui.mcard(f"<span class='kq-cd'>{t}</span><span class='nm'>{ui.esc(NAMES[j])}</span>", ui.badge(lab, col), "",
                           f"進場 {entry.split('<br>')[0]}　報酬 {ui.pct(ret, 1, color=True) if ui.ok(ret) else '–'}　排名 {trail}"
                           f"<br>下次檢查 {nxt.split('<br>')[0]}｜{ui.esc(why)}"))
    n_exit, n_watch, n_keep = n["exit"] + len([t for t in sold if t not in held]), n["watch"], n["keep"]
    head = (f"<div class='kq-muted' style='margin:2px 0 8px'>{ui.badge('預計賣出 %d' % n_exit, '#9c1854')} "
            f"{ui.badge('觀察 %d' % n_watch, '#8a5a00')} {ui.badge('續抱 %d' % n_keep, '#0e1a33')}　"
            f"規則：每份資金到「下次檢查日」時，排名仍在前 {buf} 名就續抱，跌出就在隔天開盤賣出、換成當時的新名單；"
            f"不設固定停利停損，所以賣點會隨排名浮動。排名走勢＝最近 5 次（每 5 個交易日）的名次；持有報酬算到 {RDAY:%m/%d} 收盤。</div>")
    if not trs:
        return head + "<div class='kq-muted'>目前沒有持股紀錄。</div>"
    desk = ui.table(["股票", "進場日／價", "持有報酬", "排名走勢", "下次檢查日", "判斷"], trs, left=(0, 1, 4, 5))
    return head + ui.resp(desk, "".join(mc))


def us_session_label(q: dict) -> str:
    """美股報價的時間說明：美股盤中（台北約 22:30～05:00）＝「盤中即時」，其餘＝「MM/DD（週X）收盤，下一個台股交易日開盤參考」。"""
    if not q.get("live"):
        return "前一個美股交易日收盤"
    now = pd.Timestamp.now(tz="Asia/Taipei")
    hm = now.hour * 60 + now.minute
    us_open = (hm >= 22 * 60 + 30 and now.weekday() < 5) or (hm < 5 * 60 and 0 < now.weekday() <= 5)
    if us_open:
        return f"美股盤中 即時 {q.get('time', '')}"
    bd = q.get("bar_date")
    if bd is not None and not pd.isna(bd):
        bd = pd.Timestamp(bd)
        return f"{bd:%m/%d}（週{'一二三四五六日'[bd.weekday()]}）美股收盤 → 下一個台股交易日開盤參考"
    return f"即時 {q.get('time', '')}"


def preopen_box() -> str:
    snap = world_snapshot()
    if "SOX" not in snap:
        return ""
    sox = snap["SOX"]
    lab, row, adv = overnight_read(sox["chg"])
    if not adv:
        return ""
    when = us_session_label(sox)
    nq = snap.get("NQF")
    nq_txt = f"｜那指期 {wchg('NQF', nq)}" if nq else ""
    return (f"<div class='kq-verdict'><b>開盤前看美股</b>　費半 {wchg('SOX', sox)}（{ui.esc(when)}）{nq_txt}"
            f"　<span class='kq-tag'>{ui.esc(lab)}</span><br><span class='kq-muted'>{row.get('stat', '')}</span><br>{ui.esc(adv)}</div>")


def crash_mode_now() -> bool:
    """v3.17：研究資料判定「急跌」，或今天觸發急跌警報（加權距一年高點 −15% 等，比研究資料新）。"""
    from kosto import crash as C
    try:
        stt = crash_state(BID)
        if stt and not stt.get("error") and C.regime(stt)[0] == "crash":
            return True
        df, _, _ = insight_frame(BID)
        cur = crash_now(df) if not df.empty else {}
        return any(ok_ for _, _, ok_ in cur.get("flags", []))
    except Exception:  # noqa: BLE001
        return False


def correction_banner():
    """v2.0／v2.2：大盤修正（距高點 ≥10%）或觸發急跌條件時，提醒先看盤勢儀表板。"""
    df, _, sto = insight_frame(BID)
    if not sto:
        return
    cur = crash_now(df) if not df.empty else {}
    on = [t for _, t, ok_ in cur.get("flags", []) if ok_]
    if not on and not sto.get("corr"):
        return
    col = "var(--bad)" if on or sto["score"] <= 2 else "var(--warn)"
    head = ("急跌警報：" + "｜".join(on) + "。") if on else f"大盤修正中：距近半年高點 {ui.pct(sto['dd'], 1)}。"
    st.markdown(f"<div class='kq-warn' style='border-color:{col}'>{ui.esc(head)}止穩訊號 {sto['score']}/8，"
                f"{'新資金建議分批、小量，不要在恐慌時殺低' if sto['score'] <= 2 else '可開始分批布局'}；"
                "<a href='./insight' target='_self'>看盤勢儀表板（急跌應變、分批計畫、反彈候選）→</a></div>", unsafe_allow_html=True)


def extras_note() -> str:
    """v3.26：選用研究（換股日平移、贏 0050、擁擠、巴菲特…）是今天算的，還是沿用上一次的結果（後補中）。"""
    ex = (RES or {}).get("extras") or {}
    tm = (RES or {}).get("timing") or {}
    last = ((RES or {}).get("protocol") or {}).get("last_date")
    t = f"名單 {tm['core_done'][11:16]} 算完" if tm.get("core_done") else ""
    if not ex:
        return ""
    if ex.get("date") == last and ex.get("fresh"):
        return "" + "，".join(x for x in (t, f"選用研究是今天（{last}）的結果") if x)
    if ex.get("date"):
        return "" + "，".join(x for x in (t, f"選用研究後補中：目前先顯示 {ex['date']} 的結果（不影響名單）") if x)
    return "" + "，".join(x for x in (t, "選用研究後補中（不影響名單）") if x)


def picks_status_banner(part: str = "all"):
    """part＝warn 只放還沒定版的提醒（最上面）、note 只放研究時間的小字（價位尺下面）。
    v2.1：初版／完整版的名單狀態（v3.28：15:13 起每 30 分鐘檢查）。v3.25：時間預算不足而略過的選用研究（名單不受影響）。
    v3.26：名單先發布、選用研究後補——後補中的研究先顯示上一次的結果，並註明日期。"""
    note = extras_note() if part != "warn" else ""
    if note:
        st.caption(note)
    sk = (RES or {}).get("skipped") or []
    if sk and part != "warn":
        st.caption("昨晚研究時間不夠，略過：" + "、".join(sk) + "（名單照常產生；這些研究下一次有時間時補上）")
    ds = (RES or {}).get("data_status") or {}
    if not ds or ds.get("complete") or part == "note":
        return
    col = "var(--ok)" if ds.get("final") else "var(--warn)"
    used = ds.get("margin_factors") or {}
    extra = ("；用到融資因子的期間：" + "、".join(f"{HZ.get(h, h)}（{'、'.join(FZH.get(f, f) for f in fs)}）" for h, fs in used.items())) if used else ""
    st.markdown(f"<div class='kq-warn' style='border-color:{col}'>{'✓ 名單已定版' if ds.get('final') else '初版名單'}：{ui.esc(ds.get('text', ''))}{ui.esc(extra)}</div>",
                unsafe_allow_html=True)


# ================================================================== v3.39 進場方式檢驗（kosto/entry.py）
def entry_setups() -> dict:
    """每個期間的（歷史名單, 母池, 母池大小, 模型, 持有天數）：有每日研究就用它的名單；示範模式用目前設定重跑回測。"""
    from kosto import entry as EN
    out = {}
    for h in HZ:
        hb = hblock(h)
        H = int(CFG0["horizons"][h]["days"])
        if hb is not None and hasattr(hb.get("tranches"), "iterrows") and hb.get("chosen"):
            out[h] = (hb["tranches"], hb["chosen_pool"]["rule"], int(hb["chosen_pool"]["size"]), EN.variant_from(hb["chosen"]), H)
            continue
        try:
            rule, size, v = default_choice(h)
            R.cfg = CFG0
            ev = R.evaluate(rule, size, h, v, keep=True)
            out[h] = (ev["_res"].tranches, rule, size, v, H)
        except Exception:  # noqa: BLE001
            continue
    return out


@st.cache_resource(show_spinner="檢驗進場方式（歷史名單 × 6 種進場方式；第一次約 10～60 秒）…", max_entries=1)
def entry_compute(bid) -> dict:
    from kosto import entry as EN
    return EN.summary(R, entry_setups())


def entry_data(run: bool = False) -> dict | None:
    """每日研究已算好（RES["entry"]）就直接用；否則按了按鈕才在 App 裡算（快取）。"""
    ex = (RES or {}).get("entry")
    if ex and any(isinstance((ex.get(h) or {}).get("table"), pd.DataFrame) for h in HZ):
        return ex
    if run or st.session_state.get("entry_run"):
        st.session_state["entry_run"] = True
        return entry_compute(BID)
    return None


def entry_section(h: str):
    """名單裡的股票常常「等拉回」、有時一檔都不能買：用歷史名單檢驗不同進場方式，回答「是不是該觀望、要不要放寬」。"""
    from kosto import entry as EN
    st.markdown(ui.section("名單裡的股票常常「等拉回」？進場方式檢驗（v3.39）",
                           "同一批歷史名單、同一個賣出點，只換買進方式；判斷規則在看結果之前寫好（docs/v3.39_protocol.md）"), unsafe_allow_html=True)
    ex = entry_data()
    if ex is None:
        c1, c2 = st.columns([1, 3], vertical_alignment="center")
        if c1.button("跑一次進場方式檢驗", key=f"entry_btn_{h}"):
            ex = entry_data(run=True)
        c2.markdown("<div class='kq-muted' style='font-size:12.5px'>每日研究下一次執行後會自動算好；現在也可以先在 App 裡跑（約 10～60 秒）。</div>",
                    unsafe_allow_html=True)
        if ex is None:
            return
    if ex.get("error"):
        st.markdown(f"<div class='kq-note'>{ui.esc(ex['error'])}</div>", unsafe_allow_html=True)
        return
    d = ex.get(h) or {}
    if d.get("error") or not isinstance(d.get("table"), pd.DataFrame) or not len(d["table"]):
        st.markdown(f"<div class='kq-note'>這個期間還算不出來（{ui.esc(d.get('error', '資料不足'))}）。</div>", unsafe_allow_html=True)
        return
    dec = d["decision"]
    col = "var(--ok)" if not dec.get("changed") else "#2552aa"
    st.markdown(f"<div class='kq-vcard' style='--kc:{col}'><div class='t'>{HZ[h]}：{ui.esc(dec['why'])}</div>"
                f"<div class='kq-muted' style='margin-top:4px'>{ui.esc(EN.advice(d))}</div></div>", unsafe_allow_html=True)
    st.markdown(ui.bullets([
        "「等拉回」不是掉出名單：名單每天都有，等拉回只是這個價位比交易計畫的追價上限高（約比前一天收盤高 2%～3.5%）。",
        "模型的回測成績是「隔日開盤直接買」算出來的；追價上限、買進區是後來加的風控建議，這一段就是在檢驗它們有沒有幫上忙。",
        f"歷史上新買進的股票有 {d['over_chase']:.0%} 開盤就超過追價上限（{d['n_lists']} 份名單，{ui.esc(d['since'])} 起）。"
        if ui.ok(d.get("over_chase")) else ""]), unsafe_allow_html=True)
    with st.expander("看三個期間的完整比較", expanded=False):
        for hh in HZ:
            dd = ex.get(hh) or {}
            t = dd.get("table")
            if not isinstance(t, pd.DataFrame) or not len(t):
                continue
            pick = dd["decision"]["rule"]
            st.markdown(f"<b>{HZ[hh]}</b>（{dd['n_lists']} 份名單，{ui.esc(dd['since'])} 起）", unsafe_allow_html=True)
            ci = dd.get("ci") if isinstance(dd.get("ci"), pd.DataFrame) and len(dd["ci"]) else pd.DataFrame()
            cm = ci.set_index("rule") if len(ci) else pd.DataFrame()
            g = lambda k, c: cm.loc[k, c] if k in cm.index else np.nan          # noqa: E731
            st.markdown(ui.table(["進場方式", "買到", "每個名額費後平均（期滿改買 0050）", "比現行多", "90% 區間", "名單較好比例", "沒買到放現金", "先買 0050 再換回", "情境上限（做不到）", "前半", "後半", ""],
                                 [[ui.esc(f"{r['rule']} {r['zh']}"), f"{r['fill']:.0%}", ui.pct(r["avg_0050"], 2, color=True),
                                   ui.pct(g(r["rule"], "diff"), 2, color=True) if r["rule"] != "B" else "（基準）",
                                   (f"{ui.pct(g(r['rule'], 'lo'), 2)}～{ui.pct(g(r['rule'], 'hi'), 2)}" if ui.ok(g(r["rule"], "lo")) else "–"),
                                   (f"{g(r['rule'], 'win_lists'):.0%}" if ui.ok(g(r["rule"], "win_lists")) else "–"),
                                   ui.pct(r["avg_cash"], 2, color=True), ui.pct(r.get("avg_swap"), 2, color=True), ui.pct(r.get("avg_bound"), 2, color=True), ui.pct(r["h1"], 2, color=True), ui.pct(r["h2"], 2, color=True),
                                   "★" if r["rule"] == pick else ""] for _, r in t.iterrows()], left=(0,)),
                        unsafe_allow_html=True)
            sens = dd.get("sens") if isinstance(dd.get("sens"), pd.DataFrame) else pd.DataFrame()
            fw = dd.get("forward") or {}
            extra = []
            if len(sens):
                extra.append("等拉回的天數（只報告）：" + "；".join(f"等 {int(r['wait'])} 天 現行 {ui.pct(r['B'], 2)}、只等拉回買點 {ui.pct(r['C'], 2)}"
                                                         for _, r in sens.iterrows()))
            if ui.ok(dd.get("locked")):
                extra.append(f"開盤就鎖漲停買不到的比例 {dd['locked']:.1%}（這些改成隔天開盤或等拉回才買，已照實計算）")
            if fw.get("n_lists"):
                ft_ = fw.get("table")
                if isinstance(ft_, pd.DataFrame) and len(ft_):
                    f2 = ft_.set_index("rule")
                    extra.append(f"前瞻（{fw['from']} 規則寫好之後的 {fw['n_lists']} 份名單）：開盤直接買 {ui.pct(f2.loc['A', 'avg_0050'], 2)}、"
                                 f"現行 {ui.pct(f2.loc['B', 'avg_0050'], 2)}")
            else:
                extra.append(f"前瞻：{fw.get('from', '2026-12-10')} 之後的名單要到換股日才有結果（短線約 1 週、中線約 1 個月、長線約 3 個月）")
            st.markdown("<div class='kq-muted' style='font-size:12.5px;margin:-4px 0 10px'>" + "<br>".join(ui.esc(x) for x in extra) + "</div>",
                        unsafe_allow_html=True)
        st.caption("報酬＝從買到那天到模型換股日開盤（同一個賣出點）；已扣個股與 0050 各自的來回成本。等拉回最多等 5 個交易日，期滿沒買到才在下一個開盤買 0050；「情境上限」假設第一天就知道會買不到，實際做不到，不參與判定。候補＝同一組權重下名單以外分數最高的 8 檔（近似）。"
                   "判定：比現行多 0.1 個百分點以上、而且前後兩半都比較好才建議改。只檢驗執行方式，不改選股模型。")


def page_picks():
    # v3.48：不新增頁面（維持原本 21 頁），在「今日選股」頁內切換 ChatGPT 3.45 的每日決策（自選池、最多 3 檔或空手；計分與手機版相同）
    header()
    top = st.container()                                                  # 結論放最上面，但要等期間選好才寫得出來
    with st.container(key="kq_pv"):                                       # v3.51.0 電腦放在同一列的右邊；手機排到最後，先看到名單
        view = st.segmented_control("檢視", ["正式模型名單", "每日決策（手機同步）"], default="正式模型名單", key="picks_view",
                                    label_visibility="collapsed") or "正式模型名單"
    if view != "正式模型名單":
        page_desk()
        return
    h = st.segmented_control("選股期間", list(HZ), format_func=lambda x: f"{HZ[x]}", default="mid", key="pick_h", label_visibility="collapsed") or "mid"
    lt = latest(h)
    off, d = paused(), f"{data_day(B):%m/%d}"                            # v3.50.0 四章：先看為什麼，再比較，價位放最後。資料過期時最後一章改成回顧
    with top:
        safe_block("名單結論", picks_head, h, lt, off)
    with st.container(key="kq_chap"):
        t = st.tabs(["名單與理由", "並排比較", "整合候選", "價位回顧" if off else "價位參考", "資料怎麼說"])
    with t[0]:
        safe_block("名單與理由", brief_section, h, lt, off)              # v3.52.0 一檔一列：分數從哪幾面來、理由、要注意什麼；點開看細節
    with t[1]:
        safe_block("並排比較", compare_section, h, lt)
    with t[2]:
        safe_block("整合候選", kx_section, h, lt)
    with t[4]:
        safe_block("資料怎麼說", ask_section)                            # v3.57.0 使用者的觀察拿去問歷史資料，每天重算
    with t[3]:
        if not off:
            _picks_body(h, lt)
            return
        st.markdown(f"<div class='kq-warn'><b>這一頁是 {d} 收盤後的樣子，不是今天的建議。</b>不要照舊的價位或動作下單；等下一次每日研究（{ui.esc(next_run_text())}）。</div>", unsafe_allow_html=True)
        _picks_body(h, lt, review=True)


@st.cache_data(show_spinner="拿歷史資料來回答…", max_entries=2)
def ask_data(bid: str, since: str) -> list[dict]:
    from kosto import ask as AK
    from kosto import supply as S
    tb = {h: (hblock(h) or {}).get("factor_table") for h in ("short", "mid", "long")}
    dd = None
    if "Q_V" in B.a and "Q_C" in B.a:
        n = min(len(B.a["R"]), len(B.a["Q_C"]))
        amt = np.nan_to_num(np.asarray(B.a["Q_V"], float)[-n:] * np.asarray(B.a["Q_C"], float)[-n:])
        cy = [TIDX[t] for t, _ in S.theme_members(S.THEME_BY_ID["cyber"]) if t in TIDX]
        dd = AK.down_days(np.asarray(B.a["R"], float)[-n:], amt, cy)
    se = (live_data(bid) or {}).get("_stocks")
    return AK.build(tb, dd, AK.seats(se, {str(t): SECTORS[j] for j, t in enumerate(B.tickers)}))


def ask_section():
    """使用者的看法拿去問歷史資料：短線追不追、強勢股抗不抗跌、長線趨勢或拉回、看不看營收、集中的產業有沒有比較強。"""
    from kosto import ask as AK
    xs = ask_data(BID, str(_live_log()[1]))
    if not xs:
        st.markdown("<div class='kq-note keep'>要等每日研究跑完，才有因子的歷史證據。</div>", unsafe_allow_html=True)
        return
    if B.meta.get("synthetic"):
        st.markdown("<div class='kq-note keep'>現在是合成示範資料，下面的答案沒有意義；真實資料會自動換成真的答案。</div>", unsafe_allow_html=True)
    st.markdown(AK.cards(xs), unsafe_allow_html=True)
    st.caption("答案每天由全市場歷史資料重算。這裡只回答問題，不改模型；想改模型，要先登錄成試驗線，跑滿前瞻再比。")


def seal_text(lt: dict) -> str:
    """這份名單有沒有在開盤前正式封存。沒有封存的，日後不能當證據，選期間的地方就要看得到。"""
    from kosto import sealtime as ST
    if not RES or not lt.get("date"):
        return ""
    s = ST.seal_status(RES)
    if s["list"] != str(lt["date"]):
        return ""
    at = pd.to_datetime(s["list_at"], errors="coerce")
    if s["list_sealed"] and not seal_of(lt)[1]:
        return "畫面上的名單和封存的不是同一份，不計入前瞻證據"
    if s["list_sealed"]:
        return "開盤前已正式封存" + (f"（{at:%m/%d %H:%M}）" if pd.notna(at) else "")
    return "現在是收盤預覽，23:00 後才正式封存" if ST.seal_need((RES.get("auto") or {}).get("seals"), now_tpe()) or now_tpe().hour < 23 and str(pd.Timestamp(lt["date"]).date()) == f"{now_tpe():%Y-%m-%d}" else "沒有正式封存，這份不計入前瞻證據"


def picks_head(h: str, lt: dict, off: bool):
    """今日選股的頁首：這份名單的一句結論、實測成績、使用狀態。"""
    zh, rs = HZ[h].split("(")[0].split("（")[0], safe_value(board_rows, h) or []
    tl, g = FA.tally(rs), cap_state().get(h) or {}
    n = ((live_data(BID) or {}).get("lists") or {}).get(h) or {}
    rec = (f"上線後到期 {n['comparable']} 份，扣成本平均{'贏' if n['m_net'] >= 0 else '輸'} 0050 {abs(100 * n['m_net']):.1f} 個百分點、勝率 {n.get('m_net_win', 0):.0%}。" if n.get("comparable") and ui.ok(n.get("m_net"))
           else "上線後還沒有到期的名單。")                                # 驗效報告裡短線落後 0050：選期間的地方就要看得到，不用跑去驗證頁
    sub = (pause_word() if off else "") + rec + (f"最集中在{ui.esc(tl['top_sector'])}（{tl['top_n']} 檔）。" if tl["top_n"] >= 2 else "")
    wait = off and data_wait()
    title = f"{pd.Timestamp(lt['date']):%m/%d} 的{zh}名單（回顧）" if off and not wait and lt.get("date") else LX.headline(rs, zh)
    gt = ((hblock(h) or {}).get("validation") or {}).get("gates")          # 驗效報告：長線只過 5／8。選期間的時候就要看得到
    sub += f"歷史門檻過 {int(gt['通過'].sum())}／{len(gt)}，前瞻證據 {ui.esc(evidence_text(h).replace('待證 ', ''))}。" if gt is not None and len(gt) else ""
    st.markdown(DK.head([f"持有 {H_DAYS[h]} 個交易日", f"名單 {pd.Timestamp(lt['date']):%m/%d}" if lt.get("date") else "", safe_value(seal_text, lt) or "", "分數來源：正式模型 B0"], title, sub, (), *seal_of(lt), off and not wait, hero_three(h, off and not wait)), unsafe_allow_html=True)


def brief_rows(h: str, lt: dict) -> list[dict]:
    """名單重點與並排比較共用的列：名次、名稱、產業、資金、離均線、變動、逐因子貢獻。"""
    from kosto import briefs as BR
    from kosto import frontpage as FP
    cp = (hblock(h) or {}).get("chosen_pool") or {}
    if not cp.get("rule"):
        r0, s0, _ = default_choice(h)
        cp = {"rule": r0, "size": s0}
    wt = {it["t"]: it.get("w") for it in pick_items(h, lt)}
    ex = FP.explain(B, lt, cp["rule"], int(cp["size"]))
    mv = BR.moves([r["ticker"] for r in ex], prev_picks(h))
    out = []
    for r in ex:
        j = TIDX.get(r["ticker"])
        out.append({"rank": r["rank"], "t": r["ticker"], "name": NAMES[j] if j is not None else r["name"], "sector": SECTORS[j] if j is not None else "", "w": wt.get(r["ticker"]), "d": leash_of(r["ticker"]),
                    "mv": mv.get(r["ticker"], ""), "state": r["state"], "detail": r["detail"], "missing": r["n_missing"]})
    return out


def evidence_text(h: str) -> str:
    """這個期間的模型扣成本以後有沒有證據。"""
    g = cap_state().get(h)
    if not g or not g["kill"]:
        return "待證；還沒有前瞻紀錄"
    n, need = g["ev"]["n"], g["ev"]["need"]
    if g["kill"] in ("停用", "退回基準", "人工檢視"):
        return g["kill"]
    return f"待證 {n}／{need} 份" if n < need else (f"{n} 份，保守下緣大於 0" if g["evidence"] > 0 else f"{n} 份，保守下緣還沒大於 0")


@st.cache_data(show_spinner=False, max_entries=6)
def worst_list(bid, h: str, stamp: str) -> str:
    """選股卡上的反例：這個期間已到期、可比的名單裡，扣成本後輸 0050 最多的那一份。沒有到期的就照實寫沒有。"""
    from kosto import forward
    log = [x for x in ((RES or {}).get("auto") or {}).get("picks_log") or [] if x.get("h") == h]
    t = forward.entry_returns(B, log) if log else pd.DataFrame()
    g = t[t["matured"].astype(bool) & t["comparable"].astype(bool)].dropna(subset=["excess_net_net"]) if len(t) else t
    if not len(g):
        return "還沒有到期的名單，連反例都還沒有"
    x = g.loc[g["excess_net_net"].astype(float).idxmin()]
    return f"{pd.Timestamp(x['date']):%Y/%m/%d} 那一份扣成本後 {x['net_w']:+.1%}，和 0050 差 {100 * float(x['excess_net_net']):+.1f} 個百分點（{len(g)} 份裡最差的）"


def held_tickers() -> list[str]:
    """選股卡要標出「你已經有」的代號：網址帶的持股、盤中頁填的張數、首頁試算填的既有持股、選股頁自己填的。只看這次瀏覽，不上傳、不寫檔。"""
    txt = str(st.session_state.get("fq_hold") or "")
    return list(dict.fromkeys(my_holdings() + [t for t in st.session_state.get("held_keep") or [] if t in TIDX] + [t for t in (ln.replace("，", ",").split(",")[0].strip() for ln in txt.splitlines()) if t in TIDX]))


def held_changed():
    """填完持股代號：記在這個分頁，順便寫進網址（重新整理或加書籤都還在）。"""
    codes = resolve_codes(str(st.session_state.get("held_in") or ""))
    st.session_state["held_keep"] = codes
    if codes:
        st.query_params["w"] = ",".join(codes)
    elif "w" in st.query_params:
        del st.query_params["w"]


EXPORT_NOTE = "研究紀錄：封存名單用真實價格回算，不是成交，也不是可新增部位"      # v3.51.0（RC17 8.3）匯出的名單一律帶資料截止日與性質


def round_trip_cost() -> float:
    from kosto.ledger import CostModel
    cm = CostModel()
    return 2 * cm.comm + cm.tax_stock + 2 * cm.slip_stock


def brief_section(h: str, lt: dict, off: bool = False):
    """v3.52.0 名單與理由：總表＋每一面在歷史上有沒有用。取代 3.51.0 的選股卡與研究短評，同樣的內容收進一張表。"""
    if not lt.get("picks"):
        st.info("沒有符合條件的標的。空手也是一種結果，不會硬湊。")
        return
    list_board(h, top=3)                                                   # v3.58.0 先看三檔
    safe_block("分數與風險", glance, h)
    safe_block("歷史對照", proof_section, h)
    with st.expander("標出我已經有的股票", expanded=False):
        if "held_in" not in st.session_state:
            st.session_state["held_in"] = ",".join(held_tickers())
        st.text_input("代號或名稱，逗號分隔", key="held_in", on_change=held_changed, placeholder="例：2330, 2603", help="只記在這個分頁和網址（可以加書籤），不會上傳，也不寫進任何檔案")


def compare_section(h: str, lt: dict):
    """v3.50.0 左邊排名、右邊並排兩到三檔（平板與電腦）；手機自動上下排。v3.51.0 左邊固定而且可以搜尋、切換期間保留選擇、加上同日同本金的走勢（RC17 8.3）。"""
    from kosto import briefs as BR
    rows = brief_rows(h, lt)
    if len(rows) < 2:
        st.info("名單不到兩檔，沒有東西可以比。")
        return
    st.markdown(ui.section("並排比較兩到三檔", "同一天、同一池、同一把尺；向右加分、向左扣分"), unsafe_allow_html=True)
    ss = st.session_state
    with st.container(key="kq_cmpw"):                                    # 平板也維持左右兩欄（CSS）
        a, b = st.columns([1, 2.9], gap="medium")
    lab = {r["t"]: f"{r['rank']}　{r['name']}" for r in rows}
    with a, st.container(key="kq_cmp_side"):
        q = (st.text_input("找代號或名稱", key="cmp_q", placeholder="例：2330") or "").strip()
        keep = [t for t in ss.get("cmp_keep") or [] if t in lab]         # 換期間時保留兩邊都有的
        show = [t for t in lab if not q or q in t or q in lab[t] or t in keep]
        pick = st.pills("選兩到三檔", show, format_func=lab.get, selection_mode="multi", default=keep if len(keep) >= 2 else [r["t"] for r in rows[:2] if r["t"] in show], key=f"cmp_{h}") or []
        if not [t for t in show if q in t or q in lab[t]]:
            st.caption(f"這份名單裡沒有「{q}」。")
        elif len(pick) > 3:
            st.caption("最多比三檔，先顯示前三個。")
        elif len(pick) < 2:
            st.caption("再選一檔就能比。")
        if len(pick) >= 2:
            ss["cmp_keep"] = list(pick[:3])
    with b:
        sel = [r for r in rows if r["t"] in pick[:3]]
        if len(sel) >= 2:
            fr = {r["t"]: r for r in board_rows(h)}
            st.markdown(DK.versus([fr[r["t"]] for r in sel if r["t"] in fr], FA.share(lt.get("weights") or {})) + "<div class='kd-sub'>模型分數怎麼來</div>" + BR.compare(sel), unsafe_allow_html=True)
            st.markdown(PL.fig("同一天、同一筆 100 萬", f"從 {_race_start():%Y/%m/%d} 開始，每一檔都放 100 萬；灰線是 0050。還原價、含息、沒有扣成本。這是過去走過的路，不是名單的績效。", BR.race(race_series([r["t"] for r in sel]), both=True, dates=pd.DatetimeIndex(B.days[-min(RACE_DAYS, len(B.days)):]))), unsafe_allow_html=True)


RACE_DAYS = 120


def _race_start():
    return pd.Timestamp(B.days[-min(RACE_DAYS, len(B.days))])


def race_series(ts: list[str]) -> list[dict]:
    """[{name, y（從 1 開始的淨值）, base}]：最近 120 個交易日的還原報酬累乘；上市不滿的股票不畫。"""
    n = min(RACE_DAYS, len(B.days))
    age = np.asarray(B.a["X_AGE"][-1], int) if "X_AGE" in B.a else np.full(len(B.tickers), 10**6)
    out = [{"name": NAMES[TIDX[t]], "y": np.r_[1.0, np.cumprod(1 + np.nan_to_num(np.asarray(B.a["R"][-n + 1:, TIDX[t]], float)))]} for t in ts if age[TIDX[t]] >= n]
    return [*out, {"name": "0050", "y": np.r_[1.0, np.cumprod(1 + np.nan_to_num(np.asarray(B.a["BENCH"][-n + 1:], float)))], "base": True}] if out else []


@st.cache_data(show_spinner="計算整合候選名單…", max_entries=6)
def line_picks(bid, key: str, h: str) -> list[str]:
    """一條影子線在最新資料上的名單（和 B0 同母池、同交易規則）。只給人看，不寫入任何紀錄。"""
    from kosto import watch as WT
    from kosto.backtest import run
    from kosto.shadow import latest_picks
    rule, size, v = default_choice(h)
    R.cfg = CFG0
    W, _ = R.schedule(rule, size, h, v)
    spec = R.spec(h, v)
    out = WT.variant(R, key, h, rule, size, v, W, spec)
    if out is None:
        return []
    view = out[2] if len(out) > 2 else R.view(rule, size)
    r = run(B, view, out[0], out[1], start_i=R.first_oos)
    return latest_picks(B, view, out[0], out[1], r.tranches, R.S)


def composite_ic_rows() -> list[dict]:
    import csv
    p = Path(__file__).resolve().parent / "kosto" / "data" / "composite_ic.csv"
    if not p.is_file():
        return []
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def kx_section(h: str, lt: dict):
    """v3.50.0 這一版的整合候選 KX：一半現行、一半證據權重。列名單差異與它的證據現況；不是正式名單。"""
    from kosto import briefs as BR
    from kosto import lines350 as L35
    st.markdown(ui.section("整合候選 KX：一半現行權重，一半證據權重", "研究線，不是正式名單；2026-12-29 起每天封存，用前瞻決定要不要換"), unsafe_allow_html=True)
    nm = lambda t: {"t": t, "name": NAMES[TIDX[t]] if t in TIDX else t}                                   # noqa: E731
    kx = line_picks(BID, "KX", h)
    b0 = [p["ticker"] for p in lt.get("picks") or []]
    if kx and b0:
        st.markdown(BR.versus([nm(t) for t in b0], [nm(t) for t in kx], "正式模型 B0", "整合候選 KX"), unsafe_allow_html=True)
    else:
        st.info("這個期間還算不出 KX 名單（因子或歷史不足）。")
    z = {"short": "短線", "mid": "中線", "long": "長線"}[h]
    rows = [r for r in composite_ic_rows() if r["期間"] == z and r["版本"] in ("B0", "KX", "OPT-EHO")]
    if rows:
        rng = lambda r, k, m=False: "～".join(f"{x:.3f}" for x in (min(q), max(q))) if (q := [float(v) for c, v in r.items() if c.startswith(k) and v not in ("", None) and (m or "缺項" not in c)]) else "–"                 # noqa: E731
        st.markdown(ui.table(["權重", "開發期", "歷史留出", "近一年", "沒有真實數字的權重", "缺的各假設 ±0.05，歷史留出"], [[{"B0": "正式 B0", "KX": "整合候選 KX", "OPT-EHO": "證據權重 OPT-EHO"}[r["版本"]], rng(r, "開發期"), rng(r, "歷史留出"), rng(r, "近一年"),
                                                                                                                 f"{float(r['沒有真實 IC 的權重']):.0%}" + (f"（{ui.esc(r['沒有真實 IC 的因子'])}）" if r["沒有真實 IC 的因子"] else ""), rng(r, "歷史留出", True)] for r in rows], left=(0,)), unsafe_allow_html=True)
    ex = (((RES or {}).get("influence") or {}).get("h") or {}).get(h) or {}
    if ex.get("B0") and ex.get("KX"):                                     # 名目權重不等於實際影響力：動能因子彼此同方向，影響力會放大
        fm = RES["influence"]["families"]
        a = lambda k, n: ex[k]["avg"]["actual"][fm.index(n)]                                              # noqa: E731
        st.markdown(f"<p class='kq-muted' style='font-size:15px'>實際左右名次的比例（最近 60 個換股日）：動能 B0 <b>{a('B0', '動能'):.0%}</b> → KX <b>{a('KX', '動能'):.0%}</b>，營收 {a('B0', '營收'):.0%} → {a('KX', '營收'):.0%}，"
                    f"估值獲利 {a('B0', '估值獲利'):.0%} → {a('KX', '估值獲利'):.0%}。整個母池的名次和 B0 相關 {ex['KX']['avg'].get('corr', float('nan')):.2f}。</p>", unsafe_allow_html=True)
    st.caption("表是整個母池的排序能力（等級相關），用你 2026-12-15 驗證報告的真實單因子數字推估，範圍來自三種因子間相關的假設。沒有真實數字的因子，權重留在分母、先當成沒有用（0）。這不是前 8 名的報酬：我們只買前幾名，排序比較好不代表賺比較多。"
               f"動能與營收的名目權重：B0 {'89%' if h == 'long' else '76%'}，KX 約 {'64%' if h == 'long' else '60%' if h == 'mid' else '58%'}。規則：先看 120 個交易日初篩（累積報酬比 B0 高、回撤不深超過 2 個百分點），過了才進確認池；不會自動換模。")


def _picks_body(h: str, lt: dict, review: bool = False):
    """價位參考：第一眼只看價位尺與名單變動，其他收在「想看更多」。review＝資料過期時的回顧，動作清單改寫成當時的紀錄。"""
    correction_banner()
    picks_status_banner("warn")
    its = pick_items(h, lt)
    if review:                                                           # v3.57.0 資料不是今天的：價位尺、大卡、地圖都不給價位，只留當時的名單
        its = [{**it, "pl": None} for it in its]
    now_set = [p["ticker"] for p in lt["picks"]]
    new = [it["t"] for it in its if not it["kept"]]
    sold = [t for t in prev_picks(h) if t not in now_set and t in TIDX]
    wmap = {it["t"]: it.get("w") for it in its}
    kept = [it["t"] for it in its if it["kept"]]
    chip = lambda t, x="": ui.schip(t, NAMES[TIDX[t]], x)                     # noqa: E731
    paper = model_cap() <= 0 if h == "mid" else model_cap(h) <= 0         # v3.50.0 上限 0% 時名單的變動是紙上紀錄，不寫成買賣指示；v3.51.0 看這個期間自己的資格
    try:
        if not review:
            best_now_section(h)                                          # v3.25 即時價位；v3.57.0 八檔放在同一把尺上
    except Exception as e:  # noqa: BLE001
        st.caption(f"即時名單略過：{e}")
    st.markdown(ui.action_board(f"當時的動作清單（{HZ[h]}，回顧）" if review else f"名單的變動（{HZ[h]}）" if paper else f"{exec_day()} 開盤要做的事（{HZ[h]}）",
                                f"名單日 {lt['date']} 收盤後產生" + ("；資料已過期，不要照做" if review else "；因模型新增的部位上限是 0%，這是紙上紀錄，不是下單指示。已經持有的人：移出＝模型不再續抱" if paper else "｜點股票看診斷"), [
        ("新進名單" if paper else "買進", "#2552aa", [chip(t, f"{wmap[t] * 100:.1f}%" if wmap.get(t) else "") for t in new if t in TIDX], "這次沒有新進" if paper else "今天沒有新買進"),
        ("移出名單" if paper else "賣出", "var(--bad)", [chip(t) for t in sold if t in TIDX], "這次沒有移出" if paper else "今天沒有要賣的"),
        ("續留" if paper else "續抱", "#6a86ea", [chip(t, f"{wmap[t] * 100:.1f}%" if wmap.get(t) else "") for t in kept if t in TIDX], "—")]),
        unsafe_allow_html=True)
    secs = pd.Series([SECTORS[TIDX[t]] for t in now_set if t in TIDX]).value_counts()
    if len(secs) and secs.iloc[0] >= 3:                    # v2.2 產業集中提醒（研究：同產業 ≤2～3 檔可降低回撤，但報酬也略降）
        st.markdown(f"<div class='kq-muted' style='margin:-4px 0 8px'>名單中有 {secs.iloc[0]} 檔{ui.esc(secs.index[0])}"
                    f"（占 {secs.iloc[0] / max(len(now_set), 1):.0%}），同族群容易一起漲跌" + ("。" if paper else "；想降低波動可只買其中 2 檔，其餘名額改用下一名（見「盤勢儀表板 → 特別時期選股」）。")
                    + "</div>", unsafe_allow_html=True)
    if new and crash_mode_now():                           # v3.17 急跌中：高風險或連續跌停的新進股暫不新買（歷史統計，非選股規則）
        from kosto import crash as C
        rk = crash_risk_map(BID)
        risky = [t for t in new if t in TIDX and ((rk.get(t) or {}).get("tier") == "高" or C.recent_limit_downs(B, t) >= 2)]
        if risky:
            st.markdown("<div class='kq-warn' style='border-color:var(--bad);margin:-2px 0 8px'>急跌期間："
                        + "、".join(f"{t} {ui.esc(NAMES[TIDX[t]])}" for t in risky)
                        + " 標示「急跌風險高」或近 5 日已有 2 根以上跌停，<b>暫不新買</b>，資金先留著分批（或改放 0050）。"
                        "歷史 6 次崩跌：這一級平均跌 31%、57% 出現 2 次以上跌停；連續第 2 根跌停後隔天再跌停 65%。"
                        "已持有的不在跌停價殺出。主模型名單不變（v3.17 急跌選股規則未過門檻）。</div>", unsafe_allow_html=True)
    data_strip()
    st.markdown(weather_html(compact=True), unsafe_allow_html=True)    # v3.18 模型天氣（只有弱勢狀態時顯示）
    if h == "short":                                                   # v3.19 逐年檢驗：短線近兩年落後 0050
        from kosto import review as rv
        ys = {y: x for k, y, *x in [(r[0], r[1], r[4], r[7]) for r in rv.V319_YEARS] if k == "short"}
        if 2025 in ys:
            st.markdown(f"<div class='kq-warn' style='margin:-2px 0 8px'>短線近兩年：2025 年落後 0050 {abs(ys[2025][0]):.0f} 個百分點（五種換股日全負）、"
                        f"2026 年 {ys[2026][0]:+.0f}；成本加倍時最近一年只剩 +8%。短線對成本與時點很敏感 → 只當參考，主力用中線（模型驗證頁 v3.19）。</div>",
                        unsafe_allow_html=True)
    hold = holdings_of(BID, h)
    n_sell = sum(1 for x in hold if x["status"] == "exit")
    with more_group("px"):
        with st.expander(f"持股追蹤（何時賣）{'・' + str(n_sell) + ' 檔預計賣出' if n_sell else ''}", expanded=False):
            st.markdown(holdings_board(h, lt), unsafe_allow_html=True)
            holdings_return_chart(h)                                            # v3.30 持股報酬橫條圖
        with st.expander("候補與排除：差一點進名單的", expanded=False):
            try:
                rk = ranks(BID, h)
                alt = rk[rk["valid"] & (rk["rank"] > 0)].sort_values("rank")
                alt = alt[~alt.index.isin(now_set) & (alt["rank"] <= BUF(h))]
                rows2, cards2 = [], []
                for t, r in alt.iterrows():
                    cl, ch = last_close(TIDX[t])
                    why = "、".join(clean_reason(x) for x in r["reasons"][:3])
                    badge_ = " " + ui.tag(f"前 {KH(h)} 名" if model_cap(h) <= 0 else "新資金可買", "g") if r["rank"] <= KH(h) else ""
                    rows2.append([f"{int(r['rank'])}{badge_}", stock_cell(t), chain_html(t, themes=False), ui.price(cl), ui.chg(ch, px=cl),
                                  f"<span class='sub'>{ui.esc(why)}</span>"])
                    cards2.append(ui.mcard(f"<span class='rk'>#{int(r['rank'])}</span><span class='kq-cd'>{t}</span>"
                                           f"<span class='nm'>{ui.esc(NAMES[TIDX[t]])}</span>{badge_}",
                                           f"{ui.price(cl)}<small>{ui.chg(ch, px=cl)}</small>", "", ui.esc(why)))
                st.markdown(f"<div class='kq-muted' style='margin:2px 0 8px'>排名在前 {BUF(h)} 名、但不在名單：已持有可續抱；"
                            + (f"標「前 {KH(h)} 名」的這次沒進名單，是因為名額先給續留股。</div>" if model_cap(h) <= 0 else f"標「新資金可買」者排名在前 {KH(h)}。</div>"), unsafe_allow_html=True)
                st.markdown(ui.resp(ui.table(["排名", "股票", "族群", "收盤", "漲跌", "主要加分"], rows2, left=(1, 2, 5)), "".join(cards2)),
                            unsafe_allow_html=True)
            except Exception as e:  # noqa: BLE001
                st.caption(f"無法計算候補：{e}")
            if lt.get("blocked"):
                st.markdown(ui.section("高分但被風控規則排除"), unsafe_allow_html=True)
                st.markdown(ui.table(["股票", "原因"], [[stock_cell(b["ticker"]), ui.esc(b["why"])] for b in lt["blocked"]
                                                      if b["ticker"] in TIDX], left=(0, 1)), unsafe_allow_html=True)
        with st.expander(f"{len(its) or KH(h)} 檔的大卡：走勢、標籤、資金怎麼分", expanded=False):
            mode = st.segmented_control("卡片走勢圖", list(CARD_CHART), format_func=CARD_CHART.get, default="today",
                                        key="pick_chart") or "today"
            st.markdown(f"<div class='kq-muted' style='margin:2px 0 8px'>市場階段 {ui.esc(STAGE_ZH.get(lt.get('market_stage'), '').split(' ')[0])}"
                        "｜走勢圖：虛線＝" + ("平盤（昨收），線在虛線上方紅、下方綠" if mode == "today" else "期初價，高於期初紅、低於綠")
                        + "｜價位尺：<span style='color:var(--bad)'>紫紅＝警戒價</span>、<span style='color:#2552aa'>藍＝參考買進區</span>、"
                        "<span style='color:#ba7f14'>金＝可小量追</span>、白線＝最新價</div>", unsafe_allow_html=True)
            if its:
                st.markdown(picks_mix_html(its), unsafe_allow_html=True)              # v3.30 資金分配圓餅（個股、族群）
                st.markdown(render_picks(its, mode), unsafe_allow_html=True)
            else:
                st.info("目前沒有符合條件的標的。")
        with st.expander("該不該等拉回？過去的檢驗", expanded=False):
            safe_block("進場方式檢驗", entry_section, h)                  # v3.39 名單裡的股票常常「等拉回」怎麼辦
        if not review:
            with st.expander("跟著費半會動多少、名單地圖、完整表格", expanded=False):
                safe_block("名單地圖", best_now_more, h)
        with st.expander("開盤前看美股", expanded=False):
            st.markdown(preopen_box(), unsafe_allow_html=True)
        with st.expander("回測成績、資料日期，以及這些數字怎麼看", expanded=False):
            picks_status_banner("note")
            if h in ("short", "mid"):
                st.markdown(same_signal_note(), unsafe_allow_html=True)
            hb = hblock(h)
            items = []
            ph = phase_stats(h)
            if ph is not None:
                items += [("回測年化 2021 起（五種換股日平均）", ui.pct(ph["樣本外年化_平均"], 1, color=True),
                           f"範圍 {ui.pct(ph['樣本外年化_最低'], 0)}～{ui.pct(ph['樣本外年化_最高'], 0)}｜0050 {ui.pct(ph['0050樣本外'], 1)}"),
                          ("近一年（未參與建模）", ui.pct(ph["近一年_平均"], 1, color=True),
                           f"範圍 {ui.pct(ph['近一年_最低'], 0)}～{ui.pct(ph['近一年_最高'], 0)}｜0050 {ui.pct(ph['0050近一年'], 1)}"),
                          ("最大回撤（平均）", ui.pct(ph["最大回撤_平均"], 1), "股價下跌時帳面可能先虧到這個幅度")]
            elif hb:
                ev = hb["eval"]
                items += [("回測年化（2021 至今）", ui.pct(ev.get("oos_cagr"), 1, color=True), f"同期 0050 {ui.pct(ev.get('oos_bench_cagr'), 1)}"),
                          ("近一年（未參與建模）", ui.pct(ev.get("hold_cagr"), 1, color=True), f"同期 0050 {ui.pct(ev.get('hold_bench_cagr'), 1)}"),
                          ("最大回撤", ui.pct(ev.get("oos_mdd"), 1), f"Sharpe {ev.get('oos_sharpe', np.nan):.2f}")]
            items += [("策略", f"<span style='font-size:15px'>{HZ_STYLE[h]}</span>", HZ_SUB[h])]
            st.markdown(ui.cards(items), unsafe_allow_html=True)
            st.markdown(evidence_legend(), unsafe_allow_html=True)               # v3.49.5（RC12 p.2 呈現防誤）
        with st.expander("五種換股日共識：不再取決於「哪一天開始買」", expanded=False):
            st.markdown(consensus_html(h), unsafe_allow_html=True)
        with st.expander("個股看盤：K 線、價位計畫、三大法人、融資券、大戶", expanded=False):
            opts = [p["ticker"] for p in lt["picks"] if p["ticker"] in TIDX]
            if opts:
                sel = st.selectbox("選擇個股", opts, format_func=lambda t: f"{t} {NAMES[TIDX[t]]}｜{CH.get(t, {}).get('group', '')}",
                                   key=f"pick_sel_{h}")
                stock_view(TIDX[sel], h, key=f"pv_{h}", review=review)
    st.caption("僅供研究參考，非投資建議；系統不會自動下單。回測以隔日開盤價成交並計入手續費、證交稅與滑價；"
               "價位計畫（買進區、追價上限、警戒價）為執行風控建議，未納入回測。")


# ================================================================== v3.25 ⚡ 現在最值得買（即時）
FIT_ORDER = {"dip": 0, "buy": 1, "buy_s": 2, "wait": 3, "lock": 4, "warn": 5, "none": 6}


def ref_flags() -> dict:
    """參考標記（研究中、不改名單）：投信擁擠（v3.24）、輝達特有連動最高 10%（v3.21）、關稅情境受影響深（v3.24 判斷）。"""
    from kosto import impact as I
    from kosto import supply as S
    out = {}
    for r in ((RES or {}).get("crowd") or {}).get("latest") or []:
        out.setdefault(r["ticker"], []).append("投信擁擠")
    st_ = (((RES or {}).get("shock") or {}).get("linkage") or {}).get("stocks") or []
    if st_:
        cut = np.nanquantile([x["beta_idio"] for x in st_], 0.9)
        for x in st_:
            if x["beta_idio"] >= cut:
                out.setdefault(x["ticker"], []).append("輝達連動高")
    sc = I.SCEN_BY_ID.get("tariff_301")
    deep = {g for g, d, *_ in (sc or {}).get("impacts", []) if d <= -2}
    if deep:
        for t in TIDX:
            if deep & set(S.groups_of(t)):
                out.setdefault(t, []).append("關稅受影響深")
    return out


def best_now(h: str) -> dict:
    """模型名單（排名＝已回測）× 即時價位（價格適合度＝參考）：誰現在可以買、誰要等。
    盤中與盤後用證交所報價（約 5 秒延遲）；其他時間用最近收盤。不改名單、不改排名。"""
    lt = latest(h)
    its = pick_items(h, lt)
    if not its:
        return {}
    tks = [it["t"] for it in its]
    q, live = None, False
    if market_phase() in ("盤前試撮", "盤中", "盤後"):
        try:
            q, _ = quotes_for(tks)
            if len(q) and "date" in q:
                q = q[q["date"].astype(str) > RDAY.strftime("%Y%m%d")]
            live = bool(len(q))
        except Exception:  # noqa: BLE001
            q = None
    fl = ref_flags()
    rows = []
    for it in its:
        t = it["t"]
        row = q.loc[t].to_dict() if q is not None and len(q) and t in q.index else None
        bq = IDY.best_quote(row, None, it["close"], it["ch"], RDAY)
        pl = it["pl"]
        if pl is not None and bq["live"] and ui.ok(bq.get("prev")):
            pl = planlib.rebase(pl, bq["prev"])
        code, fit_txt, col = planlib.price_fit(bq["px"], pl, bq["px"] if bq.get("lock") == "up" else np.nan)
        g = IDY.gate(bq, market_phase())
        if g["mode"] != "live":                                        # 非盤中＝照收盤資料規劃；盤中報價不合格＝暫停判斷
            code, fit_txt, col = "none", ("非盤中，僅供觀察" if g["mode"] == "plan" else f"暫停判斷：{g['why']}"), "var(--muted)"
        base = code if code != "buy_s" else "buy"
        rows.append({"n": it["n"], "t": t, "w": it.get("w"), "px": bq["px"], "chg": bq["chg"], "lock": bq.get("lock"), "code": code,
                     "fit": fit_txt, "col": col, "advice": planlib.entry_advice(base, pl), "base": base, "plan": pl, "mode": g["mode"], "kept": it["kept"], "flags": fl.get(t, []),
                     "pos": planlib.price_pos(bq["px"], pl), "reasons": it.get("reasons", ""), "j": it["j"], "live": bq["live"],
                     "ttl": g["ttl"], "px_ttl": IDY.left(bq.get("px_ttl"), bq) if bq.get("px_ttl") is not None and market_phase() == "盤中" and bq.get("verdict") not in ("closed", None) else None})
        if g["mode"] == "live":
            log_lit(t, bq, "現在最值得買", g["ttl"])
    rows.sort(key=lambda r: (FIT_ORDER.get(r["code"], 9) > 2, r["n"]))
    return {"rows": rows, "live": all(r["live"] for r in rows), "date": lt["date"], "h": h}


def best_view(h: str) -> dict:
    """v3.50.0 給人看的版本：不是盤中就只給參考區間（以前名單裡的股票在非盤中會寫「模型沒有選到」）；模型還沒過檢查點（上限 0%）時，「可進場、分批」換成價位在哪裡。"""
    b = best_now(h)
    if not b:
        return b
    idle = {"盤前": "還沒開盤", "盤前試撮": "試撮中"}.get(market_phase(), "收盤價")
    k = None if h == "mid" else h                                       # 中線是預設；短線、長線看自己的資格
    rows = [{**r, "fit": pos_zh(r["fit"], k), "advice": entry_text(r["base"], r["plan"], r["mode"], k),
             "act": ACT_ZH.get(r["code"]) if r["mode"] == "live" else "暫停判斷" if r["mode"] == "hold" and market_phase() == "盤中" else idle} for r in b["rows"]]
    cap = model_cap(k) if k else model_cap()
    return {**b, "rows": rows, "cap": cap, "paper": cap <= 0}


def regime_line() -> str:
    """現在的資金比例（v3.50.0 由「停用與試行」的上限決定，不再用風險屬性推）＋急跌狀態（v3.17）。"""
    txt = "因模型新增的部位：" + cap_text()
    if crash_mode_now():
        txt += "｜急跌中：" + ("已經持有的，先檢查標「急跌風險高」的" if model_cap() <= 0 else "新資金分批、標「急跌風險高」的先不買")
    return txt


def best_now_html(b: dict, top: int = 8, compact: bool = False) -> str:
    if not b or not b.get("rows"):
        return "<div class='kq-muted'>今天沒有名單（等每日研究更新）。</div>"
    rows = b["rows"][:top]
    act = [r for r in rows if r["code"] in ("dip", "buy", "buy_s")]
    nm = lambda t: f"{t} {ui.esc(NAMES[TIDX[t]])}" if t in TIDX else t                 # noqa: E731
    src = "證交所即時（約 5 秒延遲）" if b.get("live") else f"{RDAY:%m/%d} 收盤（非交易時間）"
    lit = lambda r, x: ui.expiring(x, r["ttl"], "提示已到期，等下一筆報價") if r.get("ttl") else x          # noqa: E731  v3.49.6 提示自己會到期
    held_n = sum(1 for r in rows if r["fit"].startswith("暫停判斷"))
    first = ("、".join(lit(r, f"<b>{nm(r['t'])}</b>（第 {r['n']} 名・{ui.esc(r['fit'])}）") for r in act[:4]) if act else
             (f"{held_n} 檔的即時報價不合格，暫停判斷（不是「沒有買點」）" if held_n else "沒有一檔的現價在參考買進區" if b.get("paper") else "目前沒有在買進區的名單股（都偏高或漲停）→ 掛買進區等拉回，或先放 0050"))
    if compact:
        return (f"<div class='kq-panel' style='margin:4px 0 10px'><b>現在最值得買</b>（中線名單 × 即時價位｜{src}）：{first}。"
                f"<a href='./picks' target='_self'>看完整名單與價位 →</a></div>")
    h = f"<div class='kq-muted' style='margin-bottom:4px'>{src}｜名單日 {ui.esc(b['date'])}｜{regime_line()}</div>"
    h += (f"<div class='kq-panel' style='margin-bottom:6px'><b>現價在參考區的</b>（模型待證，只供觀察）：{first}</div>" if b.get("paper") else
          f"<div class='kq-panel' style='margin-bottom:6px'><b>先買順序</b>（人工複核用，不是自動下單）：{first}</div>")
    trs = []
    for r in rows:
        tags = "".join(ui.tag(x, "") for x in r["flags"])
        trs.append([f"<b>{r['n']}</b>", stock_cell(r["t"]) if r["t"] in TIDX else r["t"], f"{r['w'] * 100:.1f}%" if r.get("w") else "–",
                    f"{ui.expiring(ui.price(r['px']), r['px_ttl'], '現價暫停') if r.get('px_ttl') and ui.ok(r['px']) else ui.price(r['px'])} {ui.chg(r['chg'], px=r['px'])}",
                    lit(r, f"<b style='color:{r['col']}'>{ui.esc(r['fit'])}</b>"), lit(r, ui.esc(r["advice"])),
                    ("續抱" if r["kept"] else "新進") + (" " + tags if tags else "")])
    h += ui.table(["排名", "股票", "占名單比重", "現價", "價格適合度", "現在的價位" if b.get("paper") else "現在怎麼做", "標記"], trs, left=(1, 5, 6))
    h += ("<div class='kq-muted'>排名與占名單比重＝模型（已回測，2021 起五種換股日）；價格適合度與做法＝價位尺（執行參考，未納入回測）；"
          "標記＝研究中的風險（投信擁擠、輝達連動高、關稅受影響深），只提醒、不改名單。"
          "為什麼不在盤中改排名：v1.7 測過「收盤前就進場」比隔天開盤差，模型照收盤資料、隔天開盤執行。</div>")
    return h


def price_row(r: dict, live: bool) -> dict:
    """best_view 的一列 → 價位尺的一列。盤中的字與價格沿用同一個到期時間，過期就自己收掉。"""
    pl, lit = r.get("plan"), (lambda x: ui.expiring(x, r["ttl"], "提示已到期，等下一筆報價")) if r.get("ttl") else (lambda x: x)
    px = ui.price(r["px"])
    out = {"n": r["n"], "t": r["t"], "name": NAMES[TIDX[r["t"]]] if r["t"] in TIDX else r["t"], "w": r.get("w"), "px": r["px"], "new": not r["kept"],
           "px_html": ui.expiring(px, r["px_ttl"], "現價暫停") if r.get("px_ttl") and ui.ok(r["px"]) else px, "chg_html": ui.chg(r["chg"], px=r["px"])}
    if pl is not None:
        out.update(lo=pl.buy_low, hi=pl.buy_high, cap=pl.chase, al=pl.alert)
    if live:
        out.update(word=lit(ui.esc(r["fit"])) if r["mode"] == "live" else "暫停判斷", tone="" if r["mode"] == "live" else "near")
    return out


def entry_edge(h: str) -> float | None:
    """隔天開盤直接買比等拉回平均多多少；檢驗沒有判定比較好就不寫。"""
    d = (entry_data() or {}).get(h) or {}
    t = d.get("table")
    if not isinstance(t, pd.DataFrame) or (d.get("decision") or {}).get("rule") != "A":
        return None
    t = t.set_index("rule")
    return float(t.loc["A", "avg_0050"] - t.loc["B", "avg_0050"]) if {"A", "B"} <= set(t.index) else None


def price_note(b: dict) -> str:
    """價位尺下面那一行：價格是哪裡、什麼時候的。"""
    idle = {"盤前": "還沒開盤", "盤前試撮": "試撮中", "盤中": "即時報價還沒連上"}.get(market_phase(), "")
    return ("證交所即時，約晚 5 秒" if b.get("live") else f"{RDAY:%m/%d} 收盤價" + (f"，{idle}" if idle else "")) + "。刻度是離現價幾 %；價位只是執行參考，沒有放進回測。"


def list_moves(h: str) -> tuple[int, int]:
    """這次名單換進、換出幾檔。"""
    now, old = {p["ticker"] for p in latest(h).get("picks") or []}, {t for t in prev_picks(h) if t in TIDX}
    return sum(not it["kept"] for it in pick_items(h, latest(h))), len(old - now)


def best_now_section(h: str):
    on = market_phase() in ("盤中", "盤前試撮")
    auto = st.toggle("盤中每 10 秒自動更新", value=True, key=f"best_auto_{h}") if on else False

    @st.fragment(run_every=10 if auto else None)
    def body():
        stale_guard()
        b = best_view(h)
        rows = (b or {}).get("rows") or []
        if rows:                                                       # v3.57.0 八檔同一把尺；v3.31 的卡片、地圖與表格收在下面
            pr = [price_row(r, on) for r in sorted(rows, key=lambda r: r["n"])]
            note = price_note(b)
            st.markdown(KY.strip(PB.facts(pr, *list_moves(h), bool(b.get("live")), safe_value(entry_edge, h))) + PB.board(pr, note), unsafe_allow_html=True)
        else:
            st.markdown(best_now_html(b), unsafe_allow_html=True)
    body()


def best_now_more(h: str):
    """價位尺以外的三樣：跟著費半會動多少（前五檔）、名單地圖、完整表格。"""
    from kosto.charts import pick_map
    b = best_view(h)
    rows = (b or {}).get("rows") or []
    if not rows:
        return
    try:
        us = xm_us_now()
    except Exception:  # noqa: BLE001
        us = {}
    links = xm_links(BID)
    top = sorted(rows, key=lambda r: (FIT_ORDER.get(r["code"], 9) > 2, r["n"]))[:5]
    st.markdown("<div class='kq-top5'>" + "".join(rank_card(r, links, us) for r in top) + "</div>", unsafe_allow_html=True)
    st.plotly_chart(pick_map(pick_map_rows(b), height=320, dark=DARK, **MAP_WORDS(b)), width="stretch", theme=None, key=f"pick_map_{h}",
                    config={"displaylogo": False, "displayModeBar": False})
    st.markdown(best_now_html(b), unsafe_allow_html=True)


# ================================================================== page: 盤中監控
def holdings_param() -> list[str]:
    raw = st.query_params.get("w", "")
    return [x for x in raw.replace("，", ",").replace(" ", ",").split(",") if x]


def resolve_codes(text: str) -> list[str]:
    out = []
    by_name = {n: t for t, n in zip(B.tickers, NAMES)}
    for x in text.replace("，", ",").replace("、", ",").replace(" ", ",").split(","):
        x = x.strip()
        if not x:
            continue
        if x in TIDX:
            out.append(x)
        elif x in by_name:
            out.append(by_name[x])
    return list(dict.fromkeys(out))


def watch_cards(codes, qx: dict, intr: dict | None = None, q=None, limit: int = 30) -> None:
    """v3.43 自選股卡片（參考看盤 App）：盤中＝即時強弱（最新盤中訊號）＋昨日趨勢；盤後＝今日焦點（法人）＋今日趨勢。"""
    if st.session_state.get("live_cards") == "不顯示" or not codes or not HAS_Q:
        return
    live = market_phase() in ("盤中", "盤前試撮")
    today = now_tpe().date()
    dw = "今日" if RDAY.date() == today else ("昨日" if live else f"{RDAY:%m/%d} ")
    cards = []
    for t in list(codes)[:limit]:
        if t not in TIDX:
            continue
        j = TIDX[t]
        try:
            ind = ind_frame(BID, j, "D", True)
            s_ = TC.summary(ind)
            closes = ind["close"].tail(60).to_numpy(float)
        except Exception:  # noqa: BLE001
            s_, closes = None, None
        px, chg, hs, code, txt = qx.get(t, (np.nan, np.nan, [], "none", ""))
        if not ui.ok(px) and s_:
            px = s_["close"]
        d = (intr or {}).get(t)
        ev = ISG.latest(intraday_events(t, d, q)) if (live and d is not None) else None
        focus = None
        if not live:
            try:
                r_ = raw_frame(BID, j).iloc[-1]
                focus = TC.focus_of({k: float(r_[k]) for k in ("foreign", "trust", "dealer", "volume") if k in r_})
            except Exception:  # noqa: BLE001
                focus = None
        extra = " ".join(ui.tag(HZ[x]) for x in hs) if hs else ""
        if code not in ("none",):
            extra += " " + ui.badge(pos_zh(txt), planlib.STATUS_STYLE[code])
        cards.append(TC.watch_card(t, NAMES[j], px, chg, closes, s_, href=f"./stock?s={t}", extra=extra,
                                   intraday=d if (d is not None and (live or d["date"] == today)) else None,
                                   event=ev, focus=focus, live=live, day_word=dw))
    if cards:
        st.markdown(ui.section("技術面卡片", ("盤中：即時強弱＝最新盤中訊號、趨勢＝多空力道 5 格" if live else
                                         "盤後：焦點＝三大法人買賣超占成交量最大的一方（≥5%）、趨勢＝多空力道 5 格")
                               + "｜點卡片看個股診斷｜參考，不在模型裡"), unsafe_allow_html=True)
        st.markdown("<div class='kq-wcs'>" + "".join(cards) + "</div>", unsafe_allow_html=True)


def page_live():
    header()
    st.caption("報價：證交所基本市況報導，約 5 秒延遲。")
    ph = market_phase()
    c1, c2 = st.columns([1.2, 2])
    lists = c1.pills("監控名單", list(HZ), selection_mode="multi", default=list(HZ), format_func=HZ.get, key="live_lists") or []
    hold_txt = c2.text_input("我的持股／自選股（代號或名稱，逗號分隔；會記在網址，可加入書籤）",
                             value=",".join(holdings_param()), key="live_hold", placeholder="例：2330, 2603, 聯發科")
    holds = resolve_codes(hold_txt)
    if ",".join(holds) != ",".join(holdings_param()):
        st.query_params["w"] = ",".join(holds)
    a1, a2 = st.columns([1, 1.4])
    auto = a1.toggle("盤中每 10 秒自動更新", value=ph in ("盤中", "盤前試撮"), key="live_auto")
    card_scope = a2.segmented_control("技術面卡片", ["持股／自選", "全部監控", "不顯示"], default="持股／自選" if holds else "不顯示",
                                      key="live_cards", label_visibility="collapsed") or "不顯示"

    @st.fragment(run_every=10 if auto else None)
    def board():
        stale_guard()
        member = {}
        for h in lists:
            for p in latest(h)["picks"]:
                member.setdefault(p["ticker"], []).append(h)
        uni = list(dict.fromkeys(list(member) + holds))
        uni = [t for t in uni if t in TIDX]
        if not uni:
            st.info("請選擇名單或輸入持股。")
            return
        q, err = quotes_for(uni) if ph != "休市" else (pd.DataFrame(), "")
        if err:
            st.caption(f"{err}")
        if ph in ("盤中", "盤前試撮"):                                    # v3.29 報價健康：讓使用者知道現在的價格是幾秒前的
            hh = quote_hub().health()
            st.caption(f"即時報價：證交所 {hh['ok_age']:.0f} 秒前更新｜近 1 分鐘 {hh['per_min']} 次請求（全 App 共用、保守限流）"
                       + (f"｜被擋 {hh['n_err']} 次" if hh["n_err"] else "") if hh.get("ok_age") is not None else "即時報價連線中…")
            if hh.get("best_feed") and hh["best_feed"] != "twse":                # v3.49.4 目前實際用的來源
                from kosto.feeds import FEED_ZH
                st.caption(f"目前報價主要來自 {FEED_ZH.get(hh['best_feed'], hh['best_feed'])}（中位數約 {hh['best_age']:.0f} 秒前）；"
                           "來源狀態見「系統狀態 → 即時報價來源」。")
        market_today(compact=True)
        intr = tw_intraday(uni)
        rows, chances, mcards, qx = [], [], [], {}
        for t in uni:
            j = TIDX[t]
            hs = member.get(t, [])
            h = "mid" if "mid" in hs or not hs else hs[0]              # 價位以中線計畫為準（不在中線名單時用所在名單）
            di = intr.get(t)
            bq = now_quote(t, di, q)
            pl = None if paused() else plan_today(j, h, bq)             # v3.50.0 資料過期：不用舊資料算的價位判斷今天
            live, px, chg = bq["live"], bq["px"], bq["chg"]
            lu = px if bq["lock"] == "up" else (float(q.loc[t, "limit_up"]) if bq["src"] not in ("yahoo", "close") and "limit_up" in q.columns
                                                 else np.nan)
            role = "pick" if hs else "none"
            if not hs:
                for hh in HZ:
                    try:
                        rk = ranks(BID, hh)
                        if t in rk.index and ui.ok(rk.loc[t, "rank"]) and rk.loc[t, "rank"] <= BUF(hh):
                            role = "keep"
                            break
                    except Exception:  # noqa: BLE001
                        pass
            if paused():
                code, txt = "none", ("今天的資料整理中" if data_wait() else "資料過期，停用")
            elif live:
                code, txt = planlib.live_status(px, pl, role, lu)
            elif pl and ui.ok(bq.get("px_last") if not ui.ok(px) else px) and (bq.get("px_last") if not ui.ok(px) else px) <= pl.alert:
                code, txt = "warn", "最後已知價跌破警戒"               # 風險提醒不因報價不合格而消失，但標明不是即時
            else:
                code, txt = "none", ("開盤後判斷" if ph in ("盤前", "盤前試撮") else f"{bq['label']}參考")
            if code in ("buy", "dip") and quote_gate(bq)["mode"] == "live":
                chances.append(t)
            qx[t] = (px, chg, hs, code, txt)
            sig = ui.badge(pos_zh(txt) if model_cap() <= 0 else txt.replace("可進場", "可複核").replace("拉回買點", "拉回・可複核") if ph == "盤中" else txt, planlib.STATUS_STYLE[code])     # 盤中只到「人工複核」
            if ph in ("盤中", "盤前試撮") and code != "warn":              # 盤中一律經過閘門：不合格就直接寫原因
                sig = prompt(t, sig, bq, "盯盤")
            vol = f"{bq['volume']:,.0f}" if live and ui.ok(bq["volume"]) else "–"
            src_tag = quote_tags(bq)
            rows.append([stock_cell(t), chain_html(t, themes=False), f"<b>{live_price(bq)}</b>{src_tag}", ui.chg(chg, px=px),
                         ui.intraday_mini(di, h=34, fluid=False, w=120, labels=False) or "–",
                         (f"{ui.price(bq['open'])}/{ui.price(bq['high'])}/{ui.price(bq['low'])}" if live and ui.ok(bq["open"]) else "–"),
                         vol, f"{ui.price(pl.buy_low)}～{ui.price(pl.buy_high)}" if pl else "–",
                         ui.price(pl.chase) if pl else "–", ui.price(pl.alert) if pl else "–",
                         sig,
                         " ".join(ui.tag(HZ[x]) for x in hs) + (ui.tag("持股", "g") if t in holds else "")])
            mcards.append(ui.mcard(f"<span class='kq-cd'>{t}</span><span class='nm'>{ui.esc(NAMES[j])}</span> "
                                   + " ".join(ui.tag(HZ[x]) for x in hs) + (ui.tag("持股", "g") if t in holds else ""),
                                   f"{live_price(bq)}<small>{ui.chg(chg, px=px)}</small>{quote_tags(bq)}",
                                   ui.intraday_mini(di, h=44, labels=False)
                                   + (ui.ladder(px, pl.buy_low, pl.buy_high, pl.chase, pl.alert, compact=True) if pl else ""),
                                   sig + (f" <span>量 {vol} 張</span>" if vol != "–" else "")))
        tm = q["time"].iloc[0] if len(q) else ("分時報價（證交所即時報價暫停，可能延遲約 20 分鐘）" if any(
            d_ is not None and d_["date"] > RDAY.date() for d_ in intr.values()) else f"{RDAY:%m/%d} 收盤價")
        st.markdown(f"<div class='kq-muted'>更新 {pd.Timestamp.now(tz='Asia/Taipei'):%H:%M:%S}｜報價時間 {ui.esc(tm)}｜{ph}</div>",
                    unsafe_allow_html=True)
        st.markdown(ui.resp(ui.table(["股票", "族群", "現價", "漲跌", "今日走勢（虛線＝平盤）", "開/高/低", "量(張)", "買進區", "追價上限",
                                      "警戒價", "狀態", "名單"], rows, left=(0, 1, 10, 11)), "".join(mcards)), unsafe_allow_html=True)
        st.markdown("<div class='kq-muted' style='margin-top:6px'>" + "　".join(
            f"{ui.badge(pos_zh(k_), planlib.STATUS_STYLE[c_])} {ui.esc(planlib.STATUS_HELP[c_].split('→')[0 if model_cap() <= 0 else -1].strip().replace('建議買進區', '參考買進區'))}"
            for c_, k_ in (("buy", "可進場"), ("dip", "拉回買點"), ("wait", "等拉回"), ("warn", "跌破警戒"), ("lock", "漲停不追")))
            + f"<br>價位（買進區、追價上限、警戒價）以前一個交易日（{RDAY:%m/%d}）收盤計算，同時在多個名單時以中線為準；"
              "除權息日或研究資料不是前一個交易日時，自動依證交所今日參考價等比例換算。</div>", unsafe_allow_html=True)
        if chances:
            (st.success if model_cap() > 0 else st.info)(("盤中可進場：" if model_cap() > 0 else "現價在參考區（模型待證，只供觀察）：") + "、".join(f"{t} {NAMES[TIDX[t]]}" for t in chances))
        watch_cards(holds if (holds and card_scope == "持股／自選") else uni, qx, intr, q)
        if holds:
            st.markdown(ui.section("持股健檢", "仍在任一期間的續抱門檻內 → 續抱"), unsafe_allow_html=True)
            hr, hc = [], []
            for t in holds:
                if t not in TIDX:
                    continue
                cells, acts = [], []
                for hh in HZ:
                    try:
                        rk = ranks(BID, hh)
                    except Exception:  # noqa: BLE001
                        rk = pd.DataFrame()
                    picks = [p["ticker"] for p in latest(hh)["picks"]]
                    if t in picks:
                        cells.append(ui.badge("在名單內", "#2552aa"))
                        acts.append("hold")
                    elif t in rk.index and ui.ok(rk.loc[t, "rank"]):
                        r = int(rk.loc[t, "rank"])
                        cells.append(f"第 {r} 名" + (" ✓" if r <= BUF(hh) else ""))
                        acts.append("hold" if r <= BUF(hh) else "out")
                    elif t in rk.index:
                        cells.append(f"<span class='sub'>{ui.esc(rk.loc[t, 'why'] or '排除')}</span>")
                        acts.append("out")
                    else:
                        cells.append("<span class='sub'>不在選股範圍</span>")
                        acts.append("na")
                bq_h = now_quote(t, intr.get(t), q)
                pl = plan_today(TIDX[t], "mid", bq_h)
                px = bq_h["px"]
                if pl and px <= pl.alert:
                    act = ui.badge("跌破警戒，重新檢視", "#9c1854")
                elif "hold" in acts:
                    act = ui.badge("續抱", "#0e1a33")
                elif "out" in acts:
                    act = ui.badge("下次檢查日換股", "#8a5a00")
                else:
                    act = ui.badge("非模型標的", "#5c667a")
                hr.append([stock_cell(t), ui.price(px)] + cells + [act])
                hc.append(ui.mcard(f"<span class='kq-cd'>{t}</span><span class='nm'>{ui.esc(NAMES[TIDX[t]])}</span>", ui.price(px), "",
                                   act + " " + "　".join(f"{HZ[hh]}：{c_}" for hh, c_ in zip(HZ, cells))))
            st.markdown(ui.resp(ui.table(["股票", "現價", "短線", "中線", "長線", "建議"], hr, left=(0, 5)), "".join(hc)),
                        unsafe_allow_html=True)
            st.caption(f"規則：仍在任一期間的續抱門檻內（短線前 {BUF('short')}、中線前 {BUF('mid')}、長線前 {BUF('long')} 名）→ 續抱；"
                       "全部跌出 → 在你的下一個檢查日換成名單上的新股票。")

    board()
    paper = model_cap() <= 0
    with st.expander("盤後：名單什麼時候更新、怎麼看" if paper else "盤後：決定明日標的（每晚自動更新）", expanded=False):
        when = ("- 系統每個交易日 **15:13 起每 30 分鐘**檢查新資料：收盤後先出名單，三大法人到齊再更新一次，**21:07 起**等證交所公布融資券（約 21:00～21:30），公布後約 30～40 分鐘出完整版（名單算完先發布、選用研究之後補）；"
                f"隔天開盤前打開「今日選股」即可看到最新名單（目前名單日：**{latest('short')['date']}**）。\n")
        night = "- 隔日 **開盤前** 先看「國際盤」：昨夜費半大跌 → 台股多半開低後盤中小幅收斂，不要開盤殺低；大漲 → 開高後常回落，不追開盤。\n"
        if paper:                                                         # v3.50.0 上限 0%：說明名單怎麼看，不寫明天要買賣什麼
            st.markdown(when + "- **名單怎麼看**：因模型新增的部位上限是 0%，名單只供觀察。「新進」是這次才進榜，「續留」是名次還在門檻內。\n"
                        "- **已經持有的人**：手上有、但已跌出門檻的，看「今日選股」的持股追蹤或下方「持股健檢」，重新檢視理由。\n" + night
                        + "- 參考買進區、追價上限、警戒價怎麼算，見「操作指南」。")
        else:
            st.markdown(when + "- **明日要買**：名單中標「新進」的股票；**續抱**：標「續抱」或仍在續抱門檻內；**要賣**：手上有、但已跌出續抱門檻（看「今日選股」的持股追蹤或下方「持股健檢」）。\n" + night
                        + "- 以「建議買進區上緣」以內掛單；**開盤跳空超過追價上限就不追**，盤中回到買進區再分批買。\n"
                        "- 13:25 前仍未成交 → 當天放棄，下一個交易日再看；不要用市價追。")


# ================================================================== page: 個股診斷
def verdict_for(t, h, live_px=np.nan, bq=None):
    """回傳 (等級, 標題, 細節)；等級 buy/hold/watch/no/na。"""
    j = TIDX[t]
    try:
        rk = ranks(BID, h)
    except Exception:  # noqa: BLE001
        rk = pd.DataFrame()
    picks = [p["ticker"] for p in latest(h)["picks"]]
    if paused():                                                       # v3.50.0 資料過期：只回顧當時的名次，不判斷買進區、不寫動作
        d = f"{data_day(B):%m/%d}"
        if t not in rk.index:
            return "na", "當時不在選股範圍", f"{d} 的成交量或規模沒有進入模型股票池"
        q = rk.loc[t]
        if not q["valid"]:
            return "na", f"{d} 被風控排除", f"原因：{q['why']}"
        return "na", f"{d} 第 {int(q['rank'])} 名", ("當時在名單內" if t in picks else f"當時不在前 {KH(h)} 名") + "；" + ("今天的資料整理中，不給價位" if data_wait() else "資料過期，今天不排名、不給價位")
    pl = plan_today(j, h, bq)
    px = live_px if ui.ok(live_px) else last_close(j)[0]
    lu = px if bq and bq.get("lock") == "up" else np.nan
    if t not in rk.index:
        return "na", "不在選股範圍", "成交量或規模未進入模型股票池，模型不評分"
    r = rk.loc[t]
    n = int(r["n_valid"]) if ui.ok(r["n_valid"]) else 0
    top = f"前 {max(1, int(round((1 - r['pct']) * 100)))}%"
    if not r["valid"]:
        return "no", "暫不建議（風控排除）" if model_cap(h) > 0 else "被風控規則排除", f"原因：{r['why']}｜分數位於股票池{top}"
    rank = int(r["rank"])
    if (model_cap() if h == "mid" else model_cap(h)) <= 0:              # v3.50.0 模型還沒過檢查點：只講名次與價位在哪裡，不寫「可以買」；v3.51.0 看這個期間自己的資格
        if t in picks or rank <= KH(h):
            g = quote_gate(bq)
            code, _ = planlib.live_status(px, pl, "pick", lu)
            return ("watch" if g["mode"] == "hold" or code not in ("buy", "dip") else "buy"), f"名單第 {rank} 名" if t in picks else f"第 {rank} 名（本期名單保留了續留股）", entry_text(code, pl, g["mode"])
        if rank <= BUF(h):
            return "hold", f"續留門檻內（第 {rank}/{n} 名）", f"不在前 {KH(h)} 名；已經持有的人照原規則，下次檢查日再看名次"
        return "no", f"不在名單（第 {rank}/{n} 名）", f"分數位於股票池{top}；持有者可在下次檢查日重新檢視"
    if t in picks or rank <= KH(h):
        g = quote_gate(bq)
        if g["mode"] == "hold":                                        # v3.49.6 盤中報價不合格：只講排名，不用昨收冒充現價判斷買點
            return "watch", f"名單第 {rank} 名・現價未確認", f"暫停判斷買進區：{g['why']}"
        code, txt = planlib.live_status(px, pl, "pick", lu)
        note = "" if t in picks else f"（排名前 {KH(h)}；本期名單保留了續抱股，空手者可列為首選候補）"
        if code in ("buy", "dip"):
            return "buy", f"在買進區，可人工複核（第 {rank} 名）", planlib.STATUS_HELP[code] + note
        if code == "wait":
            return "watch", f"名單第 {rank} 名，價位已高、先別追", planlib.STATUS_HELP["wait"] + note
        if code == "warn":
            return "watch", f"名單第 {rank} 名，但股價轉弱", planlib.STATUS_HELP["warn"] + note
        if code == "lock":
            return "watch", f"名單第 {rank} 名，但今天漲停", planlib.STATUS_HELP["lock"] + note
        return "buy", f"名單第 {rank} 名，價位在參考區", f"{txt}{note}"
    if rank <= BUF(h):
        return "hold", f"持有可續抱（第 {rank}/{n} 名）", f"未進前 {KH(h)} 名：空手者不新買，等它進入名單"
    return "no", f"不建議（第 {rank}/{n} 名）", f"分數位於股票池{top}；持有者可在下次檢查日換股"


VCOLOR = {"buy": "#2552aa", "hold": "#0e1a33", "watch": "#8a5a00", "no": "#5c667a", "na": "#5c667a"}
MODEL_OF = {"buy": "pick", "watch": "pick", "hold": "keep", "no": "out", "na": "na"}


def position_section(t: str, j: int, vs: dict, bq, live_px):
    """v3.11 個股診斷：空手怎麼做／持有怎麼做（可輸入平均成本、張數）。"""
    order = ["pick", "keep", "out", "na"]
    model = min((MODEL_OF[v[0]] for v in vs.values()), key=order.index)
    h_use = next((h for h in ("mid", "short", "long") if MODEL_OF[vs[h][0]] == model), "mid")
    pl = plan_today(j, h_use, bq)
    px = live_px if ui.ok(live_px) else last_close(j)[0]
    lu = px if bq and bq.get("lock") == "up" else np.nan
    role = {"pick": "pick", "keep": "keep"}.get(model, "none")
    code, txt = planlib.live_status(px, pl, role, lu)
    if quote_gate(bq)["mode"] == "hold" and code in ("buy", "dip"):
        code, txt = "none", "現價未確認，暫停判斷"
    paper = model_cap() <= 0 if h_use == "mid" else model_cap(h_use) <= 0
    st.markdown(ui.section("價位在哪裡、持有的人看什麼" if paper else "怎麼做：空手 vs 持有", f"依 {HZ[h_use]}模型與交易計畫；現價 {ui.price(px)}"
                           + ("（即時）" if ui.ok(live_px) else f"（{RDAY:%m/%d} 收盤）") + ui.evidence("ref")), unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1, 1, 1.2])
    cost = c1.number_input("我的平均成本（元，選填）", min_value=0.0, value=float(st.session_state.get(f"kq_cost_{t}", 0.0)),
                           step=0.05, format="%.2f", key=f"cost_in_{t}")
    lots_ = c2.number_input("持有張數（選填）", min_value=0, value=int(st.session_state.get(f"kq_lots_{t}", 0)), step=1, key=f"lots_in_{t}")
    st.session_state[f"kq_cost_{t}"], st.session_state[f"kq_lots_{t}"] = cost, lots_
    if cost > 0 and ui.ok(px):
        pnl = px / cost - 1
        amt = (px - cost) * lots_ * 1000 if lots_ else None
        c3.markdown(f"<div class='kq-panel' style='padding:8px 12px'>損益 <b style='color:{ui.color_of(pnl)}'>{pnl:+.1%}</b>"
                    + (f"｜<b style='color:{ui.color_of(pnl)}'>{amt:+,.0f}</b> 元" if amt is not None else "")
                    + (f"<br><span class='kq-muted'>距警戒價 {pl.alert / px - 1:+.1%}</span>" if pl else "") + "</div>", unsafe_allow_html=True)
    hcode, head, notes = planlib.holding_advice(px, cost if cost > 0 else np.nan, pl, model, "" if paper else code)      # v3.50.0 上限 0% 時不建議加碼，其他持有規則不變
    say = entry_text(code, pl, h=h_use) if paper else planlib.entry_advice(code, pl)
    if paper and code == "none":                                        # 不在名單、或現價還沒確認：只給參考區間
        say = entry_text(code, pl, "plan", h_use)
    left = (f"{ui.badge(pos_zh(txt, h_use), planlib.STATUS_STYLE.get(code, '#5c667a'))}<div style='margin-top:6px'>{ui.esc(say)}</div>"
            + (ui.ladder(px, pl.buy_low, pl.buy_high, pl.chase, pl.alert, compact=True) if pl else ""))
    right = (f"{ui.badge(head, planlib.HOLD_STYLE[hcode])}" + ui.bullets([ui.esc(x) for x in notes])
             + ("" if cost > 0 else "<div class='kq-muted'>輸入平均成本，會加上損益與停利／停損提醒。</div>"))
    a, b = st.columns(2)
    a.markdown(ui.panel("現在的價位" if paper else "○ 空手的人", left), unsafe_allow_html=True)
    b.markdown(ui.panel("已經持有的人", right), unsafe_allow_html=True)
    st.caption("第一層照模型規則（回測驗證過：排名在續抱門檻內就續抱、跌出門檻在下次檢查日換股；機械式停損在 v1.1 測試中拖累績效，所以不設）。"
               "成本、損益、停利停損那一層是資金控管紀律（未經回測）。成本只在這次開啟的頁面裡有效（關掉就清除），不會存到 GitHub。")
    if cost > 0 and ui.ok(px):
        safe_block("持股健檢", holdcheck_section, t, j, float(px), float(cost), model)            # v3.37


@st.cache_resource(show_spinner="整理歷史機率（第一次約 5～20 秒）…", max_entries=1)    # v3.40：大表共用一份、不每次複製
def hold_base(bid) -> pd.DataFrame:
    from kosto import holdcheck as HC
    return HC.base_table(B)


def holdcheck_section(t: str, j: int, px: float, cost: float, model: str):
    """v3.37 停損還是續抱：前景（展望分數）＋歷史機率（類似情況多常漲回成本）＋固定規則（kosto/holdcheck.py）。"""
    from kosto import holdcheck as HC
    now = HC.stock_now(B, j)
    pnl, need = px / cost - 1, cost / px - 1
    stt = HC.recover_stats(hold_base(BID), need, now["dd60"], now["outlook"])
    risk = (crash_risk_map(BID).get(t) or {}).get("tier")
    code, head, notes = HC.advise(pnl, model, now["outlook"], stt, risk)
    col = {"hold": "var(--ok)", "wait": "#2552aa", "watch": "var(--warn)", "switch": "var(--bad)", "own": "var(--muted)"}[code]
    same, allg = (stt or {}).get("same") or {}, (stt or {}).get("all") or {}
    st.markdown(ui.section("停損還是續抱？看前景與歷史機率（v3.37）",
                           "成本不會影響股價接下來怎麼走：看模型、展望，以及類似情況過去多常漲回成本"), unsafe_allow_html=True)
    o = now["outlook"]
    st.markdown("<div class='kq-hgrid' style='margin-bottom:10px'>"
                + ui.kpi("展望分數", f"{o:.0%}" if ui.ok(o) else "–", "佳 ≥60%｜弱 ≤40%", "var(--ok)" if ui.ok(o) and o >= 0.6 else "var(--bad)" if ui.ok(o) and o <= 0.4 else "var(--warn)")
                + ui.kpi("距 60 日高", ui.pct(now["dd60"], 1), "跌越深、波動越大", "var(--muted)")
                + ui.kpi("漲回成本需要", ui.pct(max(need, 0), 1) if need > 0 else "已獲利", f"目前損益 {pnl:+.1%}", "var(--muted)")
                + ui.kpi("類似情況 60 日內漲回成本", f"{same['p60']:.0%}" if ui.ok(same.get("p60")) else "–",
                         f"全部股票 {allg['p60']:.0%}" if ui.ok(allg.get("p60")) else "", col)
                + "</div>", unsafe_allow_html=True)
    st.markdown(ui.panel("持股的判斷（前景＋歷史機率）", ui.badge(head, col) + ui.bullets([ui.esc(x) for x in notes])), unsafe_allow_html=True)
    parts = [(k, v) for k, v in now["parts"].items()]
    if parts:
        st.markdown("<div class='kq-muted' style='margin:6px 0'>展望細項（全市場百分位，越高越好）："
                    + "｜".join(f"{ui.esc(k)} {('前 ' + str(max(1, round(100 - v * 100))) + '%') if v is not None else '–'}" for k, v in parts)
                    + "</div>", unsafe_allow_html=True)
    if stt:
        rows = []
        for lab, x in ((f"同一級：{stt['group']}", same), ("全部股票", allg)):
            rows.append([ui.esc(lab), f"{x.get('n', 0):,}"] + [f"{x[f'p{w}']:.0%}" if ui.ok(x.get(f"p{w}")) else "–" for w in HC.HORIZONS]
                        + [ui.pct(x.get("med60"), 1, color=True), f"{x['up60']:.0%}" if ui.ok(x.get("up60")) else "–"])
        st.markdown(ui.table(["過去 5 年的類似情況", "樣本"] + [f"{w} 日內漲回成本" for w in HC.HORIZONS] + ["之後 60 日報酬中位數", "60 日後上漲比例"],
                             rows, left=(0,)), unsafe_allow_html=True)
    st.caption("歷史機率＝過去 5 年每個換股日、研究範圍內可交易股票中，「距 60 日高的跌幅」與「展望分數」同一級的情況，之後 20／60／120 個交易日內"
               "收盤曾經漲到「需要的漲幅」的比例（同一檔不同日期會重複計入，機率是參考值）。判斷規則在看結果之前寫好（docs/v3.37_protocol.md），只顯示、不進選股模型。")


def parse_codes(txt: str) -> tuple[list[str], list[str]]:
    """v3.8 多檔對照：從一段文字找出股票（代號或公司名），回傳（找到的代號, 找不到的字）。"""
    import re
    found, miss = [], []
    name_idx = {str(n): t for t, n in zip(B.tickers, NAMES)}
    for tok in [x for x in re.split(r"[\s,，、;；/（）()]+", txt) if x]:
        code = re.match(r"^(\d{4,6}[A-Z]?)", tok)
        t = code.group(1) if code and code.group(1) in TIDX else name_idx.get(tok)
        if t is None and len(tok) >= 2 and not tok.isdigit():
            t = next((tt for nm, tt in name_idx.items() if tok in nm), None)
        if t and t not in found:
            found.append(t)
        elif not t and tok not in miss:
            miss.append(tok)
    return found[:40], miss


def fwd_fund(t: str) -> str:
    """v3.9 季報反推的前瞻基本面（只供參考、不在模型裡）：淨利率一年變化、最新一季獲利上修、成長合理價——
    資料包存的是在全市場（可交易股票）中的百分位；舊資料包沒有這三個因子就空白。"""
    fs = list(B.factors)
    if "f_margin_chg" not in fs or t not in TIDX:
        return ""
    U = B.a["U"][-1, TIDX[t]]
    out = []
    for k, lab in (("f_margin_chg", "淨利率改善"), ("f_eps_rev", "獲利上修"), ("f_garp", "成長合理價")):
        u = int(U[fs.index(k)])
        if u > 0:
            out.append(f"{lab} 前 {max(1, round(100 - (u - 1) / 65534 * 100))}%")
    return "｜".join(out)


def multi_check_html(txt: str) -> str:
    """v3.8 多檔對照：貼上雜誌或別人的名單 → 每檔在三個模型的判斷、題材、是否在反彈候選。"""
    from kosto import supply as S
    ts, miss = parse_codes(txt)
    if not ts:
        return "<div class='kq-muted'>沒有找到股票代號或名稱。</div>"
    rb = {x["ticker"]: k for k, x in enumerate(B.meta.get("rebound") or [], 1)}
    order = ["buy", "watch", "hold", "low", "risk", "na"]
    rows, mrows, cnt = [], [], {k: 0 for k in order}
    for t in ts:
        j = TIDX[t]
        vs = {h: verdict_for(t, h) for h in HZ}
        cat = [("risk" if v[1].startswith(("暫不建議", "被風控")) else "low") if v[0] == "no" else v[0] for v in vs.values()]
        cnt[min(cat, key=order.index)] += 1
        lab = CH.get(t) or chainlib.label(t, SECTORS[j])
        grp = lab.get("segment") or lab.get("group") or ""
        th = "、".join(S.themes_of(t)[:2])
        px, chg = last_close(j)
        why = lambda v: (v[2].split("｜")[0].replace("原因：", "") if v[1].startswith(("暫不建議", "被風控")) else "")   # noqa: E731
        cells = [ui.badge(vs[h][1], VCOLOR[vs[h][0]]) + (f"<div class='kq-muted' style='font-size:12px'>{ui.esc(why(vs[h]))}</div>"
                                                          if why(vs[h]) else "") for h in HZ]
        reb = f"第 {rb[t]} 名" if t in rb else "–"
        ff = fwd_fund(t)
        rows.append([stock_cell(t), ui.esc(grp) + (f"<div class='kq-muted' style='font-size:12px'>{ui.esc(th)}</div>" if th else "")
                     + (f"<div class='kq-muted' style='font-size:12px'>{ui.esc(ff)}</div>" if ff else ""),
                     *cells, reb, ui.num(px) + f"<div style='font-size:12px'>{ui.pct(chg, 1, color=True)}</div>"])
        mrows.append(ui.mcard(f"<span class='nm'>{t} {ui.esc(NAMES[j])}</span>", ui.num(px),
                              "".join(f"<div style='margin:2px 0'>{HZ[h]} {ui.badge(vs[h][1], VCOLOR[vs[h][0]])}"
                                      + (f" <span class='kq-muted' style='font-size:12px'>{ui.esc(why(vs[h]))}</span>" if why(vs[h]) else "")
                                      + "</div>" for h in HZ),
                              ui.esc(grp) + (f"｜{ui.esc(th)}" if th else "") + (f"｜反彈候選 {reb}" if t in rb else "")
                              + (f"<br>{ui.esc(ff)}" if ff else "")))
    head = (f"<div class='kq-verdict'>{len(ts)} 檔（取三個期間中最好的判斷）：<b>{cnt['buy']}</b> 檔在名單內、"
            f"{cnt['watch']} 檔在名單內但價位不在參考區、{cnt['hold']} 檔持有可續抱、{cnt['low']} 檔排名不夠前面、{cnt['risk']} 檔被風控排除、"
            f"{cnt['na']} 檔不在選股範圍。雜誌名單和模型重疊的，才是兩邊都看好的。</div>")
    tail = (f"<div class='kq-muted'>找不到：{ui.esc('、'.join(miss[:20]))}</div>" if miss else "")
    return head + ui.resp(ui.table(["股票", "族群／題材", "短線", "中線", "長線", "反彈候選", "收盤"], rows, left=(0, 1)),
                          "".join(mrows)) + tail + (
        f"<div class='kq-muted'>依研究資料 {RDAY:%m/%d} 收盤；點代號可看完整診斷。判斷說明：在名單內＝名單成員或排名前段；"
        "風控排除＝M 頭、過熱、乖離過大等；不在選股範圍＝模型不評分。"
        "族群欄下方的「淨利率改善／獲利上修／成長合理價」是全市場排名（前 x%，越小越好），由交易所本益比與月營收反推（v3.9），用來檢查雜誌說的三率三升、獲利成長是否屬實；"
        "歷史驗證顯示這些季報訊號公布時股價多半已反映，所以只供參考、不在模型裡。</div>")


def multi_check_section():
    with st.expander("多檔對照：貼上雜誌、投顧或朋友的名單，一次看模型怎麼評", expanded=bool(st.session_state.get("multi_q"))):
        mq = st.text_area("股票代號或名稱（空白、逗號或換行分隔，最多 40 檔）", key="multi_q", height=80,
                          placeholder="例：6669 2382 2317 2330 3017 2059 2308（理財周刊 AI 供應鏈估值表）")
        if mq.strip():
            st.markdown(multi_check_html(mq), unsafe_allow_html=True)


def page_stock():
    header()
    opts = sorted(B.tickers)
    q0 = st.query_params.get("s", "")
    idx = opts.index(q0) if q0 in TIDX else None
    t = st.selectbox("輸入股票代號或名稱", opts, index=idx, placeholder="例：2330 或 台積電（可直接打字搜尋）",
                     format_func=lambda x: f"{x} {NAMES[TIDX[x]]}", key="diag_sel")
    if not t:
        st.markdown(ui.panel("使用方式", ui.bullets([
            "輸入代號或公司名，看分數從哪幾面來、理由是什麼、要注意什麼。",
            "結果包含：五個面向與理由、三個期間的名次、參考買進區／追價上限／警戒價、K 線與技術指標、三大法人、融資券、大戶持股。",
            "只有成交量與規模達標、進入模型股票池的股票才會評分（約 500 檔）。"])), unsafe_allow_html=True)
        rows, lt = sheet_rows("mid")                                     # 還沒輸入時，先從今天的名單挑
        if rows:
            st.markdown(ui.section("還沒想到要看哪一檔？", f"從 {lt.get('date', '')} 的中線名單開始") + "<div class='kq-chips'>" + "".join(ui.schip(r["t"], r["name"], "") for r in rows) + "</div>", unsafe_allow_html=True)
        multi_check_section()
        return
    if q0 != t:
        st.query_params["s"] = t
    j = TIDX[t]
    live_px, bq = np.nan, None
    if market_phase() in ("盤前試撮", "盤中", "盤後"):
        q, _ = quotes_for([t])
        bq = now_quote(t, tw_intraday([t]).get(t), q)
        if bq["live"]:
            live_px = bq["px"]
    vs = {h: verdict_for(t, h, live_px, bq) for h in HZ}
    color = {"buy": "#2552aa", "hold": "#0e1a33", "watch": "#8a5a00", "no": "#5c667a", "na": "#5c667a"}
    items = []
    for h, (lvl, title, det) in vs.items():
        items.append((f"{HZ[h]}｜{HZ_SUB[h].split('・')[0]}", f"<span style='font-size:16px;color:var(--strong)'>{ui.badge(title, color[lvl])}</span>",
                       ui.esc(det)))
    best = next((h for h in ("mid", "short", "long") if vs[h][0] == "buy"), None)
    pl = plan_today(j, best or "mid", bq)
    if paused():
        inn = [HZ[h].split("(")[0].split("（")[0] for h in HZ if t in [p["ticker"] for p in latest(h)["picks"]]]
        msg = (f"<b>{pause_word()}</b>" + (f"當時在{'、'.join(inn)}名單內。" if inn else "當時不在任何一份名單內。")
               + f"下面的走勢、籌碼與估值都是當時的數字，只供回顧；下一次：{ui.esc(next_run_text())}。")
    elif model_cap() <= 0:                                              # v3.50.0 上限 0%：名次、價位、證據三句話，沒有「可以買」
        inn = [HZ[h].split("(")[0].split("（")[0] for h in HZ if vs[h][1].startswith("名單第")]
        ev_ = f"扣成本以後的證據：{ui.esc(evidence_text('mid'))}，因模型新增的部位上限是 0%，只供觀察。"
        if all(v[0] == "na" for v in vs.values()):
            msg = "<b>不在模型選股範圍</b>：成交量或規模沒有進入模型股票池，模型不評分；下面的走勢、籌碼與估值仍可參考。"
        elif inn:
            zone = f"參考買進區 <b class='kq-mono'>{ui.price(pl.buy_low)}～{ui.price(pl.buy_high)}</b>、追價上限 <b class='kq-mono'>{ui.price(pl.chase)}</b>、警戒價 <b class='kq-mono'>{ui.price(pl.alert)}</b>。" if pl else ""
            msg = f"<b>在{'、'.join(inn)}名單內。</b>{zone}{ev_}"
        elif any(v[0] == "hold" for v in vs.values()):
            msg = f"<b>在續留門檻內，但不是名單成員。</b>已經持有的人照原規則，下次檢查日再看名次。{ev_}"
        else:
            why = next((v[2].split("｜")[0].replace("原因：", "") for v in vs.values() if v[1].startswith("被風控")), "")
            msg = "<b>不在名單內</b>：" + (f"被風控規則排除（{ui.esc(why)}）。" if why else "三個模型都沒有把它排進續留門檻。")
    elif best:
        msg = (f"✓ <b>在名單內，價位也在買進區</b>：{HZ[best]}模型選到。參考價位 <b class='kq-mono'>{ui.price(pl.buy_low)}～{ui.price(pl.buy_high)}</b>，"
               f"高於 <b class='kq-mono'>{ui.price(pl.chase)}</b> 不追；跌破 <b class='kq-mono'>{ui.price(pl.alert)}</b> 重新檢視。") if pl else \
            f"✓ <b>在名單內</b>：{HZ[best]}模型選到。"
    elif any(v[0] == "watch" for v in vs.values()):
        h2 = next(h for h in HZ if vs[h][0] == "watch")
        pl = plan_today(j, h2, bq)
        msg = (f"<b>可以買但先等價位</b>：{vs[h2][2].split('（')[0]}。等回到 <b class='kq-mono'>{ui.price(pl.buy_low)}～{ui.price(pl.buy_high)}</b> 再分批。"
               if pl else f"<b>可以買但先等價位</b>：{vs[h2][2]}")
    elif any(v[0] == "hold" for v in vs.values()):
        msg = "<b>持有者續抱、空手者先觀望</b>：排名在續抱門檻內但沒有進名單。"
    elif all(v[0] == "na" for v in vs.values()):
        msg = "<b>不在模型選股範圍</b>：成交量或規模未進入模型股票池，模型不評分；可參考下方技術與籌碼自行判斷。"
    else:
        why = next((v[2].split("｜")[0].replace("原因：", "") for v in vs.values() if v[1].startswith("暫不建議（風控")), "")
        msg = ("<b>目前不建議買進</b>：" + (f"被風控規則排除（{ui.esc(why)}），等型態修復後再評估。" if why
                                            else "三個模型都沒有把它排進續抱門檻內。"))
    if best:
        msg = prompt(t, msg, bq, "個股診斷")
    safe_block("研究短評", stock_note, t, best or "mid")                # v3.52.0 五個面向放最上面：分數從哪幾面來、理由、要注意什麼
    st.markdown(f"<div class='kq-verdict'>{msg}</div>", unsafe_allow_html=True)
    st.markdown(ui.cards(items), unsafe_allow_html=True)
    ff = fwd_fund(t)
    if ff:
        st.markdown(f"<div class='kq-muted'>季報反推（v3.9，只供參考、不在模型裡）：{ui.esc(ff)}</div>", unsafe_allow_html=True)
    try:
        tg = stock_tags_html(t, j)                                   # v3.13 Yoda 式標籤＋營收公布反應
        if tg:
            st.markdown(tg, unsafe_allow_html=True)
    except Exception:  # noqa: BLE001
        pass
    if paused():                                                       # v3.50.0 交易計畫收起來，標明是回顧
        with st.expander(f"{data_day(B):%m/%d} 當時的交易計畫（回顧，不要照做）", expanded=False):
            position_section(t, j, vs, bq, live_px)
    else:
        position_section(t, j, vs, bq, live_px)
    stock_view(j, best or "mid", key="diag")                           # v3.52.0 加分、扣分已在最上面「模型怎麼給分」，這裡不再重複一行
    multi_check_section()


# ================================================================== page: 資金配置
def no50(w: dict) -> dict:
    """拿掉 0050、其餘按比例放大。"""
    ww = {k: v for k, v in w.items() if k != "0050" and v > 0}
    tot = sum(ww.values()) or 1.0
    return {k: v / tot for k, v in ww.items()}


@st.cache_data(show_spinner=False, max_entries=8)
def mix_stats(bid, weights: tuple, cash: bool = False):
    """cash=True：模型沒買滿時空出的資金放現金（完全不含 0050）。"""
    if not RES:
        return None
    col = "策略(不含0050)"
    navs = {h: (RES["horizons"][h]["nav"][col] if cash and col in RES["horizons"][h]["nav"] else RES["horizons"][h]["nav"]["策略"])
            for h in HZ if h in RES["horizons"]}
    any_h = next(iter(RES["horizons"].values()))
    navs["0050"] = any_h["nav"]["0050"]
    w = dict(weights)
    nav = planlib.blend_nav(navs, w)
    if nav.empty:
        return None
    b = navs["0050"].reindex(nav.index)
    hs = pd.Timestamp(RES["protocol"]["holdout_start"])
    full, last = perf(nav, b), perf(nav[nav.index >= hs], b[b.index >= hs])
    return {"nav": nav, "bench": b, "full": full, "last": last}


def beat_alloc_html() -> str:
    """v3.23 資金配置頁：報酬與回撤都勝過 0050 的組合（歷史門檻通過者），沒有就說明最接近的。"""
    bo = (RES or {}).get("beat0050") or {}
    cs = bo.get("cands") or []
    if not cs:
        return ""
    ok = [x for x in cs if x.get("pass")]
    if ok:
        x = max(ok, key=lambda z: (z["full"]["cagr"] - z["full"]["b_cagr"]))
        f = x["full"]
        return (f"<div class='kq-panel' style='border-left:4px solid var(--ok);margin:6px 0'><b>贏 0050 組合（v3.23 歷史門檻通過、{ui.esc(bo.get('fwd_start', ''))} 起前瞻追蹤）</b>："
                f"{ui.esc(x['key'])} {ui.esc(x['name'])}｜{ui.esc(bo.get('start', ''))} 起年化 {ui.pct(f['cagr'], 1)}（0050 {ui.pct(f['b_cagr'], 1)}）、"
                f"最大回撤 {ui.pct(f['mdd'], 1, sign=False)}（0050 {ui.pct(f['b_mdd'], 1, sign=False)}）。細節與目前權重：<a href='./validate' target='_self'>模型驗證</a>。"
                f"回測不保證未來；現在因模型新增的部位上限是 {model_cap():.0%}。</div>")
    return ("<div class='kq-muted' style='margin:6px 0'>v3.23「報酬與回撤都勝過 0050」的 8 個組合目前沒有一個通過全部門檻"
            "（見 <a href='./validate' target='_self'>模型驗證</a>）。</div>")


def page_alloc():
    header()
    with st.container(key="kq_chap"):                                    # v3.50.0 先看現在的上限，歷史比例另外一章
        now, hist = st.tabs(["錢怎麼放", "調比例，看歷史"])
    with now:
        money_section()                                                 # v3.34 我有 X 元怎麼放；v3.50.0 預設照停用與試行的上限
    with hist:
        mix_section()


def mix_section():
    """自己調 0050 與模型名單的比例，看 2021 年以來的回測。只說明風險怎麼變，不是建議。"""
    st.markdown(ui.section("調比例，看歷史", "0050 與模型名單各放多少，2021 年以來會怎樣；歷史回測，不是建議比例"), unsafe_allow_html=True)
    st.markdown(beat_alloc_html(), unsafe_allow_html=True)                  # v3.23
    c1, c2, c3 = st.columns([1, 2, 1])
    cap = c1.number_input("投資金額（元）", min_value=50_000, max_value=1_000_000_000, value=1_000_000, step=50_000)
    prof = c2.segmented_control("投資風格", list(planlib.PROFILES) + ["自訂"], default="保守型", key="alloc_prof") or "保守型"
    use50 = c3.toggle("包含 0050", value=True, key="alloc_50", help="關閉＝全部資金投入模型股票；模型沒買滿時空出的部分留現金")
    if prof == "自訂":
        s1, s2, s3, s4 = st.columns(4)
        w = {"0050": s1.slider("0050", 0, 100, 30, 5) / 100, "short": s2.slider("短線", 0, 100, 0, 5) / 100,
             "mid": s3.slider("中線", 0, 100, 40, 5) / 100, "long": s4.slider("長線", 0, 100, 30, 5) / 100}
        tot = sum(w.values()) or 1
        w = {k: v / tot for k, v in w.items()}
        st.caption("短線與中線名單重疊約 8 成，同時配置等於重複持有同一批股票，建議兩者擇一。")
    else:
        w = dict(planlib.PROFILES[prof])
        st.markdown(f"<div class='kq-muted'>{planlib.PROFILE_NOTE[prof]}</div>", unsafe_allow_html=True)
    _, _, sto = insight_frame(BID)
    if use50 and prof != "自訂" and sto and sto.get("corr") and sto.get("score", 9) <= 2:
        from kosto import market as mklib
        if st.toggle(f"套用修正期調整：0050 提高 20 個百分點（大盤距高點 {ui.pct(sto['dd'], 1)}、止穩訊號 {sto['score']}/8）",
                     value=True, key="alloc_tilt", help="止穩訊號 ≥3 項或回落小於 10% 時，系統會自動恢復基本比例"):
            w = mklib.tilt_weights(w, mklib.TILT)
    if not use50:
        w = no50(w) or {"mid": 0.5, "long": 0.5}
    mix_lbl = "＋".join(f"{('0050' if k == '0050' else HZ[k])} {v:.0%}" for k, v in w.items() if v > 0)
    ms = mix_stats(BID, tuple(sorted(w.items())), not use50)
    if ms:
        f, l = ms["full"], ms["last"]
        st.markdown(ui.cards([
            ("配置", f"<span style='font-size:15px'>{ui.esc(mix_lbl)}</span>", "每月再平衡" + ("" if use50 else "｜不含 0050")),
            ("回測年化（2021 至今）", ui.pct(f.get("cagr"), 1, color=True), f"0050 {ui.pct(f.get('bench_cagr'), 1)}"),
            ("近一年", ui.pct(l.get("cagr"), 1, color=True), f"0050 {ui.pct(l.get('bench_cagr'), 1)}"),
            ("最大回撤", ui.pct(f.get("mdd"), 1), f"Sharpe {f.get('sharpe', np.nan):.2f}")]), unsafe_allow_html=True)
        from kosto.charts import nav_figure
        pc, nc = st.columns([1, 2.2])                                     # v3.30 配置圓餅＋回測走勢並排
        pc.markdown(pie_html([("0050" if k == "0050" else f"{HZ[k]}名單") for k, v in w.items() if v > 0],
                             [v * cap for v in w.values() if v > 0], f"{cap / 1e4:,.0f} 萬"), unsafe_allow_html=True)
        nc.plotly_chart(nav_figure({f"配置：{mix_lbl}": ms["nav"], "0050": ms["bench"]}, height=240, dark=DARK), width="stretch",
                        theme=None, config={"displaylogo": False})
    with st.expander("一定要買 0050 嗎？（各配置含／不含 0050 的回測比較）", expanded=not use50):
        rows, mc, pairs = [], [], {}
        for name, ww in planlib.PROFILES.items():
            for flag in (True, False):
                if not flag and "0050" not in ww:
                    continue
                wx = ww if flag else no50(ww)
                m = mix_stats(BID, tuple(sorted(wx.items())), not flag)
                if not m:
                    continue
                if "0050" in ww:
                    pairs.setdefault(name, {})[flag] = m
                lbl = name + ("" if flag else "　→ 拿掉 0050")
                rows.append([ui.esc(lbl), ui.esc("＋".join(f"{('0050' if k == '0050' else HZ[k])} {v:.0%}" for k, v in wx.items() if v > 0)),
                             ui.pct(m["full"].get("cagr"), 1, color=True), ui.pct(m["full"].get("mdd"), 1), ui.num(m["full"].get("sharpe")),
                             ui.pct(m["last"].get("cagr"), 1, color=True), ui.pct(m["last"].get("mdd"), 1)])
                mc.append(ui.mcard(f"<span class='nm' style='font-size:14px'>{ui.esc(lbl)}</span>", ui.pct(m["full"].get("cagr"), 1, color=True),
                                   "", f"回撤 {ui.pct(m['full'].get('mdd'), 1)}　Sharpe {ui.num(m['full'].get('sharpe'))}　近一年 "
                                       f"{ui.pct(m['last'].get('cagr'), 1)}（回撤 {ui.pct(m['last'].get('mdd'), 1)}）"))
        st.markdown(ui.resp(ui.table(["配置", "比例", "年化(2021起)", "最大回撤", "Sharpe", "近一年", "近一年回撤"], rows, left=(0, 1)),
                            "".join(mc)), unsafe_allow_html=True)
        facts = []
        for name, pr in pairs.items():
            if True in pr and False in pr:
                a, b_ = pr[True]["full"], pr[False]["full"]
                facts.append(f"{name}：含 0050 年化 {ui.pct(a.get('cagr'), 1, sign=False)}、最大回撤 {ui.pct(a.get('mdd'), 1)}；"
                             f"拿掉 0050 → {ui.pct(b_.get('cagr'), 1, sign=False)}、{ui.pct(b_.get('mdd'), 1)}。")
        st.markdown(ui.bullets([
            "<b>0050 的角色</b>：不要落後大盤太多、不要把錢全壓在一個還沒證明的模型上。"] + [ui.esc(x) for x in facts] + [
            "0050 本身也會大跌（2022 年最大回撤約 −34%），和模型股票高度同向，所以加進來全期回撤改善有限；"
            "但在權值股獨強、模型落後大盤的期間（例如 2019–2020）可以縮小與大盤的落差，近一年含 0050 的配置回撤也較淺。",
            f"模型沒買滿 {K} 檔時（漲停買不到、名單不足），回測預設把空出的資金放 0050；關閉 0050 後改留現金，報酬差異很小。",
            f"這張表只說明歷史上拿掉 0050 以後起伏怎麼變。現在因模型新增的部位上限是 {model_cap():.0%}，這裡的比例都是試算。"]),
            unsafe_allow_html=True)
    st.markdown(ui.section("試算明細", "照上面的比例換算成股數；不是下單指示"), unsafe_allow_html=True)
    wmode = st.segmented_control("每檔資金分配", ["rank", "rank_invvol"], default="rank", key="alloc_wmode",
                                 format_func=lambda k: {"rank": "名次加權（預設、報酬較高）", "rank_invvol": "名次×波動（回撤較小）"}[k]) or "rank"
    if wmode == "rank_invvol":
        st.caption("v3.1 研究（五種換股日、2021–25 開發期）：同一份名單，波動大的股票少放。中線最大回撤少 6.7 個百分點，"
                   "但年化超額少 5.1 個百分點；短線回撤少 7.4、超額少 4.0。適合在意帳面起伏、不追求最高報酬的人。")
    vol_now = B.a["VOL60"][-1] if "VOL60" in B.a else None
    agg, sleeves = {}, []
    for h in HZ:
        if w.get(h, 0) <= 0:
            continue
        picks = [p for p in latest(h)["picks"] if p["ticker"] in TIDX]
        ws = planlib.stock_weights(len(picks), h, wmode if wmode == "rank_invvol" else CFG0["horizons"][h].get("weighting"),
                                   vols=[float(vol_now[TIDX[p["ticker"]]]) for p in picks] if vol_now is not None else None)
        sleeves.append(f"{HZ[h]} {w[h]:.0%}：{HZ_SUB[h]}")
        for p, wt in zip(picks, ws):
            t = p["ticker"]
            a = agg.setdefault(t, {"amt": 0.0, "src": []})
            a["amt"] += cap * w[h] * wt
            a["src"].append(f"{HZ[h]} {wt:.0%}")
    rows, mc = [], []
    for t, a in sorted(agg.items(), key=lambda kv: -kv[1]["amt"]):
        j = TIDX[t]
        px = last_close(j)[0]
        lot, odd = planlib.lots(a["amt"], px)
        pl = plan_of(j, "mid")
        sh = (f"<b>{lot}</b> 張" + (f" + {odd} 股" if odd else "")) if lot else f"<b>{odd}</b> 股（零股）"
        zone = f"{ui.price(pl.buy_low)}～{ui.price(pl.buy_high)}" if pl and not paused() else ""      # v3.50.0 過期時不留任何價位
        rows.append([stock_cell(t), chain_html(t, themes=False), " ".join(ui.tag(s) for s in a["src"]), f"{a['amt']:,.0f}",
                     f"{a['amt']/cap:.1%}", ui.price(px), sh, *([] if paused() else [zone or "–"])])
        mc.append(ui.mcard(f"<span class='kq-cd'>{t}</span><span class='nm'>{ui.esc(NAMES[j])}</span>", sh,
                           "", f"{a['amt']:,.0f} 元（{a['amt']/cap:.1%}）" + (f"　參考買進區 {zone}" if zone else "")))
    if w.get("0050", 0) > 0:
        rows.append(["<span class='cd'>0050</span><span class='nm'>元大台灣50</span>", ui.tag("核心 ETF", "gold"), ui.tag("核心"),
                     f"{cap * w['0050']:,.0f}", f"{w['0050']:.1%}", "–", "依現價換算", *([] if paused() else ["可定期定額"])])
        mc.append(ui.mcard("<span class='kq-cd'>0050</span><span class='nm'>元大台灣50</span>", f"{w['0050']:.0%}", "",
                           f"{cap * w['0050']:,.0f} 元，可定期定額"))
    if rows:
        st.markdown(ui.resp(ui.table(["股票", "族群", "來源（子帳戶權重）", "金額", "占總資金", f"參考價（{RDAY:%m/%d} 收盤）", "試算股數", *([] if paused() else ["參考買進區"])],
                                     rows, left=(0, 1, 2)), "".join(mc)), unsafe_allow_html=True)
    st.markdown(ui.panel("模型怎麼換股（回測照這樣算）", ui.bullets([ui.esc(s) for s in sleeves] + [
        "中線：把中線資金分成 4 份，每週用 1 份換成當週最新名單（每份約抱 4 週）；長線：分成 3 份，每 4 週換 1 份。",
        "股價太高買不到一張時，用零股（盤後零股或盤中零股）湊足金額。",
        f"模型名單不足 {K} 檔時，空出的比例" + ("放 0050（回測就是這樣計算）。" if use50 else "留現金（已關閉 0050）。")])),
        unsafe_allow_html=True)
    st.caption("回測為每月再平衡、含交易成本的歷史模擬，不代表未來報酬。")


# ================================================================== page: 大盤
def chart_controls(key: str, ma_default: list, ind_opts: dict, ind_default: list, rng_index: int):
    """K 線控制列（v1.9 精簡）：週期、區間一列；均線與指標收進「圖表設定」彈出選單。"""
    a1, a2, a3 = st.columns([1.1, 1, 1.3], vertical_alignment="bottom")
    per = a1.segmented_control("週期", list(PERIOD), format_func=PERIOD.get, default="D", key=f"{key}_per") or "D"
    rng = a2.selectbox("區間", list(RANGE), index=rng_index, key=f"{key}_rng")
    if IS_MOBILE:                                  # v2.2 手機：預設只開最常用的兩個副圖，圖比較不擁擠
        ind_default = [x for x in ind_default if x in ("boll", "volume", "power", "inst")][:3]
    with a3.popover("均線・指標設定", width="stretch"):
        mas = st.multiselect("均線", list(MA_OPTS), default=ma_default, format_func=MA_OPTS.get, key=f"{key}_ma")
        inds = st.multiselect("指標", list(ind_opts), default=ind_default, format_func=ind_opts.get, key=f"{key}_ind")
    return per, rng, mas, inds


@st.cache_data(show_spinner=False, max_entries=2)
def market_frame(bid) -> tuple[pd.DataFrame, bool]:
    """加權指數日資料：開高低收、成交金額(億)、三大法人(億)、融資券(億)、漲跌家數；第二個值＝是否有官方開高低。"""
    if "Q_MKT" in B.a and B.meta.get("q_mkt_cols"):
        df = pd.DataFrame(B.a["Q_MKT"].astype(float), index=pd.DatetimeIndex(B.meta["q_days"]), columns=B.meta["q_mkt_cols"])
    elif "Q_TAIEX" in B.a:
        df = pd.DataFrame({"close": B.a["Q_TAIEX"].astype(float)}, index=pd.DatetimeIndex(B.meta["q_days"]))
    else:
        return pd.DataFrame(), False
    df = df[df["close"].notna()]
    for c in ("open", "high", "low"):
        if c not in df:
            df[c] = np.nan
    real = df["open"].notna()
    has_ohlc = bool(real.tail(60).mean() > 0.8)
    prev = df["close"].shift(1).fillna(df["close"])            # 缺開高低的日子：以前一日收盤近似開盤
    df["open"] = df["open"].where(real, prev)
    df["high"] = df["high"].where(real, np.maximum(df["open"], df["close"]))
    df["low"] = df["low"].where(real, np.minimum(df["open"], df["close"]))
    df["volume"] = df["amount"] if "amount" in df else np.nan
    return df, has_ohlc


MARKET_REF_TW = ["2330", "2454", "2317", "2308", "2382"]       # 權值股：台積電、聯發科、鴻海、台達電、廣達


def market_today(compact: bool = False):
    """大盤今日走勢：加權指數分時（平盤線置中、紅漲綠跌）＋盤中參考（權值股、那斯達克期貨、櫃買）。"""
    d = taiex_intraday()
    c1, c2 = st.columns([1.75, 1]) if not compact else (st.container(), None)
    with c1:
        st.markdown("<div class='kq-h' style='margin:8px 0 4px'><span class='t'>加權指數｜今日走勢</span>"
                    "<span class='s'>分時｜虛線＝平盤（昨收），線在上方紅、下方綠</span></div>", unsafe_allow_html=True)
        if d is None:
            st.markdown(f"<div class='kq-muted'>{no_yahoo('分時資料暫時無法取得（Yahoo Finance），請稍後重新整理；K 線與統計不受影響。')}</div>",
                        unsafe_allow_html=True)
        else:
            st.markdown(intraday_stats(d, 2), unsafe_allow_html=True)
            intraday_chart(d, key=f"tx_intra_{'c' if compact else 'm'}", height=200 if (compact or IS_MOBILE) else 240, digits=2, volume=False)
    if c2 is None:
        return
    rows = []
    tw = tw_intraday(MARKET_REF_TW)
    rows += [(f"{t} {NAMES[TIDX[t]]}", tw.get(t), "") for t in MARKET_REF_TW if t in TIDX]
    wd = world_intraday(["NQF", "SOX"])
    rows += [("那斯達克期貨", wd.get("NQF"), ""), ("費城半導體", wd.get("SOX"), "")]
    otc = ""
    if market_phase() in ("盤中", "盤後", "盤前試撮"):
        q, _ = live_quotes((INDEX_CH["櫃買指數"],))
        if len(q) and ui.ok(q["price"].iloc[0]):
            otc = (f"<div class='kq-imini'><span class='n'>櫃買指數</span><span class='g kq-muted'>{ui.num(q['price'].iloc[0], 2)}</span>"
                   f"<span class='c'>{ui.chg(q['chg'].iloc[0], px=q['price'].iloc[0], digits=2)}</span></div>")
    body = mini_rows(rows) + otc
    c2.markdown(ui.panel("盤中參考｜權值股・美股期貨", (body or "<div class='kq-muted'>分時資料暫時無法取得。</div>")
                         + "<div class='kq-muted' style='margin-top:6px'>每列小圖都以平盤為中線。v2.1 研究：今年台股盤中跟著那斯達克期貨走的程度明顯變高"
                           "（每小時相關 0.34→0.54），盤中大跌時可先看期貨是否止跌。</div>"), unsafe_allow_html=True)


def page_market():
    header()
    st.caption("法人與融資＝個股張數 × 收盤價加總估算，單位億元。")
    data_strip(("price", "institutional", "margin", "mkt"))
    df, has_ohlc = market_frame(BID)
    if df.empty:
        st.info("大盤資料將在下一次每日研究後提供。")
        return
    last, prev = df.iloc[-1], df.iloc[-2] if len(df) > 1 else df.iloc[-1]
    tx = taiex_now()
    inst = sum(float(last.get(c, np.nan)) for c in ("foreign", "trust", "dealer") if ui.ok(last.get(c)))
    mchg = last.get("mflow", np.nan) if ui.ok(last.get("mflow")) else last.get("mbal", np.nan) - prev.get("mbal", np.nan)
    stage = latest("mid").get("market_stage", "UNKNOWN")
    items = [("加權指數" + ("（即時）" if tx.get("live") else ""), f"{tx.get('px', last['close']):,.0f}",
              f"{ui.chg(tx.get('chg', last['close'] / prev['close'] - 1), px=tx.get('px', last['close']), digits=2)}　{(tx.get('date') or df.index[-1]):%m/%d}"),
             ("成交金額", f"{last.get('volume', np.nan):,.0f} 億" if ui.ok(last.get("volume")) else "–",
              f"20 日均 {df['volume'].tail(20).mean():,.0f} 億" if "volume" in df else ""),
             (("三大法人（上市官方）", f"{ui.lots_fmt(last['o_foreign'] + last['o_trust'] + last['o_dealer'])} 億",
               f"外資 {last['o_foreign']:+,.0f}｜投信 {last['o_trust']:+,.0f}｜自營 {last['o_dealer']:+,.0f}")
              if all(ui.ok(last.get(c)) for c in ("o_foreign", "o_trust", "o_dealer")) else
              ("三大法人合計（估）", f"{ui.lots_fmt(inst)} 億" if ui.ok(inst) else "–",
               "外資 " + (f"{last['foreign']:+,.0f}" if ui.ok(last.get("foreign")) else "–") + "｜投信 "
               + (f"{last['trust']:+,.0f}" if ui.ok(last.get("trust")) else "–"))),
             (("融資金額（上市官方）", f"{last['o_margin']:,.0f} 億",
               f"今日 {last['o_margin'] - prev.get('o_margin', np.nan):+,.0f} 億｜張數 {ui.pct(last['o_mlots'] / prev.get('o_mlots', np.nan) - 1, 1)}"
               if ui.ok(prev.get("o_margin")) else "")
              if ui.ok(last.get("o_margin")) else
              ("融資餘額（市值估）", f"{last.get('mbal', np.nan):,.0f} 億" if ui.ok(last.get("mbal")) else "–",
               f"今日增減 {mchg:+,.0f} 億（以張數變化計）" if ui.ok(mchg) else "")),
             ("上漲／下跌家數", f"{last.get('up', np.nan):,.0f}／{last.get('down', np.nan):,.0f}" if ui.ok(last.get("up")) else "–",
              f"市場階段 {ui.esc(STAGE_ZH.get(stage, stage).split(' ')[0])}")]
    st.markdown(ui.cards(items), unsafe_allow_html=True)
    market_today()
    opts = {k: v for k, v in IND_OPTS.items() if k != "holders"}
    opts["volume"] = "成交金額"
    per, rng, mas, inds = chart_controls("mk", [5, 20, 60, 240], opts, ["boll", "volume", "kd", "macd", "inst", "margin"], 2)
    from kosto.charts import kline
    ind = ta.indicators(ta.resample(df[[c for c in ("open", "high", "low", "close", "volume", "foreign", "trust", "dealer", "mbal", "sbal")
                                        if c in df]], per))
    bars = max(20, RANGE[rng] // {"D": 1, "W": 5, "M": 21}[per])
    fig = kline(ind, dark=DARK, mas=tuple(mas), boll="boll" in inds, panels=[x for x in inds if x != "boll"], bars=bars,
                height=(300 + 95 * len([x for x in inds if x != "boll"])) if IS_MOBILE else None,
                unit="億", vol_label="成交金額(億)")
    if IS_MOBILE:                                  # 觸控：單指拖曳用來捲動頁面，不要拖動圖表
        fig.update_layout(dragmode=False)
    st.plotly_chart(fig, width="stretch", theme=None, key="mk_fig",
                    config={"displaylogo": False, "scrollZoom": not IS_MOBILE, "displayModeBar": not IS_MOBILE,
                            "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]})
    if not has_ohlc:
        st.caption("加權指數的開高低將在下一次每日研究後補齊（目前以前一日收盤近似開盤）。")
    st.markdown(ui.section("台股熱力圖", "面積＝近 20 日成交金額、顏色＝漲跌（紅漲綠跌，越深越多）；電子依產業鏈層級與細族群分組"),
                unsafe_allow_html=True)
    heatmap_section("mk_heat", default_top=150)
    if "up" in df:
        brd = df[["up", "down"]].tail(60)
        import plotly.graph_objects as go
        from kosto.charts import THEME
        BG, GRID, TXT, MUTED = THEME[bool(DARK)]
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(x=[d.strftime("%m/%d") for d in brd.index], y=brd["up"], name="上漲家數", marker_color=ui.UP))
        fig2.add_trace(go.Bar(x=[d.strftime("%m/%d") for d in brd.index], y=-brd["down"], name="下跌家數", marker_color=ui.DOWN))
        fig2.update_layout(barmode="relative", height=200, margin=dict(l=8, r=40, t=8, b=8), paper_bgcolor=BG, plot_bgcolor=BG,
                           font=dict(color=TXT, family="Inter, Noto Sans TC, sans-serif"), legend=dict(orientation="h", y=1.15),
                           xaxis=dict(type="category", nticks=10, gridcolor=GRID), yaxis=dict(gridcolor=GRID, side="right"))
        st.markdown(ui.section("多空家數（近 60 日）"), unsafe_allow_html=True)
        st.plotly_chart(fig2, width="stretch", theme=None, config={"displaylogo": False, "displayModeBar": False})


# ================================================================== v2.0 資料依據（每頁顯示用了哪一天的資料）
DD_LABEL = {"price": "收盤", "institutional": "法人", "margin": "融資券", "valuation": "本益比", "revenue": "月營收",
            "world": "美股", "etf": "ETF", "mkt": "官方合計"}


def data_strip(keys=("price", "institutional", "margin", "valuation", "revenue", "world")):
    """「分析依據」：各資料集最新日期；比收盤日舊的標黃。研究資料日落後應有交易日 → 紅色提醒。"""
    dd = B.meta.get("data_dates") or {"price": str(data_day(B).date())}
    base = dd.get("price")
    chips = []
    for k in keys:
        v = dd.get(k)
        if not v:
            continue
        late = k in ("institutional", "margin", "valuation", "etf", "mkt") and base and v < base
        txt = v[5:] if len(v) == 10 else (v[:4] + "/" + v[5:] if len(v) == 7 else v)
        chips.append(f"<span class='kq-chip{' late' if late else ''}'>{DD_LABEL.get(k, k)} {txt}</span>")
    exp = freshness.final_day(pd.Timestamp.now(tz="Asia/Taipei"))
    warn = ""
    if pd.Timestamp(base) < exp:
        warn = (f"<div class='kq-warn'>分析依據 {pd.Timestamp(base):%m/%d} 收盤；最新交易日應為 {exp:%m/%d}，"
                "資料還沒更新（看頁首燈號）。盤中請搭配「盤中監控」的即時報價。</div>")
    lates = [c for c in chips if " late'" in c]
    mob = (f"<div class='kq-strip'><span class='kq-muted'>分析依據</span><span class='kq-chip'>收盤 {base[5:] if base else '–'}</span>"
           + ("".join(lates) if lates else "<span class='kq-chip'>各資料同步</span>") + "</div>")
    st.markdown(ui.resp(f"<div class='kq-strip'><span class='kq-muted'>分析依據</span>{''.join(chips)}</div>", mob) + warn, unsafe_allow_html=True)


# ================================================================== v2.0 市場解讀
@st.cache_data(show_spinner=False, max_entries=2)
def insight_frame(bid):
    from kosto import market as mklib
    df, _ = market_frame(bid)
    if df.empty:
        return df, pd.DataFrame(), {}
    if "foreign" in df and df["foreign"].notna().any():
        c = mklib.checklist(df)
        sto = mklib.state(df, c, latest("mid").get("market_stage", ""))
    else:
        c, sto = pd.DataFrame(), {}
    return df, c, sto


@st.cache_data(show_spinner=False, max_entries=8)
def group_moves(bid, n=5):
    """類股（細產業）近 5／20 日中位數報酬與上漲家數比例（成交金額前 500 名）。"""
    if "Q_C" not in B.a:
        return pd.DataFrame()
    C = pd.DataFrame(adj_closes(BID), index=pd.DatetimeIndex(B.meta["q_days"]), columns=B.tickers).ffill()
    g = pd.Series({t: (CH.get(t) or {}).get("group", "其他") for t in B.tickers})
    cap = B.a["CAP"][-1] if "CAP" in B.a else np.ones(len(B.tickers))
    top = pd.Index(B.tickers)[np.argsort(-np.nan_to_num(cap))[:500]]
    r5 = C.iloc[-1] / C.iloc[-6] - 1
    r20 = C.iloc[-1] / C.iloc[-21] - 1
    t = pd.DataFrame({"g": g, "r5": r5, "r20": r20}).loc[top]
    t = t[t["g"].astype(str).str.len() > 0]
    out = t.groupby("g").agg(n=("r5", "size"), r5=("r5", "median"), r20=("r20", "median"), up=("r5", lambda s: float((s > 0).mean())))
    return out[out["n"] >= 4].sort_values("r5", ascending=False)


# ================================================================== v2.2 盤勢儀表板（原「市場解讀」＋急跌應變＋特別時期選股＋模型體檢）
V22_TESTS = [  # docs/v2.2_crash_protocol.md：五種換股日、開發期 2021–2025（資料到 2026-10-22）
    ("B1 急跌時動能因子權重減半", "+0.6", "+0.02", "+1.2", "+3.2", "−0.2", "未通過（需 ≥ +1.5）"),
    ("B2 同上、急跌後 40 日內維持", "−0.3", "+0.01", "+1.4", "+0.7", "−3.3", "未通過"),
    ("C2 同產業最多 2 檔", "−3.8", "−0.05", "+4.7", "−4.2", "−3.5", "未通過（超額降太多）"),
    ("C3 同產業最多 3 檔", "−1.1", "−0.01", "+2.4", "+0.0", "−0.4", "未通過（差 0.1，列入觀察）"),
]


def crash_now(df) -> dict:
    """急跌狀態：研究資料（B.meta crash_stats.current）＋盤中即時（加權分時、前一晚費半即時報價）。"""
    from kosto import market as mklib
    cs = B.meta.get("crash_stats") or {}
    cur = dict(cs.get("current") or {})
    tx = df["close"].astype(float).dropna() if "close" in df else pd.Series(dtype=float)
    if not cur and len(tx) > 30:
        r = tx.pct_change().to_numpy()
        k = 0
        while k < len(r) - 1 and r[-1 - k] < 0:
            k += 1
        hi = float(tx.tail(250).max())
        cur = {"date": str(tx.index[-1].date()), "close": float(tx.iloc[-1]), "high250": hi, "dd250": float(tx.iloc[-1] / hi - 1),
               "streak": int(k), "streak_ret": float(tx.iloc[-1] / tx.iloc[-1 - k] - 1) if k else 0.0}
        if "sox" in df and df["sox"].notna().sum() > 2:
            sx = df["sox"].ffill()
            cur["sox_day"] = float(sx.iloc[-1] / sx.iloc[-2] - 1)
    if not cur:
        return {}
    cur["live"] = False
    d = taiex_intraday()
    if d is not None and str(d["date"]) > cur.get("date", ""):
        cur["live"] = True
        cur["live_status"] = IDY.status(d)
        hi = max(float(cur.get("high250") or 0), float(d["high"]))
        cur["dd250"] = d["last"] / hi - 1 if hi else cur.get("dd250")
        if abs(d["prev"] / cur["close"] - 1) < 0.005:          # 研究資料就是昨天 → 連跌天數可以接上今天
            if d["last"] < d["prev"]:
                cur["streak_ret"] = (1 + cur.get("streak_ret", 0.0)) * (d["last"] / d["prev"]) - 1
                cur["streak"] = cur.get("streak", 0) + 1
            else:
                cur["streak"], cur["streak_ret"] = 0, 0.0
        cur["close_live"] = d["last"]
    sx = world_snapshot().get("SOX")
    if sx and sx.get("live") and ui.ok(sx.get("chg")):
        cur["sox_day"] = float(sx["chg"])
        cur["sox_live"] = True
    cur["flags"] = mklib.crash_flags(cur)
    return cur


def crash_summary() -> tuple[dict, str, bool]:
    from kosto import market as mklib
    cs = B.meta.get("crash_stats") or {}
    if cs.get("summary"):
        return cs["summary"], cs.get("asof", ""), True
    return mklib.CRASH_FALLBACK["summary"], mklib.CRASH_FALLBACK["asof"], False


def crash_banner(cur) -> str:
    on = [f for f in cur.get("flags", []) if f[2]]
    if not on:
        return ""
    summ, _, _ = crash_summary()
    k = "E2" if any(f[0] == "E2" for f in on) else on[0][0]
    sm = summ.get(k) or {}
    lines = "｜".join(ui.esc(t) for _, t, ok_ in cur["flags"] if ok_)
    base = (f"歷史上同類事件 {sm.get('n', 0)} 次：當天就是之後 60 日最低點的只有 {sm.get('low_hits', 0)} 次；"
            f"之後 20 日內平均還會再跌 {abs(sm.get('min20') or 0):.0%}，但 60 日後平均 {sm.get('r60', 0):+.0%}"
            f"（{sm.get('win60', 0):.0%} 上漲）。" if sm else "")
    return (f"<div class='kq-alert'><div class='t'>急跌警報</div><div class='s'>{lines}</div>"
            f"<div class='s2'>{ui.esc(base)}→ 不要在恐慌時殺低，也不要一次重壓；照下方「急跌應變」分批。</div></div>")


def crash_rates_html(summ: dict) -> str:
    from kosto import market as mklib
    rows, mrows = [], []
    for k, nm in mklib.CRASH_TYPES.items():
        r = summ.get(k)
        if not r:
            continue
        low = f"{r['low_hits']}/{r['low_n']}" if r.get("low_n") else "–"
        rows.append([f"<b>{k}</b> {ui.esc(nm)}", f"{r['n']}", f"{ui.pct(r['r20'], 1, color=True)}<span class='sub'>（{ui.pct(r['win20'], 0, sign=False)}漲）</span>",
                     f"{ui.pct(r['r60'], 1, color=True)}<span class='sub'>（{ui.pct(r['win60'], 0, sign=False)}漲）</span>",
                     ui.pct(r["min20"], 1), f"{ui.pct(r['min60'], 1)}<span class='sub'>（最深 {ui.pct(r['worst60'], 0)}）</span>", low,
                     f"{ui.pct(r['lump60'], 1)} / {ui.pct(r['staged60'], 1)}"])
        mrows.append(ui.mcard(f"<span class='nm'>{k} {ui.esc(nm)}</span>", f"{r['n']} 次",
                              f"之後 20 日 {ui.pct(r['r20'], 1, color=True)}｜60 日 {ui.pct(r['r60'], 1, color=True)}（{ui.pct(r['win60'], 0, sign=False)}漲）",
                              f"20 日內再跌 {ui.pct(r['min20'], 1)}｜60 日內 {ui.pct(r['min60'], 1)}（最深 {ui.pct(r['worst60'], 0)}）｜當天是低點 {low}"))
    return ui.resp(ui.table(["事件", "次數", "之後 20 日", "之後 60 日", "20 日內再跌", "60 日內再跌", "當天＝60日低點",
                             "60 日後：一次買／分三批"], rows, left=(0,)), "".join(mrows))


def ban_html() -> str:
    """v2.3 限空令：歷次措施之後的大盤與個股（docs/v2.3_protocol.md A）。"""
    from kosto import review as rv
    rows, mrows = [], []
    for e in rv.BAN_HISTORY:
        src = "研究資料" if e["src"] == "data" else "新聞"
        r250 = ui.pct(e.get("r250"), 0, color=True) if e.get("r250") is not None else "–"
        low = f"{ui.pct(e['min60'], 1)}<span class='sub'>（第 {e['low']} 天）</span>" if e.get("min60") is not None else "–"
        rows.append([f"<b>{ui.esc(e['date'])}</b><div class='sub'>{ui.esc(e['what'])}</div>", ui.pct(e.get("dd"), 0) if e.get("dd") is not None else "–",
                     ui.pct(e.get("day0"), 1, color=True) if e.get("day0") is not None else "–",
                     ui.pct(e["r20"], 1, color=True), ui.pct(e["r60"], 1, color=True), r250, low, src])
        mrows.append(ui.mcard(f"<span class='nm'>{ui.esc(e['date'])}</span>", f"1 季 {ui.pct(e['r60'], 1, color=True)}",
                              ui.esc(e["what"]),
                              (f"生效當天 {ui.pct(e['day0'], 1, color=True)}｜" if e.get("day0") is not None else "")
                              + f"1 個月 {ui.pct(e['r20'], 1, color=True)}" + (f"｜之後再跌 {ui.pct(e['min60'], 1)}" if e.get("min60") is not None else "")))
    ref = rv.CRASH_E1_REF
    rows.append(["<span class='kq-muted'>對照：一般急跌（回落 15%、沒有限空，6 次）</span>", "", "", ui.pct(ref["r20"], 1, color=True),
                 ui.pct(ref["r60"], 1, color=True), "", ui.pct(ref["min60"], 1), "研究資料"])
    return ui.resp(ui.table(["生效日／措施", "生效前距高點", "生效當天", "之後 1 個月", "之後 1 季", "之後 1 年", "1 季內再跌（最低在第幾天）", "來源"],
                            rows, left=(0,)), "".join(mrows))


def ban_xs_html() -> str:
    from kosto import review as rv
    rows, mrows = [], []
    for nm, *evs in rv.BAN_XS:
        cells = []
        for a, b_, c_, t in evs:
            tt = f"<span class='sub'>（t {t:+.1f}）</span>" if t is not None else ""
            cells.append(f"{a * 100:+.0f}／{b_ * 100:+.0f}／<b>{c_ * 100:+.0f}</b>{tt}")
        rows.append([f"<b>{ui.esc(nm)}</b>"] + cells)
        mrows.append(ui.mcard(f"<span class='nm'>{ui.esc(nm)}</span>", "", "　".join(
            f"{e}：{x[2] * 100:+.0f}" for e, x in zip(rv.BAN_XS_EVENTS, evs)), "之後 60 日超額（百分點）"))
    return ui.resp(ui.table(["最高 20% 減最低 20%（百分點）", "2020-03　5／20／60 日", "2022-10", "2025-04（與這次相同）"], rows, left=(0,)),
                   "".join(mrows))


@st.cache_data(ttl=600, show_spinner=False, max_entries=16)
def news_headlines(query: str, n: int = 6, days: int = 3) -> list:
    from kosto import news
    return news.google_news(query, n=n, days=days)


@st.cache_data(ttl=600, show_spinner=False)
def material_state() -> dict:
    from kosto import news
    return news.material_status()


def material_today_df() -> pd.DataFrame:
    return material_state()["df"]


def headlines_html(items, empty="目前抓不到新聞（網路或來源暫時無法連線），請用下方「可靠的即時消息來源」。") -> str:
    if not items:
        return f"<div class='kq-muted'>{empty}</div>"
    rows = []
    for x in items:
        tm = f"{x['time']:%m/%d %H:%M}" if x.get("time") is not None else ""
        rows.append(f"<div style='padding:4px 0;border-bottom:1px dashed var(--line)'><a href='{ui.esc(x['link'])}' target='_blank' rel='noopener'>"
                    f"{ui.esc(x['title'])}</a><div class='kq-sub'>{ui.esc(x.get('source', ''))}　{tm}</div></div>")
    return "".join(rows)


def sources_html() -> str:
    from kosto import news
    rows = [[ui.tag(k, "gold" if k == "官方" else ""), f"<a href='{u}' target='_blank' rel='noopener'>{ui.esc(n)}</a>", ui.esc(d)]
            for k, n, u, d in news.SOURCES]
    mrows = [ui.mcard(f"<a href='{u}' target='_blank' rel='noopener'>{ui.esc(n)}</a>", ui.tag(k), "", ui.esc(d)) for k, n, u, d in news.SOURCES]
    return ui.resp(ui.table(["類別", "來源", "用途"], rows, left=(0, 1, 2)), "".join(mrows))


def material_html(tickers) -> str:
    """名單／自選股今天的重大訊息（證交所、櫃買中心 OpenAPI）。"""
    ms = material_state()
    df, bad = ms["df"], [x["name"] for x in ms["sources"] if not x["ok"]]
    mops = ("<a href='https://mops.twse.com.tw/mops/web/t05sr01_1' target='_blank' rel='noopener'>公開資訊觀測站｜即時重大訊息</a>")
    if ms["state"] == "unknown":
        return f"<div class='kq-warn'>無法確認：兩個官方來源都沒有回應，不能當成「今天沒有公告」。請到 {mops} 查。</div>"
    head = f"<div class='kq-warn'>{ui.esc('、'.join(bad))} 沒有回應，這一邊無法確認。</div>" if bad else ""
    if not len(df):
        return head + "<div class='kq-muted'>有回應的來源目前沒有任何公告。</div>"
    x = df[df["ticker"].isin(list(tickers))]
    if not len(x):
        return head + f"<div class='kq-muted'>名單中的股票在有回應的來源裡沒有重大訊息（共 {len(df)} 則）。</div>"
    rows = [[stock_cell(r.ticker) if r.ticker in TIDX else ui.esc(f"{r.ticker} {r.name}"), f"{ui.esc(r.date[5:])} {ui.esc(r.time)}",
             f"<b>{ui.esc(r.title)}</b><div class='kq-sub' style='white-space:normal'>{ui.esc(r.detail[:160])}</div>"] for r in x.itertuples()]
    return head + ui.table(["股票", "時間", "主旨"], rows, left=(0, 2))


@st.cache_data(show_spinner=False, max_entries=2)
def shock_df(bid) -> pd.DataFrame:
    from kosto import review as rv
    return rv.shock_events(B)


def shock_html(df: pd.DataFrame, cnt: dict) -> str:
    """近 10 日消息面急漲／急跌股＋歷史上同類事件之後的表現（v2.5 研究）。df：每檔只留最近一次事件。"""
    ranks_mid = {}
    try:
        rk = ranks(BID, "mid")
        ranks_mid = {t: int(r) for t, r in rk["rank"].dropna().items()}
    except Exception:  # noqa: BLE001
        pass
    picks = {p["ticker"] for h in HZ for p in latest(h).get("picks", [])}
    rows, mrows = [], []
    for r in df.itertuples():
        t = B.tickers[r.j]
        tag = ui.tag("名單", "gold") if t in picks else (ui.tag(f"中線第 {ranks_mid[t]} 名") if ranks_mid.get(t, 999) <= 50 else "")
        kind = f"<b style='color:{ui.UP if r.up else ui.DOWN}'>{'急漲' if r.up else '急跌'}</b>"
        rep = f"<span class='sub'>（10 日內 {cnt[r.j]} 次）</span>" if cnt.get(r.j, 1) > 1 else ""
        rows.append([stock_cell(t) + " " + tag, f"{r.date:%m/%d}{rep}", f"{kind} {ui.pct(r.ret, 1, color=True)}", f"{r.volx:.1f} 倍",
                     ui.pct(r.inst, 0, color=True) if ui.ok(r.inst) else "–", ui.pct(r.marg, 0) if ui.ok(r.marg) else "–",
                     ui.pct(r.rev3, 0, color=True) if ui.ok(r.rev3) else "–", ui.esc(r.group), ui.pct(r.since, 1, color=True) if r.days_ago > 0 else "<span class='sub'>最新一天</span>",
                     f"{ui.pct(r.hist_x20, 1, color=True)} / {ui.pct(r.hist_x60, 1, color=True)}"])
        mrows.append(ui.mcard(f"<span class='kq-cd'>{t}</span><span class='nm'>{ui.esc(NAMES[r.j])}</span> {tag}",
                              f"{kind} {ui.pct(r.ret, 1, color=True)}",
                              f"{r.date:%m/%d}{rep}｜量 {r.volx:.1f} 倍｜法人 {ui.pct(r.inst, 0) if ui.ok(r.inst) else '–'}｜融資 {ui.pct(r.marg, 0) if ui.ok(r.marg) else '–'}",
                              f"{ui.esc(r.group)}：歷史之後 20／60 日超額 {ui.pct(r.hist_x20, 1)}／{ui.pct(r.hist_x60, 1)}"
                              + (f"｜事件後至今 {ui.pct(r.since, 1)}" if r.days_ago > 0 else "｜最新一天")))
    return ui.resp(ui.table(["股票", "最近事件", "當天", "成交量", "法人買賣／量", "融資增減／量", "營收年增(3月)", "歸類", "事件後至今",
                             "歷史同類之後 20／60 日超額"], rows, left=(0, 7)), "".join(mrows))


def shock_section(n_show: int = 15):
    df = shock_df(BID)
    if df is None or not len(df):
        st.markdown("<div class='kq-muted'>近 10 個交易日沒有符合條件的事件（或資料包尚未更新）。</div>", unsafe_allow_html=True)
        return
    cnt = df.groupby("j").size().to_dict()
    d1 = df.drop_duplicates("j", keep="first").reset_index(drop=True)          # 已依日期新到舊排序 → 每檔留最近一次
    st.markdown(shock_html(d1.head(n_show), cnt), unsafe_allow_html=True)
    if len(d1) > n_show:
        with st.expander(f"其餘 {len(d1) - n_show} 檔（共 {len(d1)} 檔、{len(df)} 次事件）"):
            st.markdown(shock_html(d1.iloc[n_show:], cnt), unsafe_allow_html=True)


def shock_study_html() -> str:
    from kosto import review as rv
    def tbl(data):
        rows = [[ui.esc(g), f"{n:,}", ui.pct(a, 1, color=True), ui.pct(b_, 1, color=True), ui.pct(c, 1, color=True), ui.pct(d, 1, color=True),
                 f"{w20:.0%}／{w60:.0%}"] for g, n, a, b_, c, d, w20, w60 in data]
        return ui.table(["分組", "次數", "隔天", "5 日", "20 日", "60 日", "勝率 20／60 日"], rows, left=(0,))
    pk = rv.SHOCK_PEAK
    return ("<div class='kq-muted' style='margin:4px 0'>急漲（單日 ≥ +7% 且量 ≥ 20 日均量 3 倍）之後的超額報酬（減成交金額前 800 名平均）</div>" + tbl(rv.SHOCK_UP)
            + "<div class='kq-muted' style='margin:8px 0 4px'>急跌（單日 ≤ −7% 且量 ≥ 3 倍）</div>" + tbl(rv.SHOCK_DOWN)
            + ui.panel("怎麼解讀", ui.bullets([
                f"<b>多數急漲之後會修正，但少數大漲把平均拉高</b>：20 日內最高點有 {pk['day0'] + pk['day1']:.0%} 出現在當天或隔天，中位數第 {pk['median_day']} 天；"
                "60% 的事件 20 日後輸給大盤，但平均仍是正的（少數股票持續大漲）。",
                "<b>分辨「會延續」與「會修正」看三件事</b>：法人當天有沒有買（外資＋投信買超 > 當日量 5%）、營收是否真的成長、"
                "是不是融資追價而法人在賣。法人買＋營收年增 > 20% 之後 60 日超額 +4.1%；融資追＋法人賣 −3.0%。",
                "<b>近兩年消息面延續性變強</b>：急漲之後 60 日超額 2021–2024 介於 −1.4%～+1.1%，2025 年 +3.1%、2026 年 +4.9%；"
                "題材股比過去更容易續漲，但只有兩年、過去方向曾反覆。",
                "<b>急跌</b>：法人當天逢低承接的，之後 5 日小幅反彈；法人賣、營收也衰退的，之後 60 日再落後 3.5%。",
                "<b>模型怎麼用</b>：模型每天收盤後重算，急漲股要等「動能＋營收」都到位才會進名單，所以不會追第一天的消息；"
                "v2.5 測試把「急漲＋法人買」「急漲＋融資未追」當因子加進模型，2021–2025 開發期反而少 1～4 個百分點 → 不改模型；"
                "「急漲＋法人買」在最近 12 個月較好，列入觀察（不能用最近一年挑模型）。"])))


@st.cache_data(show_spinner=False, max_entries=2)
def nv_chain_set(bid) -> set:
    from kosto import review as rv
    return rv.nv_chain(CH)


def nv_event_html() -> str:
    """v2.5 輝達執行長請辭（2026-11-12）：歷史上美股半導體重挫時台灣供應鏈怎麼走＋名單曝險。"""
    from kosto import review as rv
    ev = rv.NV_EVENT
    out = ui.panel(f"重大事件：輝達執行長請辭（{ev['date']}）", ui.bullets([ui.esc(x) for x in ev["facts"]]))
    for (thr, n), data in rv.NV_CHAIN_SHOCK.items():
        rows = [[f"<b>{ui.esc(g)}</b>", ui.pct(a, 1, color=True), ui.pct(b_, 1, color=True), ui.pct(c, 1, color=True), ui.pct(d, 1, color=True),
                 ui.pct(e, 1, color=True) + (f"<span class='sub'>（20／60 日上漲比例 {w20:.0%}／{w60:.0%}）</span>" if w20 is not None else "")]
                for g, a, b_, c, d, e, w20, w60 in data]
        out += (f"<div class='kq-muted' style='margin:8px 0 2px'>費半前一晚 {thr}（2019–2026 有之後 60 日資料的 {n} 次）：台股市值前 300 大等權；之後 5／20／60 日自當天收盤起算</div>"
                + ui.table(["組別", "開盤跳空", "當天", "之後 5 日", "之後 20 日", "之後 60 日"], rows, left=(0,)))
    chain_set = nv_chain_set(BID)
    expo, nh, nt = [], 0, 0
    for h in HZ:
        xs = [p["ticker"] for p in latest(h).get("picks", []) if p["ticker"] in TIDX]
        hit = [t for t in xs if t in chain_set]
        nh, nt = nh + len(hit), nt + len(xs)
        expo.append(f"{HZ[h]} {len(hit)}/{len(xs)} 檔" + (f"（{'、'.join(f'{t} {NAMES[TIDX[t]]}' for t in hit)}）" if hit else ""))
    share = nh / nt if nt else 0.0
    out += ui.panel("怎麼看", ui.bullets([
        "<b>歷史上美股半導體重挫後，台灣輝達供應鏈並沒有「直接完蛋」</b>：開盤跳空約 −3～−4%、當天收斂一些，1～2 週內常再探底，"
        "但之後 20／60 日平均反彈，而且反彈幅度大於其他類股（費半 ≤ −7% 的 14 次：60 日平均 +18%）。",
        "<b>這次不同的地方</b>：不是景氣或總體利空，而是領導人與治理風險（婚外情對象疑涉外國情報、出口管制疑慮）。"
        "關鍵是訂單與資本支出有沒有改變——11/18 清晨的輝達財報與財測、四大雲端業者的資本支出、台積電與鴻海的月營收（12/10 前公布）。",
        "<b>輝達失分、誰補位</b>：AMD、博通與雲端自研晶片（TPU）可能分走份額；台灣多數 AI 供應商三個陣營都做（一進一出），"
        "只做輝達整櫃的環節相對受傷、ASIC／AMD 專屬環節相對受惠——見「產業鏈地圖 → 消息衝擊評估 → 輝達執行長」的陣營輪動。",
        "<b>開盤怎麼應對</b>：前一晚美股的影響幾乎在開盤一次反映（v2.3），不必在開盤恐慌賣出；分批計畫與止穩檢查照常；"
        "名單中與輝達直接相關的股票，若跌破警戒價再重新檢視。",
        "<b>模型名單的曝險</b>：" + "；".join(expo) + "。" + ("名單中輝達供應鏈占比不高，主要風險是整體電子股同步下跌。" if share < 0.34 else
                                                       "名單中輝達供應鏈占比偏高，留意財報與接班消息；不建議因單一事件全數出清（歷史上 20／60 日多半反彈）。")]))
    return out


@st.cache_data(show_spinner=False, max_entries=2)
def egg_cached(bid):
    from kosto import egg
    md = egg.market_stage(B)
    return md, egg.stage_forward(B), egg.news_reaction(B), egg.money_psych(B)


def kostolany_tab():
    """v3.3 科斯托蘭尼：雞蛋圖與目前階段、各階段歷史表現、對消息的反應、貨幣＋心理溫度計、原著原則對照。"""
    from kosto import egg
    md, fw, nr, mp = egg_cached(BID)
    if md is None or md.empty:
        st.info("大盤階段資料將在下一次每日研究後提供。")
        return
    cur = md["stage"].iloc[-1]
    info = egg.STAGE_INFO.get(cur, {"name": "階段不明", "book": "", "act": "—", "color": "var(--faint)"})
    scores = {k: float(md[k].iloc[-1]) for k in egg.STAGE_INFO if k in md}
    st.markdown(ui.section("科斯托蘭尼雞蛋理論：大盤現在在哪裡", f"依 {md.index[-1]:%Y-%m-%d} 收盤；成交量比、融資水位（代替持股人數）、廣度、位置"),
                unsafe_allow_html=True)
    c1, c2 = st.columns([1.15, 1])
    c1.markdown(ui.resp(egg.egg_svg(cur, scores), egg.egg_svg(cur, scores, width=366)), unsafe_allow_html=True)
    f = fw.loc[cur] if fw is not None and cur in fw.index else None
    hist = (f"這個階段歷史上（2019-07 起 {int(f['n'])} 天）之後 20 日大盤平均 {ui.pct(f['f20'], 1, color=True)}、60 日 {ui.pct(f['f60'], 1, color=True)}，"
            f"60 日後上漲機率 {f['w60']:.0%}。") if f is not None and f["n"] > 0 else ""
    prev = md["stage"].iloc[-21] if len(md) > 21 else cur
    since = int((md["stage"][::-1] == cur).cumprod().sum())
    c2.markdown(ui.panel(f"目前：{cur} {info['name']}", ui.bullets([
        f"<b>原著定義</b>：{ui.esc(info['book'])}；<b>原著做法</b>：<b style='color:{info['color']}'>{ui.esc(info['act'])}</b>",
        f"<b>已持續</b> {since} 個交易日（20 日前是 {prev}）；判斷信心 {float(md['confidence'].iloc[-1]):.0%}",
        hist or "歷史樣本不足。",
        "<b>本系統怎麼用</b>：長線在 A3／B1／B2 自動降低持股（60%／50%／40%，其餘放 0050）；"
        "短中線不依階段減碼（回測顯示台股過熱後常續漲，照書減碼年化少 4～7 個百分點）。"]
        + ([f"<b>B3 為 v3.3 依原著修正的判定</b>（原分類：{md['stage_model'].iloc[-1]}）；模型持股水位仍用原分類，B2 減碼的資金放 0050，總持股不變。"]
           if bool(md["b3_fix"].iloc[-1]) else []))), unsafe_allow_html=True)
    if fw is not None and len(fw):
        rows = [[f"<b style='color:{egg.STAGE_INFO[k]['color']}'>{k}</b> {ui.esc(egg.STAGE_INFO[k]['name'])}", ui.esc(egg.STAGE_INFO[k]['act']),
                 f"{int(r['n'])}", ui.pct(r["f20"], 1, color=True), ui.pct(r["f60"], 1, color=True), f"{r['w60']:.0%}" if np.isfinite(r["w60"]) else "–"]
                for k, r in fw.iterrows() if k in egg.STAGE_INFO]
        r = fw.loc["全部"]
        rows.append(["<b>全部日子</b>", "", f"{int(r['n'])}", ui.pct(r["f20"], 1, color=True), ui.pct(r["f60"], 1, color=True), f"{r['w60']:.0%}"])
        st.markdown(ui.section("原著說的對不對？各階段之後大盤怎麼走", "市值前 300 大等權；2019-07 起"), unsafe_allow_html=True)
        mrows = [ui.mcard(f"<b style='color:{egg.STAGE_INFO[k]['color']}'>{k}</b> {ui.esc(egg.STAGE_INFO[k]['name'])}", ui.esc(egg.STAGE_INFO[k]["act"]),
                          f"之後 20 日 {ui.pct(r['f20'], 1, color=True)}｜60 日 {ui.pct(r['f60'], 1, color=True)}",
                          f"60 日上漲機率 {r['w60']:.0%}｜{int(r['n'])} 天" if np.isfinite(r["w60"]) else f"{int(r['n'])} 天")
                 for k, r in fw.iterrows() if k in egg.STAGE_INFO]
        st.markdown(ui.resp(ui.table(["階段", "原著做法", "天數", "之後 20 日", "之後 60 日", "60 日上漲機率"], rows, left=(0, 1)), "".join(mrows)),
                    unsafe_allow_html=True)
        st.caption("B3（恐慌出清）與 A1（量小打底）之後最好、B1（高檔初跌）之後最差、B2（下跌途中）之後平平——與原著一致；"
                   "只有 A3（過熱）不同：台股過熱後常續漲。B3 依原著修正判定（v3.3）：原分類把 2020-03、2022-10、2025-04 的重挫都判成 B2。")
    if nr:
        lines = [f"近 20 個交易日：費半大漲（≥ +2%）{nr['good_days']} 天，其中台股沒跟漲 {len(nr['good_no_react'])} 天"
                 + (f"（{'、'.join(d[5:] for d in nr['good_no_react'])}）" if nr["good_no_react"] else "") + "；"
                 f"費半大跌（≤ −2%）{nr['bad_days']} 天，其中台股沒跟跌 {len(nr['bad_no_react'])} 天"
                 + (f"（{'、'.join(d[5:] for d in nr['bad_no_react'])}）" if nr["bad_no_react"] else "") + "。"]
        if nr.get("oversold_signal"):
            lines.append("<b style='color:var(--ok)'>超賣訊號（原著 133 題：利空不跌就進場）</b>：大盤距高點已逾 10%，且出現利空不跌。"
                         "歷史上這種情況之後 60 日大盤平均 +11.4%（一般下跌期 +7.7%），22 次。")
        elif nr.get("overbought_watch"):
            lines.append("<b style='color:var(--warn)'>原著的超買警訊（長期上漲後利多不漲）</b>：但台股 2019 年以來這種情況之後 60 日平均仍 +6.7%（48 次），"
                         "只當提醒，不當賣出訊號。")
        else:
            lines.append("目前沒有原著定義的超買或超賣訊號（需「長期上漲後利多不漲」或「長期下跌後利空不跌」）。")
        st.markdown(ui.section("市場對消息的反應（原著：好消息不漲就退場、壞消息不跌就進場）"), unsafe_allow_html=True)
        st.markdown(ui.panel("最近的反應", ui.bullets(lines)), unsafe_allow_html=True)
    if mp:
        rows = [[ui.esc(k), ui.esc(nm), ui.esc(txt), {1: "<b style='color:var(--gtx)'>偏多</b>", -1: "<b style='color:var(--ytx)'>偏空</b>"}.get(t, "中性")]
                for k, nm, v, txt, t in mp]
        sc = sum(t for *_, t in mp)
        st.markdown(ui.section("貨幣＋心理＝趨勢（原著公式）", f"偏多 {sum(1 for *_, t in mp if t > 0)} 項、偏空 {sum(1 for *_, t in mp if t < 0)} 項；"
                               "只做溫度計參考，沒有經過回測驗證"), unsafe_allow_html=True)
        st.markdown(ui.table(["類別", "指標", "現況", "傾向"], rows, left=(0, 1, 2)), unsafe_allow_html=True)
        st.caption("利率與美元指數在下一次每日更新後開始提供（v3.3 新增）；持股人數（集保）每週更新，歷史持續累積中。"
                   + (f" 綜合：{'偏多' if sc > 0 else '偏空' if sc < 0 else '中性'}。" if mp else ""))
    st.markdown(ui.section("原著原則與本系統的對照", "哪些照書做、哪些被台股資料否決（docs/v3.3_kostolany_review.md）"), unsafe_allow_html=True)
    rows = [[ui.esc(a), ui.esc(b_), ui.esc(c), ("<b>" + ui.esc(d) + "</b>") if d.startswith("✅") else ui.esc(d)] for a, b_, c, d in egg.PRINCIPLES]
    st.markdown(ui.resp(ui.table(["原著", "本系統怎麼做", "台股歷史驗證", "狀態"], rows, left=(0, 1, 2, 3)),
                        "".join(ui.mcard(f"<b>{ui.esc(a)}</b>", ui.esc(d), ui.esc(b_), ui.esc(c)) for a, b_, c, d in egg.PRINCIPLES)),
                unsafe_allow_html=True)


def stock_egg_html(j: int) -> str:
    """個股雞蛋階段（研究資料最後一個換股日）＋原著做法；個股階段閘門已關閉（回測傷報酬），只做提醒。"""
    from kosto import egg
    from kosto.config import STAGES
    if "STAGE" not in B.a:
        return ""
    code = int(B.a["STAGE"][-1, j])
    if not 1 <= code <= 6:
        return "<div class='kq-muted'>這檔目前的雞蛋階段不明確（各階段分數都不高）。</div>"
    k = STAGES[code - 1]
    info = egg.STAGE_INFO[k]
    hist = [STAGES[c - 1] if 1 <= c <= 6 else "–" for c in B.a["STAGE"][-6:, j].astype(int)]
    return (f"<div style='font-size:13.5px;line-height:1.7'><b style='color:{info['color']}'>{k} {ui.esc(info['name'])}</b>"
            f"｜原著：{ui.esc(info['book'])} → <b>{ui.esc(info['act'])}</b><br>"
            f"<span class='kq-muted'>近 6 個換股日：{' → '.join(hist)}。個股階段只做提醒：回測顯示照個股階段不買 A3／B1／B2，"
            "開發期年化少 23～50 個百分點（台股強勢股常續強），所以模型不用它擋買進。</span></div>")


def audit_html() -> str:
    """v2.4 驗效摘要（每日研究結果）＋偏移檢查（docs/v2.4_model_audit.md）。"""
    from kosto import review as rv
    from kosto import tournament as T
    rows, mrows = [], []
    au = (RES or {}).get("auto") or {}
    for h in HZ:
        hb = ((RES or {}).get("horizons") or {}).get(h)
        if not hb:
            continue
        ev = hb.get("eval") or {}
        g = (hb.get("validation") or {}).get("gates")
        npass = f"{int(g['通過'].sum())}/{len(g)}" if g is not None and len(g) else "–"
        pre = np.nan
        if g is not None and len(g):
            m = g[g["閘門"].astype(str).str.contains("未用期間")]
            pre = float(m["數值"].iloc[0]) if len(m) else np.nan
        vs = (hb.get("vs_pool_ew") or {}).get("holdout", np.nan)
        cp = hb.get("chosen_pool") or {}
        pn = hb.get("pool_note") or {}
        since = ((au.get("pools") or {}).get(h) or {}).get("since")
        pool = f"{cp.get('rule', '')}{cp.get('size', '')}" + ("<span class='sub'>（沿用）</span>" if pn.get("kept") else "") \
            + (f"<span class='sub'>　自 {since}</span>" if since else "")
        rows.append([f"<b>{HZ[h]}</b>", pool, ui.pct(ev.get("dev_excess_cagr"), 1, color=True), f"{ev.get('dev_info_ratio', np.nan):.2f}",
                     ui.pct(ev.get("hold_excess_cagr"), 1, color=True), ui.pct(pre, 1, color=True), ui.pct(vs, 1, color=True), npass])
        mrows.append(ui.mcard(f"<span class='nm'>{HZ[h]}</span>", f"閘門 {npass}",
                              f"開發期超額 {ui.pct(ev.get('dev_excess_cagr'), 1, color=True)}｜歷史留出期 {ui.pct(ev.get('hold_excess_cagr'), 1, color=True)}"
                              f"｜2019–21 {ui.pct(pre, 1, color=True)}",
                              f"母池 {pool}｜歷史留出期勝母池等權 {ui.pct(vs, 1, color=True)}"))
    out = ""
    if rows:
        out += ui.resp(ui.table(["期間", "母池", "開發期超額", "資訊比率", "歷史留出期超額", "2019–21 超額", "歷史留出期勝母池等權", "閘門"], rows, left=(0, 1)),
                       "".join(mrows))
    ld = {h: x for h, x in (au.get("leader") or {}).items() if x}
    rb = {h: x for h, x in (au.get("risk_blocked") or {}).items() if x}
    lead_txt = "；".join(f"{HZ.get(h, h)} {ui.esc(T.describe(x['params'], (au.get('champions') or {}).get(h) or T.base_params(CFG0, h)))}"
                        f"（連續 {x['streak']} 天）" for h, x in ld.items()) or "沒有"
    k = rv.TOPK_6_VS_8
    lines = [
        "<b>原來的目標</b>：開發期以「贏 0050」（超額報酬、資訊比率）挑母池與模型，並用 8 道預先宣告的閘門檢查。"
        "開發期三個期間都明顯勝過 0050；歷史留出期（最近 12 個月）與 2019–21 都落後——兩段都是台積電等權值股獨強，"
        "模型仍勝過自己的母池（中小型股等權），落後來自選股範圍，不是選股失靈。",
        "<b>權重沒有偏移</b>：12 次重估技術／基本約 48／52，長線技術 55～61%（見下方「因子權重平衡」）。"
        "v2.4 起報告的族群占比也改成含「營收相對同業」15% 疊加的實際權重（舊報告寫 57／43）。",
        "<b>母池不再每天換</b>：前一天的母池與今天第一名綜合分數差不到 0.05 就沿用（舊版短中線在 ADV500／BLEND500／MCAP500 間來回切換）。",
        f"<b>自動晉級加風險護欄</b>：中線「持股 8→6 檔」在五種換股日 × 4 個母池平均開發期超額 {k['dev_excess'] * 100:+.1f}、"
        f"但最大回撤深 {abs(k['dev_mdd']) * 100:.1f} 個百分點、2019–20 {k['pre_excess'] * 100:+.1f} → 超過 2 個百分點的回撤上限，不自動換上。"
        f"目前領先的挑戰者：{lead_txt}" + ("；被護欄擋下：" + "、".join(HZ.get(h, h) for h in rb) if rb else "") + "。",
        "<b>累積的風險偏移</b>：長線開發期最大回撤隨每次通過門檻的改良由 −39% 累積到 −45%（下表），已超過「比 0050 深不超過 10 個百分點」的閘門；"
        "降低回撤最有效的仍是 0050 核心（中線 0050 30%：全期最大回撤 −41% → −37%）。",
        "<b>選股風格</b>跟著市場領漲股走：名單市值越來越大、電子占比 2025 下半年後約 75%，這是動能模型的本質，不是參數改變；"
        "同產業 ≥3 檔時名單頁會提醒。"]
    out += ui.panel("檢查結論", ui.bullets(lines))
    mrow = [[ui.esc(v), ui.esc(w), ui.pct(x, 1, color=True), ui.pct(y, 1)] for v, w, x, y in rv.MDD_DRIFT_LONG]
    out += ("<div class='kq-muted' style='margin:8px 0 2px'>長線（MCAP500）每次改良後的開發期超額與最大回撤（研究報告）</div>"
            + ui.table(["版本", "改了什麼", "開發期超額", "開發期最大回撤"], mrow, left=(0, 1)))
    srow = [[ui.esc(a), f"{b:.2f}", f"{c:.2f}", f"{d:.2f}", f"{e:.0%}", f"{f:.0%}", f"{g_:.1f}"] for a, b, c, d, e, f, g_ in rv.STYLE_DRIFT_MID]
    out += ("<div class='kq-muted' style='margin:8px 0 2px'>中線名單特性（每半年平均；市值分位＝全市場百分位，動能／波動分位＝成交金額前 500 名中的百分位）</div>"
            + ui.table(["半年", "市值分位", "120 日動能分位", "60 日波動分位", "金融占比", "電子占比", "同產業最多檔數"], srow, left=(0,)))
    return out


def balance_html() -> str:
    from kosto import review as rv
    rows, mrows = [], []
    fams, facs = B.meta.get("families") or [], B.factors
    for h in HZ:
        w = ((RES or {}).get("horizons", {}).get(h, {}).get("latest") or {}).get("weights") or latest(h).get("weights") or {}
        fs = rv.family_shares(w, facs, fams)
        if not fs:
            continue
        hist = rv.FAMILY_HIST.get(h, {})

        def rng(k):
            v = hist.get(k)
            if v is None:
                return ""
            lo, hi = (v, v) if not isinstance(v, tuple) else v
            return f"<span class='sub'>（{lo:.0%}～{hi:.0%}）</span>" if abs(hi - lo) > 0.005 else f"<span class='sub'>（{lo:.0%}）</span>"
        rows.append([f"<b>{HZ[h]}</b>", f"{fs['T']:.0%}{rng('T')}", f"{fs['F']:.0%}{rng('F')}", f"{fs['C']:.0%}", f"{fs['K']:.0%}",
                     f"{fs['mom']:.0%}{rng('mom')}", f"{ui.esc(FZH.get(fs['top'], fs['top']))} {fs['top_w']:.0%}"])
        mrows.append(ui.mcard(f"<span class='nm'>{HZ[h]}</span>", f"技術 {fs['T']:.0%}／基本 {fs['F']:.0%}",
                              f"籌碼 {fs['C']:.0%}｜科斯托蘭尼 {fs['K']:.0%}｜其中動能 {fs['mom']:.0%}",
                              f"最大單一因子：{ui.esc(FZH.get(fs['top'], fs['top']))} {fs['top_w']:.0%}"))
    if not rows:
        return "<div class='kq-muted'>（下一次每日研究後提供）</div>"
    return ui.resp(ui.table(["期間", "技術面", "基本面", "籌碼", "科斯托蘭尼", "其中動能", "最大單一因子"], rows, left=(0,)), "".join(mrows))


@st.cache_data(show_spinner=False, max_entries=2)
def short_crowded_df(bid) -> pd.DataFrame:
    from kosto import review as rv
    return rv.short_crowded(B)


def lead_html() -> str:
    """v2.3 美股前一晚 → 台股（市值前 300 等權）。"""
    from kosto import review as rv
    rows = [[f"<b>{ui.esc(b)}</b>", f"{n}", ui.pct(g, 1, color=True), ui.pct(oc, 1, color=True), ui.pct(n5, 1, color=True),
             f"{ui.pct(n20, 1, color=True)}<span class='sub'>（{u:.0%} 漲）</span>"] for b, n, g, oc, n5, n20, u in rv.LEAD_BUCKETS]
    mrows = [ui.mcard(f"<span class='nm'>費半 {ui.esc(b)}</span>", f"開盤 {ui.pct(g, 1, color=True)}",
                      f"開盤→收盤 {ui.pct(oc, 1, color=True)}｜之後 5 日 {ui.pct(n5, 1, color=True)}", f"之後 20 日 {ui.pct(n20, 1, color=True)}（{u:.0%} 漲）｜{n} 天")
             for b, n, g, oc, n5, n20, u in rv.LEAD_BUCKETS]
    return ui.resp(ui.table(["費半前一晚", "天數", "台股開盤跳空", "開盤→收盤", "之後 5 日", "之後 20 日"], rows, left=(0,)), "".join(mrows))


def lead_section(compact: bool = False) -> None:
    """v2.3 美股、期貨、ADR 的領先意義（儀表板「觀察重點」與國際盤共用）。"""
    from kosto import review as rv
    st.markdown(ui.section("美股、期貨、台積電 ADR：開盤前看什麼", "v2.3 研究：2019-02～2026-10，1,870 個交易日；台股＝市值前 300 等權"),
                unsafe_allow_html=True)
    if not compact:
        st.markdown(lead_html(), unsafe_allow_html=True)
    ap = adr_premium(BID)
    adr_txt = ""
    if ap:
        dev = ap["last"] - ap["mean60"]
        adr_txt = (f"目前（{ap['date'][5:].replace('-', '/')} 研究資料）ADR 溢價 {ui.pct(ap['last'], 1, sign=False)}、60 日平均 {ui.pct(ap['mean60'], 1, sign=False)}"
                   f"（{'偏高' if dev > 0.01 else '偏低' if dev < -0.01 else '接近平均'} {ui.pct(dev, 1)}）。")
    from kosto import ask as AK
    c, P_ = rv.LEAD_CORR[0], rv.ADR_PREM
    st.markdown(AK.cards([
        {"q": "前一晚的美股，什麼時候反映？", "a": "開盤那一下就反映完", "why": "費半漲跌和台股各時段的相關，1 是完全同步", "kind": "n", "rows": [("開盤跳空", c[1]), ("開盤到收盤", c[2]), ("之後 5 日", c[3]), ("之後 20 日", c[4])], "note": "所以選股不看美股；大跌後不必追殺開盤"},
        {"q": "費半一晚跌 5% 以上，隔天呢？", "a": "開低，但盤中常往上", "why": "大型股平均", "kind": "p", "rows": [("開盤", -.022), ("開盤到收盤", .006), ("之後 20 日", .02)], "note": "之後 20 日有 59% 上漲，平常是 67%"},
        {"q": "台積電 ADR 溢價偏高代表什麼？", "a": "隔天開盤偏高", "why": "和自己 60 日平均比，偏高或偏低時隔天開盤平均", "kind": "p", "rows": [("溢價偏高", P_["hi_gap"]), ("溢價偏低", P_["lo_gap"])], "note": "關係弱，只適用台積電"}]), unsafe_allow_html=True)
    with st.expander("完整說明"):
        st.markdown(ui.bullets([
        f"<b>前一晚美股幾乎在開盤一次反映</b>：費半與台股開盤跳空的相關 {c[1]:.2f}，開盤後反而小幅回吐（{c[2]:+.2f}），對之後 5～20 日幾乎沒有預測力（{c[3]:+.2f}／{c[4]:+.2f}）。"
        "→ 模型在隔日開盤成交，美股資訊已在開盤價裡，所以不放進選股；大跌後不必追殺開盤。",
        "<b>費半大跌（≤ −5%）的隔天</b>：大型股平均開低 2.2%、盤中反而 +0.6%、之後 20 日 +2.0%（59% 上漲，一般日子 67%）→ 開盤殺低後盤中平均小幅回升，但之後一個月比一般日子弱。",
        "<b>那斯達克期貨</b>：台股盤中與那指期的每小時相關 2026 年升到 0.55～0.62（β 約 1.4，v2.1），盤中可看那指期判斷權值股方向（本頁「盤中止跌觀察」已納入）；"
        "但這是同步，不是領先。",
        "<b>台指期夜盤</b>：15:00～隔日 05:00 交易，收在美股收盤之後，幾乎包含前一晚美股全部資訊 → 隔天開盤跳空≈夜盤漲跌，"
        "是「開盤會怎麼開」最直接的參考；研究資料沒有夜盤歷史，無法另外驗證對選股的價值。",
        f"<b>台積電 ADR 溢價</b>（平均約 {rv.ADR_PREM['mean']:.0%}）：相對 60 日平均偏高時，台積電隔天開盤平均 {ui.pct(rv.ADR_PREM['hi_gap'], 1)}、之後 20 日 "
        f"{ui.pct(rv.ADR_PREM['hi_n20'], 1)}（偏低時 {ui.pct(rv.ADR_PREM['lo_gap'], 1)}／{ui.pct(rv.ADR_PREM['lo_n20'], 1)}）；關係弱、只適用台積電。" + adr_txt], n=9), unsafe_allow_html=True)


@st.cache_data(show_spinner=False, max_entries=2)
def adr_premium(bid) -> dict:
    """台積電 ADR 溢價（研究資料）：最新值與 60 日平均（v2.3：溢價相對平均偏高 → 台積電之後偏強，關係弱）。"""
    keys = B.meta.get("world_keys") or []
    if "WORLD" not in B.a or "TSM" not in keys or "TWD" not in keys or not HAS_Q or "2330" not in TIDX:
        return {}
    W = pd.DataFrame(B.a["WORLD"].astype(float), index=B.days, columns=keys)
    qd = pd.DatetimeIndex(B.meta["q_days"])
    c = pd.Series(B.a["Q_C"][:, TIDX["2330"]].astype(float), index=qd).ffill()
    w = W.reindex(qd)
    prem = (w["TSM"] * w["TWD"] / 5 / c.shift(1) - 1).where(lambda x: x.abs() < 0.8).dropna()
    if len(prem) < 40:
        return {}
    return {"last": float(prem.iloc[-1]), "mean60": float(prem.tail(60).mean()), "date": str(prem.index[-1].date())}


def staged_plan_html(cur, sto, live_checks) -> str:
    """分批計畫：每一批的觸發條件與目前狀態。"""
    dd = cur.get("dd250")
    sc = sto.get("score", 0)
    ma20 = (sto.get("ma") or {}).get(20)
    px = cur.get("close_live") or sto.get("close")
    live_ok = sum(1 for _, _, x in live_checks if x)
    steps = [
        ("第 1 批（計畫部位的 1/3）", "回落 ≥ 10% 且盤中出現止跌（右側「盤中止跌觀察」至少 2 項成立）",
         ui.ok(dd) and dd <= -0.10 and live_ok >= 2, f"回落 {ui.pct(dd, 1)}｜盤中止跌 {live_ok} 項"),
        ("第 2 批（1/3）", "止穩訊號 ≥ 3／8（特別是「外資賣壓減輕」「融資去槓桿」）", sc >= 3, f"止穩 {sc}/8"),
        ("第 3 批（1/3）", "加權站回月線（20 日線）且止穩 ≥ 5", bool(ui.ok(px) and ui.ok(ma20) and px > ma20 and sc >= 5),
         f"{'站上' if ui.ok(px) and ui.ok(ma20) and px > ma20 else '低於'}月線 {ma20:,.0f}" if ui.ok(ma20) else "–"),
        ("暫停加碼", "跌破前波低點再跌 5%，或費半再創新低 → 等新的止穩訊號", None, "依盤勢判斷"),
    ]
    active = ui.ok(dd) and dd <= -0.10                       # 回落未達 10%：不是急跌／修正期，照模型名單操作即可
    rows, mrows = [], []
    for nm, cond, ok_, now in steps:
        if not active:
            ok_ = None
        mark = ("<b style='color:var(--ok)'>✓ 條件成立</b>" if ok_ else "<span class='kq-muted'>等待</span>") if ok_ is not None else \
            ("<span class='kq-muted'>—</span>" if active else "<span class='kq-muted'>非急跌期</span>")
        rows.append([f"<b>{nm}</b>", ui.esc(cond), ui.esc(now), mark])
        mrows.append(ui.mcard(f"<span class='nm'>{nm}</span>", mark, ui.esc(cond), ui.esc(now)))
    return ui.resp(ui.table(["分批", "觸發條件", "目前", "狀態"], rows, left=(0, 1, 2)), "".join(mrows))


@st.cache_data(show_spinner=False, max_entries=2)
def model_health(bid) -> tuple[pd.DataFrame, dict]:
    """各期間模型 vs 0050：自高點回落、近 1／6／12 月、今年；以及 0050 核心（0／30／50%）的效果（中線）。"""
    rows, mix = [], {}
    for h in HZ:
        hb = hblock(h)
        if not hb or "nav" not in hb:
            continue
        n = hb["nav"].dropna(subset=["策略"])
        s, b = n["策略"].astype(float), n["0050"].astype(float)

        def back(x, k):
            return float(x.iloc[-1] / x.iloc[-1 - k] - 1) if len(x) > k else np.nan
        y0 = s.index[-1].year
        ys = s[s.index.year < y0]
        ytd = float(s.iloc[-1] / ys.iloc[-1] - 1) if len(ys) else np.nan
        ytd_b = float(b.iloc[-1] / b[b.index.year < y0].iloc[-1] - 1) if len(ys) else np.nan
        pool = n["母池等權"].astype(float) if "母池等權" in n else None
        ytd_p = float(pool.iloc[-1] / pool[pool.index.year < y0].iloc[-1] - 1) if pool is not None and len(ys) else np.nan
        rows.append({"h": h, "dd": float(s.iloc[-1] / s.max() - 1), "peak": str(s.idxmax().date()), "dd_b": float(b.iloc[-1] / b.max() - 1),
                     "m1": back(s, 21), "m1_b": back(b, 21), "m6": back(s, 126), "m6_b": back(b, 126), "y1": back(s, 250), "y1_b": back(b, 250),
                     "ytd": ytd, "ytd_b": ytd_b, "ytd_pool": ytd_p, "asof": str(s.index[-1].date())})
        if h == "mid":
            r = n[["策略", "0050"]].astype(float).pct_change().fillna(0)
            for w in (0.0, 0.3, 0.5):
                val, out, prev = np.array([1 - w, w]), [], None
                for d, x in r.iterrows():
                    pm = d.to_period("M")
                    if prev is not None and pm != prev:
                        val = val.sum() * np.array([1 - w, w])
                    val = val * (1 + x.to_numpy())
                    out.append(val.sum())
                    prev = pm
                v = pd.Series(out, index=r.index)
                yrs = max((v.index[-1] - v.index[0]).days / 365.25, 0.1)
                mix[w] = {"cagr": float(v.iloc[-1] ** (1 / yrs) - 1), "mdd": float((v / v.cummax() - 1).min()),
                          "y1": float(v.iloc[-1] / v.iloc[-251] - 1) if len(v) > 251 else np.nan, "dd": float(v.iloc[-1] / v.max() - 1)}
    return pd.DataFrame(rows), mix


def picks_risk() -> tuple[str, list[str]]:
    """三期間名單合併：在哪些名單、族群、近 5 日、距 20 日高、對費半 β；並檢查重疊與產業集中。"""
    lists = {h: [p["ticker"] for p in latest(h).get("picks", []) if p["ticker"] in TIDX] for h in HZ}
    union = list(dict.fromkeys(sum(lists.values(), [])))
    notes = []
    s_, m_, l_ = (set(lists.get(k, [])) for k in ("short", "mid", "long"))
    if lists.get("mid"):
        notes.append(f"三個期間的名單合計只有 <b>{len(union)}</b> 檔不同股票（短中重疊 {len(s_ & m_)} 檔、中長重疊 {len(m_ & l_)} 檔、三者都有 {len(s_ & m_ & l_)} 檔）"
                     "→ 同時照三份名單買，實際上是集中押同一批股票；資金請以一個期間為主。")
    for h, xs in lists.items():
        cnt = pd.Series([SECTORS[TIDX[t]] for t in xs]).value_counts()
        if len(cnt) and cnt.iloc[0] >= 3:
            notes.append(f"{HZ[h]}名單有 <b>{cnt.iloc[0]} 檔{ui.esc(cnt.index[0])}</b>（占 {cnt.iloc[0] / max(len(xs), 1):.0%}）："
                         "v2.2 研究顯示同產業最多 3 檔、2 檔可讓最大回撤少約 2～5 個百分點，但開發期報酬也少 1～4 個百分點；"
                         "想降低波動可自行把同產業限制在 2～3 檔。")
    C = adj_closes(BID) if "Q_C" in B.a else None
    beta_k = FIDX.get("g_us_beta")
    from kosto import review as rv
    shs = rv.short_snapshot(B, [TIDX[t] for t in union])
    rows, mrows = [], []
    for t in union:
        j = TIDX[t]
        sh = shs.get(j) or {}
        s_ratio, s_inc = sh.get("ratio", np.nan), sh.get("inc10", np.nan)
        c = C[:, j].astype(float) if C is not None else np.array([])
        c = c[np.isfinite(c)]
        r5 = c[-1] / c[-6] - 1 if len(c) > 6 else np.nan
        d20 = c[-1] / c[-20:].max() - 1 if len(c) >= 20 else np.nan
        beta = float(B.a["LATEST_RAW"][j][beta_k]) if beta_k is not None and "LATEST_RAW" in B.a else np.nan
        tags = "".join(ui.tag(HZ[h]) for h in HZ if t in lists.get(h, []))
        lab = CH.get(t) or {}
        rows.append([stock_cell(t), tags, ui.esc(lab.get("segment") or lab.get("group") or SECTORS[j]), ui.pct(r5, 1, color=True),
                     ui.pct(d20, 1), f"{beta:.2f}" if ui.ok(beta) else "–", ui.pct(s_ratio, 1, sign=False),
                     ui.pct(s_inc, 1) if ui.ok(s_inc) else "–"])
        mrows.append(ui.mcard(f"<span class='kq-cd'>{t}</span><span class='nm'>{ui.esc(NAMES[j])}</span> {tags}", ui.pct(r5, 1, color=True),
                              (f"距 20 日高 {ui.pct(d20, 1)}｜對費半 β {beta:.2f}" if ui.ok(beta) else f"距 20 日高 {ui.pct(d20, 1)}")
                              + (f"｜券資比 {ui.pct(s_ratio, 1, sign=False)}" if ui.ok(s_ratio) else ""),
                              ui.esc(lab.get("segment") or SECTORS[j])))
    html = ui.resp(ui.table(["股票", "名單", "族群", "近 5 日", "距 20 日高", "對費半 β", "券資比", "融券 10 日增減／均量"], rows, left=(0, 1, 2)),
                   "".join(mrows))
    return html, notes


def insight_checklist(c) -> str:
    from kosto import market as mklib
    hs = B.meta.get("mkt_stats") or {}
    dev_items = (hs.get("items") or {}).get("dev", {})
    rows, chips = [], []
    for k, nm, desc in mklib.CHECKS:
        on = bool(c[k].iloc[-1]) if k in c else False
        it = dev_items.get(k) or {}
        hist = (f"{ui.pct(it.get('on'), 1, color=True)} vs {ui.pct(it.get('off'), 1, color=True)}" if it else "–")
        mark = "<b style='color:var(--ok)'>✓ 成立</b>" if on else "<span class='kq-muted'>✗ 未成立</span>"
        rows.append([f"<b>{nm}</b>", ui.esc(desc), mark, hist])
        chips.append(f"<div class='kq-chk{' on' if on else ''}'><b>{'✓' if on else '✗'} {nm}</b><span>{ui.esc(desc)}</span></div>")
    return ui.resp(ui.table(["項目", "定義", "今天", "歷史（成立 vs 未成立）"], rows, left=(0, 1)),
                   "<div class='kq-chkgrid'>" + "".join(chips) + "</div>")


def insight_buckets() -> str:
    hs = B.meta.get("mkt_stats") or {}
    bk = hs.get("buckets") or {}
    if not bk:
        return ""
    brow, mrow = [], []
    for nm, lab in (("dev", "2017–2023"), ("val", "2024–2026")):
        for r in bk.get(nm, []):
            brow.append([lab, f"<b>{r['bucket']}</b>", f"{r['n']}", ui.pct(r["f20"], 1, color=True), ui.pct(r["win20"], 0, sign=False),
                         ui.pct(r["low20"], 1), ui.pct(r["f60"], 1, color=True)])
            mrow.append(ui.mcard(f"<span class='nm'>{lab}｜分數 {r['bucket']}</span>", f"{r['n']} 天",
                                 f"之後 20 日 {ui.pct(r['f20'], 1, color=True)}（{ui.pct(r['win20'], 0, sign=False)}漲）｜60 日 {ui.pct(r['f60'], 1, color=True)}",
                                 f"20 日內再跌 {ui.pct(r['low20'], 1)}"))
    html = ui.resp(ui.table(["期間", "止穩分數", "天數", "之後 20 日", "上漲機率", "20 日內再跌", "之後 60 日"], brow, left=(0, 1)), "".join(mrow))
    eps = hs.get("episodes") or []
    if eps:
        html += ("<div class='kq-muted' style='margin:4px 0 2px'>2017 年以來回落 ≥10% 的修正：" + "；".join(
            f"{e['start'][:7]} 最深 {e['max_dd']:.0%}（低點 {e['low_date'][5:]}" + (f"，之後 60 日 {e['after_low_60d']:+.0%}" if e.get("after_low_60d") is not None else "")
            + "）" for e in eps) + "</div>")
    html += ("<div class='kq-muted'>怎麼用：分數高時之後再跌的幅度明顯較小（兩段期間都成立）；但 2024 年後的修正都是 V 型反彈，"
             "分數低時進場報酬反而不差 → 檢查表適合用來<b>控制分批的速度</b>，不是預測漲跌。</div>")
    return html


def insight_focus(df, sto, f5, t5, mchg, sox_dd) -> str:
    last = df.iloc[-1]
    ma = sto["ma"]
    trend = ("均線多頭排列" if ma[5] > ma[20] > ma[60] else "均線空頭排列" if ma[5] < ma[20] < ma[60] else "均線糾結")
    amt20 = df["volume"].tail(20).mean() if "volume" in df else np.nan
    pe_now = last.get("pe_mkt", np.nan)
    pe_hist = df["pe_mkt"].dropna() if "pe_mkt" in df else pd.Series(dtype=float)
    pe_pct = float((pe_hist < pe_now).mean()) if len(pe_hist) > 100 and ui.ok(pe_now) else np.nan
    gm = group_moves(BID)
    lines = [f"<b>趨勢</b>：收盤 {sto['close']:,.0f}，{'站上' if sto['close'] > ma[20] else '跌破'}月線（{ma[20]:,.0f}）、"
             f"{'站上' if sto['close'] > ma[60] else '跌破'}季線（{ma[60]:,.0f}）、年線 {ma[240]:,.0f}；{trend}。",
             f"<b>廣度</b>：近 5 日上漲 {df['up'].tail(5).sum():,.0f} 家／下跌 {df['down'].tail(5).sum():,.0f} 家；"
             f"站上月線的股票 {ui.pct(last.get('ab20'), 0, sign=False)}，20 日新高 {last.get('hi20', 0):,.0f} 家、新低 {last.get('lo20', 0):,.0f} 家。",
             f"<b>資金</b>：成交金額 {last.get('volume', np.nan):,.0f} 億（20 日均 {amt20:,.0f} 億）；外資近 5 日 {f5:+,.0f} 億、"
             f"投信 {t5:+,.0f} 億；融資張數 10 日 {ui.pct(mchg, 1)}（{'去槓桿中' if ui.ok(mchg) and mchg <= -0.03 else '尚未明顯去槓桿'}）。"]
    if ui.ok(sox_dd):
        lines.append(f"<b>國際</b>：費半距一年高點 {ui.pct(sox_dd, 1)}，VIX {last.get('vix', np.nan):.1f}；"
                     f"美元／台幣 {last.get('twd', np.nan):.2f}（{'台幣轉弱、外資匯出壓力' if ui.ok(last.get('twd')) and df['twd'].ffill().iloc[-1] > df['twd'].ffill().iloc[-21] else '台幣持穩'}）。")
    if ui.ok(pe_now):
        lines.append(f"<b>估值</b>：大盤本益比約 {pe_now:.1f} 倍（近兩年 {ui.pct(pe_pct, 0, sign=False)} 分位）、現金殖利率 {last.get('dy_mkt', np.nan):.2f}%。")
    if len(gm):
        lines.append("<b>類股</b>：近 5 日相對強 " + "、".join(f"{ui.esc(g)} {r.r5:+.1%}" for g, r in gm.head(4).iterrows())
                     + "；最弱 " + "、".join(f"{ui.esc(g)} {r.r5:+.1%}" for g, r in gm.tail(4).iloc[::-1].iterrows()) + "。")
    lines.append("<b>資金觀望或進場</b>：" + ("修正未止穩時，歷史上之後 20 日內平均還會再跌 3～5%；想進場用「分批」：例如先投入 1/3，"
                                       "止穩訊號 ≥3（特別是融資去槓桿、外資賣壓減輕）再投入 1/3，站回月線再投入最後 1/3。"
                                       if sto["corr"] and sto["score"] <= 2 else
                                       "止穩訊號增加中，可依計畫分批布局；跌破前波低點則暫停加碼。" if sto["corr"] else
                                       "非修正期：沒有特別要做的事。" if model_cap() <= 0 else "非修正期：照模型名單操作即可。"))
    return ui.panel("今天的重點", ui.bullets(lines))


def turning_html() -> str:
    """v3.11 大跌大漲時模型準不準：重要轉折點（0050 回落 ≥10%）每段的下跌段與反彈段，依每日研究的回測淨值自動更新。"""
    from kosto import review as rv
    from kosto import turning as TP
    navs = {h: RES["horizons"][h]["nav"] for h in HZ if RES and h in RES.get("horizons", {}) and "nav" in RES["horizons"][h]}
    h = ui.section("大跌大漲時，模型準不準？（v3.11 重要轉折點驗證）", "0050 回落 ≥10% 的每一段；依每日研究的回測淨值，每天自動更新")
    D = TP.decompose(navs) if navs else pd.DataFrame()
    if len(D):
        f = lambda v: "–" if not ui.ok(v) else ui.pct(v, 1, color=True)       # noqa: E731
        rows = []
        for _, r in D.iterrows():
            seg = f"{r['peak']:%Y-%m-%d} → {r['trough']:%m-%d}" + ("（進行中）" if r["ongoing"] else "")
            rows.append([f"<b>{seg}</b>", f(r["b_dn"]), *[f(r.get(f"{k}_dn")) for k in navs], f(r["b_up60"]),
                         *[f(r.get(f"{k}_up60")) for k in navs]])
        h += ui.table(["轉折（高點 → 低點）", "0050 下跌段", *[f"{HZ[k]}下跌段" for k in navs], "0050 低點後 60 日", *[f"{HZ[k]} 60 日" for k in navs]],
                      rows, left=(0,))
    rows = [[f"<b>{a}</b>", ui.esc(b), f"{m[0]:+.1f}%／{m[1]:.1f}%", f"{s[0]:+.1f}%／{s[1]:.1f}%", f"{l[0]:+.1f}%／{l[1]:.1f}%", ui.esc(v)]
            for a, b, m, s, l, v in rv.V311_OVERLAY]
    h += "<div class='kq-muted' style='margin:10px 0 2px'><b>大跌時要不要減個股部位？（2021–2026，年化／最大回撤）</b></div>"
    h += ui.table(["", "規則", "中線", "短線", "長線", "判定"], rows, left=(0, 1, 5))
    h += f"<div class='kq-muted'>{ui.esc(rv.V311_NOTE)}</div>"
    h += "<div class='kq-muted' style='margin:10px 0 2px'><b>歷次「大跌時怎麼辦」的檢討</b></div>"
    h += ui.table(["做法", "版本", "結果", "現在怎麼做"], [[ui.esc(a), b, ui.esc(c), ui.esc(d)] for a, b, c, d in rv.V311_ANGLES], left=(0, 2, 3))
    return h


# ================================================================== v3.13 環境判定卡、估值溫度、各均線比例、底線、個股標籤（docs/v3.13_protocol.md）
ENV_WORLD = [("標普 500", "GSPC"), ("那斯達克", "IXIC"), ("費城半導體", "SOX")]


@st.cache_data(show_spinner=False, max_entries=2)
def env_cards(bid) -> list:
    """台股加權＋美股三個指數的環境判定卡（美股依台股交易日對齊＝前一晚收盤）。"""
    from kosto import env as E
    out = []
    df, _ = market_frame(bid)
    if not df.empty:
        out.append(("台股加權", E.env_card(df["close"])))
    W = world_frame(bid)
    for nm, k in ENV_WORLD:
        if k in W:
            s = W[k].dropna()
            out.append((nm, E.env_card(s[s.diff().fillna(1) != 0])))       # 去掉美股休市時往前補的重複值
    return [(n, c) for n, c in out if c]


def env_panel_html() -> str:
    from kosto import env as E
    cards = env_cards(BID)
    if not cards:
        return ""

    def chip(k, zh):
        return f"<span class='kq-tt {'up' if k >= 2 else 'dn' if k >= 0 else ''}'>{ui.esc(zh)}</span>"
    rows, mrows = [], []
    for nm, c in cards:
        s_ = chip(c["short"], c["short_zh"]) + f" {ui.steps(c['short_hist'], 3)} <span class='kq-muted' style='font-size:12px'>{c['short_days']} 天</span>"
        l_ = chip(c["long"], c["long_zh"]) + f" {ui.steps(c['long_hist'], 3)} <span class='kq-muted' style='font-size:12px'>{c['long_days']} 天</span>"
        rows.append([f"<b>{ui.esc(nm)}</b><div class='kq-muted' style='font-size:12px'>{c['close']:,.2f}（{c['date'][5:]}）</div>", s_, l_])
        mrows.append([f"<b>{ui.esc(nm)}</b>", chip(c["short"], c["short_zh"]), chip(c["long"], c["long_zh"])])       # v3.57.0 手機一張小表看完，不再四張卡
    return (ui.section("環境判定卡（v3.13）", "收盤站上幾條均線：短線 5／10／20 日、長線 20／60／120 日；3 條＝順風、2＝偏強、1＝偏弱、0＝逆風"
                       + ui.evidence("ref"))
            + ui.resp(ui.table(["指數", "短線（近 60 天）", "長線（近 60 天）"], rows, left=(0, 1, 2)), ui.table(["指數", "短線", "長線"], mrows, left=(0, 1, 2)))
            + "<div class='kq-muted' style='margin-bottom:16px'>參考 Yoda Research 綜合報告的版面重建（對方另有「拉扯」一級）。歷史檢查（2017–2026）：各狀態之後 20 日的大盤報酬差不多"
              "（短線逆風 +1.4%、順風 +1.7%）→ 用來看<b>現在的趨勢位置</b>，不是買賣訊號；美股為前一晚收盤。</div>")


# ================================================================== v3.17 崩跌因應（kosto/crash.py；docs/v3.17_protocol.md）
@st.cache_data(show_spinner=False, max_entries=2)
def crash_state(bid) -> dict:
    from kosto import crash as C
    return C.market_state(B)


@st.cache_data(show_spinner=False, max_entries=2)
def crash_risk_map(bid) -> dict:
    from kosto import crash as C
    return C.crash_risk(B)


def risk_badge(t: str) -> str:
    """選股卡片：急跌風險（融資使用率＋波動）與近 5 日跌停次數。"""
    from kosto import crash as C
    r = crash_risk_map(BID).get(t) or {}
    out = ""
    if r.get("tier") == "高":
        out += ("<span class='kq-tag' style='background:#9c1854;color:#fff' title='融資使用率與 60 日波動都在前段；"
                "歷史 6 次崩跌中這一級平均跌 31%、57% 出現 2 次以上跌停'>急跌風險高</span>")
    n = C.recent_limit_downs(B, t)
    if n >= 2:
        out += f"<span class='kq-tag' style='background:#9c1854;color:#fff'>近 5 日 {n} 根跌停</span>"
    return out


NEWS_LIVE = [("NVDA", "輝達"), ("AMD", "超微"), ("AVGO", "博通"), ("TSM", "台積電 ADR"), ("SOX", "費城半導體"), ("NQF", "那斯達克期貨"), ("IXIC", "那斯達克")]


# ================================================================== v3.31 台美即時連動＋消息→股價換算（kosto/xmarket.py）
from kosto.xmarket import DRIVERS as XM_DRIVERS  # noqa: E402
XM_ZH = dict(XM_DRIVERS)
XM_SHORT = {"SOX": "費半", "IXIC": "那指", "TSM": "台積ADR"}


@st.cache_data(show_spinner=False, max_entries=4)
def xm_trans(bid) -> pd.DataFrame:
    """細族群 × 美國指標 × 期間的傳導係數（2023 起）。"""
    from kosto import impact as I
    from kosto import xmarket as XM
    try:
        return XM.transmission(B, I.group_index(B))
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


@st.cache_data(show_spinner=False, max_entries=4)
def xm_trans_frozen(bid) -> pd.DataFrame:
    """前瞻檢驗用：係數固定在 2026-12-04（docs/v3.31_protocol.md）。"""
    from kosto import impact as I
    from kosto import xmarket as XM
    try:
        return XM.transmission(B, I.group_index(B), until=XM.FROZEN)
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


@st.cache_data(show_spinner=False, max_entries=4)
def xm_links(bid) -> pd.DataFrame:
    """市值前 300 名個股 × 美國指標的連動（近 500 個交易日）。"""
    from kosto import xmarket as XM
    try:
        return XM.stock_links(B)
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


def xm_group_name(g: str) -> str:
    from kosto import supply as S
    try:
        return S.group_name(g)
    except Exception:  # noqa: BLE001
        return str(g)


def xm_us_now() -> dict:
    """美國指標現在：prev＝前一個正規時段漲跌、ovn＝正規收盤後到現在（盤後＋夜盤）、price、spark、src。
    來源：Yahoo（含夜盤，每分鐘）→ 研究資料／國際盤快照（前一晚收盤）。"""
    from kosto import xmarket as XM
    now = now_tw()
    rows = {r["sym"]: r for r in overnight_rows(f"{now:%Y%m%d%H%M}{now.second // 30}")}     # 每 30 秒一個快取槽
    snap = world_snapshot()
    X = XM.driver_returns(B)
    out = {}
    for k, zh in XM_DRIVERS:
        sym = XM.LIVE_SYM.get(k, k)
        r = rows.get(sym) or {}
        prev = r.get("prev_ret", np.nan)
        src = "夜盤" if r.get("n") else ("盤後" if ui.ok(r.get("ext_ret")) else "")
        if not ui.ok(prev):
            sk = {"SOX": "SOX", "IXIC": "IXIC", "TSM": "TSM"}.get(k)
            if sk and sk in snap:
                prev = snap[sk].get("chg", np.nan)
            elif k in X and X[k].notna().any():
                prev = float(X[k].dropna().iloc[-1])
            src = src or "前一晚收盤"
        ovn = r.get("ext_ret", np.nan) if ui.ok(r.get("ext_ret")) else r.get("ret", np.nan)
        out[k] = {"zh": zh, "sym": sym, "prev": prev, "ovn": ovn, "price": r.get("price", np.nan), "spark": r.get("spark") or [],
                  "time": r.get("ext_time") or r.get("time"), "src": src or "前一晚收盤", "total": XM.combine(prev, ovn)}
    nq = snap.get("NQF") or {}
    out["_NQF"] = {"zh": "那斯達克期貨", "chg": nq.get("chg", np.nan), "time": nq.get("time", "")}
    return out


def xm_rows(us: dict) -> list:
    """族群：預期（β × 美股總衝擊）vs 台股實際（即時族群漲跌）。"""
    from kosto import xmarket as XM
    tr = xm_trans(BID)
    if tr is None or not len(tr):
        return []
    actual = {}
    try:
        gl, _, _, is_live = chain_live_data()
        if gl is not None and len(gl) and "chg" in gl:
            actual = {g: float(v) for g, v in gl["chg"].items() if ui.ok(v)}
    except Exception:  # noqa: BLE001
        pass
    prev = {k: v["prev"] for k, v in us.items() if not k.startswith("_")}
    ovn = {k: v["ovn"] for k, v in us.items() if not k.startswith("_")}
    rows = XM.live_rows(tr, prev, ovn, actual, {g: xm_group_name(g) for g in tr["group"].unique()})
    for r in rows:
        r["driver_zh"] = XM_ZH.get(r["driver"], r["driver"])
    return rows


def xm_tiles_html(us: dict) -> str:
    out = ["<div class='kq-xtile'>"]
    for k, zh in XM_DRIVERS:
        v = us.get(k) or {}
        tot = v.get("total", np.nan)
        col = ui.color_of(tot) if ui.ok(tot) else "var(--line)"
        sp = ui.spark(v.get("spark"), w=130, h=24) if len(v.get("spark") or []) > 2 else ""
        out.append(f"<div style='--xc:{col}'><div class='n'><span>{ui.esc(XM_SHORT.get(k, zh))}</span><span class='kq-sub'>{ui.esc(v.get('sym', ''))}・{ui.esc(v.get('src', ''))}</span></div>"
                   f"<div class='v' style='color:{col}'>{ui.pct(tot, 2) if ui.ok(tot) else '–'}</div>"
                   f"<div class='s'>前一晚 {ui.pct(v.get('prev'), 2)}｜收盤後 {ui.pct(v.get('ovn'), 2) if ui.ok(v.get('ovn')) else '–'}</div>{sp}</div>")
    nq = us.get("_NQF") or {}
    if ui.ok(nq.get("chg")):
        out.append(f"<div style='--xc:{ui.color_of(nq['chg'])}'><div class='n'><span>那指期</span><span class='kq-sub'>NQ=F・期貨</span></div>"
                   f"<div class='v' style='color:{ui.color_of(nq['chg'])}'>{ui.pct(nq['chg'], 2)}</div><div class='s'>{ui.esc(nq.get('time', ''))}</div></div>")
    out.append("</div>")
    return "".join(out)


def xm_stock_rows(us: dict, n: int = 6) -> tuple[str, list]:
    """衝擊最大的美國指標 → 最連動的台股個股：預期（β × 衝擊）vs 即時實際。"""
    from kosto import xmarket as XM
    links = xm_links(BID)
    cand = [(k, v["total"]) for k, v in us.items() if not k.startswith("_") and ui.ok(v.get("total"))]
    if not cand or links is None or not len(links):
        return "", []
    k, shock = max(cand, key=lambda x: abs(x[1]))
    top = XM.top_linked(links, k, n)
    if not len(top):
        return k, []
    tks = [t for t in top["ticker"] if t in TIDX]
    q, _ = quotes_for(tks) if is_live_time() or market_phase() == "盤後" else (pd.DataFrame(), "")
    rows = []
    for _, r in top.iterrows():
        t = r["ticker"]
        if t not in TIDX:
            continue
        act = np.nan
        if len(q) and t in q.index and ui.ok(q.loc[t, "chg"]) and "date" in q and str(q.loc[t, "date"]) > RDAY.strftime("%Y%m%d"):
            act = float(q.loc[t, "chg"])
        e = float(r["beta"]) * shock
        code, txt = XM.live_status(e, act, float(r["sd"]))
        rows.append({"t": t, "beta": float(r["beta"]), "corr": float(r["corr"]), "exp": e, "actual": act, "status": txt, "code": code})
    return k, rows


def xmarket_section():
    """台美即時連動：美股（含 12/07 起的夜盤）現在動多少 → 台股族群與個股「應該」動多少 vs 實際動多少。"""
    from kosto import xmarket as XM
    from kosto.charts import linkage_figure
    on = OVN.active() or is_live_time()
    auto = st.toggle("每 15 秒自動更新（台股即時 5 秒、美股 30 秒）", value=on, key="xm_auto")

    @st.fragment(run_every=15 if auto else None)
    def body():
        stale_guard()
        with KY.chapters("xm"):
            draw()

    def draw():
        us = xm_us_now()
        st.markdown(ui.section("台美即時連動", f"更新 {now_tw():%H:%M:%S}｜美股 12/07 起台北 10:00～16:55 也在交易（夜盤），"
                                                  "和台股 10:00～13:30 同時；美股＝前一晚收盤 ⊕ 收盤後到現在（盤後＋夜盤）"), unsafe_allow_html=True)
        st.markdown(xm_tiles_html(us), unsafe_allow_html=True)
        rows = xm_rows(us)
        if not rows:
            st.info("族群傳導係數要有研究資料包的美股收盤（WORLD）才算得出來。")
            return
        a, b = st.columns([1.35, 1])
        with a:
            st.plotly_chart(linkage_figure(rows, dark=DARK), width="stretch", theme=None, key="xm_fig",
                            config={"displaylogo": False, "displayModeBar": False})
        with b:
            beh = [r for r in rows if r["code"] == "behind"][:5]
            ahd = [r for r in rows if r["code"] == "ahead"][:5]
            box = "<div class='kq-box'><h5>落後美股（可能補漲／補跌）<small>觀察，未驗證</small></h5>"
            box += (ui.diverging([(ui.esc(f"{r['name']}（{r['driver_zh']}）"), r["gap"]) for r in beh]) if beh else
                    "<div class='kq-muted'>目前沒有明顯落後的族群（或台股不在交易時間）。</div>")
            box += "</div><div class='kq-box' style='margin-top:10px'><h5>超前美股（漲多／跌少）</h5>"
            box += (ui.diverging([(ui.esc(f"{r['name']}（{r['driver_zh']}）"), r["gap"]) for r in ahd]) if ahd else
                    "<div class='kq-muted'>目前沒有明顯超前的族群。</div>")
            st.markdown(box + "</div>", unsafe_allow_html=True)
        k, srows = xm_stock_rows(us)
        if srows:
            zh = XM_ZH.get(k, k)
            st.markdown(ui.section(f"和{zh}最連動的台股（{ui.esc(zh)} 現在 {ui.pct(us[k]['total'], 2)}）",
                                   "β＝台股當天漲跌 ÷ 美股前一晚漲跌（近 2 年）；預期＝β × 美股現在的總漲跌"), unsafe_allow_html=True)
            st.markdown(ui.table(["股票", "β", "相關", "預期今天", "實際（即時）", "狀態"],
                                 [[stock_cell(r["t"]), f"{r['beta']:.2f}", f"{r['corr']:.2f}", ui.pct(r["exp"], 2, color=True),
                                   ui.pct(r["actual"], 2, color=True) if ui.ok(r["actual"]) else "–", ui.esc(r["status"])] for r in srows],
                                 left=(0, 5)), unsafe_allow_html=True)
        st.markdown(ui.section("每個族群今天應該動多少，實際動多少", "預期＝β × 美股現在的總漲跌"), unsafe_allow_html=True)
        st.markdown(ui.table(["族群", "連動美股", "β（當天）", "美股總漲跌", "預期今天", "80% 區間", "上漲機率", "台股實際", "狀態"],
                             [[ui.esc(r["name"]), ui.esc(r["driver_zh"]), f"{r['beta']:.2f}", ui.pct(r["shock"], 2, color=True),
                               f"<b>{ui.pct(r['exp'], 2, color=True)}</b>", f"{ui.pct(r['lo'], 1)}～{ui.pct(r['hi'], 1)}",
                               f"{r['p_up']:.0%}" if ui.ok(r["p_up"]) else "–", ui.pct(r["actual"], 2, color=True) if ui.ok(r["actual"]) else "–",
                               ui.esc(r["status"]) + ("" if r["basis"].startswith("前一晚＋") else f"<br><span class='kq-sub'>{ui.esc(r['basis'])}</span>")] for r in rows[:14]], left=(0, 1, 8)), unsafe_allow_html=True)
    body()
    from kosto import impact as I
    fc = XM.forward_check(B, ((RES or {}).get("auto") or {}).get("overnight_log"), xm_trans_frozen(BID), I.group_index(B))
    st.markdown("<div class='kq-muted'>怎麼讀：β 是過去兩年「美股前一晚漲跌 → 台股族群當天漲跌」的平均傳導；美股夜盤和台股同時交易後的傳導還沒有歷史，"
                f"先用同一個 β。<b>前瞻檢驗</b>（docs/v3.31_protocol.md）：12/07 起配對成功 {fc.get('days', 0)} 天／需 {fc.get('need', 60)} 天"
                f"（有紀錄 {fc.get('days_logged', 0)} 天、覆蓋率 {fc.get('coverage', 0):.0%}、缺 {fc.get('n_gaps', 0)} 天）。13:30 的夜盤值和台股收盤同時發生，只能說明同步關係，不是可以先買的訊號"
                + (f"；目前加上夜盤後平均誤差 {fc['mae_ovn'] * 100:.2f}%、只用前一晚 {fc['mae_prev'] * 100:.2f}%（{fc['n']} 筆）" if fc.get("n") else "")
                + "。落後≠一定補漲：歷史上美股前一晚的訊號大多在台股開盤就反映完（看下方「消息換算器」的反應時間軸）。只做顯示，不改選股模型。</div>",
                unsafe_allow_html=True)


def news_converter_section():
    """消息 → 股價換算器：輸入（或用即時的）美股反應 → 各族群開盤／盤中／當天／隔天／5 日的預期漲跌、80% 區間、上漲機率；反應時間軸。"""
    from kosto import xmarket as XM
    from kosto.charts import timing_figure
    tr = xm_trans(BID)
    st.markdown(ui.section("消息 → 股價換算器", "消息很難直接量化，但「最直接受影響的美股」漲跌多少就是消息的大小；再用歷史傳導係數換算成台股族群的方向與幅度"),
                unsafe_allow_html=True)
    if tr is None or not len(tr):
        st.info("要有研究資料包的美股收盤（WORLD）才算得出來。")
        return
    with st.expander("消息類型 → 用哪個美股的反應來量化（對照表）", expanded=False):
        st.markdown(ui.table(["消息類型", "用哪個美股反應來量化", "台股最受影響"], [[ui.esc(a), ui.esc(XM_ZH.get(b, b)), ui.esc(c)] for a, b, c in XM.NEWS_MAP],
                             left=(0, 1, 2)), unsafe_allow_html=True)
    us = xm_us_now()
    keys = [k for k, _ in XM_DRIVERS if k in set(tr["driver"])]
    dflt = max(keys, key=lambda k: abs(us.get(k, {}).get("total", 0) or 0)) if keys else None
    c1, c2 = st.columns([1, 1.6])
    k = c1.selectbox("消息影響的美股指標", keys, index=keys.index(dflt) if dflt in keys else 0, format_func=lambda x: XM_ZH.get(x, x), key="cv_k")
    live = us.get(k, {}).get("total", np.nan)
    shock = c2.slider(f"{XM_ZH.get(k, k)} 漲跌（%）", -10.0, 10.0, float(round(live * 100, 1)) if ui.ok(live) else 3.0, 0.5, key="cv_s") / 100
    t = tr[(tr["driver"] == k)].sort_values("c_day", ascending=False)
    t = t[t["c_day"] > 0.1].head(12)
    rows = []
    for _, r in t.iterrows():
        o = XM.translate(r, shock)
        d = o["day"]
        rows.append([ui.esc(xm_group_name(r["group"])), f"{r['c_day']:.2f}", ui.pct(o["gap"]["exp"], 2, color=True), ui.pct(o["oc"]["exp"], 2, color=True),
                     f"<b>{ui.pct(d['exp'], 2, color=True)}</b><br><span class='kq-sub'>{ui.pct(d['lo'], 1)}～{ui.pct(d['hi'], 1)}</span>",
                     ui.pct(o["next"]["exp"], 2, color=True), ui.pct(o["d5"]["exp"], 2, color=True),
                     f"<b>{XM.direction_text(d['p_up'], d['exp'])}</b> {d['p_up']:.0%}" if ui.ok(d["p_up"]) else "–"])
    if rows:
        st.markdown(ui.table(["族群", "相關", "開盤", "開盤→收盤", "當天（80% 區間）", "隔天", "5 日", "方向・上漲機率"], rows, left=(0,)),
                    unsafe_allow_html=True)
    tp = XM.timing_profile(tr, k)
    if tp.get("share"):
        st.markdown(f"<div class='kq-muted' style='margin-top:6px'><b>反應時間軸</b>（和{ui.esc(XM_ZH.get(k, k))}連動明顯的 {tp['n_groups']} 個族群，"
                    "5 日總反應的分配；負的＝回吐）：</div>", unsafe_allow_html=True)
        st.plotly_chart(timing_figure(tp["share"], dark=DARK), width="stretch", theme=None, key="cv_timing",
                        config={"displaylogo": False, "displayModeBar": False})
        bg = tp.get("big") or {}
        if ui.ok(bg.get("day")):
            st.markdown(f"<div class='kq-muted'>大消息（{XM_ZH.get(k, k)} 單晚 ±3% 以上）：台股族群順著方向平均 開盤 {ui.pct(bg.get('gap'), 2)}、"
                        f"當天 {ui.pct(bg.get('day'), 2)}、隔天 {ui.pct(bg.get('next'), 2)}、5 日 {ui.pct(bg.get('d5'), 2)}"
                        "（隔天／5 日比當天小＝部分回吐，不要追高殺低）。</div>", unsafe_allow_html=True)
    st.markdown("<div class='kq-muted'>算法：預期＝α＋β × 美股漲跌（2023 年起每日資料）；80% 區間＝±1.28 × 殘差標準差；上漲機率＝常態近似。"
                "同一則消息若美股還沒反應（例如台股盤中才出來），先看夜盤；夜盤沒有成交就看那斯達克期貨。只做試算，不改選股模型。</div>",
                unsafe_allow_html=True)


# ================================================================== v3.31 總覽儀表板（一眼看懂）
ACT_COL = {"dip": "var(--ok)", "buy": "var(--ok)", "buy_s": "var(--warn)", "wait": "var(--warn)", "warn": "var(--bad)", "lock": "var(--bad)", "none": "var(--muted)"}
ACT_ZH = {"dip": "回落觀察", "buy": "價位符合", "buy_s": "觀察區間", "wait": "等拉回", "warn": "跌破警戒", "lock": "漲停不追", "none": "無報價"}


def dash_kpis(b: dict, us: dict) -> str:
    _, _, sto = insight_frame(BID)
    sto = sto or {}
    tone = ui.status_color(sto.get("tone"))                            # v3.49.3 環境燈號用藍／琥珀／紫紅（紅綠只表示漲跌）
    score = sto.get("score")
    view = (sto.get("view") or "資料不足").split("：")[0]
    k1 = ui.kpi("台股環境", ui.esc(view), f"止穩訊號 {score}/8，3 以上才開始分批" if score is not None else "", tone, right=ui.gauge((score or 0) / 8, "", "", tone, w=46))
    rows = (b or {}).get("rows") or []
    nfresh = sum(bool(r.get("live")) for r in rows)
    nbuy = sum(1 for r in rows if r.get("live") and r["code"] in ("dip","buy","buy_s"))
    sub2 = f"取得新價 {nfresh}/{len(rows)} · 未取得者僅供觀察"
    if rows and not nbuy and nfresh:
        sub2 += " · 請查警戒、漲停或等待條件"
    tt = [r["ttl"] for r in rows if r.get("ttl") and r["code"] in ("dip", "buy", "buy_s")]
    n_html = f"{nbuy}<small>／{len(rows)} 檔</small>"
    k2 = ui.kpi("價位符合觀察條件", ui.expiring(n_html, min(tt), "待更新") if tt else n_html, sub2, "var(--ok)" if nbuy else "var(--warn)")
    nv = us.get("NVDA") or {}
    tot = nv.get("total", np.nan)
    k3 = ui.kpi("美股（輝達）", f"<span style='color:{ui.color_of(tot)}'>{ui.pct(tot, 2) if ui.ok(tot) else '–'}</span>",
                f"前一晚 {ui.pct(nv.get('prev'), 2)}｜收盤後 {ui.pct(nv.get('ovn'), 2) if ui.ok(nv.get('ovn')) else '–'}（{ui.esc(nv.get('src', ''))}）",
                ui.color_of(tot) if ui.ok(tot) else "var(--faint)", "<a href='./insight?tab=link' target='_self'>連動 →</a>")
    ph = phase_stats("mid")
    if ph:
        ex = ph["近一年_平均"] - ph["0050近一年"]
        k4 = ui.kpi("模型近一年 vs 0050", f"<span style='color:{ui.color_of(ex)}'>{ex * 100:+.0f}<small>個百分點</small></span>",
                    f"模型 {ui.pct(ph['近一年_平均'], 0)}、0050 {ui.pct(ph['0050近一年'], 0)}（中線回測）", ui.color_of(ex))
    else:
        g = (b or {}).get("gate") or {}                                 # v3.51.0 只寫因模型可以新增多少，不替使用者決定 0050 要放幾成
        k4 = ui.kpi("因模型可新增", f"{g.get('addable') or 0:.0%}", f"還差：{ui.esc(g['gap'])}" if g.get("gap") else f"來源：{ui.esc(g.get('source', ''))}", "#2552aa")
    return f"<div class='kq-hgrid'>{k1}{k2}{k3}{k4}</div>"


def rank_card(r: dict, links: pd.DataFrame | None, us: dict) -> str:
    from kosto import xmarket as XM
    t, j = r["t"], r["j"]
    col = ACT_COL.get(r["code"], "var(--muted)")
    rk = int(r["n"])
    lk = XM.best_link_of(links, t) if links is not None and len(links) else None
    link_html = ""
    if lk:
        v = us.get(lk["driver"]) or {}
        tot = v.get("total", np.nan)
        e = lk["beta"] * tot if ui.ok(tot) else np.nan
        nm = XM_SHORT.get(lk["driver"], XM_ZH.get(lk["driver"], lk["driver"]))
        link_html = (f"<span class='kq-link' title='和{XM_ZH.get(lk['driver'], lk['driver'])}的相關 {lk['corr']:.2f}；β＝台股當天 ÷ 美股前一晚'>連動{ui.esc(nm)} "
                     f"β{lk['beta']:.2f}" + (f"｜美股 {tot * 100:+.1f}% → 預期 <b style='color:{ui.color_of(e)}'>{e * 100:+.1f}%</b>" if ui.ok(e) else "") + "</span>")
    return (f"<a href='./stock?s={t}' target='_self' style='text-decoration:none'><div class='kq-rcard' style='--rc:{col}'>"
            f"<div class='nm'><span class='rk'>{rk}</span>{ui.esc(NAMES[j])}<span class='cd'>{t}</span><span class='act'>{ui.expiring(ACT_ZH.get(r['code'], r['fit']), r['ttl'], '待更新') if r.get('ttl') else ui.esc(r.get('act') or ACT_ZH.get(r['code'], r['fit']))}</span></div>"
            f"<div class='px'>{ui.expiring(ui.price(r['px']), r['px_ttl'], '現價暫停') if r.get('px_ttl') and ui.ok(r['px']) else ui.price(r['px'])}<small>{ui.chg(r['chg'], px=r['px'])}</small></div>"
            f"{ui.meter(r.get('pos'))}{link_html}</div></a>")            # v3.52.0 理由與比重在上面的總表，這裡只放現價在參考區的哪裡


def MAP_WORDS(b: dict) -> dict:
    """名單地圖四個角的說明：模型還沒過檢查點時只寫位置。"""
    return {"words": ("名次前、價位低", "名次前、價位高", "價位低、名次後", "拉回")} if b.get("paper") else {}


def pick_map_rows(b: dict) -> list:
    rows = b.get("rows") or []
    n = max(len(rows), 1)
    out = []
    for r in rows:
        pos = r.get("pos")
        y = 1 - float(pos) if ui.ok(pos) else 0.5
        x = 1 - (int(r["n"]) - 1) / max(n - 1, 1)
        lit = bool(r.get("ttl"))                                       # v3.49.6 圖上的字不會自己到期 → 盤中只畫位置，不寫買進提示
        out.append({"x": x, "y": y, "w": float(r.get("w") or 0.05), "col": "var(--muted)" if lit else ACT_COL.get(r["code"], "var(--muted)"),
                    "label": f"{r['t']} {NAMES[r['j']]}",
                    "hover": f"#{r['n']} {r['t']} {NAMES[r['j']]}" + ("｜盤中判斷看左邊卡片" if lit else f"｜{ACT_ZH.get(r['code'], '')}｜{r['fit']}")})
    return out


def home_dashboard():
    """總覽下半：即時價位（名單每一檔現在在哪裡）、環境四個數字、族群熱度、台美連動。v3.52.0 收成兩塊，不再放大圖與重複的卡片。"""
    live_on = is_live_time() or OVN.active()
    with st.container(key="kq_dash"):
        a, b_ = st.columns([4, 1.3], vertical_alignment="bottom")
        a.markdown(ui.section("現在的價位", "模型待證，只供觀察" if model_cap() <= 0 else ""), unsafe_allow_html=True)
        auto = b_.toggle("盤中每 15 秒自動更新", value=live_on, key="dash_auto")

    @st.fragment(run_every=15 if auto else None)
    def body():
        stale_guard()
        b = best_view("mid")
        try:
            us = xm_us_now()
        except Exception:  # noqa: BLE001
            us = {}
        try:                                                           # v3.33 盤勢天氣（加權指數今日漲跌）
            wx = ART.weather_of((taiex_now() or {}).get("chg"), 0.012, 0.004)
            wx_html = f"<span class='kq-herowx'>{ART.weather_icon(wx, 22)}<em>台股天氣 <b>{ART.WEATHER_ZH[wx]}</b></em></span>"
        except Exception:  # noqa: BLE001
            wx_html = ""
        st.markdown(f"<div class='kq-hero'>{dash_kpis({**(b or {}), 'gate': cap_state().get('mid')}, us)}<div class='ft'><span>{now_tw():%m/%d %H:%M} 更新，名單日 {ui.esc((b or {}).get('date', ''))}</span>{wx_html}</div></div>",
                    unsafe_allow_html=True)
        rows = (b or {}).get("rows") or []
        if not rows:
            st.info("今天沒有名單（等每日研究更新）。")
            return
        if not paused():                                              # v3.50.0 過期：首頁不留任何價位；v3.57.0 八張小卡換成和「價位參考」同一把尺
            on = market_phase() in ("盤中", "盤前試撮")
            st.markdown(PB.board([price_row(r, on) for r in sorted(rows, key=lambda r: r["n"])], price_note(b)), unsafe_allow_html=True)
        heat = ""
        try:
            gl, _, _, _ = chain_live_data()
            if gl is not None and len(gl) and "chg" in gl:
                g = gl[gl["chg"].notna()].sort_values("chg", ascending=False)
                pick = g.loc[list(dict.fromkeys(list(g.index[:5]) + list(g.index[-5:])))]          # 最強 5＋最弱 5（族群表有清單欄，不能 drop_duplicates）
                heat = ui.diverging([(f"<a href='./chain?g={gid}' target='_self'>{ui.esc(r['name'])}</a>", r["chg"]) for gid, r in pick.iterrows()])
        except Exception:  # noqa: BLE001
            pass
        xr = []
        try:
            xr = xm_rows(us)
        except Exception:  # noqa: BLE001
            pass
        beh = [r for r in xr if r["code"] == "behind"][:5]
        xh = ("".join(f"<div class='kq-kv'><span>{ui.esc(r['name'])}<span class='kq-sub'>（{ui.esc(r['driver_zh'])}）</span></span>"
                      f"<span>預期 <b style='color:{ui.color_of(r['exp'])}'>{r['exp'] * 100:+.1f}%</b>／實際 "
                      f"<b style='color:{ui.color_of(r['actual'])}'>{r['actual'] * 100:+.1f}%</b></span></div>" for r in beh)
              if beh else "<div class='kq-muted'>目前沒有明顯落後美股的族群。</div>")
        st.markdown(f"<div class='kq-duo2'><div class='kq-box'><h5>族群熱度 <small>今天最強與最弱（即時）</small></h5>{heat or '<div class=kq-muted>盤中才有即時族群漲跌。</div>'}</div>"
                    f"<div class='kq-box'><h5>落後美股的族群 <small>可能補漲或補跌，只供觀察</small></h5>{KY.fold(xh, f'{len(beh)} 個族群：預期多少、實際多少') if beh else xh}"
                    "<div style='margin-top:6px'><a href='./insight?tab=link' target='_self'>台美即時連動與消息換算器</a></div></div></div>",
                    unsafe_allow_html=True)
    body()


def news_live_section():
    """v3.22 消息衝擊的即時區：輝達、美股同業、費半、那指期的最新分時（美股晚上盤中每分鐘更新），
    以及依 v3.21 族群輝達特有 β 推估的台股族群反應。"""
    from kosto import live as LV
    auto = st.toggle("每 60 秒自動更新", value=True, key="news_live_auto")

    @st.fragment(run_every=60 if auto else None)
    def body():
        stale_guard()
        wd = world_intraday([k for k, _ in NEWS_LIVE])
        rows = [(nm, wd.get(k), "") for k, nm in NEWS_LIVE if k != "IXIC"]
        chg = {k: (d["last"] / d["prev"] - 1) if d and d.get("prev") else None for k, d in wd.items()}
        sh = (RES or {}).get("shock") or {}
        lk = sh.get("linkage") or {}
        imp = LV.news_impact([g for g in (lk.get("groups") or []) if str(g["group"]).startswith("電子")], chg.get("NVDA"), chg.get("IXIC"), lk.get("b_nasdaq"))
        left = mini_rows(rows) or "<div class='kq-muted'>美股分時暫時無法取得（Yahoo Finance）。</div>"
        right = ""
        if imp:
            right = ui.table(["台股電子族群", "輝達特有 β", "依目前輝達推估"], [[ui.esc(r["group"]), f"{r['beta_idio']:.2f}", ui.pct(r["impact"], 1, color=True)] for r in imp],
                             left=(0,))
            right += "<div class='kq-muted'>＝族群的輝達特有 β ×（輝達漲跌 − 那指能解釋的部分）。β 是歷史平均，重大事件常被放大；開盤一次反映，之後不延續（v3.19）。</div>"
        else:
            right = "<div class='kq-muted'>族群預估反應要等每日研究算出輝達特有 β（v3.21）後出現。</div>"
        st.markdown(ui.section("即時：輝達與美股同業", f"更新 {now_tw():%H:%M:%S}｜美股盤中、盤前盤後每分鐘更新；台股盤中看那斯達克期貨")
                    + "<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px'>"
                    f"<div>{left}</div><div>{right}</div></div>", unsafe_allow_html=True)
    body()
    overnight_section()


@st.cache_data(ttl=60, show_spinner=False, max_entries=4)
def overnight_rows(slot: str) -> list:
    """v3.26 美股夜盤（Yahoo，含盤前盤後與夜盤）：v3.31 每 30 秒最多抓一次（12 檔並行）。"""
    try:
        return OVN.live()
    except Exception:  # noqa: BLE001
        return []


def overnight_html(rows: list | None = None, now: pd.Timestamp | None = None, fx: float | None = None, tw: float | None = None,
                   compact: bool = False) -> str:
    """v3.26 美股夜盤（Nasdaq 23 小時交易）：台股盤中看美股個股；台積電 ADR 換算溢價。只顯示、不進模型。"""
    now = now if now is not None else now_tw().tz_localize(None)
    start = pd.Timestamp(OVN.START)
    if now.normalize() < start:
        if compact:
            return ""
        return (f"<div class='kq-muted' style='margin-top:8px'>美股夜盤 {start:%m/%d}（一）台北 10:00 起：Nasdaq 23 小時交易開始，"
                "台股盤中就看得到輝達、台積電 ADR 的成交價（流動性薄、只當參考；v3.26 只顯示與紀錄，不進模型）。</div>")
    rows = rows if rows is not None else overnight_rows(_slot(True))
    got = [r for r in rows if r.get("n")]
    if compact:
        return "".join(f"<span class='kq-item'>{ui.esc(r['name'])}<b>{ui.quote(r.get('price'), r['ret'], digits=2)}</b></span>" for r in got[:3])
    h = ui.section("美股夜盤（Nasdaq 23 小時交易）", "台北冬令 10:00～17:00（夏令 09:00～16:00）＝美東 21:00～04:00；"
                   "相對前一個美股正規收盤；每分鐘更新")
    if not got:
        return h + ("<div class='kq-muted'>目前沒有夜盤成交資料（不在夜盤時段，或 Yahoo 尚未提供夜盤報價）→ 台股盤中請先看「那斯達克期貨」"
                    "（近 24 小時交易）。</div>")
    body = [[f"{ui.esc(r['name'])} <span class='kq-muted'>{ui.esc(r['sym'])}</span>", ui.num(r["price"], 2), ui.pct(r["ret"], 2, color=True),
             ui.pct(r["ret_1330"], 2, color=True) if ui.ok(r.get("ret_1330")) else "–", str(r["n"]), ui.esc((r.get("time") or "")[11:16])]
            for r in got]
    h += ui.table(["股票", "夜盤價（美元）", "相對美股收盤", "台股 13:30 時", "5 分 K 數", "最後成交（台北）"], body, left=(0,))
    tsm = next((r for r in got if r["sym"] == "TSM"), None)
    if tsm and fx and tw:
        pm = OVN.adr_premium(tsm["price"], fx, tw)
        if ui.ok(pm):
            h += (f"<div class='kq-panel' style='margin-top:6px'>台積電 ADR 夜盤換算溢價：<b>{ui.pct(pm, 1, color=True)}</b>"
                  f"（ADR {tsm['price']:.2f} 美元 × 匯率 {fx:.2f} ÷ 5 股 ÷ 2330 現價 {tw:,.0f}）。溢價突然擴大或縮小＝美國投資人對台積電的看法正在變。</div>")
    h += ("<div class='kq-muted'>夜盤限制：成交量薄、價差大、多半只能限價單；ETF 夜盤沒有盤中淨值參考、申購買回只在正規時段 → 價格容易偏離。"
          "本模型沒有用夜盤價（沒有歷史可以回測）；從 12/07 起每天紀錄，滿 120 個交易日再依 docs/v3.26_protocol.md 檢驗"
          "「夜盤漲跌 → 台股電子股尾盤、隔天開盤」有沒有穩定關係，通過才納入。</div>")
    return h


def overnight_section():
    """v3.26 消息衝擊頁的美股夜盤區（夜盤時段每 60 秒自動更新）。"""
    on = OVN.active()

    @st.fragment(run_every=60 if on else None)
    def body():
        stale_guard()
        fx = (world_snapshot().get("TWD") or {}).get("price")
        tw = None
        q, _ = quotes_for(["2330"])
        if len(q) and "2330" in q.index and ui.ok(q.loc["2330", "price"]):
            tw = float(q.loc["2330", "price"])
        elif "2330" in TIDX and HAS_Q:
            tw = float(B.a["Q_C"][-1, TIDX["2330"]])
        st.markdown(overnight_html(fx=fx, tw=tw), unsafe_allow_html=True)
    body()


def news_shock_html() -> str:
    """v3.21 重大消息衝擊：輝達特有連動（族群／個股）、黃仁勳事件的跌幅與反彈、消息對短中長線的影響、模型怎麼處理。"""
    from kosto import review as rv
    sh = (RES or {}).get("shock") or {}
    nm = lambda t: ui.esc(NAMES[TIDX[t]]) if t in TIDX else ""          # noqa: E731
    pc = lambda x, d=1: "–" if x is None or not ui.ok(x) else ui.pct(x, d, color=True)   # noqa: E731
    h = ui.section("重大消息衝擊（v3.21）", "黃仁勳去留這類「只跟輝達有關」的消息，台股誰最敏感、跌多少、彈多少；消息對短中長線的影響（docs/v3.21_protocol.md）")
    h += f"<div class='kq-panel' style='margin-bottom:8px'>{ui.esc(rv.V321_NOTE)}</div>"
    # 1 事件經過（新聞）
    h += "<div class='kq-muted' style='margin:6px 0 2px'><b>1. 黃仁勳事件經過</b>（新聞整理）</div>"
    h += ui.table(["日期", "事件", "市場"], [[a, ui.esc(b), ui.esc(c)] for a, b, c in rv.V321_EVENTS], left=(0, 1, 2))
    # 2 連動
    lk = sh.get("linkage") or {}
    h += "<div class='kq-muted' style='margin:10px 0 2px'><b>2. 誰跟輝達連動最高</b></div>"
    if lk.get("groups"):
        g = [x for x in lk["groups"] if str(x["group"]).startswith("電子")][:12]
        h += ui.table(["族群（電子）", "輝達特有 β", "輝達 β", "相關", "檔數"],
                      [[ui.esc(x["group"]), f"{x['beta_idio']:.2f}", f"{x['beta']:.2f}", f"{x['corr']:.2f}", str(x["n"])] for x in g], left=(0,))
        h += ui.table(["個股（前 400 大，輝達特有 β 最高 20）", "族群", "輝達特有 β", "輝達 β", "相關"],
                      [[f"{ui.esc(x['ticker'])} {nm(x['ticker'])}", ui.esc(x["group"]), f"{x['beta_idio']:.2f}", f"{x['beta']:.2f}", f"{x['corr']:.2f}"]
                       for x in lk["stocks"][:20]], left=(0, 1))
        h += (f"<div class='kq-muted'>近 {lk['days']} 個交易日、資料到 {ui.esc(lk['asof'])}。輝達特有 β＝輝達前一晚報酬扣掉那指能解釋的部分（每 1% 對台股當天報酬的影響）；"
              "黃仁勳去留、輝達財報這類消息主要落在這一部分。</div>")
    else:
        h += "<div class='kq-muted'>下一次每日研究後出現（需要研究資料包有輝達收盤）。先看 v3.19 族群開盤對前一晚美股的敏感度（2019–2023 估計、2024 後檢驗）：</div>"
        h += ui.table(["族群", "開盤敏感度（相對全市場）", "檢驗期相關"], [[ui.esc(a), f"{b:.2f}", f"{c:.2f}"] for a, b, c in rv.V321_GROUP_SENS], left=(0,))
    # 3 黃仁勳事件區間
    ep = sh.get("huang") or {}
    h += "<div class='kq-muted' style='margin:10px 0 2px'><b>3. 黃仁勳離開後跌最深、回歸後反彈最大</b></div>"
    if ep.get("stocks"):
        df = pd.DataFrame(ep["stocks"])
        gg = pd.DataFrame(ep["groups"])
        ge = gg[gg["group"].astype(str).str.startswith("電子")]
        h += (f"<div class='kq-muted'>{ui.esc(ep['start'])} 收盤 → {ui.esc(ep['trough'])} 收盤（0050 {pc(ep['bench_down'])}）；"
              f"之後到 {ui.esc(ep['end'])}（{ep['rebound_days']} 個交易日，0050 {pc(ep['bench_up'])}）。"
              + (f"跌幅與反彈的相關 {ep['corr_down_up']:+.2f}（負＝跌越深彈越多）。" if ep.get("corr_down_up") is not None else "") + "</div>")
        h += ui.table(["電子族群（跌最深 10）", "跌幅（中位數）", "反彈", "合計"],
                      [[ui.esc(r.group), pc(r.down), pc(r.up), pc(r.recover)] for r in ge.sort_values("down").head(10).itertuples()], left=(0,))
        h += ui.table(["個股（跌最深 15）", "族群", "跌幅", "反彈", "合計"],
                      [[f"{ui.esc(r.ticker)} {nm(r.ticker)}", ui.esc(r.group), pc(r.down), pc(r.up), pc(r.recover)]
                       for r in df.sort_values("down").head(15).itertuples()], left=(0, 1))
        if ep["rebound_days"] > 0:
            h += ui.table(["個股（反彈最大 15）", "族群", "跌幅", "反彈", "合計"],
                          [[f"{ui.esc(r.ticker)} {nm(r.ticker)}", ui.esc(r.group), pc(r.down), pc(r.up), pc(r.recover)]
                           for r in df.sort_values("up", ascending=False).head(15).itertuples()], left=(0, 1))
    else:
        h += (f"<div class='kq-muted'>{ui.esc(ep.get('error') or '下一次每日研究後出現')}。在那之前：歷史上急跌時「融資使用率＋波動」最高的一級跌得最深（平均 −31%），"
              "反彈也最大（低點後 60 日 +32%，最低一級 +18%）（v3.17）；跟輝達連動越高的族群，跳空幅度越大（見上表）。</div>")
    # 4 消息對短中長線的影響
    sd = sh.get("study") or {}
    h += "<div class='kq-muted' style='margin:10px 0 2px'><b>4. 消息對短中長線的影響</b>（輝達特有消息日；高連動組 − 低連動組，依消息方向調整：正＝跟著消息走、負＝回吐）</div>"
    if sd.get("summary"):
        from kosto.shock import HORIZONS
        h += ui.table(["消息", "次數"] + [a for a, _ in HORIZONS],
                      [[ui.esc(r["side"]), str(r["n"])] + [f"{pc(r.get(k), 2)}<br><small class='kq-muted'>{r.get(k + '_pos', 0):.0%} 為正</small>" for _, k in HORIZONS]
                       for r in sd["summary"]], left=(0,))
    h += "<div class='kq-muted' style='margin:6px 0 2px'>先前的研究（已回測）：</div>"
    h += ui.table(["研究", "結果", "對模型的意義"], [[ui.esc(a), ui.esc(b), ui.esc(c)] for a, b, c in rv.V321_PRIOR], left=(0, 1, 2))
    # 5 模型怎麼處理
    wr = [r for r in ((RES or {}).get("watch") or {}).get("rows", []) if r.get("key") in ("W8", "W9", "W10")]
    h += "<div class='kq-muted' style='margin:10px 0 2px'><b>5. 模型權重怎麼調</b></div>"
    h += ui.table(["", "候選", "期間", "狀態"], [[a, ui.esc(b), ui.esc(c), ui.esc(d)] for a, b, c, d in rv.V321_CAND], left=(0, 1, 2, 3))
    if wr:
        h += ui.table(["影子模型", "期間", "開發期超額差", "前瞻（11/25 起）"],
                      [[f"{r['key']} {ui.esc(r['name'])}", HZ.get(r["h"], r["h"]), pc(r.get("dev_d_excess")), ui.esc(r["status_zh"])] for r in wr], left=(0,))
    return h


def weather_now(cur: dict | None = None) -> dict:
    """v3.18 模型天氣：研究資料的狀態，VIX／費半／今天的加權有較新的就用較新的（只更新狀態，歷史統計不變）。"""
    from kosto import crash as C
    live = {}
    try:
        wsn = world_state_now()
        if wsn.get("src") == "live":
            if ui.ok(wsn.get("VIX")):
                live["vix"] = float(wsn["VIX"])
            if ui.ok(wsn.get("SOX")):
                live["sox"] = float(wsn["SOX"])
    except Exception:  # noqa: BLE001
        pass
    if cur is None:                                                     # 各頁一致：沒有傳入時自己算今天的加權狀態
        try:
            df, _, _ = insight_frame(BID)
            cur = crash_now(df) if not df.empty else {}
        except Exception:  # noqa: BLE001
            cur = {}
    if cur and cur.get("live") and ui.ok(cur.get("dd250")):
        live["dd250"] = float(cur["dd250"])
    return weather_cached(BID, tuple(sorted(live.items())))


@st.cache_data(show_spinner=False, max_entries=8)
def weather_cached(bid, live: tuple) -> dict:
    from kosto import crash as C
    return C.model_weather(B, dict(live))


def weather_html(cur: dict | None = None, compact: bool = False) -> str:
    """v3.18：現在處於哪些狀態、歷史上模型（中線）在這些狀態的年化超額；弱勢狀態標紅。"""
    from kosto import review as rv
    wx = weather_now(cur)
    rows_ = wx.get("rows") or []
    if not rows_:
        return ""
    weak = [r for r in rows_ if r.get("weak")]
    if compact:
        if not weak:
            return ""
        return ("<div class='kq-muted' style='margin:-2px 0 8px'>模型天氣：目前 " + str(len(weak)) + " 個面向處於模型弱勢狀態（"
                + "、".join(f"{ui.esc(r['state'])} 中線歷史年化 {r['mid']:+.0f}%" for r in weak)
                + "）——這種時候名單平均落後 0050，動能因子幾乎失效；看「盤勢儀表板 → 模型體檢」。</div>")
    h = ui.section("模型天氣（v3.18）", f"狀態 {ui.esc(wx.get('date', ''))}（VIX、費半、加權有較新的就用較新的）；歷史＝2021～2026 回測，模型 − 0050 年化超額")
    col = lambda v: "var(--ok)" if v >= 10 else "var(--warn)" if v >= 0 else "var(--bad)"      # noqa: E731
    h += ui.table(["面向", "現在", "中線（歷史）", "短線", "長線", "天數"],
                  [[("● " if r["weak"] else "○ ") + ui.esc(r["dim"]), ui.esc(r["state"]),
                    f"<b style='color:{col(r['mid'])}'>{r['mid']:+.1f}%</b>" if r.get("mid") is not None else "–",
                    f"{r['short']:+.1f}%" if r.get("short") is not None else "–", f"{r['long']:+.1f}%" if r.get("long") is not None else "–",
                    f"{r['days']}" if r.get("days") else "–"] for r in rows_], left=(0, 1))
    ic = {x[0]: x[1:] for x in rv.V318_IC}
    now_ic = [ic[k] for k in ("VIX ≥ 30", "急跌", "0050 在 200 日線之下", "費半在 50 日線之下") if any(r["state"] == k or r["state"].startswith(k) for r in weak) and k in ic]
    tip = ""
    if now_ic:
        avg = np.mean(np.array(now_ic, float), axis=0)
        order = sorted(zip(rv.V318_IC_COLS, avg), key=lambda x: -x[1])
        tip = ("這些狀態下各類因子的平均 IC：" + "、".join(f"{a} {b:+.1f}" for a, b in order)
               + "（正＝有效）。動能在弱勢狀態幾乎失效，營收成長、短期反轉、低波動較有效。")
    h += (f"<div class='kq-muted'>{'目前 ' + str(len(weak)) + ' 個面向處於模型弱勢狀態。' if weak else '目前沒有處於模型弱勢狀態。'}"
          f"{ui.esc(tip)}依美股狀態把個股部位減半，v1.7 檢驗過：回撤少 6pp、報酬少 2.3pp（沒有過門檻）→ 是否偏向 0050 由你依可承受的回撤決定。"
          + (" 費半跌破 50 日線且 VIX≥25：觀察名單 W7（動能減半）正前瞻追蹤。" if wx.get("us_off") else "") + "</div>")
    return h


def v318_html() -> str:
    """v3.18 全天候檢視：各狀態超額、因子 IC、候選 A1～A5、名單曝險。"""
    from kosto import review as rv
    h = f"<div class='kq-panel' style='margin-bottom:8px'>{ui.esc(rv.V318_NOTE)}</div>"
    h += "<div class='kq-muted' style='margin:6px 0 2px'><b>1. 各狀態下的年化超額</b>（模型 − 0050；2021～2026；中線三母池 × 五種換股日）" + ui.evidence("tested") + "</div>"
    h += ui.table(["面向", "狀態", "中線", "t", "短線", "長線", "天數"],
                  [[ui.esc(d), ("● " if wk else "") + ui.esc(s_), f"<b>{m:+.1f}%</b>", f"{t:.1f}", f"{sh:+.1f}%", f"{lg:+.1f}%", f"{n}"]
                   for d, s_, m, n, t, sh, lg, wk in rv.V318_REGIME], left=(0, 1))
    h += "<div class='kq-muted' style='margin:10px 0 2px'><b>2. 因子族群在各狀態的 IC</b>（方向調整後 × 100；正＝有效）</div>"
    h += ui.table(["狀態"] + rv.V318_IC_COLS, [[ui.esc(x[0])] + [f"{v:+.1f}" for v in x[1:]] for x in rv.V318_IC], left=(0,))
    h += "<div class='kq-muted' style='margin:10px 0 2px'><b>3. 會自己調整的候選</b>（預先宣告；五種換股日 × 五個母池；門檻＋全天候＋BH-FDR）</div>"
    h += ui.table(["", "候選", "開發期超額 短／中／長", "回撤（正＝較淺）", "整段", "最近 12 個月", "換股日・母池", "q", "判定"],
                  [[f"<b>{a}</b>", ui.esc(b), "／".join(f"{x:+.1f}" for x in c), "／".join(f"{x:+.1f}" for x in e),
                    "／".join(f"{x:+.1f}" for x in f), "／".join(f"{x:+.1f}" for x in g), ui.esc(ph), f"{q:.2f}", ui.esc(v)]
                   for a, b, c, ir, e, f, g, ph, wk, t, q, v in rv.V318_CAND], left=(0, 1, 8))
    h += ("<div class='kq-muted'>A3 每年（中線，pp）：" + "、".join(f"{y} {d:+.1f}（觸發 {n} 週）" for y, d, n in rv.V318_A3_YEARS)
          + "。2022 年長空頭有幫助，2026 年 4 月 V 形反彈反而少賺 → 先用新資料前瞻驗證。</div>")
    h += "<div class='kq-muted' style='margin:10px 0 2px'><b>4. 名單曝險</b>（中線，名單平均）</div>"
    h += ui.table(["項目", "歷史中位數", "2026-10-22", "在歷史中的百分位"], [[ui.esc(a), f"{b:.2f}", f"{c:.2f}", f"{d}%"] for a, b, c, d in rv.V318_EXPO], left=(0,))
    h += ("<div class='kq-muted'>已經試過、不再重測：" + "；".join(f"{ui.esc(a)}（{b}：{ui.esc(c)}）" for a, b, c in rv.V318_TRIED) + "。</div>")
    return h


# ================================================================== v3.23 贏 0050 研究、費氏回撤、知名理論、短中長線重疊
def _pp(a, b) -> str:
    return f"{(a - b) * 100:+.1f}" if ui.ok(a) and ui.ok(b) else "–"


def _beat_verdict(x) -> str:
    return "✓ 通過" if x.get("pass") else ("觀察" if x.get("observe") else "✕")


def beat_rows(items, with_gate=True) -> list:
    rows = []
    for x in items:
        f, d, c, fw = x.get("full") or {}, x.get("dev") or {}, x.get("recent") or {}, x.get("fwd") or {}
        yrs = x.get("years") or []
        g = x.get("gates") or {}
        ph = g.get("g6_n")
        row = [f"<b>{ui.esc(x['key'])}</b>", ui.esc(x["name"]),
               f"{ui.pct(f.get('cagr'), 1)}（{_pp(f.get('cagr'), f.get('b_cagr'))}）",
               f"{ui.pct(f.get('mdd'), 1, sign=False)}（{_pp(f.get('mdd'), f.get('b_mdd'))}）",
               f"{_pp(d.get('cagr'), d.get('b_cagr'))}／{_pp(d.get('mdd'), d.get('b_mdd'))}",
               f"{_pp(c.get('cagr'), c.get('b_cagr'))}／{_pp(c.get('mdd'), c.get('b_mdd'))}",
               f"{sum(a > b for _, a, b in yrs)}／{len(yrs)}" if yrs else "–",
               f"{x['p_boot']:.0%}" if ui.ok(x.get("p_boot")) else "–"]
        if with_gate:
            row += [f"{x['q']:.2f}" if ui.ok(x.get("q")) else "–", f"{ph[0]}／{ph[1]}" if ph else "–",
                    _pp(fw.get("cagr"), fw.get("b_cagr")) if fw else "–", _beat_verdict(x)]
        else:
            row += ["✓" if g.get("g1") and g.get("g2") else "✕"]
        rows.append(row)
    return rows


def fib_text(fb: dict) -> str:
    """費氏回撤研究的一句話結論（每日研究的數字）。"""
    if not fb:
        return ""
    stx = fb.get("stocks") or {}
    tb = {round(r["level"], 3): r for r in stx.get("table") or [] if r.get("n")}
    cl = stx.get("cluster") or {}
    out = []
    if 0.618 in tb and 0.382 in tb:
        a, b = tb[0.382], tb[0.618]
        out.append(f"個股反彈碰到 0.382 後先回前高 {a['up']:.0%}、先破底 {a['down']:.0%}；碰到 0.618 後先回前高 {b['up']:.0%}"
                   f"（完全隨機的走勢也有約 38%／62%）")
        if 0.55 in tb and 0.70 in tb:
            out.append(f"0.55 → 0.618 → 0.70：{tb[0.55]['up']:.0%} → {b['up']:.0%} → {tb[0.70]['up']:.0%}（平滑上升＝反彈越多越強，不是 0.618 才有的門檻）")
    if cl.get("n"):
        out.append(f"反彈停住的位置：費氏位置附近 {cl['fib']} 次、左右對照平均 {cl['expected']:.0f} 次（{cl['ratio']:.2f} 倍，z {cl['z']:+.1f}）"
                   + ("→ 費氏位置比較常當壓力" if ui.ok(cl.get("z")) and cl["z"] > 2 else "→ 費氏位置沒有比旁邊更常當壓力"))
    fc = fb.get("factor") or {}
    if ui.ok(fc.get("ic")):
        out.append(f"當選股因子：中線 IC {fc['ic']:+.3f}（t {fc['t']:+.1f}）、扣掉一年新高與相對強度後 {fc['pic']:+.3f}（t {fc['pt']:+.1f}）；"
                   f"和一年新高相關 {fc['corr_high252']:.2f}")
    return "；".join(out) + "。" if out else ""


def beat0050_html() -> str:
    """v3.23 模型驗證：報酬與回撤都勝過 0050 的候選、為何難贏 0050、短中長線重疊、費氏回撤、知名理論。"""
    bo = (RES or {}).get("beat0050")
    if not bo:
        return ("<div class='kq-muted'>規則已先寫好（docs/v3.23_protocol.md），下一次每日研究用最新資料算出後出現：</div>"
                + ui.bullets(["B1a／B1b 權值股母池（前 50／100 大選 8 檔）、B2 0050 增強（市值權重 × 模型分數傾斜）、B3 台積電錨定＋模型、"
                              "B4 200 日線趨勢切換、B5 核心衛星＋趨勢、B6 0050 增強＋趨勢、B7 0050 正 2＋200 日線",
                              "門檻：整段年化 ≥ 0050＋3pp、最大回撤淺 ≥1pp、開發期與最近 12 個月不崩、逐年 2／3 贏、自助法 ≥90%、五種換股日 4／5、BH-FDR q ≤ 0.10",
                              "費氏回撤（反彈停在哪裡、0.382／0.5／0.618 規則、當因子）與 7 個知名理論"]))
    h = ""
    cs = bo.get("cands") or []
    ok = [x for x in cs if x.get("pass")]
    ob = [x for x in cs if x.get("observe")]
    best = max(cs, key=lambda x: ((x.get("full") or {}).get("cagr") or -9) - ((x.get("full") or {}).get("b_cagr") or 0), default=None)
    if cs:
        msg = (f"<b>{len(ok)} 個候選全部門檻通過</b>：" + "、".join(f"{x['key']} {ui.esc(x['name'])}" for x in ok) if ok else
               "<b>沒有候選通過全部門檻</b>" + (f"；只差多重檢定或換股日的觀察：{'、'.join(x['key'] for x in ob)}" if ob else ""))
        h += (f"<div class='kq-panel' style='margin-bottom:8px'>資料 {ui.esc(bo.get('start', ''))}～{ui.esc(bo.get('asof', ''))}（最近 12 個月從 "
              f"{ui.esc(bo.get('holdout', ''))}；前瞻從 {ui.esc(bo.get('fwd_start', ''))}）。{msg}。主模型不變。</div>")
        hd = ["", "組合", "整段年化（−0050）", "最大回撤（−0050）", "開發期 年化／回撤 差", "最近 12 個月 差", "逐年贏", "超額>0 機率", "q", "換股日", "前瞻", "判定"]
        h += "<div class='kq-muted' style='margin:6px 0 2px'><b>1. 候選</b>（差＝候選 − 0050，個百分點；回撤差為正＝比 0050 淺）</div>"
        h += ui.table(hd, beat_rows(cs), left=(0, 1, 11))
        if bo.get("refs"):
            h += "<div class='kq-muted' style='margin:6px 0 2px'><b>對照</b></div>"
            h += ui.table(hd[:8], [r[:8] for r in beat_rows(bo["refs"], with_gate=False)], left=(0, 1))
        cur = bo.get("current") or {}
        tr = cur.get("trend") or {}
        if tr:
            h += (f"<div class='kq-muted' style='margin:4px 0'>現在：0050 {'在' if tr.get('up') else '<b>跌破</b>'} 200 日線"
                  f"（距離 {ui.pct(tr.get('gap'), 1)}）→ 趨勢類候選（B4～B7）目前為「{'之上' if tr.get('up') else '之下'}」配置。"
                  + (f"台積電在前 50 大的市值權重 {ui.pct((cur.get('B3') or {}).get('tsmc_w'), 0, sign=False)}。" if cur.get("B3") else "") + "</div>")
        if ok and cur.get("B2") and any(x["key"] in ("B2", "B6") for x in ok):
            w = (cur["B2"] or {}).get("w") or []
            h += ("<div class='kq-muted' style='margin:4px 0 2px'><b>B2 目前權重</b>（前 12 檔；括號＝市值權重）</div>"
                  + ui.table(["股票", "權重", "市值權重"], [[f"{ui.esc(t)} {ui.esc(NAMES[TIDX[t]]) if t in TIDX else ''}", f"{a * 100:.1f}%",
                                                          f"{b * 100:.1f}%"] for t, a, b in w[:12]], left=(0,)))
    elif best is None and bo.get("errors"):
        h += f"<div class='kq-muted'>候選計算失敗：{ui.esc('；'.join(bo['errors']))}</div>"
    cc = bo.get("concentration") or {}
    if cc.get("years"):
        h += "<div class='kq-muted' style='margin:10px 0 2px'><b>2. 為什麼難贏 0050</b>（逐年報酬 %）</div>"
        h += ui.table(["年", "0050", "台積電", "前 50 大市值加權", "前 50 大等權", "中線母池等權", "中線模型", "台積電權重", "0050 報酬中台積電貢獻"],
                      [[str(r["year"]), ui.pct(r["0050"], 1), ui.pct(r["tsmc"], 1), ui.pct(r["rep50"], 1), ui.pct(r["ew50"], 1),
                        ui.pct(r.get("pool_ew"), 1), ui.pct(r.get("model"), 1), ui.pct(r.get("tsmc_w"), 0, sign=False),
                        ui.pct(r.get("tsmc_share"), 0, sign=False)] for r in cc["years"]], left=(0,))
        h += (f"<div class='kq-muted'>前 50 大市值加權和 0050 的日報酬相關 {cc.get('rep_corr', float('nan')):.2f}（追蹤誤差 {ui.pct(cc.get('rep_te'), 1, sign=False)}）。"
              "等權的選股範圍先天落後市值加權（台積電一檔就占一半）；模型的超額是在這個落後之上靠選股贏回來的。</div>")
    et = bo.get("etf") or {}
    if et.get("rows"):
        h += (f"<div class='kq-muted' style='margin:10px 0 2px'><b>2b. 真實 ETF 和 0050 同期間比較</b>（不是回測；含息淨值，資料到 {ui.esc(et.get('asof', ''))}；"
              "Smart Beta／ESG／高股息等，依年化超額排序）</div>")
        h += ui.table(["ETF", "類型", "起算", "年化（−0050）", "最大回撤（−0050）", "逐年贏", "報酬與回撤都贏"],
                      [[f"{ui.esc(r['ticker'])} {ui.esc(r['name'])}", ui.esc(r["type"]), r["from"], f"{ui.pct(r['cagr'], 1)}（{_pp(r['cagr'], r['b_cagr'])}）",
                        f"{ui.pct(r['mdd'], 1, sign=False)}（{_pp(r['mdd'], r['b_mdd'])}）",
                        f"{sum(a > b for _, a, b in r['years'])}／{len(r['years'])}", "✓" if r["both"] else ""] for r in et["rows"][:20]], left=(0, 1))
        lv = et.get("lev") or {}
        if lv:
            h += (f"<div class='kq-muted'>真實 00631L（0050 正 2）{ui.esc(lv['from'])} 起：一直持有年化 {ui.pct(lv.get('hold_cagr'), 1)}、回撤 {ui.pct(lv.get('hold_mdd'), 1, sign=False)}；"
                  f"＋200 日線（之下放現金，換了 {lv.get('switches', 0)} 次）年化 {ui.pct(lv.get('cagr'), 1)}、回撤 {ui.pct(lv.get('mdd'), 1, sign=False)}；"
                  f"同期 0050 年化 {ui.pct(lv.get('b_cagr'), 1)}、回撤 {ui.pct(lv.get('b_mdd'), 1, sign=False)}。"
                  f"候選 B7 用 2×0050−年 2.5% 模擬（和真實 00631L 日報酬相關 {lv.get('sim_corr', float('nan')):.2f}，年化差 {_pp(lv.get('sim_gap'), 0)}）。</div>")
    ov = bo.get("overlap") or {}
    if ov.get("pairs"):
        hz = {"short": "短線", "mid": "中線", "long": "長線"}
        h += "<div class='kq-muted' style='margin:10px 0 2px'><b>3. 短中長線名單重疊</b></div>"
        h += ui.table(["兩份名單", "整段平均", "最近 12 個月", "今天"],
                      [[f"{hz[p['a']]}／{hz[p['b']]}", ui.pct(p["avg"], 0, sign=False), ui.pct(p["recent"], 0, sign=False), ui.pct(p["now"], 0, sign=False)]
                       for p in ov["pairs"]], left=(0,))
        mo = ov.get("momentum") or {}
        if mo:
            h += ("<div class='kq-muted'>模型權重裡的動能家族（相對強度、中期動能、一年新高、均線）："
                  + "、".join(f"{hz.get(k, k)} {ui.pct(v['momentum'], 0, sign=False)}" for k, v in mo.items())
                  + "。短線刻意用中線的慢訊號（v1.5：短線自己的快訊號扣成本後輸），所以和中線重疊最高；三份名單擇一操作即可。</div>")
    fb = bo.get("fib") or {}
    if fb:
        h += "<div class='kq-muted' style='margin:10px 0 2px'><b>4. 費氏回撤</b>（反彈第一次碰到各位置之後）</div>"
        for key, lab in (("stocks", "成交金額前 300 大個股（跌 ≥20% 的波段）"), ("bench", "0050（跌 ≥10% 的波段）")):
            t = (fb.get(key) or {}).get("table") or []
            if t:
                h += f"<div class='kq-muted'>{lab}</div>" + ui.table(
                    ["位置", "次數", "先回前高", "隨機漫步約", "先破底", "震盪（250 日內都沒有）", "之後 20 日", "之後 60 日"],
                    [[f"{r['level']:.3f}" + (" ★" if round(r["level"], 3) in (0.382, 0.5, 0.618) else ""), str(r.get("n", 0)),
                      ui.pct(r.get("up"), 0, sign=False), ui.pct(r.get("rw"), 0, sign=False), ui.pct(r.get("down"), 0, sign=False),
                      ui.pct(r.get("range"), 0, sign=False), ui.pct(r.get("f20"), 1), ui.pct(r.get("f60"), 1)] for r in t], left=())
        ft = fib_text(fb)
        if ft:
            h += f"<div class='kq-panel' style='margin:6px 0'>{ft}</div>"
    th = bo.get("theories") or []
    if th:
        h += "<div class='kq-muted' style='margin:10px 0 2px'><b>5. 知名理論</b>（同一套回測；選股類＝市值前 300 大選 8 檔，擇時類＝0050）</div>"
        h += ui.table(["", "理論", "整段年化（−0050）", "最大回撤（−0050）", "開發期 差", "最近 12 個月 差", "逐年贏", "超額>0 機率", "報酬與回撤都贏"],
                      beat_rows(th, with_gate=False), left=(0, 1))
    if bo.get("errors"):
        h += f"<div class='kq-muted'>部分計算略過：{ui.esc('；'.join(bo['errors']))}</div>"
    return h


# ================================================================== v3.24 外資賣現股、買主動式 ETF；籌碼擁擠
def buffett_html() -> str:
    """v3.26 巴菲特式選股（預先登錄的檢驗）：好公司合理價、只看好公司、恐懼時貪婪；對照 0050、90/10、中線模型；影子模型 W13。"""
    from kosto import review as rv
    bf = (RES or {}).get("buffett") or {}
    h = f"<div class='kq-panel' style='margin-bottom:8px'>{ui.esc(rv.V326_BUFFETT_NOTE)}</div>"
    if not bf.get("rows"):
        return h + ("<div class='kq-muted'>巴菲特式選股的檢驗結果由下一次每日研究產出（規則先寫好：docs/v3.26_protocol.md）。"
                    "門檻同贏 0050 研究：報酬多 3 個百分點、回撤少 1 個百分點、前後兩段不能明顯變差、2/3 年份贏、自助法、多重檢定。</div>")
    hd = ["", "組合", "整段年化（−0050）", "最大回撤（−0050）", "開發期 年化／回撤 差", "最近 12 個月 差", "逐年贏", "超額>0 機率", "q", "換股日", "前瞻", "判定"]
    rows = beat_rows(bf["rows"])
    for r, x in zip(rows, bf["rows"]):
        r[-1] = "✓ 通過（待換股日平移確認）" if x.get("pass") else "✕"
    h += f"<div class='kq-muted'>回測期間 {ui.esc(bf.get('start', ''))} 起、資料到 {ui.esc(bf.get('asof', ''))}；含手續費、稅、滑價，換股日收盤後決定、隔天執行。</div>"
    h += ui.table(hd, rows, left=(1,))
    if bf.get("refs"):
        h += ui.table(["", "對照", "整段年化（−0050）", "最大回撤（−0050）", "開發期", "最近 12 個月", "逐年贏", "超額>0 機率", "兩者都贏"],
                      beat_rows(bf["refs"], with_gate=False), left=(1,))
    cur = bf.get("current") or {}
    fe = cur.get("fear") or {}
    if fe:
        h += (f"<div class='kq-muted'>現在：0050 距一年高點 {ui.pct(fe.get('dd'), 1, sign=False)} → "
              + ("<b>恐懼區（BF3 全押）</b>" if fe.get("on") else "不是恐懼區（BF3 八成 0050＋兩成現金）") + "。</div>")
    if cur.get("BF1"):
        nm = lambda t: f"{t} {NAMES[TIDX[t]]}" if t in TIDX else t        # noqa: E731
        h += "<div class='kq-muted'>BF1 好公司合理價目前 20 檔：" + "、".join(ui.esc(nm(t)) for t in cur["BF1"]) + "</div>"
    for r in bf.get("watch") or []:
        h += (f"<div class='kq-muted'>影子模型 {ui.esc(r['key'])}（{ui.esc(r.get('name', ''))}，{HZ.get(r.get('h'), r.get('h'))}）："
              f"前瞻 {r.get('days', 0)} 天｜{ui.esc(r.get('status_zh', ''))}</div>")
    return h


def plateau_html() -> str:
    """v3.26 參數高原：現行參數附近（每個維度上下一格）是不是一樣好——一整片都好＝穩健；只有一個點好＝可能是運氣。"""
    from kosto.tournament import describe
    pl = ((RES or {}).get("plateau") or {}).get("h") or {}
    if not pl:
        return ("<div class='kq-muted'>參數高原檢查由下一次每日研究產出（用每天冠軍／挑戰者比較已經算好的五種換股日結果，不另外回測）。</div>")
    rows = []
    for h, x in pl.items():
        bt = "、".join(f"{b['label']} {b['from']:g}→{b['to']:g}（{b['d_excess'] * 100:+.1f}）" for b in x.get("better") or []) or "沒有"
        rows.append([HZ.get(h, h), ui.esc(describe(x["champion"])), ui.pct(x.get("dev_excess"), 1, color=True),
                     f"{x['rank']}／{x['of']}", f"{x['median'] * 100:+.1f}", f"{x['worst'] * 100:+.1f}",
                     f"{x['hold_rank']}／{x['of']}" if x.get("hold_rank") else "–", f"<b>{ui.esc(x['verdict'])}</b>", ui.esc(bt)])
    return (ui.table(["期間", "現行參數", "開發期超額（五種換股日平均）", "排名", "鄰居中位數差（pp）", "最差鄰居（pp）", "歷史留出期排名", "判讀",
                      "比現行好的鄰居（自動晉級觀察中）"], rows, left=(1, 8))
            + "<div class='kq-muted'>鄰居＝精簡因子數、價格領先假說比例、成長動能假說比例、續抱倍數、持股檔數各往上／往下一格。"
              "高原（穩健）：鄰居中位數差不到 3pp、最差不到 6pp；尖峰：中位數差 5pp 以上（現行參數可能只是剛好配到這段歷史）。"
              "有鄰居比較好時，不會馬上換：要連續領先 10 天、回撤不更深、再前瞻觀察通過才換（tournament.py）。</div>")


def crowd_html() -> str:
    """v3.24 每日研究：投信擁擠股（主動式 ETF／基金重倉）在大跌日、大漲日與之後的表現；W11、W12 影子模型。"""
    cr = (RES or {}).get("crowd") or {}
    if not cr or not (cr.get("down") or {}).get("summary"):
        return ("<div class='kq-muted'>擁擠研究（投信 60 日累計買超最高 10% 的股票在 0050 單日 ≤ −3% 的日子怎麼走）由下一次每日研究產出"
                "（docs/v3.24_protocol.md）。</div>")
    h = ""
    for key, lab in (("down", "0050 單日 ≤ −3%"), ("up", "0050 單日 ≥ +3%")):
        sm = (cr.get(key) or {}).get("summary") or []
        if sm:
            h += f"<div class='kq-muted' style='margin:6px 0 2px'><b>{lab} 的日子</b>：擁擠前 10% − 其他（成交金額前 300 大、等權）</div>"
            h += ui.table(["期間", "天數", "當天", "之後 5 日", "之後 20 日", "當天擁擠股較差的比例"],
                          [[ui.esc(r["period"]), str(r.get("n", 0)), ui.pct(r.get("d0"), 2, color=True), ui.pct(r.get("d5"), 2, color=True),
                            ui.pct(r.get("d20"), 2, color=True), ui.pct(r.get("d0_neg"), 0, sign=False)] for r in sm], left=(0,))
    bs = cr.get("base") or {}
    if bs.get("days"):
        h += (f"<div class='kq-muted'>對照：所有交易日平均差 {ui.pct(bs.get('mean'), 3, color=True)}／日（約年化 {ui.pct(bs.get('ann'), 1, color=True)}）。"
              "大跌日的差明顯比平常負、而且之後 5～20 日還繼續落後，才代表「擁擠股會被連續倒貨」。</div>")
    lt = cr.get("latest") or []
    if lt:
        h += ("<div class='kq-muted' style='margin:6px 0 2px'><b>目前擁擠前 15 名</b>（投信 60 日累計買超占股本；不是賣出建議，是「基金買回時最可能被賣」的名單）</div>"
              + ui.table(["股票", "族群", "百分位"], [[f"{ui.esc(r['ticker'])} {ui.esc(r['name'])}", ui.esc(r.get("group", "")), f"{r['pct']:.0%}"]
                                                 for r in lt], left=(0, 1)))
    wr = cr.get("watch") or []
    if wr:
        h += ("<div class='kq-muted' style='margin:6px 0 2px'><b>影子模型</b>（開發期差異只當參考；2026-11-27 起前瞻滿 120 日才判定）</div>"
              + ui.table(["", "期間", "開發期超額差", "開發期回撤差", "前瞻天數", "狀態"],
                         [[f"<b>{r['key']}</b> {ui.esc(r['name'])}", HZ.get(r["h"], r["h"]), ui.pct(r.get("dev_d_excess"), 1, color=True),
                           ui.pct(r.get("dev_d_mdd"), 1, color=True), str(r.get("days", 0)), ui.esc(r.get("status_zh", ""))] for r in wr], left=(0, 5)))
    if cr.get("errors"):
        h += f"<div class='kq-muted'>{ui.esc('；'.join(cr['errors']))}</div>"
    return h


def trust_footprint(n: int = 10):
    """最近一個交易日投信買超／賣超前 n 名（張）：主動式 ETF 申購（投信買）或買回（投信賣）的足跡。"""
    if "Q_TR" not in B.a or "q_days" not in B.meta:
        return None
    tr = pd.DataFrame(np.asarray(B.a["Q_TR"], float), index=pd.DatetimeIndex(B.meta["q_days"]), columns=list(B.tickers))
    last = tr.iloc[-1].dropna()
    if not len(last) or not last.abs().sum():
        return None
    cl = pd.DataFrame(np.asarray(B.a["Q_C"], float), index=tr.index, columns=tr.columns).iloc[-1] if "Q_C" in B.a else None
    val = last * (cl.reindex(last.index) if cl is not None else np.nan) * 1000 / 1e8
    top = last.sort_values(ascending=False)
    return tr.index[-1], top.head(n), top.tail(n)[::-1], val


def etf_flow_html() -> str:
    """盤勢儀表板：外資賣現股、買主動式 ETF——兩個方向的 ETF 套利、11/24～25 的數字、投信足跡、要盯的訊號、擁擠研究。"""
    from kosto import review as rv
    h = ui.section("外資賣現股、買主動式 ETF：怎麼看（v3.24）", "ETF 套利怎麼把買盤／賣壓帶到現貨；資料：公開新聞＋每日研究")
    h += f"<div class='kq-panel' style='margin-bottom:6px'>{ui.esc(rv.V324_NOTE)}</div>"
    h += ui.table(["兩個方向", "什麼時候發生", "套利者怎麼做", "對現股"],
                  [["溢價套利", "ETF 市價 > 淨值（大家搶買）", "用淨值申購新單位 → 在市場賣出 ETF（賺溢價）", "基金拿到現金要<b>買</b>持股 → 支撐"],
                   ["折價套利", "ETF 市價 < 淨值（大家搶賣）", "買進便宜的 ETF → 同時放空期貨／現股避險 → 申請買回", "基金要<b>賣</b>持股付現金 → 賣壓"]],
                  left=(0, 1, 2, 3))
    h += ("<div class='kq-muted'>例子：00981A 淨值 21.54、市價 22.04（溢價 2.3%）。券商申購 500 張（約 1,077 萬元），同一天在市場賣出 500 張（約 1,102 萬元），"
          "扣申購費 0.1%、交易稅 0.1% 約賺 2%；基金多了 1,077 萬元現金，隔天要買進台積電、聯發科、奇鋐……等持股。</div>")
    h += "<div class='kq-muted' style='margin:8px 0 2px'><b>11/24～25 的數字</b></div>" + ui.table(
        ["項目", "數字", "出處"], [[ui.esc(a), ui.esc(b), ui.esc(c)] for a, b, c in rv.V324_FACTS], left=(0, 1, 2))
    fp = trust_footprint()
    if fp:
        d, buy, sell, val = fp
        f = lambda s: "、".join(f"{ui.esc(NAMES[TIDX[t]]) if t in TIDX else t} {v:+,.0f} 張" for t, v in s.items() if abs(v) > 0)   # noqa: E731
        h += (f"<div class='kq-muted' style='margin:6px 0'><b>投信足跡（{d:%m/%d}）</b>：買超前 10＝{f(buy)}；賣超前 10＝{f(sell)}。"
              "投信由「買超重倉股」轉成「賣超重倉股」，通常代表主動式 ETF／基金開始被買回。</div>")
    h += ui.bullets(["主動式 ETF 收盤<b>折價</b>、而且受益權單位數<b>減少</b>（買回）→ 基金要賣股票（看投信投顧公會或發行商網站的每日申贖）",
                     "投信對 AI 重倉股（奇鋐、健策、旺矽、台光電、金像電、貿聯、信驊、智邦、創意、欣興、南電）由買轉賣",
                     "外資台指期淨空單（105,709 口）是增加還是回補；外資連續賣超何時停止",
                     "融資維持率與斷頭（11/24 起門檻 120%）；融資餘額有沒有明顯下降（籌碼清洗）",
                     "外資在主動式 ETF 是溢價時買（看好或代客買）還是折價時買（套利、之後可能買回）"])
    h += crowd_html()
    return h


def fib_panel_html() -> str:
    """盤勢儀表板：加權指數目前的費氏回撤位置（只顯示），附每日研究對費氏回撤的檢驗結論。"""
    if "Q_TAIEX" not in B.a or "q_days" not in B.meta:
        return ""
    tx = pd.Series(B.a["Q_TAIEX"], index=pd.DatetimeIndex(B.meta["q_days"])).dropna()
    if len(tx) < 60:
        return ""
    hd = tx.idxmax()
    H = float(tx.max())
    after = tx[tx.index >= hd]
    L, ld = float(after.min()), after.idxmin()
    now = taiex_now() or {}
    cur = float(now.get("px") or tx.iloc[-1])
    head = ui.section("費氏回撤：加權指數現在在哪裡", "只是位置參考；有沒有用看下方的歷史檢驗（v3.23）")
    if (H - L) / H < 0.10:
        return head + f"<div class='kq-muted'>近兩年高點 {H:,.0f}（{hd:%Y-%m-%d}）之後沒有跌超過 10% 的波段。</div>"
    x = (cur - L) / (H - L)
    rows = [[f"{r:.3f}", f"{L + r * (H - L):,.0f}", "✓ 已站上" if cur >= L + r * (H - L) else "未到"] for r in (0.236, 0.382, 0.5, 0.618, 0.786)]
    h = head + (f"<div class='kq-muted'>高點 {H:,.0f}（{hd:%m/%d}）→ 低點 {L:,.0f}（{ld:%m/%d}，{L / H - 1:+.1%}）→ 現在 {cur:,.0f}："
                f"<b>反彈到跌幅的 {x:.0%}</b></div>") + ui.table(["回撤位置", "加權指數", "現在"], rows, left=())
    ft = fib_text(((RES or {}).get("beat0050") or {}).get("fib") or {})
    h += ("<div class='kq-muted' style='margin-top:4px'>" + (f"歷史檢驗（台股，每日研究）：{ft}" if ft else
          "歷史檢驗由下一次每日研究產出（v3.23）。國外研究（外匯、美股）多半發現費氏位置沒有比隨機位置更準。")
          + "注意：完全沒有規律的走勢，從反彈 x 成的位置先回到前高的機率本來就約 x 成，所以「到 0.618 才有機會」本身不代表費氏有效。</div>")
    return h


def v320_html() -> str:
    """v3.20 挑戰架構：機器學習排序／集成／濾網、美股 GBM、五種換股日共識。"""
    from kosto import review as rv
    hz = {"short": "短線", "mid": "中線", "long": "長線"}
    h = f"<div class='kq-panel' style='margin-bottom:8px'>{ui.esc(rv.V320_NOTE)}</div>"
    h += "<div class='kq-muted' style='margin:6px 0 2px'><b>1. 台股：換掉線性架構的候選</b>（候選 − 現行，年化超額 pp；五種換股日 × 五個母池）</div>"
    h += ui.table(["", "架構", "開發期 短／中／長", "中線最近 12 個月", "中線 IR 差", "中線換股日為正", "q", "判定"],
                  [[f"<b>{a}</b>", ui.esc(b), "／".join(f"{x:+.1f}" for x in c), f"{d:+.1f}", f"{e:+.2f}", ui.esc(f),
                    "–" if q is None else f"{q:.2f}", ui.esc(v)] for a, b, c, d, e, f, t, q, v in rv.V320_TW], left=(0, 1, 7))
    m3 = rv.V320_M3
    h += (f"<div class='kq-muted'>拿掉市場狀態（M3）：開發期 {m3['M3'][0]:+.1f}%、最近一年 {m3['M3'][1]:+.1f}%（有狀態 {m3['M1'][0]:+.1f}%／{m3['M1'][1]:+.1f}%；"
          f"線性 {m3['base'][0]:+.1f}%／{m3['base'][1]:+.1f}%）→ 市場狀態讓 GBM 更差。GBM 最重視：" + "、".join(f"{a} {b:.1f}%" for a, b in rv.V320_IMP) + "。</div>")
    h += "<div class='kq-muted' style='margin:10px 0 2px'><b>2. 美股：GBM 排序（第五輪）</b>（對 SPY 年化超額 %）</div>"
    h += ui.table(["母池", "期間", "開發期 2005–21", "IR", "驗證期 2022–24", "2025 後"],
                  [[a, b, f"{c:+.1f}", f"{d:.2f}", f"{e:+.1f}", f"{f:+.1f}"] for a, b, c, d, e, f in rv.V320_US], left=(0, 1))
    h += "<div class='kq-muted' style='margin:10px 0 2px'><b>3. 五種換股日共識組合</b>（每種換股日各 1／5 資金；2021～2026）" + ui.evidence("tested") + "</div>"
    h += ui.table(["期間", "母池", "年化超額：單一換股日平均（最差）", "共識", "最大回撤：單一平均（最差）", "共識", "2026 年：單一換股日範圍", "共識"],
                  [[hz[a], b, f"{c:+.1f}%（{d:+.1f}%）", f"<b>{e:+.1f}%</b>", f"{f:.1f}%（{g:.1f}%）", f"<b>{hh:.1f}%</b>",
                    f"{rg[0]:+.1f}%～{rg[1]:+.1f}%", f"<b>{y:+.1f}%</b>"] for a, b, c, d, e, f, g, hh, rg, y in rv.V320_BLEND], left=(0, 1))
    return h


def consensus_html(h: str) -> str:
    """v3.20 今日選股：五種換股日共識組合（每種換股日各 1／5 資金）。"""
    cs = ((RES or {}).get("consensus") or {}).get(h)
    head = ui.section("五種換股日共識組合（v3.20）", "把「今天」換成「五種換股日各 1／5」：歷史上報酬期望值相同，但不再取決於哪一天開始買")
    if not cs or not cs.get("rows"):
        return head + "<div class='kq-muted'>下一次每日研究（含換股日敏感度）完成後出現。</div>"
    now = {p["ticker"] for p in (latest(h) or {}).get("picks", [])}
    rows = [[f"{'★ ' if r['ticker'] in now else ''}{ui.esc(r['ticker'])} {ui.esc(NAMES[TIDX[r['ticker']]]) if r['ticker'] in TIDX else ''}",
             f"{r['weight'] * 100:.1f}%", f"{r['phases']}／{cs['n_phases']}"] for r in cs["rows"][:16]]
    n5 = sum(1 for r in cs["rows"] if r["phases"] >= cs["n_phases"])
    return (head + ui.table(["股票（★＝今天的名單）", "共識權重", "幾種換股日持有"], rows, left=(0,))
            + f"<div class='kq-muted'>共 {len(cs['rows'])} 檔；{n5} 檔五種換股日都持有。2021～2026 回測：中線共識組合年化超額與單一換股日平均相同，"
              "但單一換股日 2026 年從 −2% 到 +38% 都有可能，共識是 +12.5%（模型驗證頁 v3.20）。想照做：資金分 5 份，每週固定 5 天各換 1 份（零股即可）。</div>")


def v319_html() -> str:
    """v3.19 全方位驗證：隨機名單對照、自助法、DSR、壓力、逐年；台美連動；美股第四輪。"""
    from kosto import review as rv
    hz = {"short": "短線", "mid": "中線", "long": "長線"}
    h = f"<div class='kq-panel' style='margin-bottom:8px'>{ui.esc(rv.V319_NOTE)}</div>"
    h += "<div class='kq-muted' style='margin:6px 0 2px'><b>1. 隨機名單對照</b>（同母池、同換股日與規則，只把名次換成隨機；2021～2026 年化超額）" + ui.evidence("tested") + "</div>"
    h += ui.table(["期間", "母池", "模型", "隨機中位數", "隨機第 95 百分位", "隨機最好", "模型百分位"],
                  [[hz[a], b, f"<b>{c:+.1f}%</b>", f"{d:+.1f}%", f"{e:+.1f}%", f"{f:+.1f}%", f"{g}%"] for a, b, c, d, e, f, g in rv.V319_RANDOM], left=(0, 1))
    h += "<div class='kq-muted' style='margin:10px 0 2px'><b>2. 統計可信度</b>（區塊自助法 5,000 次；DSR＝扣掉「試過很多次」的運氣，≥ 0.95 才算嚴格顯著）</div>"
    h += ui.table(["期間", "年化超額", "90% 區間", "超額 > 0 的機率", "IR", "DSR"],
                  [[hz[a], f"{b:+.1f}%", f"{c:+.1f}%～{d:+.1f}%", f"{e:.1f}%", f"{f:.2f}", f"{g:.2f}"] for a, b, c, d, e, f, g in rv.V319_BOOT], left=(0,))
    h += "<div class='kq-muted' style='margin:10px 0 2px'><b>3. 成本與成交時點壓力</b>（年化超額：開發期／最近 12 個月／整段）</div>"
    h += ui.table(["期間", "現行", "成本加倍", "改在隔日收盤成交"],
                  [[hz[a], "／".join(f"{x:+.1f}" for x in b), "／".join(f"{x:+.1f}" for x in c), "／".join(f"{x:+.1f}" for x in d)] for a, b, c, d in rv.V319_STRESS], left=(0,))
    h += "<div class='kq-muted' style='margin:10px 0 2px'><b>4. 逐年</b>（五種換股日 × 母池平均；2021 年從 1 月中開始）</div>"
    yrs = sorted({y for _, y, *_ in rv.V319_YEARS})
    rows = []
    for k in ("short", "mid", "long"):
        cells = []
        for y in yrs:
            r = next((x for x in rv.V319_YEARS if x[0] == k and x[1] == y), None)
            cells.append("–" if r is None else f"{ui.pct(r[4] / 100, 1, color=True)}<br><small class='kq-muted'>{r[7]}% 為正</small>")
        rows.append([hz[k], *cells])
    h += ui.table(["超額"] + [str(y) for y in yrs], rows, left=(0,))
    lk = rv.V319_LINK
    h += "<div class='kq-muted' style='margin:10px 0 2px'><b>5. 台美連動預測</b>（2019～2023 估計、2024 後檢驗）</div>"
    h += ui.table(["項目", "檢驗期結果", "判定"], [
        ["大盤開盤（費半、那指、台積電 ADR）", f"相關 {lk['market_corr']:.2f}", "已回測（v3.16）"],
        [f"族群開盤（{lk['groups']} 個族群）", f"族群模型相關中位數 {lk['corr_ridge_med']:.2f}；只用大盤×β {lk['corr_idx_med']:.2f}",
         f"{lk['groups_pass']} 個族群通過（電子族群用大盤×β 就夠）"],
        ["個股相對開盤（前 300 大）", f"排名相關 {lk['l2']['test'][0]:.2f}（t {lk['l2']['test'][1]:.0f}），最強 10% − 最弱 10% {lk['l2']['test'][2]:.2f}pp", "✓ 通過"],
        ["費半多日 → 0050 之後 5／20 日", "相關 −0.03～0.15，兩段方向不一致", "✕ 沒有可靠的多日領先"]], left=(0, 1, 2))
    h += ui.table(["期間", "條件", "族群日數", "平均跳空", "開盤→收盤（減大盤）", "為正", "之後 5 日（減大盤）"],
                  [[a, b, f"{c:,}", f"{d:+.2f}%", f"{e:+.2f}%", f"{f}%", f"{g:+.2f}%"] for a, b, c, d, e, f, g in rv.V319_L3], left=(0, 1))
    h += ("<div class='kq-muted'>通過的族群：" + "、".join(f"{a}（相關 {b:.2f}、方向命中 {c}%）" for a, b, c in lk["pass_list"]) + "。</div>")
    h += "<div class='kq-muted' style='margin:10px 0 2px'><b>6. 美股第四輪</b>（中線、對 SPY 年化超額 %；門檻：開發期與驗證期都 +3pp、IR 0.4）</div>"
    q = rv.V319_QQQ
    h += ui.table(["", "候選", "母池", "開發期 2004–21", "IR", "驗證期 2022–24", "2025 後", "判定"],
                  [[a, ui.esc(b), c, f"{d:+.1f}", f"{e:.2f}", f"{f:+.1f}", f"{g:+.1f}", v] for a, b, c, d, e, f, g, v in rv.V319_US]
                  + [["", "參考：一直抱 QQQ", "", f"{q[0]:+.1f}", "0.52", f"{q[1]:+.1f}", f"{q[2]:+.1f}", "（被動 ETF）"]], left=(0, 1, 2))
    return h


def crash_now_html(cur: dict | None = None) -> str:
    from kosto import crash as C
    from kosto import review as rv
    stt = crash_state(BID)
    if not stt or stt.get("error"):
        return ""
    stt = dict(stt)
    live_note, live_vix = "", None
    if cur and cur.get("live") and ui.ok(cur.get("dd250")):          # 研究資料落後時，市況用今天的加權（較新）判斷
        stt["dd250"] = min(float(stt.get("dd250") or 0), float(cur["dd250"]))
        live_note = f"｜今天加權距一年高點 {ui.pct(cur['dd250'], 1)}（即時）"
    try:
        wsn = world_state_now()
        if wsn.get("src") == "live" and ui.ok(wsn.get("VIX")):
            live_vix = float(wsn["VIX"])
    except Exception:  # noqa: BLE001
        pass
    code, zh = C.regime(stt)
    col = {"crash": "#9c1854", "correction": "#8a5a00", "normal": "#2552aa"}[code]
    h = ui.section("現在在哪裡（v3.17）", f"研究資料 {ui.esc(stt.get('date', ''))}{ui.esc(live_note)}；歷史比較用 2017～2026 的 6 次崩跌")
    items = [(f"<span style='color:{col}'>●</span> 市況", f"<b style='color:{col}'>{zh}</b>",
              f"距一年高點 {ui.pct(stt.get('dd250'), 1)}" + ("（含今天）" if live_note else "") + f"｜0050 近 20 日 {ui.pct(stt.get('r20'), 1)}"),
             ("融資去槓桿", ui.pct(stt.get("margin_chg120"), 0), "較 120 日高點；歷史大崩跌見底時約 −48～−52%"),
             ("跌停家數（近 5 日）", "、".join(str(x) for x in stt.get("limit_down5") or []) or "–", "≥200 降到 ≤30 是止跌參考"),
             ("外資", f"連 {abs(stt.get('foreign_streak') or 0)} 日{'買' if (stt.get('foreign_streak') or 0) > 0 else '賣'}超",
              f"近 5 日 {stt.get('foreign5', 0):+,.0f} 億")]
    h += ui.cards(items, raw=True)
    rows = [[("✓" if r["ok"] else "–") + " " + ui.esc(r["name"]), ui.esc(r["now"]), f"{r['n']}", f"{r['days_vs_trough']:+d} 天",
             f"{r['r60']:+.1f}%", f"{r['further']:+.1f}%"] for r in C.reversal_checklist(stt, live_vix)]
    h += ("<div class='kq-muted' style='margin:8px 0 2px'><b>反轉觀察清單</b>（急跌開始後第一次出現；歷史只有 4～6 次，只能參考）</div>"
          + ui.table(["訊號", "現在", "歷史次數", "相對低點", "之後 60 日 0050", "之後再跌"], rows, left=(0, 1)))
    now = rv.V317_NOW
    h += (f"<div class='kq-muted' style='margin-top:6px'>新聞（{now['close'][0]}）：加權指數由 {now['high'][0]} 高點 {now['high'][1]:,} 跌到 {now['close'][1]:,}"
          f"（{now['dd']:+.1f}%），單週 {now['week']:+.1f}%；上市融資餘額 10/6 以來 {now['margin_chg']:+.1f}%、維持率 {now['maint']:.0f}%；"
          f"單日最多約 {now['limit_down']} 檔跌停；金管會已兩波限空。" + "｜".join(f"<a href='{u}' target='_blank' rel='noopener'>{ui.esc(n)}</a>" for n, u in now["src"]) + "</div>")
    return h


def crash_history_html() -> str:
    from kosto import review as rv
    pc = lambda v: "–" if v is None else f"{v:+.1f}%"            # noqa: E731
    h = f"<div class='kq-panel' style='margin-bottom:8px'>{ui.esc(rv.V317_NOTE)}</div>"
    h += "<div class='kq-muted' style='margin:6px 0 2px'><b>1. 歷次崩跌（0050 含息跌 15% 以上）</b>" + ui.evidence("tested") + "</div>"
    h += ui.table(["高點", "低點", "0050 跌幅", "下跌天數", "回到前高", "融資至低點", "單日跌停最多", "VIX 最高", "中線模型同期", "低點後 60 日 模型／0050", "0050 120 日"],
                  [[a, b, f"{c:+.1f}%", f"{d}", f"{e} 天", f"{f:+.0f}%", f"{g:,}", f"{i:.0f}", pc(j), f"{pc(k)}／{pc(l)}", pc(m)]
                   for a, b, c, d, e, f, g, i, j, k, l, m in rv.V317_EPISODES], left=(0, 1))
    mm = rv.V317_MODEL
    h += (f"<div class='kq-muted'>模型（中線）在崩跌中平均 {mm['avg_crash'][0]:.0f}%、0050 {mm['avg_crash'][1]:.0f}%；低點後 60 日 {mm['avg_reb60'][0]:+.0f}% vs {mm['avg_reb60'][1]:+.0f}%、"
          f"120 日 {mm['avg_reb120'][0]:+.0f}% vs {mm['avg_reb120'][1]:+.0f}%。2020 年為往回套用的權重（非嚴格樣本外）。</div>")
    h += "<div class='kq-muted' style='margin:10px 0 2px'><b>2. 哪些股票跌最多、最常連續跌停</b>（成交金額前 800 名；融資使用率＋60 日波動的百分位）" + ui.evidence("tested") + "</div>"
    h += ui.table(["急跌風險", "崩跌期間平均", "低點後 60 日反彈", "2 次以上收盤跌停"],
                  [[f"<b>{ui.esc(a)}</b>", f"{b:+.1f}%", f"{c:+.1f}%", f"{d:.0f}%"] for a, b, c, d in rv.V317_TIERS], left=(0,))
    tw = rv.V317_TWO
    h += (f"<div class='kq-muted'>急跌中「連續第 2 根收盤跌停」之後（{tw['n']:,} 次）：隔天再跌停 {tw['next_ld']:.0f}%；5 日後相對 0050 {tw['r5']:+.1f}%、"
          f"20 日 {tw['r20']:+.1f}%（絕對 {tw['a20']:+.0f}%）、60 日 {tw['r60']:+.1f}%，其中 {100 - tw['p_r60_pos']:.0f}% 落後 0050。"
          "→ 跌停價殺出最吃虧；打開跌停後的反彈是減碼或換成 0050 的時機。樣本以 2025 年 4 月為主。</div>")
    h += "<div class='kq-muted' style='margin:10px 0 2px'><b>3. 低點想進場：0050 分批方案</b>（6 次崩跌平均）</div>"
    h += ui.table(["方案", "平均投入", "成本比最低點高", "一年後報酬", "第一筆後再跌"],
                  [[ui.esc(a), f"{b}%", f"{c:+.1f}%", f"{d:+.1f}%", f"{e:+.1f}%"] for a, b, c, d, e in rv.V317_PLANS], left=(0,))
    h += "<div class='kq-muted'>沒有一個方案買在最低點；分批的好處是不會一天把子彈用完。跌 35% 才買的那一份，6 次中只有 2 次用得到。</div>"
    h += "<div class='kq-muted' style='margin:10px 0 2px'><b>4. 急跌時改選股規則的檢驗</b>（預先宣告；五種換股日）</div>"
    h += ui.table(["", "規則", "急跌期間每批報酬差", "急跌回撤差（正＝較淺）", "全期開發期 短／中／長", "判定"],
                  [[f"<b>{a}</b>", ui.esc(b), f"{c:+.2f}pp", f"{d:+.2f}pp", "／".join(f"{x:+.2f}" for x in e), ui.esc(f)] for a, b, c, d, e, f in rv.V317_RULES],
                  left=(0, 1, 5))
    h += ("<div class='kq-muted'>都沒有通過門檻 → 主模型不變。高融資股在崩跌中跌得多、反彈也大，避開它們只讓回撤淺約 1 個百分點；"
          "真正有效的是部位大小、不用融資、分批與 0050 核心。反彈候選（C4）全期報酬較高，列入觀察名單 W6 用新資料追蹤。</div>")
    return h


def analysis_html(rep: dict) -> str:
    """v3.17 盤前評析（第一段）：今日一句話、各段評析、反轉觀察、名單風險。"""
    an = rep.get("analysis") or {}
    if not an:
        return ""
    code, zh = (an.get("regime") or ["normal", "正常"])[:2]
    col = {"crash": "#9c1854", "correction": "#8a5a00", "normal": "#2552aa"}.get(code, "var(--muted)")
    h = (f"<div class='kq-verdict' style='border-left-color:{col}'><span class='kq-tag' style='background:{col};color:#fff'>{ui.esc(zh)}</span> "
         f"<b style='font-size:16px'>{ui.esc(an.get('oneliner', ''))}</b></div>")
    for p in an.get("paragraphs") or []:
        h += (f"<div style='margin:8px 0'><b>{ui.esc(p['title'])}</b>{ui.evidence('tested' if p.get('ev') == 'tested' else 'ref')}"
              f"<div style='margin-top:2px;line-height:1.7'>{ui.esc(p['text'])}</div></div>")
    wt = an.get("watch") or []
    if wt and code != "normal":
        h += ("<div style='margin:8px 0 2px'><b>反轉觀察清單</b>" + ui.evidence("ref") + "<span class='kq-sub'>　歷史 4～6 次，出現後之後 60 日 0050 平均</span></div>"
              + "".join(f"<div style='margin:2px 0'>{'✓' if r['ok'] else '–'} {ui.esc(r['name'])}<span class='kq-sub'>　現在：{ui.esc(r['now'])}｜"
                        f"歷史出現後 60 日 {r['r60']:+.1f}%、再跌 {r['further']:+.1f}%</span></div>" for r in wt if r.get("r60") is not None))
    return h


# ================================================================== v3.16 每日台股盤前日報（kosto/morning.py；docs/v3.16_protocol.md）
@st.cache_resource(show_spinner=False)
def clip_box() -> dict:
    """開盤報短影片（約 1 MB）另外放：{日期: {mime, b64, sec, bytes} 或 {why}}，不跟著日報在每次重跑時複製。"""
    return {}


def _no_clip(x):
    if isinstance(x, dict) and "video" in x:
        v = x.pop("video")
        box = clip_box()
        box.clear()
        box[str(x.get("date"))] = v
    return x


@st.cache_data(ttl=300, show_spinner=False)
def morning_files() -> tuple[dict, list]:
    """(最新日報, 日報歷史)：GitHub 模式讀 kosto-research 的 morning.json；本機讀 artifacts/。"""
    import json
    rep, hist = {}, []
    if REPO:
        for nm in ("morning.json", "morning_hist.json"):
            try:
                x = _no_clip(json.loads(fetch_asset(REPO, RESEARCH_TAG, nm, TOKEN).decode("utf-8")))
                rep, hist = (x, hist) if nm == "morning.json" else (rep, x)
            except Exception:  # noqa: BLE001
                pass
    for nm in ("morning.json", "morning_hist.json"):
        p = Path("artifacts") / nm
        if p.is_file() and not (rep if nm == "morning.json" else hist):
            try:
                x = _no_clip(json.loads(p.read_text(encoding="utf-8")))
                rep, hist = (x, hist) if nm == "morning.json" else (rep, x)
            except Exception:  # noqa: BLE001
                pass
    return rep, hist


@st.cache_data(show_spinner=False, max_entries=8)
def morning_score(bid, hist_json: str) -> dict:
    import json
    from kosto import morning as M
    return M.score(json.loads(hist_json or "[]"), B)


def morning_now() -> dict:
    """給人看的日報（v3.50.0 開盤報、首頁、盤勢儀表板、下載檔共用這一個出口）：資料過期＝名單暫停；資料是新的但模型還沒過檢查點＝只供觀察；過了檢查點才照原文。"""
    from kosto import morning as M
    rep = morning_raw()
    if not rep:
        return rep
    if paused():
        return M.pause(rep, data_day(B), len(_lag_days(data_day(B))))
    return M.observe(rep, evidence_text("mid")) if model_cap() <= 0 else rep


def morning_raw() -> dict:
    """今天的日報：GitHub 排程產出的那一份；沒有或不是今天的 → 用本頁「立即產生」的那一份。"""
    from kosto import morning as M
    rep, _ = morning_files()
    day = str(M.report_date(now_tw()).date())
    live = st.session_state.get("kq_morning_live") or {}
    if live.get("date") == day and (rep.get("date") != day or live.get("generated_at", "") > rep.get("generated_at", "")):
        return live
    return rep


def _ev(kind: str) -> str:
    return ui.evidence("tested" if kind == "tested" else "ref")


def groups_html(g: dict) -> str:
    """v3.19 族群與個股開盤預估（前一晚美股 → 台股；2019–2023 估計、2024 後檢驗）。"""
    if not g or not g.get("groups"):
        return ""
    pc = lambda x: "–" if x is None else ui.pct(x, 1, color=True)          # noqa: E731
    gs = g["groups"]
    pick = gs[:5] + [r for r in gs[-5:] if r not in gs[:5]]
    h = ui.section("族群與個股開盤預估（v3.19）", f"全市場等權平均預估 {ui.pct(g.get('market'), 2)}（成交金額前 800 名平均，和上方 0050 口徑不同）｜"
                   "族群＝成分股平均；已回測＝通過檢驗的族群模型，其餘＝全市場預估×族群 β；個股＝族群預估＋個股對費半的 β")
    rows = [[ui.esc(r["group"]), pc(r["pred"]), ui.evidence(r["ev"]), f"{r['corr']:.2f}" if r.get("corr") is not None else "–"] for r in pick]
    left = ui.table(["族群（預估最高 5、最低 5）", "預估開盤", "證據", "檢驗期相關"], rows, left=(0,))
    srows = [[f"{'★ ' if r.get('pick') else ''}{ui.esc(r['ticker'])} {ui.esc(r.get('name', ''))}", pc(r["pred"]),
              ui.pct(r["rel"], 1, color=True), ui.esc(r.get("group") or "")] for r in (g.get("stocks") or [])[:18]]
    l2 = g.get("l2") or {}
    right = ui.table(["名單股（★）與權值股", "預估開盤", "相對大盤", "族群"], srows, left=(0, 3))
    h += f"<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:10px'><div>{left}</div><div>{right}</div></div>"
    h += (f"<div class='kq-muted'>個股相對開盤{ui.evidence('tested')}：2024 年後每天的排名相關平均 {l2.get('ic', 0):.2f}（t {l2.get('t', 0):.0f}），"
          f"預估最強 10% 比最弱 10% 實際多開 {l2.get('spread', 0) * 100:.1f} 個百分點。族群跳空在開盤一次反映，之後幾乎沒有延續 → 開高的族群不追、開低的族群不殺。</div>")
    return h


def morning_html(rep: dict, hist: list | None = None) -> str:
    from kosto import morning as M
    pc = lambda x, d=1: "–" if x is None else ui.pct(x, d, color=True)          # noqa: E731
    p0 = lambda v: "–" if v is None else f"{v:.0%}"                              # noqa: E731
    f2 = lambda v: "–" if v is None else f"{v:.2f}"                              # noqa: E731
    gen = pd.Timestamp(rep.get("generated_at")).tz_convert("Asia/Taipei") if rep.get("generated_at") else None
    d = pd.Timestamp(rep["date"])
    st_txt = "完整" if rep.get("status") == "complete" else "部分資料缺（" + "、".join(
        {"us": "美股", "night": "夜盤", "heavy": "權值股", "news": "新聞", "link": "開盤預估"}[k] for k, v in (rep.get("sections_ok") or {}).items() if not v) + "）"
    h = ui.section(f"台股盤前日報 {d:%m/%d}（週{'一二三四五六日'[d.weekday()]}）",
                   f"產出 {gen:%m/%d %H:%M}｜美股資料日 {ui.esc(rep.get('us_date') or '–')}｜研究資料到 {ui.esc(rep.get('model_asof') or '–')}｜{ui.esc(st_txt)}"
                   if gen is not None else "")
    if rep.get("headline"):
        h += "<div class='kq-verdict'>" + "<br>".join(f"<b>{ui.esc(x)}</b>" if k == 0 else ui.esc(x) for k, x in enumerate(rep["headline"])) + "</div>"
    lk = rep.get("link") or {}
    pr = lk.get("pred") or {}
    m1 = lk.get("m1") or {}
    cards = []
    if pr:
        t1 = m1.get("test") or {}
        cards.append(("預估大盤開盤" + _ev("tested" if pr.get("tested") else "ref"), pc(pr["gap"]),
                      f"區間 {ui.pct(pr['lo'], 1)}～{ui.pct(pr['hi'], 1)}｜2024 年後方向命中 {p0(t1.get('hit'))}"))
    tsm = next((r for r in (rep.get("heavy") or {}).get("rows", []) if r["ticker"] == "2330"), {})
    if pr.get("g2330") is not None:
        adr = tsm.get("adr") or {}
        cards.append(("台積電預估開盤" + _ev("tested" if pr.get("g2330_tested") else "ref"), pc(pr["g2330"]),
                      f"ADR {pc(adr.get('chg'), 2)}｜換算溢價 {ui.pct(adr.get('premium'), 1)}" if adr else ""))
    us = {r["key"]: r for r in (rep.get("us") or {}).get("rows", [])}
    if "SOX" in us:
        cards.append(("費城半導體", pc(us["SOX"]["chg"], 2), f"那指 {pc(us.get('IXIC', {}).get('chg'), 2)}｜VIX {f2(us.get('VIX', {}).get('price'))}"))
    nt = rep.get("night") or {}
    tx = nt.get("tx") or nt.get("nq") or nt.get("nq_day")
    cards.append(("夜盤／期貨" + _ev("ref"), pc((tx or {}).get("chg"), 2) if tx else "–",
                  "台指期夜盤" if nt.get("tx") else "台股收盤後那指期" if nt.get("nq") else "那指期（相對前一日）" if nt.get("nq_day") else "見下方說明"))
    h += ui.cards(cards, raw=True)
    h += ui.section("盤前評析", "把美股、夜盤、權值股、消息與歷史統計整理成今天的意義；每段標證據等級")
    h += analysis_html(rep)
    adv = rep.get("advice") or {}
    h += ui.section("今日操作建議", "只用經過歷史檢驗的規則與模型名單；每點標證據等級")
    col = lambda nm, xs, c: (f"<div class='kq-panel' style='border-top:3px solid {c}'><h4>{nm}</h4><ol style='margin:4px 0 0 18px;padding:0'>"   # noqa: E731
                             + "".join(f"<li style='margin:4px 0'>{ui.esc(x['text'])}{_ev(x['ev'])}</li>" for x in xs) + "</ol></div>")
    h += ("<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:10px'>"
          + col("保守型", adv.get("conservative") or [], "#2552aa") + col("積極型", adv.get("aggressive") or [], "#0e1a33") + "</div>")
    h += groups_html(rep.get("groups") or {})                            # v3.19 族群與個股開盤預估
    h += "<details style='margin-top:12px'><summary style='cursor:pointer;font-weight:600'>原始數據：美股收盤、夜盤、權值股、新聞、開盤預估分級（點開）</summary>"
    # 1 美股
    h += ui.section("1. 美股收盤總評", ui.evidence("ref"))
    h += f"<div style='margin:2px 0 6px'>{ui.esc((rep.get('us') or {}).get('summary', ''))}</div>"
    rows = [[ui.esc(r["name"]), f"{r['price']:,.2f}" if r.get("price") is not None else "–", pc(r.get("chg"), 2), ui.esc(r.get("bar_date") or "")]
            for r in (rep.get("us") or {}).get("rows", [])]
    if rows:
        h += ui.table(["指數／商品", "收盤", "漲跌", "資料日"], rows, left=(0,))
    # 2 夜盤
    h += ui.section("2. 夜盤趨勢", "台指期夜盤 15:00～05:00；連不到期交所時改看台股收盤後的美股期貨" + ui.evidence("ref"))
    h += f"<div>{ui.esc(nt.get('text', ''))}</div>"
    # 3 權值股
    h += ui.section("3. 權值股動態", "昨收與外資（研究資料）、ADR 換算價（ADR 收盤 × 匯率 ÷ 換股比例）、對應的美股同業" + ui.evidence("ref"))
    rows = []
    for r in (rep.get("heavy") or {}).get("rows", []):
        adr = r.get("adr") or {}
        rows.append([f"<b>{r['ticker']}</b> {ui.esc(r['name'])}", f"{r['close']:,.1f}" if r.get("close") else "–", pc(r.get("chg"), 2),
                     (f"{r['fi1']:+,.0f}／{r['fi5']:+,.0f}" if r.get("fi1") is not None else "–"),
                     (f"{ui.esc(adr['name'])} {pc(adr['chg'], 2)}｜換算 {adr['implied']:,.1f}（溢價 {ui.pct(adr['premium'], 1)}）" if adr else "–"),
                     "、".join(f"{ui.esc(p['name'])} {pc(p['chg'], 1)}" for p in r.get("peers", []) if p["name"] != adr.get("name")) or "–"])
    if rows:
        h += ui.table(["權值股", "昨收", "漲跌", "外資 今日／5日（張）", "ADR", "美股同業"], rows, left=(0, 4, 5))
    # 4 消息
    h += ui.section("4. 重大消息", "近 24 小時新聞標題（美股、台股、台積電、聯準會、輝達），依關鍵字標主題" + ui.evidence("ref"))
    items = (rep.get("news") or {}).get("items") or []
    if items:
        h += "<ul style='margin:4px 0 6px 18px;padding:0'>" + "".join(
            f"<li style='margin:2px 0'><a href='{ui.esc(x['link'])}' target='_blank' rel='noopener'>{ui.esc(x['title'])}</a>"
            f"<span class='kq-sub'>　{ui.esc(x.get('source') or '')} {pd.Timestamp(x['time']).tz_convert('Asia/Taipei'):%m/%d %H:%M}</span>"
            + "".join(ui.tag(t, "g") for t in x.get("tags") or []) + "</li>" if x.get("time") else
            f"<li><a href='{ui.esc(x['link'])}' target='_blank' rel='noopener'>{ui.esc(x['title'])}</a></li>" for x in items) + "</ul>"
    else:
        h += "<div class='kq-muted'>新聞來源暫時取不到（不影響其他段落）。</div>"
    # 5 關聯性
    h += ui.section("5. 影響台股關聯性", "前一夜美股 → 今天台股開盤的歷史關係（2024 年起為檢驗期，不參與估計）")
    if pr:
        x = pr.get("x") or {}
        t1, t2 = m1.get("test") or {}, ((lk.get("m2") or {}).get("test") or {})
        h += (f"<div style='margin:2px 0 6px'>依前一夜費半 {pc(x.get('sox'), 2)}、那指 {pc(x.get('ixic'), 2)}、台積電 ADR（台幣計）{pc(x.get('tsm_twd'), 2)}、"
              f"VIX {x.get('dvix', 0):+.1f} → <b>預估大盤開盤 {pc(pr['gap'])}</b>（誤差帶 ±{(m1.get('rmse') or 0) * 100:.1f}%）{_ev('tested' if pr.get('tested') else 'ref')}<br>"
              f"<span class='kq-muted'>檢驗：2024 年後 {t1.get('n', 0)} 天，預估與實際相關 {f2(t1.get('corr'))}、"
              f"預估 |跳空|≥0.3% 的 {t1.get('n_hit', 0)} 天方向命中 {p0(t1.get('hit'))}；台積電開盤相關 {f2(t2.get('corr'))}。"
              "大盤＝市值前 50 名市值加權開盤，與加權指數接近。</span></div>")
        bks = lk.get("buckets") or []
        if bks:
            cur = pr.get("bucket")
            h += ui.table(["預估開盤", "天數（2024 年後）", "實際開盤平均", "開盤→收盤（大型股）"],
                          [[("<b>▶ " if b["bucket"] == cur else "") + ui.esc(b["bucket"]) + ("</b>" if b["bucket"] == cur else ""), f"{int(b['n'])}",
                            pc(b["gap"], 2), pc(b["oc"], 2)] for b in bks], left=(0,))
        m3, m4 = lk.get("m3") or {}, lk.get("m4") or {}
        h += (f"<div class='kq-muted'>開高不追：預估開高 ≥1% 的 {m3.get('n', 0)} 天，大型股開盤→收盤平均 {ui.pct(m3.get('oc300'), 2)}"
              f"（{(m3.get('neg') or 0):.0%} 收在開盤價之下）{_ev('tested' if m3.get('tested') else 'ref')}；"
              f"大跌不恐慌：預估開低 ≤−1% 的 {m4.get('n', 0)} 天，開盤→收盤平均 {ui.pct(m4.get('oc300'), 2)}{_ev('tested' if m4.get('tested') else 'ref')}</div>")
    else:
        h += "<div class='kq-muted'>缺少研究模型或美股報價，今天沒有開盤預估。</div>"
    th = lk.get("themes") or []
    if th:
        h += "<div style='margin:8px 0 2px'><b>美股族群大漲跌 → 台股相關族群</b>" + ui.evidence("ref") + "</div>"
        h += ui.table(["主題", "美股", "台股相關"], [[f"<b>{ui.esc(t['theme'])}</b> {pc(t['avg'], 1)}",
                                                   "、".join(f"{ui.esc(u['name'])} {pc(u['chg'], 1)}" for u in t["us"]), ui.esc(t["tw"])] for t in th],
                      left=(0, 1, 2))
    h += "</details>"
    if hist:
        sc = morning_score(BID, M.dumps(hist))
        if sc.get("n"):
            h += (f"<div class='kq-muted' style='margin-top:8px'>日報前瞻紀錄：{sc['n']} 天已有實際開盤，方向命中 "
                  f"{p0(sc.get('hit'))}（{sc['n_dir']} 天），平均誤差 {sc['mae'] * 100:.2f}%" + (f"；{sc['pending']} 天待研究資料更新" if sc.get("pending") else "") + "</div>")
    h += f"<div class='kq-muted' style='margin-top:6px'>{ui.esc(rep.get('disclaimer', ''))}</div>"
    return h


def morning_tab():
    from kosto import morning as M
    now = pd.Timestamp.now(tz="Asia/Taipei")
    day = str(M.report_date(now).date())
    rep, hist = morning_files()
    cur = morning_now()
    if cur.get("date") != day:
        st.markdown(ui.section("台股盤前日報", f"每個交易日台北 05:43 自動產出（06:13、06:38 備援），07:00 前可看；{day} 的日報還沒有產出"),
                    unsafe_allow_html=True)
        if cur:
            st.caption(f"以下是最近一份（{cur.get('date')}）。")
    if st.button("立即產生今日盤前日報（約 20～40 秒）", key="kq_morning_btn",
                 help="抓最新的美股收盤、期貨、ADR 與新聞，用每日研究的模型做開盤預估（不會上傳，只在這次瀏覽使用）"):
        with st.spinner("抓取美股、期貨、ADR 與新聞…"):
            st.session_state["kq_morning_live"] = M.build((RES or {}).get("morning_model") or {}, M.fetch_live(now), RES or {}, now)
        cur = morning_now()
    if cur:
        st.markdown(morning_html(cur, hist), unsafe_allow_html=True)
    else:
        st.info("還沒有任何盤前日報：第一次請按上方按鈕，或到 GitHub Actions 執行「Kosto 盤前日報」。")


def morning_banner() -> str:
    """盤勢儀表板頂端：和開盤報同一份的前四個重點（v3.57.0；全文在開盤報，也在最後一個分頁「盤前日報」）。"""
    try:
        from kosto import morning as M
        from kosto import slides as SLD
        cur = morning_now()
        if cur.get("date") != str(M.report_date(pd.Timestamp.now(tz="Asia/Taipei")).date()):
            return ""
        return KY.agenda(SLD.bullets(SLD.build(cur, {t: SECTORS[j] for t, j in TIDX.items()}))[:4]) + "<p class='kq-muted keep' style='margin:-6px 0 14px;font-size:13px'><a href='./daily' target='_self'>看完整的開盤報</a></p>"
    except Exception:  # noqa: BLE001
        return ""


def morning_home_line() -> str:
    try:
        from kosto import morning as M
        cur = morning_now()
        if cur.get("date") != str(M.report_date(pd.Timestamp.now(tz="Asia/Taipei")).date()):
            return ""
        pr = (cur.get("link") or {}).get("pred") or {}
        hd = cur.get("headline") or []
        return ("<br><span class='kq-muted'>今日盤前日報：" + ui.esc(hd[0] if hd else "")
                + ("" if pr else "") + "（<a href='./insight' target='_self'>盤勢儀表板 → 盤前日報</a>）</span>")
    except Exception:  # noqa: BLE001
        return ""


def env_tab_html(df: pd.DataFrame) -> str:
    """環境與估值：估值溫度、站上各均線比例、底線（關鍵價位）、歷史檢查。"""
    from kosto import env as E
    from kosto import review as rv
    h = ""
    v = B.meta.get("valuation") or (E.valuation(df["pe_mkt"]) if "pe_mkt" in df else {})
    if v:
        pct = v.get("pct")
        hist = [x[1] for x in v.get("hist", [])] or df["pe_mkt"].dropna().tolist()
        txt = (f"比 {v['since'][:4]} 年以來 <b>{pct:.0%}</b> 的時間貴" if ui.ok(pct) else "歷史百分位：下一次每日研究後提供")
        h += ui.section("估值溫度（台股加權）", f"市值加權本益比（排除虧損股），資料日 {v['asof']}")
        h += ui.cards([("本益比", f"{v['pe']:.1f} 倍", txt), ("距近一年高點", ui.pct(v.get("off_high_12m"), 1), f"一年高點 {v.get('high_12m', np.nan):.1f} 倍"),
                       ("2017 年以來", f"{v.get('min', np.nan):.1f}～{v.get('max', np.nan):.1f} 倍", f"中位數 {v.get('median', np.nan):.1f} 倍")], raw=True)
        h += f"<div style='margin:4px 0'>{ui.spark(hist, w=600, h=60, fluid=True)}</div>"
        h += ui.table(["本益比歷史百分位", "天數", "之後 60 日", "之後一年", "一年後上漲比例"],
                      [[f"<b>{a}</b>", str(n), f"{b:+.1f}%", f"{c:+.1f}%", f"{d:.0f}%"] for a, n, b, c, d in rv.V313_T3], left=(0,))
        h += ("<div class='kq-muted'>2017–2026 只有約 10 年、一次大循環，樣本少：估值高（≥90%）之後一年平均仍 +20%，只是比 50～90% 的 +43% 少；"
              "估值低（<50%）多在 2018–2019、2022 這種空頭，之後也只有 +11%。估值告訴你「貴不貴」，不告訴你「什麼時候跌」。</div>")
    cols = [c for c in ("ab5", "ab10", "ab20", "ab60", "ab120", "ab240") if c in df and df[c].notna().any()]
    if cols:
        lab = {"ab5": "5 日線", "ab10": "10 日線", "ab20": "月線（20）", "ab60": "季線（60）", "ab120": "半年線（120）", "ab240": "年線（240）"}
        rows = []
        for c in cols:
            s_ = df[c].dropna()
            x = float(s_.iloc[-1])
            zone = "偏多" if x >= 0.6 else "拉鋸" if x >= 0.4 else "偏空"
            col = ui.BULL if x >= 0.6 else ui.BEAR if x < 0.4 else ui.FLAT
            ch5 = x - float(s_.iloc[-6]) if len(s_) > 6 else np.nan
            rows.append([f"<b>{lab[c]}</b>", f"<b style='color:{col}'>{x:.0%}</b>", ui.esc(zone),
                         ("–" if not ui.ok(ch5) else f"{ch5 * 100:+.0f} 個百分點"), ui.spark(s_.tail(120).tolist(), w=160, h=26)])
        h += ui.section("站上各條均線的股票比例", "上市櫃可交易股票；≥60% 偏多、40～60% 拉鋸、<40% 偏空")
        h += ui.table(["均線", "目前", "區間", "近 5 日變化", "近半年"], rows, left=(0, 2))
        if len(cols) < 6:
            h += "<div class='kq-muted'>5／10／120／240 日線比例：下一次每日研究（v3.13 起）後提供。</div>"
    lv = E.key_levels(df["close"])
    if lv:
        px = float(df["close"].dropna().iloc[-1])
        h += ui.section("底線：加權指數的關鍵價位", f"{df['close'].dropna().index[-1]:%m/%d} 收盤 {px:,.0f}；跌破代表那個期間的趨勢判斷要重新檢視")
        h += ui.table(["價位", "點數", "收盤距離", "狀態"],
                      [[ui.esc(x["name"]), f"{x['level']:,.0f}", ui.pct(x["dist"], 1, color=True), "站上" if x["above"] else "<b>跌破</b>"] for x in lv],
                      left=(0, 3))
    h += ui.section("環境判定卡的歷史檢查（加權指數，2017–2026）", "各狀態之後的大盤報酬；最後一欄＝中線模型之後 20 日比 0050 多賺")
    h += ui.table(["卡", "狀態", "天數", "之後 20 日", "20 日上漲比例", "之後 60 日", "2017–23 之後 20 日", "2024–26 之後 20 日", "中線模型超額"],
                  [[a, f"<b>{b}</b>", str(n), f"{c:+.1f}%", f"{d:.0f}%", f"{e:+.1f}%", f"{f:+.1f}%", f"{g:+.1f}%", f"{i:+.1f}%"]
                   for a, b, n, c, d, e, f, g, i in rv.V313_T1], left=(0, 1))
    h += ui.table(["部位規則", "", "中線 年化／回撤", "短線", "長線", "判定"],
                  [[f"<b>{a}</b>", ui.esc(b), f"{m[0]:+.1f}%／{m[1]:.1f}%", f"{s_[0]:+.1f}%／{s_[1]:.1f}%", f"{l_[0]:+.1f}%／{l_[1]:.1f}%", ui.esc(j)]
                   for a, b, m, s_, l_, j in rv.V313_POS], left=(0, 1, 5))
    h += ui.table(["跌破 50 或 120 日線時的「止跌條件」", "次數", "之後 20 日", "上漲比例", "之後 60 日", "20 日內再跌"],
                  [[ui.esc(a), str(n), f"{b:+.1f}%", f"{c:.0f}%", f"{d:+.1f}%", f"{e:+.1f}%"] for a, n, b, c, d, e in rv.V313_T2], left=(0,))
    h += ("<div class='kq-muted'>結論：環境判定卡與止跌條件都只能描述「現在在哪裡」，之後的大盤報酬和沒有訊號時差不多；"
          "依卡片減碼（P5、P6）也沒有改善回撤。本系統沒有 VIX 期貨與信用利差資料，止跌條件以那斯達克、VIX 均線代替。</div>")
    return h


@st.cache_data(show_spinner=False, max_entries=2)
def tag_context(bid) -> dict:
    """個股標籤需要的全市場資料：族群帶頭名單、最近一次營收公布的反應分類。"""
    from kosto.sources.official import revenue_available_date
    from kosto import env as E
    out = {"lead": set(), "react": {}, "react_ym": None}
    if "Q_C" not in B.a:
        return out
    days = pd.DatetimeIndex(B.meta["q_days"])
    C = pd.DataFrame(adj_closes(BID), index=days, columns=B.tickers).ffill()
    cap = B.a["CAP"][-1] if "CAP" in B.a else np.ones(len(B.tickers))
    top = pd.Index(B.tickers)[np.argsort(-np.nan_to_num(cap))[:800]]
    r20 = (C.iloc[-1] / C.iloc[-21] - 1).reindex(top)
    g = pd.Series({t: ((CH.get(t) or {}).get("segment") or (CH.get(t) or {}).get("group") or "") for t in top})
    t_ = pd.DataFrame({"g": g, "r": r20}).dropna()
    t_ = t_[t_["g"].astype(str).str.len() > 0]
    gm = t_.groupby("g")["r"].agg(["median", "size"])
    gm = gm[gm["size"] >= 5]
    if len(gm):
        for gname in gm[gm["median"] >= gm["median"].quantile(0.8)].index:
            out["lead"].add(t_[t_["g"] == gname]["r"].idxmax())
    if "REV_M" in B.a and B.meta.get("rev_ym"):
        rm = pd.DataFrame(B.a["REV_M"].astype(float), index=B.meta["rev_ym"], columns=B.tickers)
        s3 = rm.rolling(3, min_periods=3).sum()
        for ym in reversed(list(rm.index)[15:]):
            k = int(days.searchsorted(revenue_available_date(ym)))
            if k + 2 >= len(days) or k < 3:
                continue
            base = s3.loc[ym]
            prev = s3.iloc[list(rm.index).index(ym) - 12] if list(rm.index).index(ym) >= 12 else None
            if prev is None:
                continue
            yoy = (base / prev - 1).where(prev > 0).reindex(top)
            rr = (C.iloc[k + 2] / C.iloc[k - 3] - 1).reindex(top)
            rr = rr - rr.mean()
            ok = yoy.notna() & rr.notna()
            if ok.sum() < 200:
                continue
            yr, rk = yoy[ok].rank(pct=True), rr[ok].rank(pct=True)
            out["react"] = {t: E.revenue_reaction(float(yr[t]), float(rk[t])) for t in yr.index}
            out["react_ym"] = int(ym)
            break
    return out


def stock_tags_html(t: str, j: int) -> str:
    """個股診斷：Yoda 式標籤＋營收公布反應（只供參考，附歷史驗證）。"""
    from kosto import env as E
    from kosto import review as rv
    if "Q_C" not in B.a:
        return ""
    days = pd.DatetimeIndex(B.meta["q_days"])
    col = lambda k: pd.Series(B.a[k][:, j].astype(float), index=days) if k in B.a else pd.Series(np.nan, index=days)   # noqa: E731
    fo = col("Q_FI")
    tot = fo.fillna(0) + col("Q_TR").fillna(0) + col("Q_DL").fillna(0)
    tags = E.stock_tags(pd.Series(adj_closes(BID)[:, j], index=days), col("Q_V"), fo, tot.where(fo.notna()))
    ctx = tag_context(BID)
    if t in ctx["lead"]:
        tags.append("LEAD")
    ev = {k: (a, b) for k, a, b, _ in rv.V313_T4E}
    parts = [f"<span class='kq-tag'>{ui.esc(E.TAGS[k])}</span>" for k in tags]
    note = "；".join(f"{E.TAGS[k]}：之後 20 日比大盤 2018–23 {ev[k][0]:+.1f}%、2024–26 {ev[k][1]:+.1f}%" for k in tags if k in ev)
    rc = ctx["react"].get(t)
    t5 = {k: (n, a, c) for k, n, a, _, c, _, _ in rv.V313_T5}
    rtxt = ""
    if rc and ctx.get("react_ym"):
        ym = ctx["react_ym"]
        n, a, c = t5[rc]
        rtxt = (f"<div class='kq-muted'>{ym // 100}/{ym % 100:02d} 營收公布反應：<b>{ui.esc(n)}</b>（歷史上之後 20 日比大盤 2019–23 {a:+.1f}%、2024–26 {c:+.1f}%）</div>")
    if not parts and not rtxt:
        return ""
    head = ("<div class='kq-muted'>Yoda 式標籤（v3.13）" + ui.evidence("ref") + "：" + (" ".join(parts) if parts else "無") + "</div>")
    tail = (f"<div class='kq-muted' style='font-size:12px'>{ui.esc(note)}。這些標籤加進模型三個期間都變差，"
            "代表「籌碼熱、剛創高」之後不一定比較好；模型名單與排名仍以上方為準。</div>" if note else "")
    return head + tail + rtxt


def v313_html() -> str:
    """模型體檢：v3.13 和 Yoda 綜合報告截長補短的歷史檢查。"""
    from kosto import review as rv
    h = ui.section("和 Yoda 綜合報告截長補短（v3.13）", "對方的判讀方法先用 2017–2026 資料檢查；預先宣告：docs/v3.13_protocol.md")
    h += ui.table(["Yoda 的做法", "歷史檢查", "App 怎麼用"], [[ui.esc(a), ui.esc(b), ui.esc(c)] for a, b, c in rv.V313_COMPARE], left=(0, 1, 2))
    h += "<div class='kq-muted' style='margin:10px 0 2px'><b>選股標籤加進模型（各 15%，五種換股日，百分點）</b></div>"
    f = lambda v: "0" if abs(v) < 0.005 else f"{v:+.2f}"          # noqa: E731
    h += ui.table(["", "標籤", "中線超額", "中線 IR", "中線回撤", "短線超額", "長線超額", "整段樣本外 短／中／長", "中線為正", "判定"],
                  [[f"<b>{a}</b>", ui.esc(b), f(c), f"{d:+.3f}", f(e), f(g), f(i), ui.esc(k), ui.esc(m), ui.esc(n)]
                   for a, b, c, d, e, g, i, k, m, n in rv.V313_T4], left=(0, 1, 9))
    h += "<div class='kq-muted' style='margin:10px 0 2px'><b>營收公布後的反應（成交金額前 800 名，每月一次）：之後 20／60 日比大盤多</b></div>"
    h += ui.table(["分類", "2019–23 20 日", "60 日", "2024–26 20 日", "60 日", "每月平均檔數"],
                  [[f"<b>{ui.esc(n)}</b>", f"{a:+.1f}%", f"{b:+.1f}%", f"{c:+.1f}%", f"{d:+.1f}%", str(m)] for _, n, a, b, c, d, m in rv.V313_T5], left=(0,))
    h += f"<div class='kq-muted'>{ui.esc(rv.V313_NOTE)}</div>"
    return h


def v312_html() -> str:
    """v3.12 回頭檢查：稽核、觀察清單重測、觀察名單前瞻追蹤（每日影子模型，kosto/watch.py）。"""
    from kosto import review as rv
    from kosto import watch as wt
    f = lambda v: "0" if abs(v) < 0.005 else f"{v:+.2f}"          # noqa: E731
    h = ui.section("回頭檢查：有沒有被遺漏或改掉的好策略？（v3.12）",
                   "逐版比對設定與程式；重測歷次「列入觀察」的候選；之後用新資料每天追蹤")
    h += "<div class='kq-muted' style='margin:6px 0 2px'><b>A. 稽核：設定、程式、頁面有沒有被不小心改掉</b></div>"
    h += ui.table(["項目", "方法", "結果"], [[f"<b>{ui.esc(a)}</b>", ui.esc(b), ui.esc(c)] for a, b, c in rv.V312_AUDIT], left=(0, 1, 2))
    h += ("<div class='kq-muted' style='margin:10px 0 2px'><b>B. 重測歷次「列入觀察」的候選</b>（五種換股日、2021–2025 開發期；百分點，"
          "回撤改善為正；預先宣告：docs/v3.12_protocol.md）</div>")
    rows = [[f"<b>{a}</b>", ui.esc(b), f(c), f(d), f(e), f(g), f(i), f(j), ui.esc(k), ui.esc(m), ui.esc(n)]
            for a, b, c, d, e, g, i, j, k, m, n in rv.V312_TESTS]
    h += ui.table(["", "候選", "中線超額", "中線 IR", "中線回撤", "短線超額", "長線超額", "長線回撤", "整段樣本外 短／中／長", "一致性", "判定"],
                  rows, left=(0, 1, 10))
    h += f"<div class='kq-muted'>{ui.esc(rv.V312_NOTE)}</div>"
    w = (RES or {}).get("watch") or {}
    h += (f"<div class='kq-muted' style='margin:10px 0 2px'><b>C. 觀察名單前瞻追蹤</b>（影子模型：同資料、同母池、同權重流程，只多一個改動；"
          f"比較 {wt.SINCE} 之後的新資料，滿 {wt.NEED_DAYS} 個交易日判定；不影響選股）</div>")
    if w.get("rows"):
        rows = []
        for r in w["rows"]:
            pct = lambda v: "–" if v is None or not ui.ok(v) else ui.pct(v, 1, color=True)       # noqa: E731
            st_ = f"<b>{ui.esc(r['status_zh'])}</b>" if r["status"] in ("pass", "fail") else ui.esc(r["status_zh"])
            rows.append([f"<b>{r['key']}</b> {ui.esc(r['name'])}", HZ.get(r["h"], r["h"]), wt.KIND_ZH[r["kind"]], ui.esc(r["pool"]),
                         f"{r['days']} 日" + (f"（{r['first']}～{r['last']}）" if r.get("first") else ""),
                         f"{pct(r.get('ret_var'))}／{pct(r.get('ret_base'))}", pct(r.get("d_ret")), pct(r.get("d_mdd")), st_])
        h += ui.table(["影子模型", "期間", "類型", "母池", "前瞻期", "累積報酬 影子／現行", "差", "最大回撤差", "狀態"], rows, left=(0, 8))
        if w.get("errors"):
            h += "<div class='kq-muted'>" + ui.esc("；".join(w["errors"])) + "</div>"
    else:
        h += ui.table(["影子模型", "期間", "類型", "為什麼在名單上"],
                      [[f"<b>{it['key']}</b> {ui.esc(it['name'])}", "、".join(HZ.get(x, x) for x in it["hz"]), wt.KIND_ZH[it["kind"]],
                        ui.esc(it["why"])] for it in wt.ITEMS], left=(0, 3))
        h += "<div class='kq-muted'>下一次每日研究（v3.12 起）開始計算。</div>"
    h += ("<div class='kq-muted'>判定規則（預先寫好）：報酬型＝" + ui.esc(wt.RULE["return"]) + "；平衡型＝" + ui.esc(wt.RULE["balanced"])
          + "。v3.49.1 起「通過初篩」只代表沒有明顯變差、可送進確認軌（RC11：735 日、QS 檢定、Holm、急跌段閘門），不能單獨作為換模理由；「未通過初篩」就移出觀察。</div>")
    return h


def v37_html() -> str:
    """v3.7 週刊觀點的歷史驗證（資安事件、巨型 IPO、搶反彈三條件）。"""
    from kosto import review as rv
    f = lambda v: "–" if v is None else f"{v:+.1f}%"          # noqa: E731
    h = ui.section("週刊觀點的歷史驗證（v3.7～v3.9）", "先寫規則再跑；只報告，主模型不變")
    h += "<div class='kq-muted' style='margin:6px 0 2px'><b>A. 重大駭客事件後，資安股有沒有超額報酬？</b></div>"
    h += ui.table(["市場", "事件數", "事件後", "平均多大盤", "平常同期", "上漲比例 事件／平常"],
                  [[ui.esc(a), str(n), b, c, d, e] for a, n, b, c, d, e in rv.V37_CYBER], left=(0,))
    h += f"<div class='kq-muted'>{ui.esc(rv.V37_CYBER_NOTE)}</div>"
    h += "<div class='kq-muted' style='margin:10px 0 2px'><b>B. 巨型 IPO 掛牌後，大盤會不會回檔？</b></div>"
    h += ui.table(["掛牌日", "IPO（募資，美元）", "標普 20 日", "60 日", "60 日內最大回落", "加權 20 日", "60 日", "最大回落"],
                  [[f"<b>{a}</b>", ui.esc(b), f(c), f(d), f(e), f(g), f(i), f(j)] for a, b, c, d, e, g, i, j in rv.V37_IPO], left=(0, 1))
    h += f"<div class='kq-muted'>{ui.esc(rv.V37_IPO_NOTE)}</div>"
    h += "<div class='kq-muted' style='margin:10px 0 2px'><b>C. 搶反彈「跌深＋融資減＋低本益比」（台灣 50 成分股，修正期）</b></div>"
    h += ui.table(["選法（各取前 5 名）", "開發期 20 日", "開發期 60 日", "驗證期 20 日", "驗證期 60 日"],
                  [[ui.esc(a), f(b), f(c), f(d), f(e)] for a, b, c, d, e in rv.V37_REBOUND], left=(0,))
    h += f"<div class='kq-muted'>{ui.esc(rv.V37_REBOUND_NOTE)}</div>"
    h += "<div class='kq-muted' style='margin:10px 0 2px'><b>D. 美國選舉後，電力／綠能股會不會比較強？（v3.8）</b></div>"
    h += ui.table(["勝選", "次數", "5 日", "20 日", "60 日", "公用事業 XLU 60 日", "60 日贏 SPY"],
                  [[ui.esc(a), "–" if n is None else str(n), f(b), f(c), f(d), f(e), w] for a, n, b, c, d, e, w in rv.V38_ELECT], left=(0,))
    h += f"<div class='kq-muted'>{ui.esc(rv.V38_ELECT_NOTE)}</div>"
    h += "<div class='kq-muted' style='margin:10px 0 2px'><b>E. 週刊的「前瞻」選股理由，歷史上準不準？（v3.9：三率三升、獲利上修、成長合理價）</b></div>"
    g = lambda v: f"{v:+.3f}"          # noqa: E731
    h += ui.table(["因子（之後 60 日報酬的 IC）", "2019–26", "2022", "2023", "2024", "2025", "2026", "模型"],
                  [[ui.esc(a), f"<b>{g(b)}</b>", g(c), g(d), g(e), g(f_), g(i), ui.esc(j)] for a, b, c, d, e, f_, i, j in rv.V39_IC], left=(0, 7))
    h += f"<div class='kq-muted'>{ui.esc(rv.V39_NOTE)}</div>"
    return h


def insight_rebound() -> str:
    rb = B.meta.get("rebound") or []
    head = ui.section("修正期反彈候選（與主模型分開）",
                      f"依 {B.meta.get('rebound_asof', '')} 收盤；成交金額前 500 名中「近 20 日跌多、距 60 日高點跌深、營收年增優於同業、投信沒有追高」等權排名")
    if not rb:
        return head + "<div class='kq-muted'>下一次每日研究後提供。</div>"
    inpick = {}
    for h in HORIZON_KEYS:
        for p in latest(h).get("picks", []):
            inpick.setdefault(p["ticker"], []).append(HZ[h])
    rows, mrows = [], []
    for k, x in enumerate(rb[:20], 1):
        lab = CH.get(x["ticker"]) or chainlib.label(x["ticker"], x.get("sector", ""))
        g = lab.get("segment") or lab.get("group") or ""
        also = "、".join(inpick.get(x["ticker"], []))
        name = f"<b>{x['ticker']} {ui.esc(x['name'])}</b>" + (f" <span class='kq-tag'>也在{also}名單</span>" if also else "")
        rows.append([f"{k}", name, ui.esc(g), ui.num(x["close"]), ui.pct(x["ret20"], 1, color=True), ui.pct(x["dd60"], 1),
                     f"{x['rev_rel'] * 100:+.0f}pp" if ui.ok(x.get("rev_rel")) else "–", ui.pct(x["trust20"], 2), f"{x['score']:.2f}"])
        mrows.append(ui.mcard(f"<span class='nm'>{k}. {x['ticker']} {ui.esc(x['name'])}</span>", ui.num(x["close"]),
                              f"近20日 {ui.pct(x['ret20'], 1, color=True)}｜距60日高 {ui.pct(x['dd60'], 1)}｜{ui.esc(g)}",
                              (f"營收年增比同業 {x['rev_rel'] * 100:+.0f}pp｜" if ui.ok(x.get("rev_rel")) else "") + f"分數 {x['score']:.2f}"
                              + (f"｜也在{also}名單" if also else "")))
    return (head + ui.resp(ui.table(["#", "股票", "族群", "收盤", "近20日", "距60日高", "近3月營收年增 vs 同業", "投信20日/股本", "反彈分數"],
                                    rows, left=(1, 2)), "".join(mrows))
            + "<div class='kq-muted'>研究（docs/v2.0_rebound_protocol.md）：2017–2026 共 6 次修正中，這個分數的前 20 名之後 20 日平均 +6%、"
              "勝過同期大型股平均約 3 個百分點（2024–2026 驗證期 +6.3% vs 平均 +3.3%、0050 +5.2%）；但 2024 年 8 月那次輸給 0050。"
              "跌深股波動也大，請小量、分批，並設停損。兩份名單重疊的股票最值得優先看。"
              "v3.7 另測週刊常見的「跌深＋融資減＋低本益比」：低本益比在修正期最弱，60 日落後 0050，所以沒有改這份名單（見模型體檢）。</div>")


def dash_today(cur):
    """今日盤中：加權分時大圖＋盤中止跌觀察（加權、那指期、台積電）＋權值股小圖。"""
    from kosto import market as mklib
    d = taiex_intraday()
    wd = world_intraday(["NQF", "SOX"])
    tw = tw_intraday(["2330"] + [t for t in MARKET_REF_TW if t != "2330"])
    checks = mklib.intraday_checks(d, wd.get("NQF"), tw.get("2330")) if d is not None else []
    if d is None and not any(x is not None and len(x) for x in (*wd.values(), *tw.values())):                      # v3.57.0 什麼都沒有就一句話，不留兩個空框
        st.markdown(f"<div class='kq-muted'>今天的分時走勢：{no_yahoo('暫時無法取得，請稍後重新整理。')}</div>", unsafe_allow_html=True)
        return checks
    c1, c2 = st.columns([1.75, 1])
    with c1:
        st.markdown("<div class='kq-h' style='margin:8px 0 4px'><span class='t'>加權指數｜今日走勢</span>"
                    "<span class='s'>分時｜虛線＝平盤（昨收），線在上方紅、下方綠</span></div>", unsafe_allow_html=True)
        if d is None:
            st.markdown(f"<div class='kq-muted'>{no_yahoo('分時資料暫時無法取得（Yahoo Finance），請稍後重新整理。')}</div>", unsafe_allow_html=True)
        else:
            st.markdown(intraday_stats(d, 2), unsafe_allow_html=True)
            intraday_chart(d, key="dash_tx", height=200 if IS_MOBILE else 240, digits=2, volume=False)
    body = ""
    if checks:
        body += "".join(f"<div class='kq-kv'><span>{'✓' if ok_ else ('–' if ok_ is not None else '·')} {ui.esc(nm)}</span>"
                        f"<span class='kq-mono'>{ui.esc(v)}</span></div>" for nm, v, ok_ in checks)
        body += (f"<div class='kq-muted' style='margin:6px 0 8px'>成立 {sum(1 for *_, x in checks if x)}/{len(checks)} 項。"
                 "只看當天，用來決定「今天要不要先買第一批」；收盤前仍可能翻轉。</div>")
    rows = [("那指期", wd.get("NQF"), ""), ("費半(前一晚)", wd.get("SOX"), "")]
    rows += [(f"{t} {NAMES[TIDX[t]]}", tw.get(t), "") for t in MARKET_REF_TW if t in TIDX]
    body += mini_rows(rows)
    c2.markdown(ui.panel("盤中止跌觀察", body or "<div class='kq-muted'>盤中資料暫時無法取得。</div>"), unsafe_allow_html=True)
    return checks


def page_insight():
    header()
    data_strip()
    df, c, sto = insight_frame(BID)
    st.markdown(morning_banner(), unsafe_allow_html=True)            # v3.16 今日盤前日報摘要（全文在下方第一個分頁）
    if df.empty or not sto:
        st.info("盤勢儀表板需要新版每日研究資料（下一次每日更新後提供）。")
        return
    last = df.iloc[-1]
    cur = crash_now(df)
    st.markdown(crash_banner(cur), unsafe_allow_html=True)
    tone_col = {"red": "var(--bad)", "amber": "var(--warn)", "green": "var(--ok)"}[sto["tone"]]
    st.markdown(
        f"<div class='kq-panel' style='border-left:4px solid {tone_col}'>"
        f"<div style='font-size:19px;font-weight:700;color:{tone_col};margin-bottom:6px'>{ui.esc(act_text(sto['view']))}</div>"
        f"<div class='kq-muted' style='font-size:13px'>{ui.esc(sto['date'])} 收盤 {sto['close']:,.0f}，距近半年高點 {ui.pct(sto['dd'], 1)}"
        f"（{ui.esc(sto['regime'])}）｜止穩訊號 <b>{sto['score']}/8</b>｜科斯托蘭尼階段 {ui.esc(STAGE_ZH.get(sto['stage'], sto['stage']).split(' ')[0])}"
        f"｜因模型新增的部位上限 {model_cap():.0%}</div>"
        + ("<div class='kq-muted' style='margin-top:4px;color:var(--bad)'>↑ 這是依前一個收盤日的判斷；今天觸發急跌條件，請以上方急跌警報與「急跌應變」為準。</div>"
           if any(f[2] for f in cur.get("flags", [])) and sto["tone"] != "red" else "") + "</div>", unsafe_allow_html=True)
    f5 = df["foreign"].tail(5).sum() if "foreign" in df else np.nan
    t5 = df["trust"].tail(5).sum() if "trust" in df else np.nan
    o_f = last.get("o_foreign", np.nan)
    mchg = (df["mlots"].iloc[-1] / df["mlots"].iloc[-11] - 1) if "mlots" in df and len(df) > 11 else np.nan
    sox = df["sox"].ffill() if "sox" in df else pd.Series(dtype=float)
    sox_dd = float(sox.iloc[-1] / sox.tail(250).max() - 1) if len(sox.dropna()) else np.nan
    wsn = world_state_now()
    vix_now = float(wsn.get("VIX", np.nan) if wsn.get("src") == "live" else last.get("vix", np.nan))
    if wsn.get("src") == "live" and len(sox.dropna()):             # 最新美股收盤比研究資料新 → 距高點用最新收盤
        sox_dd = float(wsn["SOX"] / max(float(sox.tail(250).max()), wsn["SOX"]) - 1)
    fs = df["foreign"].dropna() if "foreign" in df else pd.Series(dtype=float)
    nsell = 0
    while nsell < len(fs) and fs.iloc[-1 - nsell] < 0:
        nsell += 1

    def dot(level):
        return f"<i class='kq-dot {level}'></i>"
    dd_now = cur.get("dd250", sto["dd"])
    items = [(dot("red" if dd_now <= -0.15 else "amber" if dd_now <= -0.05 else "green") + "距一年高點", ui.pct(dd_now, 1),
              (f"{cur.get('live_status', '')}｜" if cur.get("live") else "") + f"高點 {cur.get('high250', sto['high120']):,.0f}"),
             (dot("green" if sto["score"] >= 5 else "amber" if sto["score"] >= 3 else "red") + "止穩訊號", f"{sto['score']} / 8", "≥3 開始分批、≥5 多數止穩"),
             (dot("red" if cur.get("streak", 0) >= 5 else "amber" if cur.get("streak", 0) >= 3 else "green") + "連跌", f"{cur.get('streak', 0)} 天",
              f"累計 {ui.pct(cur.get('streak_ret'), 1)}"),
             (dot("red" if nsell >= 5 else "amber" if nsell >= 3 else "green") + "外資", f"連賣 {nsell} 天" if nsell else "買超",
              f"近 5 日 {f5:+,.0f} 億" + (f"｜今日官方 {o_f:+,.0f}" if ui.ok(o_f) else "")),
             (dot("green" if ui.ok(mchg) and mchg <= -0.03 else "amber") + "融資 10 日", ui.pct(mchg, 1), "≤ −3% 代表去槓桿"),
             (dot("red" if (cur.get("sox_day") or 0) <= -0.05 else "amber" if ui.ok(sox_dd) and sox_dd <= -0.10 else "green") + "費半",
              ui.pct(cur.get("sox_day"), 1) if cur.get("sox_day") is not None else ui.pct(sox_dd, 1),
              ("前一晚（即時）" if cur.get("sox_live") else "最近一日") + f"｜距高點 {ui.pct(sox_dd, 0)}｜VIX {vix_now:.1f}")]
    st.markdown(ui.cards(items, raw=True), unsafe_allow_html=True)
    st.markdown(env_panel_html(), unsafe_allow_html=True)
    live_checks = dash_today(cur)

    in_crash = any(f[2] for f in cur.get("flags", [])) or sto["corr"]
    names = ["急跌應變", "✓ 止穩檢查", "特別時期選股", "模型體檢", "觀察重點", "科斯托蘭尼", "環境與估值"]
    order = names if in_crash else [names[4], names[6], names[5], names[1], names[0], names[2], names[3]]
    order = order + ["盤前日報"]                                     # v3.16 每日台股盤前日報（07:00 前）；v3.57.0 移到最後，重點已經在最上面
    order.insert(1, "消息衝擊")                                       # v3.21 重大消息（輝達／黃仁勳）衝擊；v3.22 移到第二個分頁
    order.insert(1, "台美連動")                                       # v3.31 台美即時連動＋消息換算器（美股夜盤和台股同時交易）
    qt = st.query_params.get("tab", "")
    dflt = "消息衝擊" if qt == "news" else ("台美連動" if qt == "link" or (is_live_time() and OVN.active()) else None)
    tabs = dict(zip(order, st.tabs(order, default=dflt)))             # ./insight?tab=news｜?tab=link
    with tabs["台美連動"], KY.chapters("link", 0, "自己算算看"):
        xmarket_section()
        news_converter_section()
    with tabs["消息衝擊"], KY.chapters("shock", 0):
        news_live_section()                                                # v3.22 即時：輝達與美股同業、台股族群預估反應
        st.markdown(news_shock_html(), unsafe_allow_html=True)
    with tabs["盤前日報"], KY.chapters("morning"):
        morning_tab()

    with tabs["急跌應變"], KY.chapters("crash"):
        st.markdown(crash_now_html(cur), unsafe_allow_html=True)         # v3.17 現在在哪裡＋反轉觀察清單（今天的加權較新時以今天為準）
        with st.expander("歷史 6 次崩跌怎麼走、模型表現、哪些股票跌最多、分批進場、急跌選股規則檢驗（v3.17）", expanded=False):
            st.markdown(crash_history_html(), unsafe_allow_html=True)
        summ, asof, fresh = crash_summary()
        flags = cur.get("flags", [])
        st.markdown("<div class='kq-flags'>" + "".join(
            f"<span class='kq-chip{' late' if ok_ else ''}'>{'!' if ok_ else '·'} {k} {ui.esc(t)}</span>" for k, t, ok_ in flags) + "</div>",
            unsafe_allow_html=True)
        st.markdown(ui.section("今天會是低點嗎？歷史上急跌之後怎麼走",
                               f"加權指數 2017 年以來（資料到 {asof}{'' if fresh else '，研究時的結果；下一次每日更新後自動重算'}）；樣本少，只當量級參考"),
                    unsafe_allow_html=True)
        st.markdown(crash_rates_html(summ), unsafe_allow_html=True)
        e2 = summ.get("E2") or {}
        st.markdown(ui.panel("怎麼解讀", ui.bullets([
            f"<b>急跌當天通常不是最低點</b>：費半大跌後的 {e2.get('n', 0)} 次中，台股那天收盤就是之後 60 日最低點的只有 {e2.get('low_hits', 0)} 次；"
            f"之後 20 日內平均還會再跌 {abs(e2.get('min20') or 0):.0%}、最深 {abs(e2.get('worst60') or 0):.0%}。",
            f"<b>但 1～3 個月後多半比較高</b>：之後 60 日平均 {e2.get('r60', 0):+.0%}、{e2.get('win60', 0):.0%} 的次數上漲 → 恐慌時殺低通常不划算。",
            f"<b>分三批（第 0、5、10 天）和一次買進的 60 日報酬幾乎一樣</b>（{ui.pct(e2.get('staged60'), 1)} vs {ui.pct(e2.get('lump60'), 1)}），"
            "但分批可以大幅降低「買在半山腰」的風險 → 用分批，依止穩訊號決定速度。",
            "<b>利空是否出盡沒有人能確定</b>：能做的是用下面的條件分批，並保留「暫停加碼」的紀律。"])), unsafe_allow_html=True)
        st.markdown(ui.section("分批計畫", "每一批的觸發條件與目前狀態（第 1 批看盤中，第 2、3 批看收盤後的止穩訊號）"), unsafe_allow_html=True)
        st.markdown(staged_plan_html(cur, sto, live_checks), unsafe_allow_html=True)
        stage = latest("long").get("market_stage", "")
        exp_l = latest("long").get("exposure", 1.0)
        st.markdown(ui.panel("模型怎麼因應", ui.bullets([
            f"<b>長線</b>：科斯托蘭尼階段 {ui.esc(STAGE_ZH.get(stage, stage).split(' ')[0])}，模型持股水位 {exp_l:.0%}（A3／B1／B2 自動降到 60%／50%／40%，其餘放 0050）。",
            "<b>短線、中線</b>：維持 100% 持股——v1.1、v1.7 實測「依階段或費半跌破百日線降水位」兩段期間都拖累報酬，所以不自動降。",
            "<b>v2.2、v2.3 測試</b>（見「模型體檢」）：急跌時動能權重減半、同產業檔數上限、技術面上限、加入籌碼或券資比，"
            "都沒有通過預先宣告的門檻 → 主模型不改。",
            "<b>你可以做的</b>：提高 0050 等大盤 ETF 的比例（「資金配置」頁可一鍵套用修正期 +20 個百分點）、名單中同產業不超過 2～3 檔、"
            "新資金照分批計畫進場，並優先看「反彈候選」與模型名單重疊的股票。"])), unsafe_allow_html=True)
        from kosto import review as rv
        bn = rv.BAN_2026
        st.markdown(ui.section("限空令（禁空令）：歷史上有用嗎？",
                               f"金管會 {bn['announce'][5:].replace('-', '/')} 宣布、{bn['effective'][5:].replace('-', '/')} 起實施（與 2025-04-07 相同）；"
                               "大盤報酬從生效日收盤起算（與新聞相同基準）"), unsafe_allow_html=True)
        st.markdown(ui.panel("這次的措施", ui.bullets([ui.esc(m) for m in bn["measures"]])
                             + f"<div class='kq-muted' style='margin-top:4px'>結束日：{ui.esc(bn['end'])}</div>"), unsafe_allow_html=True)
        st.markdown(ban_html(), unsafe_allow_html=True)
        st.markdown(ui.panel("怎麼解讀限空", ui.bullets([
            "<b>2017 年後 3 次限空，之後 1 季都上漲（+16%～+25%）</b>，比一般急跌（+8%）好；但每次同時有更大的事件"
            "（2020 聯準會無限 QE、2022 美國通膨見頂、2025 關稅暫緩＋國安基金），而且都在回落 20～30% 的恐慌高點才出手 →"
            "<b>限空本身不是原因，政府通常在最恐慌時出手，而那常接近低點</b>。",
            "<b>限空不保證隔天止跌</b>：2025 年同樣的措施生效當天仍跌 9.7%，兩天後才見低點（再跌 9.6%）；2008 年全面禁空後一個月仍跌 20%"
            "（金融海嘯，基本面持續惡化時擋不住）。",
            "→ 把限空當成「賣壓會減輕」的加分項，而不是買進訊號；仍照上方分批計畫與止穩檢查進場。"])), unsafe_allow_html=True)
        st.markdown(ui.section("被空單集中的個股，限空後比較會止穩嗎？",
                               "成交金額前 500 名，依生效前的融券狀況分五組，比較之後的超額報酬（減 500 檔平均）；t＝控制前 20 日漲跌與市值"),
                    unsafe_allow_html=True)
        st.markdown(ban_xs_html(), unsafe_allow_html=True)
        st.markdown(ui.panel("結論", ui.bullets([
            "<b>融券餘額大（券資比高）的股票</b>：2020、2022 兩次限空後 1 季多漲約 10 個百分點；<b>但 2025 年（措施與這次相同）幾乎沒有差別</b>。"
            "2025、2026 的措施主要限制「借券賣出」（法人的主要放空管道），研究資料只有融券（散戶為主），借券的效果無法驗證。",
            "<b>最近 10 天才被大量放空（被空單狙擊）的股票</b>：沒有比較容易止穩，2020 年反而落後 22 個百分點——空方通常是放空基本面轉弱的股票。",
            "<b>跌最深的股票</b>：2020、2022 之後反彈最多；2025 年前 1 個月仍是抗跌股較強，3 個月後才換跌深股反彈。",
            f"<b>平時</b>：券資比高低之後 20 日只差 {rv.SHORT_RATIO_NORMAL['q5q1_20'] * 100:+.1f} 個百分點（勝率 {rv.SHORT_RATIO_NORMAL['win']:.0%}），"
            "逐年方向正負交替 → 不放進選股模型（v2.3 測試 S1、S2 都未通過）。名單的券資比列在「特別時期選股」供參考。"])),
            unsafe_allow_html=True)
        cs_ev = (B.meta.get("crash_stats") or {}).get("events") or []
        if cs_ev:
            with st.expander("過去的急跌事件明細"):
                rows = [[e["date"], e["type"], f"{e['close']:,.0f}", ui.pct(e.get("dd250"), 1), ui.pct(e.get("r20"), 1, color=True),
                         ui.pct(e.get("r60"), 1, color=True), ui.pct(e.get("min60"), 1), "✓" if e.get("is_low60") else ""] for e in cs_ev[::-1]]
                st.markdown(ui.table(["日期", "事件", "收盤", "距一年高點", "之後 20 日", "之後 60 日", "60 日內再跌", "當天＝低點"], rows,
                                     left=(0, 1)), unsafe_allow_html=True)

    with tabs["✓ 止穩檢查"], KY.chapters("calm"):
        st.markdown(ui.section("止穩檢查表", "每項只用當天收盤後已知的資料；歷史欄＝2017–2023 修正期中，該項成立 vs 未成立時加權指數之後 20 日平均報酬"),
                    unsafe_allow_html=True)
        st.markdown(insight_checklist(c), unsafe_allow_html=True)
        bh = insight_buckets()
        if bh:
            st.markdown(ui.section("歷史上修正 10% 以上時：止穩分數 vs 之後走勢", "加權指數；之後 20 日內再跌＝這 20 日中最低點相對當天的幅度"),
                        unsafe_allow_html=True)
            st.markdown(bh, unsafe_allow_html=True)

    with tabs["特別時期選股"], KY.chapters("special"):
        st.markdown(ui.section("模型名單在急跌時的風險", "三個期間合併；β＝費半漲跌 1% 時此股隔天平均漲跌（越高越容易跟著美股科技股大跌）"),
                    unsafe_allow_html=True)
        html, notes = picks_risk()
        if notes:
            st.markdown(ui.panel("提醒", ui.bullets(notes)), unsafe_allow_html=True)
        with st.expander("名單每一檔：近 5 日、距高點、對費半的 β、券資比", expanded=False):
            st.markdown(html, unsafe_allow_html=True)
            st.markdown("<div class='kq-muted' style='margin:2px 2px 10px'>券資比＝融券餘額÷融資餘額；融券 10 日增減以 20 日平均成交量為分母"
                        "（+20% 代表 10 天內新增的融券相當於兩成的日均量）。v2.3 研究：限空後融券集中股只有 2/3 次較強，近期融券大增的股票沒有比較好。</div>",
                        unsafe_allow_html=True)
        sc_df = short_crowded_df(BID)
        if len(sc_df):
            with st.expander(f"融券集中股（成交金額前 500 名、融券 ≥500 張，券資比最高 {len(sc_df)} 檔）— 只供參考"):
                rows = [[stock_cell(B.tickers[r.j]), ui.pct(r.ratio, 1, sign=False), f"{r.sbal:,.0f}", ui.pct(r.inc10, 1) if ui.ok(r.inc10) else "–",
                         ui.pct(r.r20, 1, color=True), ui.pct(r.d60, 1)] for r in sc_df.itertuples()]
                st.markdown(ui.table(["股票", "券資比", "融券（張）", "融券 10 日增減／均量", "近 20 日", "距 60 日高"], rows, left=(0,)),
                            unsafe_allow_html=True)
                st.caption(f"融資券資料 {(B.meta.get('data_dates') or {}).get('margin') or '–'}。歷史上限空後這類股票 2020、2022 年較強、2025 年沒有差別；"
                           "資料不含借券賣出餘額。")
        st.markdown(ui.section("近 10 日消息面急漲／急跌股", "成交金額前 800 名；單日 ≥ ±7% 且量 ≥ 20 日均量 3 倍；依法人、融資、營收歸類，附歷史上同類事件之後的表現"),
                    unsafe_allow_html=True)
        shock_section()
        with st.expander("歷史研究：消息面急漲急跌之後怎麼走（2019-07～2026-10，v2.5）"):
            st.markdown(shock_study_html(), unsafe_allow_html=True)
        tick_all = sorted({p["ticker"] for h in HZ for p in latest(h).get("picks", [])})
        st.markdown(ui.panel("名單今天的重大訊息（證交所／櫃買中心）", material_html(tick_all)), unsafe_allow_html=True)
        gm = group_moves(BID)
        if len(gm):
            g2 = gm.sort_values("r20", ascending=False)
            strong = "、".join(f"{ui.esc(g)} {r.r20:+.0%}" for g, r in g2.head(6).iterrows())
            weak = "、".join(f"{ui.esc(g)} {r.r20:+.0%}" for g, r in g2.tail(6).iloc[::-1].iterrows())
            st.markdown(ui.panel("族群：近 20 日抗跌 vs 重災（成交金額前 500 名、中位數）",
                                 f"<div style='margin-bottom:4px'><b style='color:{ui.BULL}'>抗跌</b>　{strong}</div>"
                                 f"<div><b style='color:{ui.BEAR}'>重災</b>　{weak}</div>"
                                 "<div class='kq-muted' style='margin-top:6px'>v2.0 研究：修正期間「近期跌深、營收仍優於同業、不是投信擁擠股」反彈最好；"
                                 "修正前的強勢股之後 20 日反彈較弱。</div>"), unsafe_allow_html=True)
        st.markdown(insight_rebound(), unsafe_allow_html=True)

    with tabs["模型體檢"], KY.chapters("checkup"):
        st.markdown(weather_html(cur), unsafe_allow_html=True)          # v3.18 模型天氣
        mh, mix = model_health(BID)
        if len(mh):
            rows, mrows = [], []
            for r in mh.to_dict("records"):
                rows.append([f"<b>{HZ[r['h']]}</b>", f"{ui.pct(r['dd'], 1)}<span class='sub'>（高點 {r['peak'][2:]}）</span>", ui.pct(r["dd_b"], 1),
                             f"{ui.pct(r['m1'], 1, color=True)} / {ui.pct(r['m1_b'], 1, color=True)}",
                             f"{ui.pct(r['m6'], 1, color=True)} / {ui.pct(r['m6_b'], 1, color=True)}",
                             f"{ui.pct(r['y1'], 1, color=True)} / {ui.pct(r['y1_b'], 1, color=True)}",
                             f"{ui.pct(r['ytd'], 1, color=True)} / {ui.pct(r['ytd_b'], 1, color=True)} / {ui.pct(r['ytd_pool'], 1, color=True)}"])
                mrows.append(ui.mcard(f"<span class='nm'>{HZ[r['h']]}</span>", f"自高點 {ui.pct(r['dd'], 1)}",
                                      f"近1月 {ui.pct(r['m1'], 1, color=True)}（0050 {ui.pct(r['m1_b'], 1)}）｜近6月 {ui.pct(r['m6'], 1, color=True)}（{ui.pct(r['m6_b'], 1)}）",
                                      f"近12月 {ui.pct(r['y1'], 1, color=True)}（0050 {ui.pct(r['y1_b'], 1)}）｜今年 {ui.pct(r['ytd'], 1, color=True)}（0050 {ui.pct(r['ytd_b'], 1)}、母池 {ui.pct(r['ytd_pool'], 1)}）"))
            st.markdown(ui.section("模型 vs 0050", f"回測淨值到 {mh['asof'].iloc[0]}；欄位為「模型 / 0050」，今年多一欄同母池等權（中小型股平均）"),
                        unsafe_allow_html=True)
            st.markdown(ui.resp(ui.table(["期間", "模型自高點", "0050 自高點", "近 1 月", "近 6 月", "近 12 月", "今年（模型/0050/母池）"], rows, left=(0,)),
                                "".join(mrows)), unsafe_allow_html=True)
            r = mh.set_index("h").loc["mid"] if "mid" in set(mh["h"]) else None
            lines = []
            if r is not None:
                gap = r["y1"] - r["y1_b"]
                lines.append(f"<b>中線</b>：自 {r['peak']} 高點回落 {ui.pct(r['dd'], 1)}（0050 {ui.pct(r['dd_b'], 1)}）；"
                             f"近 12 月 {ui.pct(r['y1'], 1)} vs 0050 {ui.pct(r['y1_b'], 1)}（{'落後' if gap < 0 else '領先'} {abs(gap) * 100:.0f} 個百分點）。")
                if ui.ok(r["ytd_pool"]) and r["ytd_b"] - r["ytd_pool"] > 0.05:
                    lines.append(f"<b>今年的落差主要來自「選股範圍」</b>：0050 由台積電等權值股帶動（今年 {ui.pct(r['ytd_b'], 0)}），"
                                 f"中小型股平均（母池等權）只有 {ui.pct(r['ytd_pool'], 0)}；模型今年 {ui.pct(r['ytd'], 0)}"
                                 + ("，和母池平均差不多 → 選股本身沒有失效，但追不上權值股集中的行情。" if abs(r["ytd"] - r["ytd_pool"]) < 0.08 else
                                    "，勝過母池平均 → 選股仍有效，只是權值股漲更多。" if r["ytd"] > r["ytd_pool"] else "，也落後母池平均。"))
                if r["dd"] < r["dd_b"] - 0.05:
                    lines.append("<b>回落比大盤深</b>：模型偏好「相對強勢、接近新高、營收動能」的股票，這類股票在急跌與反轉時跌得比大盤多（動能反轉）。"
                                 "v2.2 測試「急跌時動能權重減半」在 2021–2025 只多 0.6 個百分點，未達門檻，所以不改模型；想降低波動請提高 0050 比例（下表）。")
            lines.append("<b>三個期間的名單高度重疊</b>（短線與中線用同一套模型），同時買三份名單等於加碼同一批股票。")
            st.markdown(ui.panel("體檢結論", ui.bullets(lines)), unsafe_allow_html=True)
        if mix:
            rows = [[f"<b>{w:.0%}</b>", ui.pct(m["cagr"], 1), ui.pct(m["mdd"], 1), ui.pct(m["y1"], 1, color=True), ui.pct(m["dd"], 1)]
                    for w, m in mix.items()]
            st.markdown(ui.section("搭配 0050 當核心（中線，每月再平衡）", "0050 比例越高：長期報酬較低，但回撤較小、在權值股行情中不容易落後"),
                        unsafe_allow_html=True)
            st.markdown(ui.table(["0050 比例", "年化（2021 起）", "最大回撤", "近 12 月", "目前自高點"], rows, left=(0,)), unsafe_allow_html=True)
        from kosto import review as rv
        st.markdown(ui.section("驗效與偏移檢查（v2.4）", "研究報告的預先宣告閘門、歷史留出期、未用期間；模型有沒有往某個方向偏"),
                    unsafe_allow_html=True)
        st.markdown(audit_html(), unsafe_allow_html=True)
        st.markdown(ui.section("因子權重平衡", "目前權重（每日研究）中各家族的占比；括號為 2021 年以來每 6 個月重估一次的範圍"),
                    unsafe_allow_html=True)
        st.markdown(balance_html(), unsafe_allow_html=True)
        st.markdown(ui.panel("平衡檢查結論", ui.bullets([
            "<b>沒有隨時間往某一邊偏移</b>：2021 年以來 12 次重估，短中線都是技術面約 48%、基本面約 52%；長線技術面 55～61%。"
            "每次重估都用到當時為止的全部歷史（2019 年起）並向先驗收縮，所以不會追著最近一兩季的行情跑。",
            "<b>最大的集中是「動能」</b>（相對強度、120 日動能、一年新高，中線約 41%、長線約 60%）——這是 7 月與 11 月初回落比大盤深的原因。"
            "v2.2「急跌時動能減半」與 v2.3「技術面上限 45%」都只多不到 1 個百分點、回撤改善不到 2 個百分點 → 歷史資料不支持調低。",
            "<b>籌碼面權重為 0</b>：外資、投信、融資券在中線的 IC 多半是反向且不穩定；v2.3 加入籌碼 15% 中線變好、但長線少 8 個百分點 → 未通過。",
            "<b>想要更平衡，比改因子更有效的是配置</b>：中線搭配 0050 30%，最大回撤由 −37% 降到 −33%（上表）。"])), unsafe_allow_html=True)
        st.markdown(ui.section("急跌時哪些因子還有效？", "中線因子的平均 IC：一般時期 vs 急跌狀態（0050 近 20 日 ≤ −8% 或距 120 日高 ≥ 12%，2019 年後 48 個換股日）"),
                    unsafe_allow_html=True)
        rows = [[ui.esc(nm), rv.FAMILY_ZH[f], f"{a:+.3f}", f"<b style='color:{ui.UP if b_ > 0 else ui.DOWN}'>{b_:+.3f}</b>"] for nm, f, a, b_ in rv.PANIC_IC]
        st.markdown(ui.table(["因子", "家族", "一般時期", "急跌時"], rows, left=(0, 1)), unsafe_allow_html=True)
        st.caption("急跌時「接近新高、低波動、高殖利率」失效，「營收動能」更有效。這正是 B1（急跌時動能減半）想利用的現象，但開發期只多 0.6 個百分點、未達門檻。")
        st.markdown(ui.section("預先宣告測試（docs/v2.2_crash_protocol.md、v2.3、v2.5、v3.0、v3.1、v3.5_protocol.md）",
                               "五種換股日、2021–2025 開發期；單位：百分點（資訊比率為差值）；與 v1.9 相同的採用門檻"), unsafe_allow_html=True)
        st.markdown(ui.table(["候選", "中線超額", "中線 IR", "中線回撤改善", "短線超額", "長線超額", "判定"],
                             [[f"<b>{a}</b>", b, c_, d, e, f, g] for a, b, c_, d, e, f, g in V22_TESTS + rv.V23_TESTS]
                             + [[f"<b>{a}</b>", b, c_, d, e, f, f"{g_}（歷史留出期中線 {bl}，只報告）"] for a, b, c_, d, e, f, bl, g_ in rv.V25_TESTS + rv.V30_TESTS + rv.V31_TESTS + rv.V35_TESTS + rv.V39_TESTS],
                             left=(0, 6)),
                    unsafe_allow_html=True)
        st.markdown(v37_html(), unsafe_allow_html=True)
        st.markdown(turning_html(), unsafe_allow_html=True)
        st.markdown(v312_html(), unsafe_allow_html=True)
        st.markdown(v313_html(), unsafe_allow_html=True)
        st.markdown(ui.section("模型的時效（v2.5）", "中線分數與之後 60 日報酬的相關（IC，越高越準）；消息面因子逐年方向"), unsafe_allow_html=True)
        rows = [[f"<b>{y}</b>", f"{v:+.3f}"] for y, v in rv.SCORE_IC.items()] + [[f"<b>{q}</b>", f"{v:+.3f}"] for q, v in rv.SCORE_IC_Q.items()]
        rows2 = [[f"<b>{y}</b>", f"{rv.SHOCK_IC['t_limitup20'].get(y, np.nan):+.3f}", f"{rv.SHOCK_IC['t_max20'].get(y, np.nan):+.3f}"]
                 for y in rv.SHOCK_IC["t_limitup20"]]
        c1, c2 = st.columns(2)
        c1.markdown(ui.table(["期間", "模型分數 IC"], rows, left=(0,)), unsafe_allow_html=True)
        c2.markdown(ui.table(["年", "近 20 日漲停次數", "近 20 日沒有暴漲"], rows2, left=(0,)), unsafe_allow_html=True)
        st.caption("模型分數的預測力逐年上升（2026 年 0.079），但 2026 第二、三季明顯轉弱（0.012、0.036）——權值股獨強、題材輪動快的行情。"
                   "「漲停次數」以前是反向（追漲停股之後較差），2025 年起轉正；「沒有暴漲」以前是正向，2025 年起轉為零或負："
                   "最近兩年題材股比較會延續。方向還不穩定、只有兩年，依規則不加入模型，持續觀察。")
        with st.expander("歷次想法總檢視（v1.1～v3.14）：每個想法對模型的影響"):
            rows = [[ui.esc(v), ui.esc(i), ui.esc(src), ui.esc(tp), ui.esc(res), ("<b>" if st_.startswith("✅") else "") + ui.esc(st_)
                     + ("</b>" if st_.startswith("✅") else ""), ui.esc(imp)] for v, i, src, tp, res, st_, imp in rv.IDEAS]
            st.markdown(ui.table(["版本", "想法", "來源", "類型", "驗證結果", "狀態", "對模型的影響"], rows, left=(1, 2, 3, 4, 5, 6)),
                        unsafe_allow_html=True)
            n_user = sum(1 for x in rv.IDEAS if x[2] == "使用者提問")
            n_user_ok = sum(1 for x in rv.IDEAS if x[2] == "使用者提問" and x[5].startswith("✅"))
            st.caption(f"使用者提問引發的 {n_user} 組想法中，{n_user_ok} 組改變了主模型；其餘都轉為儀表板、燈號、提醒等資訊顯示。"
                       "主模型最近一次調整是 v3.14（回應同儕評審：跌停賣不掉納入回測；「營收優於同業」的同業改用官方產業別）；"
                       "之前是 v3.0（短中線改名次加權）、v1.9（營收優於同業 15%）。"
                       "v3.5 從美股借來的「風險調整動能」開發期過門檻，但整段樣本外沒有進步，未採用。")

    with tabs["科斯托蘭尼"], KY.chapters("egg"):
        kostolany_tab()

    with tabs["環境與估值"], KY.chapters("env"):
        st.markdown(env_tab_html(df), unsafe_allow_html=True)

    with tabs["觀察重點"], KY.chapters("focus"):
        st.markdown(insight_focus(df, sto, f5, t5, mchg, sox_dd), unsafe_allow_html=True)
        try:
            st.markdown(fib_panel_html(), unsafe_allow_html=True)            # v3.23 費氏回撤位置＋歷史檢驗
        except Exception:  # noqa: BLE001
            pass
        st.markdown(ui.section("即時消息", "最新頭條，10 分鐘更新"), unsafe_allow_html=True)
        n1, n2 = st.columns(2)
        n1.markdown(ui.panel("台股頭條（Google 新聞，近 2 天）", headlines_html(news_headlines("台股 盤勢", 6, 2))), unsafe_allow_html=True)
        n2.markdown(ui.panel("輝達／AI 供應鏈頭條（近 2 天）", headlines_html(news_headlines("輝達 供應鏈 台股", 6, 2))), unsafe_allow_html=True)
        with st.expander("過去的例子：外資賣現股、買主動式 ETF（2026-11-24）"):
            try:
                st.markdown(etf_flow_html(), unsafe_allow_html=True)         # v3.24 外資賣現股、買主動式 ETF；擁擠研究
            except Exception:  # noqa: BLE001
                pass
        with st.expander("過去的例子：輝達執行長事件與台灣供應鏈（2026-11-12）"):
            st.markdown(nv_event_html(), unsafe_allow_html=True)
        with st.expander("可靠的即時消息來源（官方優先）"):
            st.markdown(sources_html(), unsafe_allow_html=True)
            st.caption("媒體標題只是線索；公司是否「打入供應鏈」「取得專利」等，以公開資訊觀測站的重大訊息為準。")
        lead_section()
        with st.expander("模型裡原本就有的「跌深／止跌」設計"):
            st.markdown(ui.bullets([
                "短期反轉因子「近 5 日跌多」（t_rev5）：在短線候選池中，由每日研究決定是否使用。",
                "科斯托蘭尼雞蛋階段：B3（下跌末段）要有「止跌確認」（W 底支撐或站回 5 日線且 5 日上漲）才會買。",
                "長線持股水位：B1／B2 階段自動降到 50%／40%；短線、中線不降（實測降水位拖累績效）。",
                "v2.0 研究：修正期間「近期跌深、營收仍優於同業、不是投信擁擠股」反彈最好，所以修正期另外提供反彈候選，而不是改主模型。"]),
                unsafe_allow_html=True)


# ================================================================== v2.0 精選 ETF
@st.cache_data(show_spinner=False, max_entries=2)
def etf_table(bid) -> pd.DataFrame:
    t = pd.DataFrame(B.meta.get("etf_table") or [])
    return t


# ================================================================== v3.30 ETF：最佳組合、配息日曆、成分股
HOLD_COLS = ["code", "name", "mkt", "kind", "weight", "shares"]


@st.cache_data(ttl=3 * 3600, show_spinner=False, max_entries=4)
def _announce_ok(slot: str) -> pd.DataFrame:
    from kosto import holdings as HD
    df = HD.fetch_twt48u(timeout=8)
    if not len(df):
        raise RuntimeError("證交所預告表沒有資料")
    return df


def _neg_cached(key: str, fn, empty, ttl: float = 600.0):
    """成功的結果交給 st.cache_data 快取；失敗只在這個工作階段記 10 分鐘（不會把「抓不到」快取半天，也不會每次重畫都重試）。"""
    fails = st.session_state.setdefault("_fetch_fail", {})
    hit = fails.get(key)
    if hit and time.time() - hit[0] < ttl:
        return empty(hit[1])
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        fails[key] = (time.time(), f"{type(e).__name__}: {str(e)[:80]}")
        return empty(fails[key][1])


def etf_announce(slot: str) -> pd.DataFrame:
    """證交所除權除息預告表（TWT48U，只留 ETF）；每 3 小時抓一次，失敗回傳空表。"""
    return _neg_cached("twt48u", lambda: _announce_ok(slot),
                       lambda e: pd.DataFrame(columns=["date", "ticker", "name", "kind", "cash", "status"]))


@st.cache_data(ttl=12 * 3600, show_spinner=False, max_entries=80)
def _holdings_ok(code: str, day: str) -> dict:
    from kosto import holdings as HD
    h = HD.fetch_holdings(code, timeout=8)
    if not len(h["rows"]):
        raise RuntimeError(h.get("err") or "來源沒有資料")
    return h


def etf_holdings(code: str, day: str) -> dict:
    """一檔 ETF 的全部持股（MoneyDJ 理財網，每天抓一次）。"""
    return _neg_cached(f"hold:{code}", lambda: _holdings_ok(code, day),
                       lambda e: {"asof": None, "rows": pd.DataFrame(columns=HOLD_COLS), "err": e})


def etf_ctx() -> dict | None:
    """ETF 頁共用資料：指標表、含息淨值、除息紀錄、資料日、收盤、名稱、預告。"""
    from kosto import income as INC
    t, tr = etf_table(BID), etf_tr(BID)
    if t.empty or tr.empty:
        return None
    asof = pd.Timestamp(B.meta.get("etf_asof") or tr.index[-1])
    ann = etf_announce(f"{pd.Timestamp.now(tz='Asia/Taipei'):%Y%m%d}{pd.Timestamp.now(tz='Asia/Taipei').hour // 3}")
    from kosto import holdings as HD
    return {"t": t, "tr": tr, "dv": INC.divs_frame(B.meta), "asof": asof, "close": {r["ticker"]: r["close"] for _, r in t.iterrows()},
            "names": {r["ticker"]: r["name"] for _, r in t.iterrows()}, "ann": ann,
            "amap": HD.announced_map(ann, pd.Timestamp.now(tz="Asia/Taipei").tz_localize(None))}


@st.cache_data(show_spinner=False, max_entries=16)
def etf_cadences(bid, codes: tuple, ann_key: str) -> dict:
    from kosto import divcal as DC
    cx = etf_ctx()
    today = pd.Timestamp.now(tz="Asia/Taipei").tz_localize(None).normalize()
    return {c: DC.cadence(DC.events(cx["dv"], c), cx["asof"], cx["amap"].get(c), today=today) for c in codes}


@st.cache_data(show_spinner="計算年化報酬最佳組合（前推驗證約 5～20 秒）…", max_entries=24)
def etf_mix(bid, cands: tuple, objective: str, max_n: int, need_months: bool, months_key: str) -> dict:
    """目前最佳組合（最近 2 年）＋前推驗證（前 2 年挑、下 1 年驗，串 3 年）。"""
    from kosto import divcal as DC
    cx = etf_ctx()
    tr = cx["tr"][list(cands)]
    R = tr.pct_change(fill_method=None).iloc[1:]
    cad = etf_cadences(bid, cands, months_key)
    months = {c: cad[c]["months"] for c in cands}
    cur = DC.best_mix(R.iloc[-504:], list(cands), objective, max_n=max_n, months=months, need_all_months=need_months)
    wf = DC.walk_forward(R, list(cands), objective, months=months, need_all_months=need_months, max_n=max_n)
    return {"cur": cur, "wf": wf, "months": months}


def pie_html(labels, vals, center: str = "") -> str:
    """不靠 Plotly 的小圓餅（SVG 甜甜圈＋圖例），給卡片、手機用。"""
    from kosto.charts import cat_colors
    tot = float(sum(v for v in vals if v and v > 0)) or 1.0
    cols = cat_colors(labels)
    r, cx_, cy, sw = 42, 60, 60, 22
    circ = 2 * np.pi * r
    off, segs = 0.0, []
    for v, c in zip(vals, cols):
        frac = max(float(v), 0) / tot
        segs.append(f"<circle r='{r}' cx='{cx_}' cy='{cy}' fill='none' stroke='{c}' stroke-width='{sw}' "
                    f"stroke-dasharray='{frac * circ:.2f} {circ:.2f}' stroke-dashoffset='{-off * circ:.2f}' transform='rotate(-90 {cx_} {cy})'/>")
        off += frac
    svg = (f"<svg width='120' height='120' viewBox='0 0 120 120'>{''.join(segs)}"
           f"<text x='60' y='64' text-anchor='middle' font-size='12' fill='currentColor' font-weight='600'>{ui.esc(center)}</text></svg>")
    lg = "".join(f"<div><i style='background:{c}'></i>{ui.esc(lab)}<em>{float(v) / tot * 100:.1f}%</em></div>" for lab, v, c in zip(labels, vals, cols))
    return f"<div class='kq-pie'>{svg}<div class='lg'>{lg}</div></div>"


def bars_html(rows) -> str:
    """[(名稱 html, 比重%)] → 橫條清單。"""
    mx = max([float(v) for _, v in rows] + [1e-9])
    return "<div class='kq-bars'>" + "".join(
        f"<div class='r'><span class='n'>{nm}</span><span class='b'><i style='width:{float(v) / mx * 100:.1f}%'></i></span>"
        f"<span class='v'>{float(v):.2f}%</span></div>" for nm, v in rows) + "</div>"


def month_grid(months, nxt=None) -> str:
    nm = pd.Timestamp(nxt).month if nxt is not None else None
    return "<div class='kq-cal'>" + "".join(
        f"<div class='{'on' if m in months else ''}{' nx' if m == nm else ''}'>{m}月</div>" for m in range(1, 13)) + "</div>"


def etf_best_section():
    """年化報酬最佳組合：圓餅、每月入帳、本金＋配息、前推驗證。"""
    from kosto import divcal as DC
    from kosto import income as INC
    from kosto.charts import cash_bars, donut, nav_figure, principal_figure
    cx = etf_ctx()
    if cx is None:
        st.info("ETF 資料要等下一次每日更新後才有。")
        return
    st.markdown(ui.section("年化報酬最佳 ETF 組合", "含息總報酬；前 2 年挑組合、下 1 年驗證（前推 3 次），不是只挑過去最強的"),
                unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1.2, 1.6, 1])
    amount = c1.number_input("投入金額（元）", min_value=100_000, value=1_000_000, step=100_000, key="mix_amt")
    goals = {"年化最高": ("cagr", False), "穩健：年化÷回撤": ("calmar", False), "月月配：12 個月都有配息": ("calmar", True)}
    goal = c2.segmented_control("目標", list(goals), default="穩健：年化÷回撤", key="mix_goal") or "穩健：年化÷回撤"
    max_n = c3.segmented_control("最多幾檔", [2, 3, 4], default=3, key="mix_n") or 3
    cands = DC.universe(cx["t"], cx["tr"], 504, min_amt=0.5, cap=14, must=INC.TW_CORE + INC.TW_DIV)
    if len(cands) < 3:
        st.info("有 2 年以上資料、成交量夠的 ETF 太少，暫時無法計算。")
        return
    obj, need = goals[goal]
    ak = f"{len(cx['amap'])}"
    res = etf_mix(BID, tuple(cands), obj, int(max_n), need, ak)
    cur, wf = res["cur"], res["wf"]
    if not cur:
        st.warning("在這個條件下找不到符合的組合（例如候選 ETF 的除息月份湊不滿 12 個月）。")
        return
    w = dict(sorted(cur["w"].items(), key=lambda kv: -kv[1]))
    st.session_state["mix_last_w"] = w
    cad = etf_cadences(BID, tuple(cands), ak)
    names = cx["names"]
    lab = [f"{c} {names.get(c, '')}" for c in w]
    o = wf.get("oos", {})
    b = wf.get("bench", {})
    e = wf.get("eq", {})
    left, right = st.columns([1, 1.35])
    with left:
        st.plotly_chart(donut(lab, [v * 100 for v in w.values()], center=f"{amount / 1e4:,.0f} 萬", height=270, dark=DARK), width="stretch",
                        theme=None, key="mix_donut", config={"displaylogo": False, "displayModeBar": False})
    rows = []
    for c, v in w.items():
        px = ui.ok(cx["close"].get(c)) and float(cx["close"][c])
        cd = cad.get(c, {})
        lots = amount * v / px / 1000 if px else np.nan
        nxt = cd.get("next")
        rows.append([f"<b>{c}</b> {ui.esc(names.get(c, ''))}", f"<b>{v:.0%}</b>", f"{amount * v:,.0f}", f"{lots:,.1f}" if ui.ok(lots) else "–",
                     ui.esc(cd.get("freq", "")) + (" <span class='kq-tag'>頻率變更</span>" if cd.get("changed") else ""),
                     "、".join(str(m) for m in cd.get("months", [])) or "–",
                     (f"{nxt:%m/%d}" + ("（公告）" if cd.get("next_src") == "公告" else "（預估）")) if nxt is not None else "–"])
    with right:
        st.markdown(ui.table(["ETF", "比重", "金額", "約幾張", "配息", "除息月", "下次除息"], rows, left=(0, 4)), unsafe_allow_html=True)
        st.markdown(ui.cards([
            ("近 2 年（挑選期）", ui.pct(cur["cagr"], 1, color=True), f"最大回撤 {ui.pct(cur['mdd'], 0)}"),
            ("前推驗證（樣本外 3 年）", ui.pct(o.get("cagr"), 1, color=True) if o else "–",
             f"0050 {ui.pct(b.get('cagr'), 1)}・候選等權 {ui.pct(e.get('cagr'), 1)}" if o else "資料不足"),
            ("每年贏 0050", f"{wf.get('beat', 0)}／{len(wf.get('segs', []))} 年", "樣本外逐年比"),
        ]), unsafe_allow_html=True)
    if o and b:
        good = o["cagr"] > b["cagr"]
        st.markdown("<div class='kq-verdict'>" + (
            f"用同一個方法每年重挑，過去 3 年樣本外年化 {o['cagr']:.1%}，{'贏' if good else '輸'} 0050 的 {b['cagr']:.1%}"
            f"、{'贏' if o['cagr'] > e.get('cagr', -9) else '輸'}候選等權的 {e.get('cagr', np.nan):.1%}。"
            + ("方法有用，但每年重挑的組合會變（看下方「每年挑到什麼」）。" if good else
               "→ 挑「過去最強」的組合不保證未來也最強；想要報酬最高，0050 這類大盤型當核心通常更好，配息 ETF 當現金流來源。"))
            + "</div>", unsafe_allow_html=True)
        st.plotly_chart(nav_figure({"最佳組合（樣本外）": o["nav"], "0050": b["nav"], "候選等權": e["nav"]}, height=230, log=False, dark=DARK),
                        width="stretch", theme=None, key="mix_nav", config={"displaylogo": False, "displayModeBar": False})
        with st.expander("每年挑到什麼（前推驗證明細）"):
            st.markdown(ui.table(["挑選期", "驗證期", "挑到的組合", "挑選期年化", "驗證期報酬", "0050", "等權"],
                                 [[g["train"], g["test"], "、".join(f"{k} {v:.0%}" for k, v in sorted(g["w"].items(), key=lambda kv: -kv[1])),
                                   ui.pct(g["in_cagr"], 1), ui.pct(g["oos_ret"], 1, color=True), ui.pct(g["bench_ret"], 1, color=True),
                                   ui.pct(g["eq_ret"], 1, color=True)] for g in wf["segs"]], left=(2,)), unsafe_allow_html=True)
    # ---- 每月入帳
    cal = DC.cash_calendar(w, amount, cx["dv"], cx["close"], cx["asof"])
    if len(cal):
        yr = float(cal.to_numpy().sum())
        st.markdown(ui.section("每月約入帳多少", f"依目前配息節奏與近 12 個月金額；一年約 {yr:,.0f} 元（現金殖利率 {yr / amount:.1%}），"
                                              f"有配息的月份 {int((cal.sum(axis=0) > 0).sum())}／12"), unsafe_allow_html=True)
        st.plotly_chart(cash_bars(cal, height=230, dark=DARK, names=names), width="stretch", theme=None, key="mix_cash",
                        config={"displaylogo": False, "displayModeBar": False})
        st.markdown(f"<div class='kq-muted'>{ui.esc(DC.nhi_note(cal))}入帳月＝除息後約 1 個月。配息不是額外的錢：除息當天股價會扣掉配息，"
                    "要看的是下方「本金＋配息」的合計。</div>", unsafe_allow_html=True)
    # ---- 本金＋配息（組合）
    start = cx["tr"].index[-min(756, len(cx["tr"]))]
    parts = []
    for c, v in w.items():
        pt = DC.principal_track(cx["tr"][c], DC.events(cx["dv"], c), cx["close"].get(c, np.nan), start, amount * v)
        if pt is not None:
            parts.append(pt)
    if parts and len(parts) == len(w):
        pt = sum(p.reindex(parts[0].index).ffill() for p in parts)
        sm = DC.principal_summary(pt, pd.DataFrame(columns=["date", "cash"]), amount)
        st.markdown(ui.section("本金＋配息（近 3 年，配息領現金不再投入）", ui.esc(DC.principal_verdict(sm))), unsafe_allow_html=True)
        st.plotly_chart(principal_figure(pt, height=240, dark=DARK), width="stretch", theme=None, key="mix_principal",
                        config={"displaylogo": False, "displayModeBar": False})
    st.markdown("<div class='kq-muted'>做法：候選＝有 2 年以上資料、日均成交 ≥0.5 億的國內股票型 ETF（含 0050、高股息、主動式）；每檔 10% 一格、單檔最多 60%；"
                "每日依比重再平衡的含息報酬（實際上每年調一次即可）。「月月配」用目前的除息月份判斷。只做試算，不進選股模型。</div>",
                unsafe_allow_html=True)
    etf_cash_rank_section(cx)


def etf_cash_rank_section(cx):
    """本金＋利息最高：同樣 10 萬元、配息領現金不再投入，期末本金＋累積配息排行；本金縮水＝配息吃本金。"""
    from kosto import divcal as DC
    from kosto import income as INC
    st.markdown(ui.section("本金＋配息最高", "同樣 10 萬元、配息領現金不再投入；本金一路變小＝配息有一部分是拿本金發，之後配息也會變少"),
                unsafe_allow_html=True)
    per = st.segmented_control("期間", ["1年", "3年", "5年"], default="3年", key="cash_rank_per") or "3年"
    n = {"1年": 252, "3年": 756, "5年": 1260}[per]
    tr = cx["tr"]
    if len(tr) <= n:
        n = len(tr) - 1
    start = tr.index[-n - 1]
    t = cx["t"]
    pool = t[(t["配息"].fillna(False).astype(bool) | t["ticker"].isin(INC.TW_CORE)) & t["type"].isin(["國內股票", "主動式"])
             & (t["成交額"].fillna(0) >= 0.3)]["ticker"].tolist()
    df = DC.rank_cash_mode(tr, cx["dv"], cx["close"], pool, start)
    if not len(df):
        st.markdown("<div class='kq-muted'>這段期間的資料不足。</div>", unsafe_allow_html=True)
        return
    rows = []
    for k, r in df.head(15).iterrows():
        rows.append([f"{k + 1}", f"<b>{r['ticker']}</b> {ui.esc(cx['names'].get(r['ticker'], ''))}", ui.pct(r["principal_ret"], 1, color=True),
                     f"{r['div']:,.0f}", f"<b>{r['total']:,.0f}</b>", ui.pct(r["cagr"], 1, color=True), f"{r['reinvest']:,.0f}",
                     "配息吃本金" if r["erosion"] else "本金成長"])
    st.markdown(ui.table(["#", "ETF", "本金變化", "領到配息", "本金＋配息", "年化", "配息再投入", "判斷"], rows, left=(1, 7)),
                unsafe_allow_html=True)
    st.markdown(f"<div class='kq-muted'>從 {start:%Y-%m-%d} 起；股價由含息淨值與證交所除息金額回推（含息淨值資料包涵蓋的期間）。"
                "上市較晚、期間內才有資料的不列入。「配息再投入」＝同期間含息總報酬（通常最高）。</div>", unsafe_allow_html=True)


def etf_calendar_section():
    """配息日曆：確切除息日與金額、頻率變更、下一次（公告／預估）、現在買何時領、除息後買會不會吃虧、本金＋配息。"""
    from kosto import divcal as DC
    from kosto.charts import div_timeline, principal_figure
    cx = etf_ctx()
    if cx is None:
        st.info("ETF 資料要等下一次每日更新後才有。")
        return
    st.markdown(ui.section("配息日曆", "證交所除息紀錄逐筆列出；頻率變了會標出來；下一次除息：證交所預告表有公告就用公告的日期與金額"),
                unsafe_allow_html=True)
    ann = cx["ann"]
    today = pd.Timestamp.now(tz="Asia/Taipei").tz_localize(None).normalize()
    if len(ann):
        up = ann[pd.to_datetime(ann["date"]) >= today].head(30)
        if len(up):
            st.markdown(ui.panel(f"證交所除權除息預告（ETF，{len(up)} 筆）", ui.table(
                ["除息日", "ETF", "每單位配息", "狀態"],
                [[f"{pd.Timestamp(r['date']):%m/%d}（{'一二三四五六日'[pd.Timestamp(r['date']).weekday()]}）", f"<b>{r['ticker']}</b> {ui.esc(r['name'])}",
                  f"{r['cash']:.4f} 元" if ui.ok(r["cash"]) else "–",
                  "日期、金額都已公告" if r["status"] == "已公告" else ("已公告日期，金額待公告" if r["status"] == "待公告" else ui.esc(r["status"]))]
                 for _, r in up.iterrows()], left=(1,))),
                unsafe_allow_html=True)
    else:
        st.markdown("<div class='kq-muted'>證交所除權除息預告表暫時讀不到；下一次除息先用過去節奏推估。</div>", unsafe_allow_html=True)
    t = cx["t"]
    pool = t[t["配息"].fillna(False).astype(bool) & ~t["type"].isin(["槓桿反向", "期貨商品"]) & (t["成交額"].fillna(0) >= 0.1)]
    pool = pool.sort_values("成交額", ascending=False)
    q = st.text_input("找 ETF（代號或名稱，空白＝成交量前 30 檔配息 ETF）", key="cal_q")
    if q:
        pool = t[t["ticker"].str.contains(q, case=False) | t["name"].str.contains(q, case=False)]
    codes = tuple(pool["ticker"].head(30))
    cad = etf_cadences(BID, codes, f"{len(cx['amap'])}")
    rows, mrows = [], []
    for c in codes:
        cd = cad[c]
        px = cx["close"].get(c)
        nxt = cd.get("next")
        rec = " → ".join(f"{x:.3f}" for _, x in cd["recent"][-4:])
        yl = cd["ttm"] / float(px) if ui.ok(px) and float(px) > 0 else np.nan
        nx = ((f"<b>{nxt:%Y-%m-%d}</b>" + (f" {cd['next_cash']:.3f}元" if ui.ok(cd.get("next_cash")) and cd["next_src"] == "公告" else "")
               + ("<span class='kq-tag'>公告</span>" if cd["next_src"] == "公告" else "<span class='kq-sub'> 預估</span>"))
              if nxt is not None else "–")
        freq = ui.esc(cd["freq"]) + (f"<br><span class='kq-tag'>{cd['change_at']:%Y-%m} 起由{ui.esc(cd['change_from'])}改</span>" if cd["changed"] else "")
        rows.append([f"<span style='white-space:nowrap'><b>{c}</b> {ui.esc(cx['names'].get(c, ''))}</span>", freq,
                     ("每月" if len(cd["months"]) == 12 else "、".join(str(m) for m in cd["months"])) or "–",
                     (f"{cd['last_date']:%Y-%m-%d}<br><span class='kq-sub'>{cd['last']:.3f} 元</span>" if cd["last_date"] is not None else "–"),
                     rec or "–", f"{cd['ttm']:.3f}" + (f"<br><span class='kq-sub'>{yl:.1%}</span>" if ui.ok(yl) else ""), nx,
                     (f"{cd['days_to']} 天" if cd["days_to"] >= 0 else "<span class='kq-sub'>已過預估日</span>") if cd.get("days_to") is not None else "–"])
        mrows.append(ui.mcard(f"<span class='kq-cd'>{c}</span><span class='nm'>{ui.esc(cx['names'].get(c, ''))}</span>",
                              f"{ui.esc(cd['freq'])}", month_grid(cd["months"], nxt), ui.esc(DC.cadence_text(cd))))
    st.markdown(ui.resp(ui.table(["ETF", "目前頻率", "除息月", "最近一次", "近 4 次金額（元）", "近 12 月（元／殖利率）", "下次除息", "距今"],
                                 rows, left=(0, 1, 4)), "".join(mrows)), unsafe_allow_html=True)
    if not codes:
        return
    pick = st.selectbox("看單一 ETF 的配息明細", [f"{c} {cx['names'].get(c, '')}" for c in codes], key="cal_pick")
    c = pick.split(" ")[0]
    cd = cad[c]
    ev = DC.events(cx["dv"], c)
    st.markdown(f"<div class='kq-verdict'><b>{c} {ui.esc(cx['names'].get(c, ''))}</b>：{ui.esc(DC.cadence_text(cd))}<br>"
                f"{ui.esc(DC.buy_hint(cd, today))}</div>", unsafe_allow_html=True)
    a, b_ = st.columns([1.6, 1])
    with a:
        st.plotly_chart(div_timeline(ev, cd.get("next"), cd.get("next_cash"), cd.get("change_at"), height=220, dark=DARK), width="stretch",
                        theme=None, key="cal_tl", config={"displaylogo": False, "displayModeBar": False})
    with b_:
        st.markdown("<div class='kq-muted' style='margin:4px 0'>目前的除息月份（藍框＝下一次）</div>" + month_grid(cd["months"], cd.get("next")),
                    unsafe_allow_html=True)
        by = ev.groupby(pd.DatetimeIndex(ev["date"]).year)["cash"].agg(["sum", "count"]) if len(ev) else pd.DataFrame()
        if len(by):
            st.markdown(ui.table(["年", "每單位配息合計", "次數"], [[str(y), f"{r['sum']:.3f}", f"{int(r['count'])}"] for y, r in by.iterrows()]),
                        unsafe_allow_html=True)
    # ---- 除息後買進會不會吃虧（事件研究）
    st_one = DC.ex_study(cx["tr"][c], cx["tr"].get("0050"), list(ev["date"]))
    pool_codes = [x for x in pool["ticker"].head(30) if x != "0050"]
    st_all = etf_pooled_study(BID, tuple(pool_codes))
    st.markdown(ui.section("剛除息完買，會不會不划算？", "除息當天股價扣掉配息，含息報酬不受影響；用歷史資料檢驗除息後買進的表現（扣 0050 同期）"),
                unsafe_allow_html=True)
    st.markdown(ui.table(["樣本", "除息後 20 日", "除息後 60 日", "除息前 20 日（先漲？）", "次數"], [
        [f"{c} 自己", ui.pct(st_one.get("post20"), 2, color=True), ui.pct(st_one.get("post60"), 2, color=True), ui.pct(st_one.get("pre"), 2, color=True),
         f"{st_one.get('n', 0)}"],
        [f"成交量前 {len(pool_codes)} 檔配息 ETF 合計", ui.pct(st_all.get("post20"), 2, color=True), ui.pct(st_all.get("post60"), 2, color=True),
         ui.pct(st_all.get("pre"), 2, color=True), f"{st_all.get('post60_n', 0)}"]], left=(0,)), unsafe_allow_html=True)
    st.markdown(f"<div class='kq-muted'>{ui.esc(DC.study_verdict(st_all if st_all.get('post60_n', 0) > st_one.get('post60_n', 0) else st_one))}</div>",
                unsafe_allow_html=True)
    # ---- 本金＋配息（單檔）
    tr = cx["tr"][c].dropna()
    if len(tr) > 30:
        start = tr.index[-min(756, len(tr))]
        pt = DC.principal_track(cx["tr"][c], ev, cx["close"].get(c, np.nan), start, 100_000)
        sm = DC.principal_summary(pt, ev)
        if pt is not None:
            st.markdown(ui.section(f"10 萬元買 {c}：本金＋配息（{start:%Y-%m} 起，配息領現金）", ui.esc(DC.principal_verdict(sm))), unsafe_allow_html=True)
            st.plotly_chart(principal_figure(pt, height=230, dark=DARK), width="stretch", theme=None, key="cal_principal",
                            config={"displaylogo": False, "displayModeBar": False})


@st.cache_data(show_spinner=False, max_entries=8)
def etf_pooled_study(bid, codes: tuple) -> dict:
    from kosto import divcal as DC
    cx = etf_ctx()
    return DC.pooled_study(cx["tr"], cx["tr"].get("0050"), cx["dv"], list(codes))


def etf_holdings_section(default=None):
    """成分股：一檔 ETF 的持股與比重（圓餅＋清單），以及組合穿透（實際買到哪些股票、重疊多少）。"""
    from kosto import holdings as HD
    from kosto.charts import donut
    cx = etf_ctx()
    if cx is None:
        st.info("ETF 資料要等下一次每日更新後才有。")
        return
    st.markdown(ui.section("ETF 成分股與比重", "資料：MoneyDJ 理財網「全部持股」（投信每日公布，約前一個交易日）；每天更新一次"), unsafe_allow_html=True)
    t = cx["t"]
    qe = str(st.query_params.get("e", "")).upper()                       # 從排行點「」過來：?tab=holdings&e=0056
    opts = list(dict.fromkeys([c for c in [qe] + list(default or []) if c in cx["names"]]
                              + t.sort_values("成交額", ascending=False)["ticker"].head(40).tolist()))
    day = f"{pd.Timestamp.now(tz='Asia/Taipei'):%Y%m%d}"
    a, b = st.columns([1, 1])
    pick = a.selectbox("ETF", [f"{c} {cx['names'].get(c, '')}" for c in opts], key="hold_pick")
    typed = b.text_input("或輸入代號", key="hold_code").strip().upper()
    code = typed or pick.split(" ")[0]
    h = etf_holdings(code, day)
    rows = h.get("rows")
    if rows is None or not len(rows):
        st.warning(f"{code} 的成分股暫時讀不到（{ui.esc(h.get('err', '')) or '來源沒有資料'}）。債券、期貨型 ETF 可能沒有個股持股。")
    else:
        stocks = rows[rows["kind"] == "股票"]
        labels, vals = HD.top_slices(rows, 10)
        l1, l2 = st.columns([1, 1.3])
        with l1:
            st.plotly_chart(donut(labels, vals, center=f"{code}<br>{len(stocks)} 檔", height=300, dark=DARK), width="stretch", theme=None,
                            key="hold_donut", config={"displaylogo": False, "displayModeBar": False})
        with l2:
            top = rows.head(15)
            st.markdown(bars_html([((f"<a href='./stock?s={r['code']}' target='_self'>{r['code']}</a> " if r["kind"] == "股票" else "")
                                    + ui.esc(r["name"]), r["weight"]) for _, r in top.iterrows()]), unsafe_allow_html=True)
            st.markdown(f"<div class='kq-muted' style='margin-top:6px'>資料日期 {ui.esc(h.get('asof') or '–')}｜共 {len(rows)} 項（個股 {len(stocks)} 檔）｜"
                        f"前十大合計 {rows['weight'].head(10).sum():.1f}%｜來源：{ui.esc(h.get('src', 'MoneyDJ'))}</div>", unsafe_allow_html=True)
        with st.expander(f"{code} 全部持股（{len(rows)} 項）"):
            st.markdown(ui.table(["#", "名稱", "比重", "持有股數／口數", "類別"],
                                 [[f"{k + 1}", (f"<b>{r['code']}</b> " if r["code"] else "") + ui.esc(r["name"]), f"{r['weight']:.2f}%",
                                   f"{r['shares']:,.0f}" if ui.ok(r["shares"]) else "–", ui.esc(r["kind"])] for k, r in rows.iterrows()], left=(1,)),
                        unsafe_allow_html=True)
    # ---- 組合穿透
    st.markdown(ui.section("組合穿透：實際買到哪些股票", "多檔 ETF 合起來，每一檔股票占整個組合多少；重疊越多，分散效果越差"), unsafe_allow_html=True)
    pre = ", ".join(f"{c}:{int(round(v * 100))}" for c, v in (st.session_state.get("mix_last_w") or {}).items()) or "0050:40, 0056:30, 00878:30"
    txt = st.text_input("代號:比重(%)，用逗號分開", value=pre, key="lt_txt")
    w = parse_holdings(txt)
    if w:
        hold = {c: etf_holdings(c, day) for c in list(w)[:6]}
        lt = HD.lookthrough(hold, w)
        if len(lt):
            top = lt.head(12)
            rest = max(100 - float(top["weight"].sum()), 0)
            labs = [f"{r['code']} {r['name']}".strip() for _, r in top.iterrows()] + (["其他"] if rest > 0.1 else [])
            l1, l2 = st.columns([1, 1.3])
            with l1:
                st.plotly_chart(donut(labs, top["weight"].tolist() + ([rest] if rest > 0.1 else []), center="穿透", height=300, dark=DARK),
                                width="stretch", theme=None, key="lt_donut", config={"displaylogo": False, "displayModeBar": False})
            with l2:
                codes = [c for c in w if len((hold.get(c) or {}).get("rows", [])) > 0]
                ov = [[f"{x}＋{y}", f"{HD.overlap(hold[x]['rows'], hold[y]['rows']):.0f}%"] for i, x in enumerate(codes) for y in codes[i + 1:]]
                st.markdown(bars_html([((f"<a href='./stock?s={r['code']}' target='_self'>{r['code']}</a> " if r["code"] else "") + ui.esc(r["name"]),
                                        r["weight"]) for _, r in lt.head(10).iterrows()]),
                            unsafe_allow_html=True)
                if ov:
                    st.markdown(ui.table(["兩兩重疊（同一檔股票取較小比重加總）", "重疊度"], ov, left=(0,)), unsafe_allow_html=True)


def etf_boards_section():
    """v3.51.0（RC17 6.4）先問要什麼：資產變大，還是每年有現金。兩個目的兩張榜，不混成一個分數。"""
    from kosto import etfboards as EB
    from kosto import etfscore as ES
    tr, tb = ES.frame(B)
    if tr.empty or tb.empty:
        st.info("ETF 淨值資料要等每日研究更新後才有。")
        return
    goal = st.segmented_control("你要什麼", ["資產成長", "每年有現金", "自己挑幾檔比"], default="資產成長", key="eb_goal") or "資產成長"
    f = lambda v, d=1, c=True: ui.pct(v, d, color=c) if v is not None and ui.ok(v) else "–"             # noqa: E731
    if goal == "資產成長":
        cats = [c for c in EB.CATS if (tb["cat"] == c).any()]
        a, b = st.columns([3, 1])
        cat = a.segmented_control("類別", cats, default=cats[0], key="eb_cat") or cats[0]
        yr = b.segmented_control("看幾年", [1, 3, 5], default=3, format_func=lambda y: f"{y} 年", key="eb_yr") or 3
        d = EB.growth(tr, tb, cat, yr)
        if d.empty:
            st.info("這一類還沒有資料。")
            return
        rows, ph = [], []
        for i, r in enumerate(d.head(20).to_dict("records"), 1):
            nm = f"<span class='cd'>{r['ticker']}</span><span class='nm'>{ui.esc(r['name'][:12])}</span>"
            ann = f(r["cagr"]) if r["full"] else f"{f(r['total'])}<span class='sub'>（只有 {r['days']} 日，不年化）</span>"
            heal = f"{r['recover']} 日" + ("" if r["healed"] else "，還沒回來")
            rows.append([str(i) if r["full"] else "–", nm, ann, f(r["vs_peer"]), f(r["vs_0050"]), f"{r['vol']:.0%}" if ui.ok(r["vol"]) else "–", f(r["mdd"], 0), heal, f"{r['amount']:,.1f}" if ui.ok(r["amount"]) else "–"])
            ph.append(ui.mcard(f"<span class='rk'>{i if r['full'] else '–'}</span>{nm}", ann, f"同類平均差 {f(r['vs_peer'])}｜0050 差 {f(r['vs_0050'])}", f"最深跌 {f(r['mdd'], 0)}，{heal}"))
        st.markdown(ui.resp(ui.table(["名次", "ETF", f"近 {yr} 年含息年化", "累積比同類平均", "累積比 0050", "波動", "最深跌", "跌下去到回來", "日均成交（億）"], rows, left=(1,)), "".join(ph)), unsafe_allow_html=True)
        st.caption("含息再投資，基金費用已經反映在淨值，不再扣一次；沒有扣你自己的買賣手續費與稅。上市不滿的只列有的日子，不排名、不年化。債券、海外股票不拿 0050 比：匯率、存續期間、收盤時間都不一樣。追蹤差、買賣價差、折溢價公開資料不完整，沒有就不寫。")
    elif goal == "每年有現金":
        d = EB.cash(tr, tb, B.meta.get("etf_divs") or [])
        if d.empty:
            st.info("還沒有配息紀錄。")
            return
        rows, ph = [], []
        for r in d.head(25).to_dict("records"):
            nm = f"<span class='cd'>{r['ticker']}</span><span class='nm'>{ui.esc(r['name'][:12])}</span>"
            warn = " " + ui.tag("配息部分來自股價下跌", "hot") if r["eaten"] else ""
            rows.append([nm, f"{r['paid']:.3f} 元", f"{r['times']} 次", f"{r['low']:.0%}", f(r["yield"], 1, False), f(r["price"]), f"<b>{f(r['total'])}</b>" + ("" if r["full"] else "<span class='sub'>（不滿一年）</span>"), f(r["vs_0050"]) + warn])
            ph.append(ui.mcard(nm, f"<b>{f(r['total'])}</b><small>含息總報酬</small>", f"配 {r['paid']:.3f} 元／{r['times']} 次｜現金率 {f(r['yield'], 1, False)}", f"股價 {f(r['price'])}{warn}"))
        st.markdown(ui.resp(ui.table(["ETF", "近一年每單位配息", "次數", "最低一次占平均", "配息 ÷ 現價", "股價變化", "含息總報酬", "比 0050"], rows, left=(0, 7)), "".join(ph)), unsafe_allow_html=True)
        st.caption(f"依含息總報酬排，不依殖利率：配得多但股價跌更多，錢沒有變多。配息來源（股利、資本利得、收益平準金）：{EB.UNKNOWN}。配息要繳所得稅；單次領到 2 萬元以上另扣 2.11% 二代健保。")
    else:
        names = {t: f"{t} {tb.at[t, 'name']}" for t in tb.index}
        dft = [t for t in ("0050", "0056", "00878") if t in names][:3]
        cs = st.multiselect("挑兩到四檔", list(names), default=dft, format_func=names.get, max_selections=4, key="eb_cmp")
        x = EB.compare(tr, cs)
        if x["rows"]:
            st.markdown(ui.table(["ETF", "共同期間累積", "年化", "波動", "最深跌", "最長修復"], [[ui.esc(names[r["ticker"]]), f(r["total"]), f(r["cagr"]) if r["cagr"] is not None else "不滿一年", f(r["vol"], 0, False), f(r["mdd"], 0), f"{r['recover']} 日"] for r in x["rows"]], left=(0,)), unsafe_allow_html=True)
        (st.caption if x["ok"] else st.info)(ui.esc(x["text"]) + (f"（{x['from']}～{x['to']}）" if x["days"] else "") + "。")


def etf_rank_section(show):
    """ETF 排行：大盤型／配息／不配息／債券／槓桿反向／全部搜尋 合成一個分頁（原本 6 個分頁）。"""
    from kosto import etf as etflib
    t = etf_table(BID)
    kinds = ["大盤型（核心）", "配息", "不配息", "債券", "槓桿反向", "全部／搜尋"]
    k = st.segmented_control("類別", kinds, default=kinds[0], key="etf_kind") or kinds[0]
    if k == kinds[0]:
        st.markdown("<div class='kq-muted'>和 0050 走勢幾乎同步（近一年日報酬相關係數 ≥0.95）的國內股票型 ETF：最適合當「核心」長期持有，"
                    "差別主要在費用、配息方式與追蹤誤差。</div>", unsafe_allow_html=True)
        show(etflib.picks(t, "大盤型", 12), "core")
    elif k == kinds[1]:
        st.markdown("<div class='kq-muted'>提醒：近年報酬最高的多是半導體／科技主題 ETF，和 0050（台積電權重最大）高度重疊、波動也大；"
                    "可以當衛星，不建議取代大盤型核心。高股息 ETF 在下跌時通常跌得較少。配息是真的嗎、換成總報酬贏不贏 0050 → 看「存股配息檢驗」。</div>",
                    unsafe_allow_html=True)
        show(etflib.picks(t, "配息", 15), "div")
    elif k == kinds[2]:
        show(etflib.picks(t, "不配息", 15), "nodiv")
    elif k == kinds[3]:
        show(etflib.picks(t, "債券", 10), "bond")
    elif k == kinds[4]:
        st.markdown("<div class='kq-warn'>槓桿／反向 ETF 每天重設倍數，長期持有會有「波動耗損」，報酬不等於指數的 2 倍；"
                    "大跌時回撤可達 50% 以上。只適合短線、看對方向時使用，不列入配置建議。</div>", unsafe_allow_html=True)
        show(etflib.picks(t, "槓桿反向", 10, min_amt=0.0), "lev")
    else:
        q = st.text_input("搜尋代號或名稱（例：0056、高股息、美國）", key="etf_q")
        x = t.copy()
        if q:
            x = x[x["ticker"].str.contains(q, case=False) | x["name"].str.contains(q, case=False)]
        show(x.head(40), "all")


def page_etf():
    from kosto import etf as etflib
    from kosto import market as mklib
    header()
    data_strip(("price", "etf"))
    t = etf_table(BID)
    if t.empty:
        st.info("ETF 資料將在下一次每日更新後開始累積：最新日期優先，約 1 個晚上有近 1 年報酬、4 個晚上補滿 5 年。")
        return
    st.markdown(f"<div class='kq-muted'>資料至 {B.meta.get('etf_asof', '')}｜上市＋上櫃 ETF {len(t)} 檔｜"
                "排除：上市未滿 1 年、近 60 日平均成交金額 < 0.1 億；槓桿反向、期貨商品型另列（不列入建議）</div>", unsafe_allow_html=True)
    tnames = ["兩張榜", "最佳組合", "配息日曆", "成分股", "ETF 排行", "存股配息檢驗", "核心＋衛星配置", "修正期怎麼選"]
    qt = st.query_params.get("tab")                                     # v3.30 分頁整理：7 個（原 9 個，排行合成一個）
    dflt = "存股配息檢驗" if st.query_params.get("tab") == "income" else {"best": "最佳組合", "calendar": "配息日曆",
                                                                        "holdings": "成分股", "rank": "ETF 排行"}.get(qt)
    tabs = dict(zip(tnames, st.tabs(tnames, default=dflt)))
    with tabs["兩張榜"]:
        safe_block("兩張榜", etf_boards_section)                        # v3.51.0 資產成長、現金流分開排
    with tabs["最佳組合"], KY.chapters("best", 2):
        etf_best_section()
    with tabs["配息日曆"]:
        etf_calendar_section()
    with tabs["成分股"]:
        etf_holdings_section(default=list((st.session_state.get("mix_last_w") or {}).keys()))
    with tabs["修正期怎麼選"]:
        etf_correction_section()
    with tabs["存股配息檢驗"], KY.chapters("income", 2):
        income_section()

    def show(x: pd.DataFrame, key: str):
        if x.empty:
            st.markdown("<div class='kq-muted'>沒有符合條件的 ETF。</div>", unsafe_allow_html=True)
            return
        rows, mrows = [], []
        for k, (_, r) in enumerate(x.iterrows(), 1):
            nm = (f"<b>{r['ticker']} {ui.esc(r['name'])}</b> <a href='./etf?tab=holdings&e={r['ticker']}' target='_self' "
                  "title='看成分股與比重' style='text-decoration:none'></a>")
            rows.append([f"{k}", nm, ui.esc(r["type"]), ui.pct(r["長期年化"], 1, color=True) + f"<span class='kq-muted'> {r['長期依據']}</span>",
                         ui.pct(r["1月"], 1, color=True), ui.pct(r["3月"], 1, color=True), ui.pct(r["6月"], 1, color=True),
                         ui.pct(r["1年"], 1, color=True), ui.pct(r["3年"], 1, color=True), ui.pct(r["5年"], 1, color=True),
                         (ui.pct(r["殖利率"], 1, sign=False) + f" {ui.esc(r['頻率'])}") if r["配息"] else ui.esc(r["頻率"]),
                         ui.pct(r["波動"], 0, sign=False), ui.pct(r["最大回撤"], 0), f"{r['成交額']:,.1f}" if ui.ok(r["成交額"]) else "–"])
            mrows.append(ui.mcard(f"<span class='nm'>{k}. {r['ticker']} {ui.esc(r['name'])}</span>",
                                  ui.pct(r["長期年化"], 1, color=True),
                                  f"1月 {ui.pct(r['1月'], 1, color=True)}｜3月 {ui.pct(r['3月'], 1, color=True)}｜1年 {ui.pct(r['1年'], 1, color=True)}｜3年年化 {ui.pct(r['3年'], 1, color=True)}",
                                  f"{ui.esc(r['type'])}｜{ui.esc(r['頻率'])}" + (f" 殖利率 {ui.pct(r['殖利率'], 1, sign=False)}" if r["配息"] else "")
                                  + f"｜回撤 {ui.pct(r['最大回撤'], 0)}"))
        st.markdown(ui.resp(ui.table(["#", "ETF", "類型", "長期年化", "1月", "3月", "6月", "1年", "3年年化", "5年年化", "殖利率／頻率",
                                      "波動", "最大回撤", "成交額(億)"], rows, left=(1, 2)), "".join(mrows)), unsafe_allow_html=True)
        sel = x["ticker"].head(5).tolist()
        tr = etf_tr(BID)
        if not tr.empty and sel:
            yrs = st.segmented_control("走勢", ["1年", "3年", "5年"], default="1年", key=f"etf_rng_{key}") or "1年"
            n = {"1年": 252, "3年": 756, "5年": 1260}[yrs]
            cols = [c for c in sel + (["0050"] if "0050" not in sel else []) if c in tr]
            seg = tr[cols].iloc[-n:]
            navs = {f"{c} {etf_name(c)}": seg[c] / seg[c].dropna().iloc[0] for c in cols if seg[c].notna().sum() > 20}
            from kosto.charts import nav_figure
            st.plotly_chart(nav_figure(navs, height=300, log=False, dark=DARK), width="stretch", theme=None, key=f"etf_nav_{key}",
                            config={"displaylogo": False, "displayModeBar": False})

    with tabs["ETF 排行"]:
        etf_rank_section(show)
    with tabs["核心＋衛星配置"]:
        cap0 = model_cap()                                                # v3.50.0 比例只看停用與試行的上限，不再用風險屬性推
        mix = None
        hb = (RES or {}).get("horizons", {}).get("mid") if RES else None
        if hb is not None and isinstance(hb.get("mix"), pd.DataFrame):
            mix = hb["mix"]
        g0 = cap_state().get("mid") or {}
        st.markdown(ui.cards([("因模型此刻可以新增", f"{cap0:.0%}", "證據最多給 5%；再往上要另外核准、滿 60 筆真實成交"),
                              ("還差哪一關", ui.esc(g0.get("gap") or "都過了"), "<a href='./validate' target='_self'>模型驗證 → 停用與試行</a>"),
                              ("0050 在這裡的角色", "比較用", "既有持倉沒有調整；模型沒有證據，不等於建議把錢全放 0050")]),
                    unsafe_allow_html=True)
        st.markdown("<div class='kq-muted' style='margin:10px 0 4px'><b style='color:var(--strong)'>不同比例，過去會怎樣</b>（歷史回測，只說明風險怎麼變，不是建議比例）</div>", unsafe_allow_html=True)
        if mix is not None and len(mix):
            rows = [[ui.esc(r["組合"]), ui.pct(r.get("oos_cagr"), 1, color=True), ui.pct(r.get("oos_mdd"), 1), f"{r.get('oos_sharpe', np.nan):.2f}",
                     ui.pct(r.get("holdout_cagr"), 1, color=True)] for _, r in mix.iterrows()]
            st.markdown(ui.table(["0050 核心＋中線模型（回測 2021 起）", "年化", "最大回撤", "Sharpe", "近一年"], rows, left=(0,)), unsafe_allow_html=True)
        st.markdown("<div class='kq-muted'>ETF 當核心就長期持有，不需要擇時。配息與不配息的總報酬比較看「年化」即可；"
                    "配息另有所得稅與二代健保補充保費（單次 ≥2 萬元扣 2.11%），在意的話優先不配息或低配息。</div>", unsafe_allow_html=True)
        st.markdown("<div class='kq-muted'>ETF 是一籃子股票、不用換股；選股模型是每週換股的 8 檔組合。把它們放在一起比，只能比「同一段時間的報酬與風險」：</div>",
                    unsafe_allow_html=True)
        rows = []
        for h in HORIZON_KEYS:
            ph = phase_stats(h)
            if ph:
                rows.append([f"<b>選股模型・{HZ[h]}</b>（回測）", ui.pct(ph["近一年_平均"], 1, color=True), ui.pct(ph["樣本外年化_平均"], 1, color=True) + "（2021 起）",
                             ui.pct(ph["最大回撤_平均"], 0), "每週換股、交易成本已扣"])
        for _, r in pd.concat([etflib.picks(t, "配息", 3), etflib.picks(t, "不配息", 3)]).iterrows():
            rows.append([f"{r['ticker']} {ui.esc(r['name'])}", ui.pct(r["1年"], 1, color=True), ui.pct(r["3年"], 1, color=True) + "（近 3 年）",
                         ui.pct(r["最大回撤"], 0), "買進持有、含息"])
        st.markdown(ui.table(["標的", "近一年", "年化", "最大回撤", "說明"], rows, left=(0, 4)), unsafe_allow_html=True)
        st.markdown("<div class='kq-muted'>模型的回測年化較高，但那段歷史大多已經看過；2019–2020（研究沒用到的期間）輸 0050，上線後的真實名單也還沒過檢查點。"
                    "要不要持有 ETF、放多少，是你自己的配置決定，不是模型的輸出。</div>", unsafe_allow_html=True)


@st.cache_data(ttl=6 * 3600, show_spinner=False, max_entries=4)
def us_income(day: str) -> dict:
    """v3.27 美股 ETF（10 年日線、還原收盤）＋美元兌台幣：台幣計價、扣 30% 股利預扣稅的累積指數。每天抓一次（失敗就回傳空的）。"""
    from kosto import income as INC
    raw = INC.fetch_us([s for s, _ in INC.US] + [INC.FX])
    fx = raw.get(INC.FX, pd.DataFrame()).get("close") if INC.FX in raw else None
    out = {}
    for sym, nm in INC.US:
        if sym in raw:
            idx = INC.us_index(raw[sym], fx)
            out[sym] = {"twd": idx if fx is not None and len(idx) else pd.Series(dtype=float), "usd": INC.us_index(raw[sym], None),
                        "gross": (raw[sym]["adj"] / raw[sym]["adj"].iloc[0]), "name": nm}
    return {"etf": out, "fx": float(fx.dropna().iloc[-1]) if fx is not None and len(fx.dropna()) else np.nan}


def income_live_prices(codes: list) -> dict:
    """盤中用證交所即時價（約 5 秒延遲），其他時間用研究資料的收盤。"""
    t = etf_table(BID)
    out = {r["ticker"]: float(r["close"]) for _, r in t.iterrows() if r["ticker"] in codes and ui.ok(r.get("close"))}
    if is_live_time() and len(t):
        bd = {r["ticker"]: r.get("board") or "TWSE" for _, r in t.iterrows()}
        chs = tuple(channel(c, bd.get(c, "TWSE")) for c in codes if c in bd)
        q, _ = live_quotes(chs) if chs else (pd.DataFrame(), "")
        for _, r in (q.iterrows() if len(q) else []):
            k = str(r["ticker"])
            if ui.ok(r.get("price")) and (k not in out or abs(float(r["price"]) / out[k] - 1) <= 0.11):   # 漲跌幅限制 10%：離譜的報價不用
                out[k] = float(r["price"])
    return out


def parse_holdings(txt: str) -> dict:
    """「0056:10, 00878:20」→ {代號: 張數}；只有代號 → 1 張。"""
    out = {}
    for part in str(txt or "").replace("，", ",").replace("、", ",").replace("：", ":").split(","):
        p = part.strip()
        if not p:
            continue
        code, _, q = p.partition(":")
        try:
            out[code.strip().upper()] = float(q) if q.strip() else 1.0
        except ValueError:
            continue
    return out


def claim_html(c: dict, preset: dict | None = None) -> str:
    """說法檢驗結果：每檔一列＋合計＋白話結論。"""
    rows = []
    for r in c["rows"]:
        rows.append([f"<b>{ui.esc(r['ticker'])}</b> {ui.esc(r['name'])}", f"{r['lots']:,.1f}", ui.num(r["price"], 2),
                     f"{r['value'] / 1e4:,.1f}" if ui.ok(r["value"]) else "–",
                     "、".join(str(m) for m in r["months"]) or "–",
                     (f"{ui.num(r['last'], 3)}（{ui.esc((r['last_date'] or '')[5:])}）" if ui.ok(r["last"]) else "–"),
                     f"{ui.num(r['sum12'], 3)}（{r['n12']} 次）", f"{r['cash12'] / 1e4:,.1f}", f"{r['run'] / 1e4:,.1f}",
                     ui.pct(r["yield12"], 1, sign=False), ui.pct(r["run_yield"], 1, sign=False)])
    h = ui.table(["ETF", "張數", "價格", "市值（萬）", "除息月", "最近一次（日期）", "近 12 月每單位", "近 12 月實領（萬）",
                  "最近一次 × 次數（萬／年）", "近 12 月殖利率", "最近一次年化"], rows, left=(0, 4))
    h += ui.cards([("近 12 個月實領・平均每月", f"{c['m12']:,.0f} 元", f"一年 {c['cash12'] / 1e4:,.1f} 萬"),
                   ("用最近一次年化・每月", f"{c['mrun']:,.0f} 元", "社群說法常用這個"),
                   ("現在市值", f"{c['value'] / 1e4:,.1f} 萬", f"現金殖利率 {ui.pct(c['y_value'], 1, sign=False)}"),
                   ("入帳月份", "月月有" if c["every_month"] else f"{len(c['pay_months'])} 個月", "、".join(str(m) for m in c["pay_months"]) + " 月")])
    if preset and preset.get("claim_text"):
        h += f"<div class='kq-muted' style='margin-top:6px'>說法：「{ui.esc(preset['claim_text'])}」</div>"
    h += "<div class='kq-verdict'>" + "<br>".join(ui.esc(x) for x in c["verdict"]) + "</div>"
    return h


def income_compare_html(df: pd.DataFrame, amount: float) -> str:
    rows = []
    for k, r in df.iterrows():
        cash = (f"{r['cash'] / 1e4:,.2f} 萬（股價部分 {r['price_value'] / 1e4:,.2f} 萬）" if ui.ok(r.get("cash")) else "–")
        late = "<span class='kq-muted'>（上市較晚，期間較短）</span>" if r.get("late") else ""
        rows.append([str(k + 1), f"<b>{ui.esc(r['key'])}</b> {ui.esc(r['name'])}{late}", ui.esc(r["group"]),
                     f"<b>{r['final'] / 1e4:,.2f} 萬</b>", ui.pct(r["ret"], 1, color=True), ui.pct(r["cagr"], 1, color=True),
                     ui.pct(r["mdd"], 1), cash, f"{ui.esc(r['start'])}～{ui.esc(r['end'][5:])}"])
    return ui.table(["#", "標的", "類別", f"{amount / 1e4:,.0f} 萬變成", "總報酬", "年化", "最大回撤", "配息領現金時：其中現金", "期間"],
                    rows, left=(1, 2, 7))


def income_section():
    """v3.27 存股配息檢驗：社群說法（月月配、880 萬月領 16～20 萬）是不是真的；同樣 10 萬元台股 ETF、0050、選股模型、美股 ETF 誰賺最多。"""
    from kosto import income as INC
    from kosto import review as rv
    st.markdown(ui.section("存股配息檢驗・同樣 10 萬元比一比", "配息是真的嗎？換成總報酬贏不贏 0050、選股模型、美股 ETF？（只做試算，不進選股模型）"),
                unsafe_allow_html=True)
    st.markdown(KY.strip([("配息不是多賺的", "除息當天股價就扣掉，要看含息總報酬"), ("0050 約兩倍", "近 3 年總報酬，和高股息三本柱比"), ("配息會下修", "今年的高配息七、八成是賣股票的資本利得")])
                + KY.fold(f"<b>先說結論</b>：{ui.esc(rv.V327_NOTE)}", "完整說明"), unsafe_allow_html=True)
    t = etf_table(BID)
    tr = etf_tr(BID)
    dv = INC.divs_frame(B.meta)
    asof = pd.Timestamp(B.meta.get("etf_asof") or (tr.index[-1] if len(tr) else B.sig_dates[-1]))
    div_from = B.meta.get("etf_div_from") or str((asof - pd.Timedelta(days=800)).date())
    if t.empty or tr.empty:
        st.info("ETF 資料要等下一次每日更新後才有（研究資料包沒有 ETF 含息淨值）。")
        return

    def compare():
        # ---------------------------------------------------------------- 3. 同樣 10 萬元（v3.57.0 移到最前面：先看總報酬）
        st.markdown(ui.section("同樣 10 萬元，誰變最多？", "台股 ETF、0050、選股模型、美股 ETF"), unsafe_allow_html=True)
        c1, c2 = st.columns([2, 1])
        per = c1.segmented_control("期間", list(INC.PERIODS), default="3年", key="inc_per") or "3年"
        amount = float(c2.number_input("金額（元）", min_value=10_000, value=100_000, step=10_000, key="inc_amt"))
        base = tr["0050"].dropna() if "0050" in tr else tr.iloc[:, 0].dropna()
        n = INC.PERIODS[per]
        start = base.index[max(0, len(base) - 1 - n)]
        names = {r["ticker"]: r["name"] for _, r in t.iterrows()}
        nav = ((RES or {}).get("beat0050") or {}).get("nav")
        model = nav["R2"] if isinstance(nav, pd.DataFrame) and "R2" in nav else None
        us = us_income(str(pd.Timestamp.now(tz="Asia/Taipei").date()))
        us_idx = {s: (v["twd"], v["name"]) for s, v in (us.get("etf") or {}).items() if len(v["twd"])}
        close = {r["ticker"]: r["close"] for _, r in t.iterrows()}
        df = INC.compare(start, tr, names, INC.TW_CORE + INC.TW_DIV, model, us_idx, dv=dv, close=close, amount=amount, div_from=div_from)
        if df.empty:
            st.info("資料不足。")
            return
        st.markdown(income_compare_html(df, amount), unsafe_allow_html=True)
        b0 = df[df["key"] == "0050"]
        hd = df[(df["group"] == "台股高股息") & ~df["late"].astype(bool)]
        dv_all = df[df["group"].str.startswith("台股") & (df["key"] != "0050") & ~df["late"].astype(bool)]
        us_rows = df[df["group"].str.startswith("美股")]
        msg = []
        if len(b0) and len(hd):
            better = dv_all[dv_all["final"] > b0["final"].iloc[0]]
            msg.append(f"這 {per}：0050 {amount / 1e4:,.0f} 萬 → {b0['final'].iloc[0] / 1e4:,.2f} 萬；高股息 ETF 平均 → {hd['final'].mean() / 1e4:,.2f} 萬；"
                       + (f"台股 ETF 贏 0050 的有 {'、'.join(better['key'])}。" if len(better) else "沒有一檔台股 ETF 贏 0050。"))
        if len(us_rows) and len(b0):
            bu = us_rows.iloc[0]
            msg.append(f"美股最好的是 {bu['key']}（{bu['final'] / 1e4:,.2f} 萬，已換台幣、扣股利預扣稅）；"
                       + ("比 0050 多。" if bu["final"] > b0["final"].iloc[0] else "仍比 0050 少。"))
        md = df[df["key"] == "模型"]
        if len(md) and len(b0):
            msg.append(f"選股模型（中線回測、含成本）→ {md['final'].iloc[0] / 1e4:,.2f} 萬、最大回撤 {md['mdd'].iloc[0]:.0%}（0050 {b0['mdd'].iloc[0]:.0%}）——回測不是實績。")
        if msg:
            st.markdown("<div class='kq-verdict'>" + "<br>".join(ui.esc(x) for x in msg) + "</div>", unsafe_allow_html=True)
        sel = [k for k in ("0050", "00878", "0056", "00919", "模型", "VOO", "QQQ", "SCHD") if k in set(df["key"])][:6]
        navs = {}
        for k in sel:
            s_ = model if k == "模型" else (us_idx[k][0] if k in us_idx else tr[k])
            s_ = s_.dropna()
            s_ = s_[s_.index >= start]
            if len(s_) > 5:
                navs[("選股模型" if k == "模型" else k)] = s_
        if navs:
            from kosto.charts import nav_figure
            st.plotly_chart(nav_figure(navs, height=300, log=False, dark=DARK), width="stretch", theme=None, key="inc_nav",
                            config={"displaylogo": False, "displayModeBar": False})
            st.caption(f"1.0＝期初 {amount / 1e4:,.0f} 萬；台股含息再投入、美股換成台幣並扣 30% 股利預扣稅；不含買賣手續費、複委託費用與所得稅。")
        if not us_idx:
            st.caption(no_yahoo("美股 ETF 暫時抓不到（Yahoo Finance）；") + "下面是文章數字（美元）。")
        st.markdown(ui.section("媒體文章的數字對照", "統計日不同；台股為含息總報酬"), unsafe_allow_html=True)
        st.markdown(ui.table(["期間", "0050", "0056", "00878", "00919", "出處"], [[ui.esc(x) for x in r] for r in rv.V327_RETURNS], left=(0, 5))
                    + ui.table(["美股（美元、含息、未扣稅，至 12/01）", "1 年", "3 年", "5 年", "10 年", "10 年年化"], [[ui.esc(x) for x in r] for r in rv.V327_US], left=(0,)),
                    unsafe_allow_html=True)


    compare()
    # ---------------------------------------------------------------- 1. 說法檢驗
    st.markdown(ui.section("月月配、每月領 16 萬，是真的嗎？社群說法檢驗", "證交所除息紀錄：近 12 個月實際領多少，和用最近一次年化比"), unsafe_allow_html=True)
    labels = [p["name"] for p in INC.PRESETS] + ["自己輸入"]
    pick = st.segmented_control("要檢驗哪一個", labels, default=labels[1], key="inc_preset") or labels[1]
    preset = next((p for p in INC.PRESETS if p["name"] == pick), None)
    if preset is None:
        txt = st.text_input("代號:張數，用逗號分開（例：0056:20, 00878:30, 00919:30）", value="0050:10, 0056:10, 00878:10, 00919:10", key="inc_custom")
        hold, by, cost, claim = parse_holdings(txt), "lots", None, None
        c1, c2 = st.columns(2)
        cv = c1.number_input("你的成本（元，選填）", min_value=0, value=0, step=100_000, key="inc_cost")
        cost = float(cv) or None
        cl = c2.number_input("說法：每月可領（元，選填）", min_value=0, value=0, step=10_000, key="inc_claim")
        claim = (float(cl), float(cl)) if cl else None
    else:
        hold, by = (preset.get("lots"), "lots") if preset.get("lots") else (preset.get("amount"), "amount")
        cost, claim = preset.get("cost"), preset.get("claim")
    prices = income_live_prices(list(hold))
    c = INC.check(hold, t, dv, asof, prices=prices, by=by, cost=cost, claim=claim)
    st.markdown(claim_html(c, preset), unsafe_allow_html=True)
    st.markdown("<div class='kq-muted'>價格：盤中為證交所即時價，其他時間為研究資料收盤；除息紀錄到 "
                f"{ui.esc(str(asof.date()))}。「最近一次 × 次數」＝最近一次配息乘上近 12 個月的配息次數，2026 年配息一路創新高，所以這個數字會比實領高很多。</div>",
                unsafe_allow_html=True)
    st.markdown(ui.table(["ETF", "2026 每單位配息", "近四季配息來源", "出處"], [[ui.esc(a), ui.esc(b), ui.esc(c_), ui.esc(d)] for a, b, c_, d in rv.V327_DIVS],
                         left=(0, 1, 2, 3)), unsafe_allow_html=True)

    # ---------------------------------------------------------------- 2. 月領試算
    st.markdown(ui.section("每月想領多少，要多少本金？", "近 12 個月殖利率；2026 年是配息特別高的一年"), unsafe_allow_html=True)
    want = st.select_slider("每月想領", options=[10_000, 20_000, 30_000, 50_000, 100_000, 160_000], value=30_000,
                            format_func=lambda v: f"{v / 1e4:g} 萬", key="inc_want")
    rows = []
    for code in INC.TW_DIV + INC.TW_CORE:
        if code not in set(t["ticker"]):
            continue
        sc = INC.schedule(dv, code, asof)
        px = prices.get(code) or float(t.loc[t["ticker"] == code, "close"].iloc[0])
        y = sc["sum"] / px if px else np.nan
        if not ui.ok(y) or y <= 0:
            continue
        cap = INC.need_capital(want, y)
        rows.append([f"<b>{code}</b> {ui.esc(etf_name(code))}", ui.pct(y, 1, sign=False), f"{cap / 1e4:,.0f} 萬", f"{cap / px / 1000:,.0f} 張",
                     ui.pct(t.loc[t["ticker"] == code, "3年"].iloc[0], 1, color=True)])
    if rows:
        st.markdown(ui.table(["ETF", "近 12 月殖利率", "需要本金", "約幾張", "近 3 年含息年化"], rows, left=(0,)), unsafe_allow_html=True)
    st.markdown("<div class='kq-muted'>本金算法＝每月金額 × 12 ÷ 殖利率。配息下修時本金要更多；退休族的「安全提領率」研究多在每年 3～4%（今周刊引晨星：股債各半約 3.3%），"
                "10% 以上的殖利率不能當成每年都有。</div>", unsafe_allow_html=True)

    # ---------------------------------------------------------------- 4. 觀念與稅
    st.markdown(ui.section("存股前要知道的 6 件事") + ui.panel("", ui.bullets([
        "<b>配息是從淨值拿出來的</b>：除息當天股價扣掉配息；沒填息＝左手換右手。比較只看「含息總報酬」（上表），不看殖利率。",
        "<b>月月配只是除息月份錯開</b>（0056 在 1、4、7、10 月，00878 在 2、5、8、11 月，00919 在 3、6、9、12 月除息，入帳約晚一個月），不會多賺。",
        "<b>2026 年的高配息是特例</b>：今年台股大漲，基金把漲幅實現後發出來（七到八成以上是資本利得）；00881 2025 年全年 1.30 元 → 2026 年 7.25 元。"
        "11 月大跌後淨值已回落，明年配息很可能下修。",
        "<b>稅與健保</b>：配息裡「股利所得」部分要併入綜合所得稅，單次 2 萬元以上扣二代健保 2.11%；資本利得、權利金部分依收益分配通知書的所得類別。"
        "880 萬這種規模，稅負會吃掉一部分。",
        "<b>美股 ETF</b>：股利被美國預扣 30%（SCHD 這類高股息影響較大）；台幣報酬還要看匯率；海外所得一年合計 100 萬以上要申報最低稅負；另有複委託手續費。",
        "<b>本 App 的建議不變</b>：0050／006208 當核心（長期總報酬最高、費用低），選股模型當衛星；需要現金流就定期賣一點（自己配息）。"
        "高股息 ETF 可以當「心理上比較抱得住」的部分，但不要期待它的總報酬贏過 0050。"])), unsafe_allow_html=True)


def etf_correction_section():
    """v3.10 修正期 1～3 個月：ETF 怎麼選、要不要留現金（docs/v3.10_protocol.md）。"""
    from kosto import etf as etflib
    from kosto import review as rv
    st.markdown(ui.section("修正期 1～3 個月：ETF 怎麼選、要不要留現金", "歷史驗證（v3.10）；只報告，不是預測"), unsafe_allow_html=True)
    tr = etf_tr(BID)
    base = tr["0050"] if "0050" in tr else pd.Series(dtype=float)
    if len(base.dropna()) > 130:
        b = base.ffill()
        dd = float(b.iloc[-1] / b.iloc[-120:].max() - 1)
        st.markdown(f"<div class='kq-verdict'>目前 0050（含息）距 120 日高點 <b>{dd * 100:+.1f}%</b>："
                    + ("<b>在修正期</b>（≥ 10%）。下表是過去每次修正第一天買進之後的表現。" if dd <= -0.10 else
                       "不在修正期（< 10%）。下表供下一次修正時參考。") + "</div>", unsafe_allow_html=True)
        perf, dates = etflib.correction_perf(tr, base)
        if len(perf):
            rows = [[f"<b>{r['ticker']}</b> {ui.esc(etf_name(r['ticker']))}", str(int(r["n"])), ui.pct(r["r20"], 1, color=True),
                     ui.pct(r["r60"], 1, color=True), "–" if not ui.ok(r["up60"]) else f"{r['up60'] * 100:.0f}%", ui.pct(r["mdd"], 1),
                     ui.pct(r["worst"], 1), "–" if r["ticker"] == "0050" or not ui.ok(r.get("beat")) else f"{r['beat'] * 100:.0f}%"]
                    for _, r in perf.iterrows()]
            st.markdown("<div class='kq-muted' style='margin:6px 0 2px'><b>實際 ETF（含息，資料包近 5 年）</b>：修正期第一天＝"
                        + "、".join(dates) + "</div>", unsafe_allow_html=True)
            st.markdown(ui.table(["ETF", "次數", "之後 20 日", "之後 60 日", "60 日上漲比例", "期間最大回落（平均）", "最差回落", "60 日贏 0050"],
                                 rows, left=(0,)), unsafe_allow_html=True)
    f = lambda v: f"{v:+.1f}%"          # noqa: E731
    st.markdown("<div class='kq-muted' style='margin:10px 0 2px'><b>較長期間（2020–2026 共 7 次修正；台股 ETF 上市較晚的用成分股代理）</b></div>",
                unsafe_allow_html=True)
    st.markdown(ui.table(["對象", "之後 20 日", "之後 60 日", "60 日上漲", "期間最大回落（平均）", "最差回落", "60 日贏 0050"],
                         [[ui.esc(a), f(b), f"<b>{f(c)}</b>", d, f(e), f(g), h] for a, b, c, d, e, g, h in rv.V310_ETF], left=(0,)),
                unsafe_allow_html=True)
    rows = []
    for dt, xs in rv.V310_REAL:
        rows.append([f"<b>{dt}</b>"] + [f"{r:+.1f}%／{m:.1f}%" for _, r, m in xs])
    st.markdown("<div class='kq-muted' style='margin:10px 0 2px'><b>實際行情檢查</b>（之後 60 日報酬／期間最大回落；價格、不含配息）</div>",
                unsafe_allow_html=True)
    st.markdown(ui.table(["修正第一天"] + [c for c, _, _ in rv.V310_REAL[0][1]], rows, left=(0,)), unsafe_allow_html=True)
    st.markdown(ui.panel("怎麼用", ui.bullets([
        ui.esc(rv.V310_NOTE),
        "分批節奏看「盤勢儀表板 → 止穩檢查」：0～2 分小量、3～4 分正常、5 分以上可以加快；急跌應變頁有一次買 vs 分批的歷史比較（差不多）。",
        "反向 ETF（00632R 等）每天重設倍數，震盪時會耗損，不適合持有 1～3 個月；買賣價位（支撐、目標價）無法用歷史驗證，只當參考。"])),
        unsafe_allow_html=True)


@st.cache_data(show_spinner=False, max_entries=2)
def etf_tr(bid) -> pd.DataFrame:
    if "ETF_TR" not in B.a or not B.meta.get("etf_tickers"):
        return pd.DataFrame()
    return pd.DataFrame(B.a["ETF_TR"].astype(float), index=pd.DatetimeIndex(B.meta["etf_days"]), columns=B.meta["etf_tickers"])


def etf_name(code: str) -> str:
    t = etf_table(BID)
    m = t[t["ticker"] == code] if len(t) else t
    return str(m["name"].iloc[0]) if len(m) else ""


# ================================================================== page: 國際盤
def link_oc_text(yl) -> str:
    """v2.1：前一夜費半 → 台股開盤跳空 vs 開盤到收盤（盤中延續）的逐年相關。"""
    c1, c2 = "相關_費半→開盤跳空", "相關_費半→開盤到收盤"
    if yl is None or c2 not in yl or yl[c2].notna().sum() < 3:
        return ("連動主要反映在<b>開盤跳空</b>：美股的影響多半在台股開盤就反映 → 用美股漲跌去「預測」台股接下來幾週哪些股票會贏，"
                "實測沒有幫助（見下方研究結論）。")
    z = yl.dropna(subset=[c2])
    old, new = z.iloc[:-2][c2].mean(), z.iloc[-1][c2]
    return (f"以前美股的影響幾乎在台股<b>開盤</b>一次反映（{int(z.iloc[0]['年'])}–{int(z.iloc[-3]['年'])} 年 費半→開盤到收盤 相關約 {old:.2f}）；"
            f"{int(z.iloc[-1]['年'])} 年升到 <b>{new:.2f}</b>，代表盤中仍持續跟著美股（期貨）走，像 11/4 跌 1,400 點後隨美股期貨翻紅急拉的 V 型走勢。"
            "週頻選股仍不受影響；盤中操作請同時看那斯達克期貨。")


@st.cache_data(ttl=120, show_spinner=False)
def peers_live() -> pd.DataFrame:
    from kosto.sources import world as W
    try:
        return W.quote(W.PEER_KEYS, workers=8)
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


def theme_section():
    """v2.1 台股連動精選：依主題的國際指標股（即時）＋台股對應族群與近一年連動係數。"""
    from kosto import peers as peerslib
    Wd = world_frame(BID)
    q = peers_live()
    live = {r["key"]: r for r in q.to_dict("records")} if len(q) else {}
    st.markdown(ui.section("台股連動精選", "國際指標股即時報價（美股含盤前盤後最新價）；台股族群為研究日收盤；連動＝近一年日報酬相關"),
                unsafe_allow_html=True)
    R = pd.DataFrame(B.a["R"].astype(float), index=B.days, columns=B.tickers) if "R" in B.a else pd.DataFrame()
    cap = B.a["CAP"][-1] if "CAP" in B.a else np.zeros(len(B.tickers))
    tabs = st.tabs([n for n, _, _ in peerslib.THEMES])
    for tab, (name, keys, pat) in zip(tabs, peerslib.THEMES):
        with tab:
            tiles = []
            wi = world_intraday(keys)
            for k in keys:
                d = live.get(k)
                di = wi.get(k)
                if di is not None:
                    tiles.append(ui.tile(peerslib.name_of(k), ui.num(di["last"], 2), di["last"] / di["prev"] - 1, IDY.status(di), px=di["last"], digits=2, sparkline=
                                         world_tile_chart(di, None)))
                elif d:
                    tiles.append(ui.tile(peerslib.name_of(k), ui.num(d["price"], 2), d["chg"], f"即時 {d['time']:%m/%d %H:%M}", px=d["price"], digits=2, sparkline=
                                         world_tile_chart(None, d.get("spark"))))
                elif k in Wd and Wd[k].notna().sum() > 2:
                    s_ = Wd[k].dropna()
                    s_ = s_[s_.diff().fillna(1) != 0]
                    if len(s_) >= 2:
                        tiles.append(ui.tile(peerslib.name_of(k), ui.num(s_.iloc[-1], 2), float(s_.iloc[-1] / s_.iloc[-2] - 1), "最近收盤", px=float(s_.iloc[-1]), digits=2, sparkline=
                                             world_tile_chart(None, s_.tail(22).tolist())))
            if tiles:
                st.markdown("<div class='kq-tiles'>" + "".join(tiles) + "</div>", unsafe_allow_html=True)
            else:
                st.markdown("<div class='kq-muted'>國際同業資料將在下一次每日更新後提供。</div>", unsafe_allow_html=True)
            mem = [t for t in peerslib.tw_members(pat, CH) if t in TIDX]
            mem = sorted(mem, key=lambda t: -np.nan_to_num(cap[TIDX[t]]))[:8]
            if not mem or R.empty:
                continue
            basket = pd.concat([Wd[k].pct_change(fill_method=None) for k in keys if k in Wd], axis=1).mean(axis=1) if any(k in Wd for k in keys) else None
            rows = []
            for t in mem:
                r = R[t]
                cor = float(pd.concat([r, basket], axis=1).dropna().tail(250).corr().iloc[0, 1]) if basket is not None else np.nan
                c = adj_closes(BID)[:, TIDX[t]] if "Q_C" in B.a else np.array([])
                rows.append([f"{t} {ui.esc(NAMES[TIDX[t]])}", ui.esc(_seg_of(t)), ui.pct(_ret_n(c, 1), 1, color=True),
                             ui.pct(_ret_n(c, 5), 1, color=True), ui.pct(_ret_n(c, 20), 1, color=True), f"{cor:.2f}" if ui.ok(cor) else "–"])
            st.markdown(ui.table(["台股", "細產業", "1日", "5日", "20日", "與國際同業連動"], rows, left=(0, 1)), unsafe_allow_html=True)


def intraday_section():
    il = B.meta.get("intraday_link") or []
    if not il:
        return
    t = pd.DataFrame(il)
    rows = [[r["季"], f"{int(r['小時數'])}", f"{r['盤中每小時相關']:.2f}" if ui.ok(r.get("盤中每小時相關")) else "–",
             f"{r['盤中β']:.2f}" if ui.ok(r.get("盤中β")) else "–",
             f"{r['開盤到收盤相關']:.2f}" if ui.ok(r.get("開盤到收盤相關")) else "–"] for _, r in t.iterrows()]
    st.markdown(ui.section("盤中連動：台股 vs 那斯達克期貨（逐季）", "台股交易時段內兩者同一小時報酬的相關係數；β＝期貨漲跌 1% 時加權指數同時段平均漲跌"),
                unsafe_allow_html=True)
    st.markdown(ui.table(["季", "小時數", "每小時相關", "盤中β", "開盤到收盤相關"], rows, left=(0,)), unsafe_allow_html=True)
    h = t["盤中每小時相關"].dropna()
    if len(h) >= 8:
        a, b = h.iloc[-4:].mean(), h.iloc[-8:-4].mean()
        verdict = "連動變緊" if a - b >= 0.1 else ("差不多" if abs(a - b) < 0.1 else "連動變鬆")
        st.markdown(f"<div class='kq-muted'>最近 4 季平均 {a:.2f}，前 4 季 {b:.2f} → <b>{verdict}</b>（預先宣告：差距 ≥0.1 才算變緊）。</div>",
                    unsafe_allow_html=True)


def linkage_ic_section():
    li = (RES or {}).get("linkage_ic") or {}
    ic = li.get("ic") or {}
    if not ic:
        return
    years = sorted({y for v in ic.values() for y in v})[-8:]
    rows = []
    for f, v in ic.items():
        rows.append([f"{ui.esc(FZH.get(f, f))}<span class='kq-muted'> {f}</span>"] +
                    [f"<span style='color:var({'--strong' if v.get(y) >= .02 else '--warn' if v.get(y) <= -.02 else '--muted'})'>{v.get(y):+.3f}</span>" if v.get(y) is not None else "–" for y in years])                      # 排序相關不是漲跌，不用紅綠
    st.markdown(ui.section("連動因子能不能用來選股？（逐年 IC，每日自動更新）",
                           f"中線母池 {li.get('pool', '')}：因子分數與之後 20 日報酬的等級相關；正＝分數高的股票之後表現較好"), unsafe_allow_html=True)
    st.markdown(ui.table(["因子"] + [str(y) for y in years], rows, left=(0,)), unsafe_allow_html=True)
    st.markdown("<div class='kq-muted'>v2.1 預先宣告的檢驗（docs/v2.1_linkage_protocol.md）：同族群動能、落後補漲、族群上漲家數，"
                "放進模型或固定 15% 加入都讓中線開發期超額報酬下降 0.8～5 個百分點，<b>未通過</b>；對費半連動高的股票在 2025–2026 年明顯較強，"
                "但 2022 年相反——屬於「AI 多頭期」的現象，現在加入等於追逐最近的行情。系統每天更新這張表，若連續轉正會在下一版重新檢驗。</div>",
                unsafe_allow_html=True)


def page_world():
    header(world=False)
    snap = world_snapshot()
    ls = link_stats(BID)
    if not snap:
        st.info("國際市場資料尚未建立：下一次每日更新會自動抓取，或目前網路無法連到 Yahoo Finance。")
        return
    tiles = []
    wi = world_intraday(WORLD_ORDER)
    for k in WORLD_ORDER:
        if k not in snap:
            continue
        d = dict(snap[k])
        di = wi.get(k)
        if di is not None:                                     # 有分時：價格、漲跌與圖的平盤一致
            d.update(price=di["last"], chg=di["last"] / di["prev"] - 1, time=IDY.status(di), live=False)
        val = ui.num(d["price"], 2 if d["price"] < 1000 else 0)
        sub = ui.esc(WORLD_SUB.get(k, "")) + f"<br>{'即時 ' if d.get('live') else ''}{ui.esc(d['time'])}"
        if k == "TSM" and "TWD" in snap and HAS_Q and "2330" in TIDX:
            px2330 = last_close(TIDX["2330"])[0]
            prem = d["price"] * snap["TWD"]["price"] / 5 / px2330 - 1 if ui.ok(px2330) else np.nan
            if ui.ok(prem):
                sub = f"ADR 溢價 {ui.pct(prem, 1)}（vs 2330 收盤）<br>{'即時 ' if d.get('live') else ''}{ui.esc(d['time'])}"
        name = {"NQF": "那斯達克期貨", "ESF": "標普期貨", "TSM": "台積電 ADR", "TWD": "美元／台幣"}.get(k, linkage_name(k))
        tiles.append(ui.tile(name, val, d["chg"], sub, world_tile_chart(di, d.get("spark")), px=d.get("price"), digits=wdig(k, d.get("price"))))
    st.markdown("<div class='kq-tiles'>" + "".join(tiles) + "</div>", unsafe_allow_html=True)
    st.markdown("<div class='kq-muted' style='margin:-6px 0 10px'>小圖＝最近一個交易時段的分時走勢，虛線＝平盤（前一日收盤），"
                "線在上方紅、下方綠；美股收盤後顯示前一晚的完整走勢（台北時間）。取不到分時時改顯示近 1 月收盤（虛線＝期初）。</div>",
                unsafe_allow_html=True)
    lvl, txt, risk = risk_light()
    stt = world_state_now()
    c1, c2 = st.columns([1, 1.25])
    with c1:
        rows = [("費半 vs 百日線", ui.pct(stt.get("SOX_vs_ma100"), 1, color=True)),
                ("VIX 恐慌指數", ui.num(snap.get("VIX", {}).get("price", stt.get("VIX")), 1)),
                ("費半 近 20 日", ui.pct(stt.get("SOX_d20"), 1, color=True)),
                ("韓股 近 20 日", ui.pct(stt.get("KS11_d20"), 1, color=True)),
                ("台幣 近 20 日", ui.pct(-stt.get("TWD_d20", np.nan) if ui.ok(stt.get("TWD_d20")) else np.nan, 1, color=True) + " 升值為正")]
        body = (f"<div style='font-size:16px;margin-bottom:6px'>{ui.light(lvl, txt)}</div>" + ui.kv(rows)
                + "<div class='kq-muted' style='margin-top:8px'>燈號只供參考，不會改變模型名單。實測：費半跌破百日線時把個股降到一半，"
                  "最大回撤可少約 6 個百分點，但年化報酬少約 2.3 個百分點、近一年少 13 個百分點 → 未達採用門檻；"
                  "保守者可自行在紅燈時降低持股。</div>")
        st.markdown(ui.panel(f"美股風險燈號（{world_label(stt)}）", body), unsafe_allow_html=True)
    with c2:
        sox = snap.get("SOX", {})
        lab, row, adv = overnight_read(sox.get("chg", np.nan))
        if adv:
            nq = snap.get("NQF")
            extra = f"；那斯達克期貨目前 {wchg('NQF', nq)}" if nq else ""
            body = (f"<div style='margin-bottom:6px'>費半 <b>{wchg('SOX', sox)}</b>（{ui.esc(us_session_label(sox))}）{extra}　"
                    f"<span class='kq-tag'>{ui.esc(lab)}</span></div><div class='kq-muted'>{row.get('stat', '')}</div>"
                    f"<div style='margin-top:8px'>{ui.esc(adv)}</div>")
            n225, ks = snap.get("N225"), snap.get("KS11")
            if n225 or ks:
                body += ("<div class='kq-muted' style='margin-top:8px'>日韓 8:00 開盤（比台股早 1 小時）："
                         + "、".join(f"{nm} {wchg(k_, x)}" for nm, k_, x in (("日經", "N225", n225), ("韓股", "KS11", ks)) if x)
                         + "；台股與日韓同日報酬相關係數約 0.6–0.7，開盤前可當領先參考。</div>")
            st.markdown(ui.panel("開盤前判讀（依歷史統計）", body), unsafe_allow_html=True)
    theme_section()
    intraday_section()
    t1, t2 = st.tabs(["和台股的關係", "研究紀錄"])                             # v3.57.0 說明與歷史研究收進分頁，第一眼只留現在的行情
    with t1:
        _world_relation(ls)
    with t2:
        linkage_ic_section()
        _world_study(ls)


def _world_relation(ls: dict):
    """台股和前一夜美股的關係：逐年相關、開盤前看什麼。"""
    yl = ls.get("yearly")
    if yl is not None and len(yl):
        st.markdown(ui.section("台股越來越受美股影響嗎？", "台股市值前 300 大等權日報酬 vs 前一夜美股／同日日韓"), unsafe_allow_html=True)
        import plotly.graph_objects as go
        from kosto.charts import THEME
        BG, GRID, TXT, MUTED = THEME[bool(DARK)]
        fig = go.Figure()
        for col, nm, c in (("相關_費半(前一夜)", "費半（前一夜）", "#ba7f14"), ("相關_那斯達克(前一夜)", "那斯達克（前一夜）", "#2552aa"),
                           ("相關_韓股(同日)", "韓股（同日）", "#229d91"), ("相關_日經(同日)", "日經（同日）", "#d0602a")):
            if col in yl:
                fig.add_trace(go.Scatter(x=yl["年"].astype(str), y=yl[col], name=nm, mode="lines+markers", line=dict(color=c, width=2.4)))
        fig.update_layout(height=280, margin=dict(l=48, r=10, t=10, b=10), paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=TXT),
                          legend=dict(orientation="h", y=-0.2), yaxis=dict(title="相關係數", gridcolor=GRID, range=[0, 1], dtick=0.2,
                                                                         tickformat=".1f"),
                          xaxis=dict(gridcolor=GRID))
        st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False, "displayModeBar": False})
        r0, r1 = yl.iloc[0], yl.iloc[-2] if len(yl) > 2 else yl.iloc[-1]
        st.markdown(KY.strip([(f"{r0.get('相關_費半(前一夜)', np.nan):.2f} → {r1.get('相關_費半(前一夜)', np.nan):.2f}", f"和前一夜費半的相關，{int(r0['年'])} 年到 {int(r1['年'])} 年"), (f"{r1.get('β_費半(前一夜)', np.nan):.2f}<small>%</small>", "費半動 1%，台股大型股隔天平均跟著動多少")]), unsafe_allow_html=True)
        with st.expander("完整說明：盤中延續、美股 23 小時交易"):
            st.markdown(ui.bullets([
            f"台股對前一夜費半的相關係數由 {int(r0['年'])} 年 {r0.get('相關_費半(前一夜)', np.nan):.2f} 升到 {int(r1['年'])} 年 "
            f"{r1.get('相關_費半(前一夜)', np.nan):.2f}；β 由 {r0.get('β_費半(前一夜)', np.nan):.2f} 升到 {r1.get('β_費半(前一夜)', np.nan):.2f}"
            "（費半漲跌 1%，台股大型股隔日平均跟漲跌的幅度）。",
            link_oc_text(yl),
            "美股 23 小時交易：Nasdaq 與 NYSE Arca 預計 2026-12-06 起週日至週五 23×5 交易（SEC 已核准 Nasdaq 方案）。"
            "夜盤時段 美東 21:00–04:00 ＝ 台北 10:00–17:00（冬令）／09:00–16:00（夏令），會與台股交易時間重疊。"
            "影響：台積電 ADR、美股科技股將在台股盤中即時交易，「隔夜跳空」可能縮小、改為盤中同步波動；"
            "本系統每日收盤後選股、隔日開盤執行的設計不受影響，盤中可多參考本頁的期貨／ADR 報價。"], n=9), unsafe_allow_html=True)
    lead_section(compact=True)


def _world_study(ls: dict):
    """歷史研究：前一夜費半的級距、v1.7 的十面向測試。"""
    ov = ls.get("overnight")
    if ov is not None and len(ov):
        with st.expander("明細：前一夜費半漲跌 → 台股隔日平均表現", expanded=False):
            rows = [[ui.esc(r["級距"]), f"{int(r['天數'])}", ui.pct(r["台股開盤跳空"], 2, color=True), ui.pct(r["開盤到收盤"], 2, color=True),
                     ui.pct(r["全日"], 2, color=True), ui.pct(r["隔一日"], 2, color=True), ui.pct(r["電子股跳空"], 2, color=True),
                     ui.pct(r["電子股盤中"], 2, color=True)] for _, r in ov.iterrows()]
            st.markdown(ui.table(["前一夜費半", "天數", "開盤跳空", "開盤→收盤", "全日", "隔一日", "電子跳空", "電子盤中"], rows, left=(0,)),
                        unsafe_allow_html=True)
            st.caption(f"期間 {ov.attrs.get('period', '')}；台股市值前 300 大等權平均。")
    sd = ls.get("study")
    if sd is not None and len(sd):
        st.markdown(ui.section("研究結論：國際連動能不能提高選股報酬？", "v1.7 預先宣告的十面向測試（開發期挑選、歷史留出與 2018–2020 驗證）"),
                    unsafe_allow_html=True)
        rows, mc = [], []
        for _, r in sd.iterrows():
            good = str(r["結論"]).startswith("✅")
            rows.append([ui.esc(r["面向"]), ui.esc(r["候選"]), ui.pct(r["中線開發期超額Δ"], 1, color=True), ui.pct(r["短線開發期Δ"], 1, color=True),
                         ui.pct(r["長線開發期Δ"], 1, color=True), ui.pct(r["中線回撤Δ"], 1, color=True),
                         ("<b>" if good else "") + ui.esc(r["結論"]) + ("</b>" if good else "")])
            mc.append(ui.mcard(f"<span class='nm' style='font-size:14px'>{ui.esc(r['候選'])}</span><div class='kq-sub'>{ui.esc(r['面向'])}</div>",
                               ui.pct(r["中線開發期超額Δ"], 1, color=True), "", ui.esc(r["結論"])))
        st.markdown(ui.resp(ui.table(["面向", "候選", "中線超額Δ", "短線Δ", "長線Δ", "回撤Δ", "結論"], rows, left=(0, 1, 6)), "".join(mc)),
                    unsafe_allow_html=True)
        st.caption("Δ＝相對 v1.6 的年化超額報酬差（正＝較好）；回撤Δ 正＝回撤較淺。只有「持股 8 檔」通過，已納入 v1.7 模型。")


def linkage_name(k):
    from kosto.sources.world import NAME_ZH
    return NAME_ZH.get(k, k)


# ================================================================== page: 操作指南
def page_guide():
    """v3.50.0 重寫：先看狀態、再看名單；沒有前瞻證據以前，因模型新增的部位上限是 0。舊版那句「不買 0050 報酬比較高」沒有真實資料支持，已刪除。"""
    header()
    steps = [
        ("收盤後｜看名單", "證交所公布就更新：收盤價約 15:00、法人約 16:30、融資券約 21:30，23:00 後定版。", [
            "頁首右邊四個點是今天的資料走到哪裡。還沒走完之前，看到的是前一個交易日的定版；過了隔天 00:30 還沒有，才會寫「今日排名暫停」。",
            "總分滿分 100：50 是同池平均，100 是每一項都第一。不是上漲機率。四根柱是技術、基本、估值、籌碼各贏過同池多少。",
            "「今日選股」的名單與理由：分數從哪幾面來、帶數字的理由、要注意的事。",
            "標「新進」是這次才進榜，標「續抱」是名次還在門檻內。名次只是同一天、同一池的相對強弱。"]),
        ("開盤前｜看國際盤", "08:00–09:00。", [
            "昨夜費半大跌：台股多半開低、盤中小幅收斂，開盤殺低通常不划算。",
            "昨夜費半大漲：開高以後常回落，不追開盤。",
            "開盤前預測每天 08:55 以前封存一份，開盤後和「只看費半」比誤差；沒有比較準就不要當真。"]),
        ("盤中｜看價位", "09:00–13:30，只看成交時間夠新的價格。", [
            "報價過期會自己消失，看不到現價就不要猜。",
            "高於追價上限就不追；漲停鎖住，當作買不到。",
            "真的有成交，到研究室登記成交價與費用，這是唯一能校正成本假設的資料。"]),
        ("持有｜定期檢查", "短線每週、中線每週換四分之一、長線每四週換三分之一。", [
            f"名次還在續抱門檻內（短 {BUF('short')}／中 {BUF('mid')}／長 {BUF('long')} 名）就不動，跌出去才在隔天開盤換。",
            "模型沒有固定的停利停損；警戒價是提醒你重看理由，不是一定要賣。",
            "大盤急跌時看「盤勢儀表板」。歷史上急跌當天很少是最低點，分批、不重壓。"]),
    ]
    st.markdown("<div class='kq-day'>" + "".join(f"<div><div class='tm'>{tm}</div><h3>{title.split('｜')[1]}</h3><p class='k'>{sub}</p>{KY.fold('<ul>' + ''.join(f'<li>{x}</li>' for x in pts) + '</ul>', f'要注意的 {len(pts)} 件事')}</div>"
                                                 for tm, (title, sub, pts) in zip(("收盤", "08:00", "09:00", "之後"), steps)) + "</div>", unsafe_allow_html=True)
    st.markdown(ui.section("先看狀態，再看名單", "總覽最上面只會出現這三種其中一種"), unsafe_allow_html=True)
    st.markdown("<div class='kq-sts'><div class='stop'><b>今日排名暫停</b><p>資料過期、封存中斷或檢查沒過。不排名、不給價位，只能回顧當時的名單。</p></div>"
                "<div class='observe'><b>只供觀察</b><p>資料是新的，但前瞻證據還不夠。可以看、可以記錄，因模型新增的部位上限是 0%。</p></div>"
                "<div class='ok'><b>可以複核</b><p>資料是新的，六道關卡都過了。再核對你自己的額度、現金與可成交量，才談要不要做。</p></div></div>", unsafe_allow_html=True)
    st.markdown(ui.section("錢怎麼放", "模型沒有證據以前，不替你決定比例"), unsafe_allow_html=True)
    st.markdown(ui.bullets([
        "<b>拿 0050 當比較的尺。</b>你 2026-12-15 的真實報告：近三年中線模型 +201%、0050 +195%，差不多，但中線最深跌 42%，0050 是 28%；短線近三年 +118%，明顯落後；長線近三年 +282%，最近一年落後。真正公布過、已到期的 14 份中線名單，兩邊都扣成本後，平均比 0050 少 2.5 個百分點。",
        "<b>因為模型而新增的部位，現在是 0%。</b>六道關卡都過了才會大於 0：資料最新、已定版、沒被停用、前瞻證據夠、有你的核准、帳對得平。前瞻證據要滿檢查點（中線 12 份、短線 52 份、長線 12 份互不重疊），而且保守下緣大於 0，才給 5%；再往上要另外核准。",
        "歷史上通過全部規則的三個組合，0050 都占五成以上（最簡單的是 0050 一半＋中線一半）。它們也還沒有前瞻證據，只能當試算。",
        "「資金配置」頁的張數是試算工具，幫你看比例與成本，不是建議買進。短線與中線名單重疊 7～10 成，不要當成兩份分散。",
        "要不要持有 ETF、放多少，是你自己的長期配置。配息與不配息，用含息年化報酬比較，不要只看配息率。"]), unsafe_allow_html=True)
    st.markdown(ui.section("每個月一次", "約五分鐘；沒有做，資料品質那一項會變成沒過"), unsafe_allow_html=True)
    st.markdown(ui.bullets([
        "「系統狀態 → 前瞻紀錄保全」下載備份檔，存到 GitHub 以外的地方，再把 App 給的那一行貼進 <code>config/offsite_backup.jsonl</code>。",
        "同一頁的「還原演練」選上個月的備份檔，確認打得開、雜湊相符。",
        "「模型驗證 → 停用與試行」看走到哪個檢查點。沒到就不要下結論，也不要因為某幾天好看就換模型。"]), unsafe_allow_html=True)
    st.markdown(ui.section("裝在手機上", "不用上架 App Store；程式與資料都在你的主機"), unsafe_allow_html=True)
    st.markdown(ui.bullets([
        "iPhone／iPad：用 Safari 打開你部署好的網址 → 分享 → 加入主畫面。之後從主畫面的 KOSTO 圖示打開，不會有網址列。",
        "Android：用 Chrome 打開 → 右上角選單 → 安裝應用程式（或加到主畫面）。",
        "沒有網路時這個網站打不開。要離線看，用離線單檔 <code>KOSTO_348_Offline.html</code>：它是另一套計分（daily-345），只顯示你上次存下來、標有日期的快照，過期就停發名單。"]), unsafe_allow_html=True)
    with st.expander("價位怎麼算（買進區、追價上限、警戒價）"):
        st.markdown(ui.table(["項目", "計算方式", "用途"], [
            ["參考買進區", "上緣＝收盤價＋0.3×ATR（最多 +1.5%）；下緣＝5日線或收盤－1×ATR（不低於 −5%）", "開盤前掛單、盤中分批"],
            ["追價上限", "收盤價＋0.6×ATR（最多 +3.5%）", "開高超過就不追"],
            ["警戒價", "短線 收盤－2×ATR（最多 −7%）／中線 −3×ATR（−10%）／長線 −4×ATR（−15%）", "跌破時重新檢視（非強制停損）"],
            ["支撐／壓力", "月線、20日低點、季線／布林上軌、60日高點", "看圖參考"],
        ], left=(0, 1, 2)), unsafe_allow_html=True)
    with st.expander("名詞解釋"):
        st.markdown(ui.bullets([
            "<b>族群</b>：依櫃買中心產業價值鏈平台標示「電子上游／中游／下游－產業鏈｜區段」，綠色標籤為相關題材（AI、雲端、低軌衛星…）。",
            "<b>週線／月線／季線／半年線／年線</b>：5、20、60、120、240 日均線。",
            "<b>KD</b> 9 日（台股慣用）、<b>MACD</b> 12/26/9、<b>布林通道</b> 20 日 ±2 標準差。",
            "<b>籌碼偏多／偏空</b>：綜合三大法人同步買賣、連續買賣超、融資增減與股價方向、大戶持股週變化。"
            "融資增而股價跌＝股票流向「猶豫者」（散戶），法人與大戶增加＝流向「固執者」（科斯托蘭尼）。",
            "<b>市場階段（雞蛋理論）</b>：A1 打底、A2 上漲、A3 過熱、B1 下跌、B2 續跌、B3 恐慌；只做參考，回測顯示依階段調整持股反而降低報酬。",
            "<b>美股風險燈號</b>：費半跌破百日線（黃）、再加上 VIX>30（紅）；只供參考，不改變模型名單。",
        ]), unsafe_allow_html=True)
    st.markdown(ui.section("風險提醒"), unsafe_allow_html=True)
    st.markdown(ui.bullets([
        "回測期間 2021–2026 是台股多頭；2019–2020 權值股獨強那一段，模型落後 0050。任何模型都可能連續幾個月、甚至幾年落後大盤。",
        "先用紙上交易走完檢查點。用真錢之前，確認自己連虧三個月也能照規則做。",
        "本系統僅供研究，不構成投資建議；系統不會自動下單。"]), unsafe_allow_html=True)


# ================================================================== page: 研究室（進階）
def picks_frame(items):
    return pd.DataFrame([{"代號": x["ticker"], "名稱": x["name"], "產業": x["sector"], "收盤": round(x["close"], 2),
                          "分數": round(x["score"], 3), "階段": x["stage"], "續抱": "✓" if x.get("kept") else "",
                          "理由": "；".join(x["reasons"]), "警戒價": x.get("stop_price")} for x in items])


FZH = dict(zip(B.factors, B.meta.get("factor_zh", B.factors)))


def auto_panel():
    from kosto import tournament as T
    au = (RES or {}).get("auto") or {}
    st.markdown(ui.section("冠軍／挑戰者（每日自動比較）",
                           f"規則：開發期超額多 {au.get('rule', {}).get('min_gain', 0.02):.0%} 以上、資訊比率不降、2019–20 不退步、"
                           f"最大回撤不深於冠軍 {float(au.get('rule', {}).get('max_mdd_worse') or 0.02) * 100:.0f} 個百分點（v2.4），"
                           f"連續 {au.get('rule', {}).get('streak', 10)} 個交易日第一名"
                           + (f"→ 先前瞻觀察 {CFG0['research'].get('auto_forward_days', 60)} 個交易日、新資料上不輸冠軍才換上（v3.15 三級晉級）"
                              if int(CFG0["research"].get("auto_forward_days", 0) or 0) > 0 else "才換上")
                           + ("" if au.get("enabled", True) else "（目前設定為只比較、不自動換）")), unsafe_allow_html=True)
    if not au.get("table"):
        st.markdown("<div class='kq-muted'>下一次每日研究後開始記錄。</div>", unsafe_allow_html=True)
        return
    rows, mc = [], []
    for h in [x for x in HORIZON_KEYS if x in au["table"]]:
        champ = au.get("champions", {}).get(h) or T.base_params(CFG0, h)
        ld = (au.get("leader") or {}).get(h) or {}
        need = au.get("rule", {}).get("streak", 10)
        lead = (f"{ui.esc(T.describe(ld['params'], champ))}（超額 +{ld['d_excess']:.1%}，已連續 {ld['streak']}/{need} 天）"
                if ld else "沒有挑戰者明顯勝出")
        ob = (au.get("observe") or {}).get(h) or {}
        if ob:
            fd = ob.get("fwd_diff")
            lead += (f"<br><span class='kq-sub'>前瞻觀察中：{ui.esc(T.describe(ob['params'], champ))}（{ob.get('since', '')} 起 {ob.get('fwd_days', 0)} 天"
                     + (f"，{'領先' if fd >= 0 else '落後'} {fd:+.1%}" if fd is not None else "") + "）</span>")
        last = (au.get("last_switch") or {}).get(h)
        rows.append([f"<b>{HZ[h]}</b>", ui.esc(T.describe(champ)), lead, last or "–"])
        mc.append(ui.mcard(f"<span class='nm'>{HZ[h]}</span>", "", "", f"冠軍：{ui.esc(T.describe(champ))}<br>挑戰者：{lead}"))
    st.markdown(ui.resp(ui.table(["期間", "目前模型（冠軍）", "領先的挑戰者", "上次換模型"], rows, left=(0, 1, 2)), "".join(mc)),
                unsafe_allow_html=True)
    rb = {h: x for h, x in (au.get("risk_blocked") or {}).items() if x}
    if rb:
        st.markdown("<div class='kq-muted' style='margin-top:6px'>風險護欄擋下（報酬較高但回撤較深）：" + "；".join(
            f"{HZ.get(h, h)} " + "、".join(f"{ui.esc(T.describe(b['params'], (au.get('champions') or {}).get(h) or T.base_params(CFG0, h)))}"
                                         f"（超額 {b['d_excess']:+.1%}、回撤 {b['d_mdd']:+.1%}）" for b in x)
            for h, x in rb.items()) + "</div>", unsafe_allow_html=True)
    if au.get("log"):
        st.markdown("<div class='kq-muted' style='margin-top:6px'>換模型紀錄：" + "；".join(
            f"{x['date']} {HZ.get(x['h'], x['h'])}：{ui.esc(x['text'])}" for x in au["log"][-6:]) + "</div>", unsafe_allow_html=True)
    with st.expander("今天的完整比較表"):
        for h in [x for x in HORIZON_KEYS if x in au["table"]]:
            t = au["table"][h].sort_values("d_excess", ascending=False)
            st.markdown(f"**{HZ[h]}**")
            st.dataframe(t[["desc", "dev_excess", "d_excess", "dev_ir", "d_ir"] + [c for c in ("d_mdd", "pre_excess") if c in t] + ["qualified"]]
                         .rename(columns={"desc": "設定（相對冠軍）", "dev_excess": "開發期超額", "d_excess": "差異", "dev_ir": "資訊比率",
                                          "d_ir": "IR差", "d_mdd": "回撤差", "pre_excess": "2019-20超額", "qualified": "今日合格"}),
                         hide_index=True, width="stretch")


# ================================================================== v3.42 上線以來真實驗效・因子可參考性・截長補短
from kosto import livecheck as LC  # noqa: E402


def _live_log():
    au = (RES or {}).get("auto") or {}
    return au.get("picks_log") or [], au.get("live_since")


@st.cache_data(show_spinner=False, max_entries=2)
def live_data(bid: str) -> dict:
    log, since = _live_log()
    if not log:
        return {}
    out = LC.summary(B, log, since)
    navs = {}
    for h in ("short", "mid", "long"):
        nv = LC.tranche_nav(B, log, h)
        if not nv.empty:
            navs[h] = nv
    out["_navs"] = navs
    out["_stocks"] = LC.stock_entries(B, log)
    return out


@st.cache_data(show_spinner="整理因子可參考性…", max_entries=2)
def factor_ref_data(bid: str) -> dict:
    from kosto import vreport as VR
    _, since = _live_log()
    out = {}
    for h in HORIZON_KEYS:
        try:
            d_rule, d_size, d_v = default_choice(h)
            ft = cached_factor_table(bid, h, d_rule, d_size, vkey(d_v))
            ic = R.ic_report(d_rule, d_size, h)
            m, t = VR.recent_ic(ic, 50, overlap=R.H(h) / int(CFG0["research"]["signal_step"]))
            mp, _ = VR.recent_ic(ic, 50, lag=13)
            fh = VR.factor_health(ft, m, t, mp, B.factors)
            order = {f: k for k, f in enumerate(B.factors)}                                            # v3.50.0：window_ic 是資料包的因子順序；以前用排序後的列號，近 3 個月與上線以來兩欄會貼錯列
            ic3, n3 = LC.window_ic(ic, B.sig_dates, n_rows=13)
            icl, nl = LC.window_ic(ic, B.sig_dates, start=since) if since else (None, None)
            idx = [order[f] for f in fh["factor"]]
            out[h] = LC.factor_matrix(fh, ic3[idx], n3[idx], icl[idx] if icl is not None else None,
                                      nl[idx] if nl is not None else None)
        except Exception:  # noqa: BLE001
            continue
    return out


@st.cache_data(show_spinner="拆解和 0050 的差…", max_entries=2)
def lag_data(bid: str) -> pd.DataFrame:
    """上線以來已到期名單和 0050 的差，拆成五塊（kosto/lagwhy.py）。"""
    from kosto import lagwhy
    log, _ = _live_log()
    return lagwhy.table(B, log, {h: pool_of(h) for h in HORIZON_KEYS}) if log else pd.DataFrame()


@st.cache_data(show_spinner=False, max_entries=2)
def heavy_data(bid: str) -> pd.DataFrame:
    """「一般股與 0050」再拆成台積電一檔與其他成分股。"""
    from kosto import lagwhy
    log, _ = _live_log()
    return lagwhy.heavy(B, log, {h: pool_of(h) for h in HORIZON_KEYS}) if log else pd.DataFrame()


def lag_section():
    """贏或輸 0050 的來源：風格、產業、選股、沒買到、成本，加起來剛好等於扣成本後的差。"""
    from kosto import lagwhy
    t = safe_value(lag_data, BID)
    if t is None or not len(t):
        return
    st.markdown(ui.section("和 0050 的差，是哪裡來的", "同一段時間、同樣開盤到開盤；五塊加起來剛好等於扣成本後的差"), unsafe_allow_html=True)
    st.markdown(DK.lag_table(t, HZ) + "".join(f"<div class='kq-muted'>{ui.esc(HZ[r['h']])}：{ui.esc(lagwhy.sentence(r))}</div>" for _, r in t.iterrows()), unsafe_allow_html=True)
    hv = safe_value(heavy_data, BID)
    if hv is not None and len(hv):                                       # v3.53.0 「一般股與 0050」再拆：台積電一檔、其他成分股
        st.markdown("".join(f"<div class='kq-muted'>{ui.esc(HZ[r['h']])}：「一般股與 0050」的 {100 * r['合計']:+.2f} 個百分點裡，台積電一檔 {100 * r['台積電一檔']:+.2f}、其他成分股 {100 * r['其他成分股']:+.2f}（台積電約占 0050 的 {r['台積電占比']:.0%}，用市值推估）</div>" for _, r in hv.iterrows()), unsafe_allow_html=True)
    st.caption("「一般股與 0050」＝母池平均減 0050，主要反映有沒有重壓台積電；「產業」＝挑到的產業減母池平均；「選股」＝這一檔減同產業平均。名單彼此重疊，只描述已經發生的事，不拿來改權重。")


def live_section(compact: bool = False) -> None:
    """上線以來的真實驗效：已到期／持有中分開、照名單操作的淨值、貝他與上漲／下跌捕獲、名單集中度、每檔貢獻、下載明細。"""
    d = live_data(BID)
    log, since = _live_log()
    days = int((pd.DatetimeIndex(B.days) >= pd.Timestamp(since)).sum()) if since else 0          # 真正的交易日（不含國定假日）
    st.markdown(ui.section(f"上線以來的真實驗效（{since or '–'} 起、{days} 個交易日）",
                           "每天真的公布過的名單，隔天開盤買、持有到期開盤賣；已到期和持有中分開列，不經回測挑選"), unsafe_allow_html=True)
    if not d or not d.get("lists"):
        st.markdown("<div class='kq-muted'>前瞻紀錄剛開始累積。</div>", unsafe_allow_html=True)
        return
    ls, nv = d["lists"], d.get("nav") or {}
    kp = []
    for h in ("short", "mid", "long"):
        a, n = ls.get(h) or {}, nv.get(h) or {}
        if not n:
            continue
        r_, x_, m_ = (n.get(f"{k}_net", n[k]) for k in ("ret", "excess", "mdd"))        # v3.49.9：大數字改成扣成本後、正式名次權重；扣成本前寫在下面
        col = ui.color_of(x_)                                          # 台股慣例：紅＝贏、綠＝輸
        sub = (f"扣成本前 {ui.pct(n['ret'], 1)}｜0050 {ui.pct(n['bench'], 1)}｜回撤 {ui.pct(m_, 1)}（0050 {ui.pct(n['b_mdd'], 1)}）"
               + (f"｜貝他 {n['beta']:.2f}" if ui.ok(n.get("beta")) else ""))
        kp.append(ui.kpi(f"{HZ[h]}：照名單操作（扣成本）", ui.pct(r_, 1), sub, col,
                         right=f"超額 <b style='color:{col}'>{ui.pct(x_, 1)}</b>"))
    st.markdown("<div class='kq-hgrid' style='margin-bottom:10px'>" + "".join(kp) + "</div>", unsafe_allow_html=True)
    for x in LC.verdict(d):
        st.markdown(f"<div class='kq-muted' style='margin:2px 0'>• {ui.esc(x)}</div>", unsafe_allow_html=True)
    if compact:
        return
    navs = d.get("_navs") or {}
    if navs:
        from kosto.charts import nav_figure
        ser = {}
        for h in ("mid", "short", "long"):
            if h in navs:
                ser[f"{HZ[h]}（扣成本）"] = (1 + navs[h]["net" if "net" in navs[h] else "strat"]).cumprod()
        first = next(iter(navs.values()))
        ser["0050"] = (1 - LC.BUY_0050) * (1 + first["bench"]).cumprod()                    # 和模型同一種口徑：扣買進成本
        st.plotly_chart(nav_figure(ser, height=260 if IS_MOBILE else 300, log=False, dark=DARK), width="stretch", theme=None,
                        key="live_nav", config={"displaylogo": False, "displayModeBar": False})
    rows = []
    for h in ("short", "mid", "long"):
        a = ls.get(h)
        if not a:
            continue
        rows.append([HZ[h], f"{a['n']}（到期 {a['matured']}／持有中 {a['open']}）",
                     ui.pct(a.get("m_net", a.get("m_ex")), 1, color=True) if a.get("comparable") else "–",
                     ui.pct(a.get("m_ex"), 1, color=True) if a.get("comparable") else "–",
                     f"{a.get('m_net_win', a['m_win']):.0%}（{a['comparable']} 份可比）" if a.get("comparable") else "–",
                     ui.pct(a.get("o_ex"), 1, color=True) if a.get("open") else "–",
                     f"{ui.pct(a.get('down_ex'), 1, color=True)}（{a['n_down']}）", f"{ui.pct(a.get('up_ex'), 1, color=True)}（{a['n_up']}）",
                     f"{a['list_beta']:.2f}" if ui.ok(a.get("list_beta")) else "–",
                     f"{a['eff_n']:.1f}" if a["eff_n"] >= 1 else "不到 1"])
    st.markdown(ui.table(["期間", "名單數", "已到期超額（兩邊扣成本）", "已到期超額（等權、扣成本前）", "已到期勝率（扣成本）", "持有中（市價、扣成本前）超額", "大盤跌時超額（份）", "大盤漲時超額（份）",
                          "名單貝他", "獨立樣本"], rows, left=(0,)), unsafe_allow_html=True)
    cc = d.get("conc") or {}
    if cc:
        parts = []
        for h in ("short", "mid", "long"):
            c = cc.get(h)
            if not c:
                continue
            top = "、".join(f"{t} {NAMES[TIDX[t]] if t in TIDX else ''}（{n}）" for t, n in c["top"][:4])
            parts.append(f"<b>{HZ[h]}</b> {c['lists']} 份名單只用了 {c['unique']} 檔" + (f"，每份平均有 {c['same_as_prev']:.1f} 檔和前一天相同" if ui.ok(c['same_as_prev']) else "") + f"；最常出現：{ui.esc(top)}")
        st.markdown("<div class='kq-panel' style='margin-top:8px'><h4>名單集中度（實際上押在哪幾檔）</h4>" + "<br>".join(parts)
                    + "<div class='kq-muted' style='margin-top:4px'>名單換手慢是設計（續抱門檻），但也代表前瞻績效主要由這幾檔決定，樣本比份數看起來更少。</div></div>",
                    unsafe_allow_html=True)
    se = d.get("_stocks")
    if se is not None and len(se):
        with st.expander("每檔股票的貢獻（入選過的股票，持有期間平均報酬與超額）"):
            hsel = st.segmented_control("期間", list(HZ), format_func=HZ.get, default="mid", key="live_stock_h") or "mid"
            g = se[se["h"] == hsel].groupby("ticker").agg(n=("ret", "size"), ret=("ret", "mean"), ex=("excess", "mean"),
                                                           mat=("matured", "sum")).sort_values("ex")
            rows = [[stock_cell(t) if t in TIDX else t, f"{int(r['n'])}（到期 {int(r['mat'])}）", ui.pct(r["ret"], 1, color=True),
                     ui.pct(r["ex"], 1, color=True)] for t, r in g.iterrows()]
            st.markdown(ui.table(["股票", "入選次數", "平均報酬", "平均超額（−0050）"], rows, left=(0,)), unsafe_allow_html=True)
        csv = se.assign(date=se["date"].dt.strftime("%Y-%m-%d"), 資料截止=f"{data_day(B):%Y-%m-%d}", 性質=EXPORT_NOTE).to_csv(index=False).encode("utf-8-sig")
        st.download_button("下載上線以來每份名單 × 每檔的明細（CSV）", csv, file_name=f"kosto_live_{RDAY:%Y%m%d}.csv", mime="text/csv",
                           key="live_csv")
    st.caption("照名單操作（扣成本）＝每天一批、每批照正式名次權重買進後放到到期，扣掉買賣手續費、證交稅與單邊 0.1% 滑價；0050 是同一段時間一直持有，不扣成本。獨立樣本＝經過的交易日 ÷ 持有天數，"
               "每天一份名單彼此高度重疊，所以 25 份中線名單其實只有 1～2 個獨立樣本。貝他＞1＝大盤漲跌時放大；上漲／下跌捕獲＝大盤漲（跌）的日子平均漲（跌）幾成。")


def factor_section() -> None:
    fr = factor_ref_data(BID)
    if not fr:
        return
    st.markdown(ui.section("因子可參考性（長期 × 近一年 × 近 3 個月 × 上線以來）",
                           "核心＝長期有效、近期也沒轉向；轉弱／反向＝觀察，不立刻改權重（依 v3.36 預先寫好的規則）"), unsafe_allow_html=True)
    cnt_txt = []
    for h in HORIZON_KEYS:
        c = LC.factor_counts(fr.get(h))
        if c:
            cnt_txt.append(f"<b>{HZ[h]}</b> " + "、".join(f"{LC.CATS[k][0]} {v}" for k, v in c.items() if v))
    st.markdown("<div class='kq-muted' style='margin-bottom:6px'>" + "<br>".join(cnt_txt) + "</div>", unsafe_allow_html=True)
    tabs = st.tabs([HZ[h] for h in HORIZON_KEYS if h in fr])
    for tb, h in zip(tabs, [h for h in HORIZON_KEYS if h in fr]):
        fm = fr[h]
        rows = []
        for _, r in fm.iterrows():
            lab, col = LC.CATS.get(r["cat"], ("", "var(--muted)"))
            n3 = int(r.get("n_3m", 0) or 0)
            nl = int(r.get("n_live", 0) or 0) if "n_live" in fm else 0
            rows.append([ui.esc(FZH.get(r["factor"], r.get("中文", r["factor"]))), f"{r['weight']:+.0%}" if r["weight"] else "0",
                         f"{r['t_all']:+.1f}" if ui.ok(r["t_all"]) else "–", f"{r['t_1y']:+.1f}" if ui.ok(r.get("t_1y")) else "–",
                         (f"{r['ic_3m']:+.3f}（{n3}）" if ui.ok(r.get("ic_3m")) else "–"),
                         (f"{r['ic_live']:+.3f}（{nl}）" if ui.ok(r.get("ic_live")) else "–"),
                         f"<span class='kq-tt' style='color:{col};border-color:{col}'>{lab}</span>"])
        with tb:
            st.markdown(ui.table(["因子", "權重", "長期 t", "近一年 t", "近 3 個月 IC（換股日數）", "上線以來 IC（換股日數）", "判讀"], rows,
                                 left=(0, 6)), unsafe_allow_html=True)
    st.caption("長期 t＝全部歷史的 IC t 值（|t|≥2 才算有效）；近一年 t 已按換股日重疊打折；近 3 個月、上線以來只有幾個換股日，只能看方向。"
               "權重為負＝分數越低越好（方向一致就是有效）。依 v3.36 規則：權重方向和近一年 IC 相反「連續兩季」才做影子模型，不會因為一個月的數字就改模型。")


def bujin_section() -> None:
    """截長補短（不改選股模型）：長處、短處、補法、證據。"""
    d = live_data(BID) or {}
    nv = (d.get("nav") or {}).get("mid") or (d.get("nav") or {}).get("short") or {}
    fr = factor_ref_data(BID) or {}
    rows = []
    if nv and ui.ok(nv.get("beta")):
        up_, dn_ = nv.get("up_cap"), nv.get("down_cap")
        good, bad, fix = [], [], []
        if ui.ok(up_) and up_ > 1.0:
            good.append(f"大盤漲時漲更多（上漲捕獲 {up_:.0%}）")
        if ui.ok(dn_) and dn_ < 0.9:
            good.append(f"抗跌（下跌捕獲 {dn_:.0%}）")
        if ui.ok(dn_) and dn_ > 1.1:
            bad.append(f"大盤跌時跌更多（下跌捕獲 {dn_:.0%}）")
            fix.append("0050 當核心、模型當衛星（贏 0050 研究 B5）；急跌時跌得多，所以模型部位有上限")
        if ui.ok(up_) and up_ < 0.9:
            bad.append(f"大盤漲時跟不上（上漲捕獲 {up_:.0%}）")
            fix.append("多頭行情多半由權值股帶動：核心部位放 0050，避免整段錯過")
        if ui.ok(nv.get("mdd")) and ui.ok(nv.get("b_mdd")) and nv["mdd"] < nv["b_mdd"] - 0.02:
            bad.append(f"回撤 {ui.pct(nv['mdd'], 1)} 比 0050 {ui.pct(nv['b_mdd'], 1)} 深")
        rows.append(["大盤方向（上線以來）", "、".join(good) or "–", "、".join(bad) or "–",
                     "；".join(dict.fromkeys(fix)) or "目前不用補（和大盤同步或更好）",
                     f"貝他 {nv['beta']:.2f}（{nv['days']} 個交易日，樣本少）"])
    for h in HORIZON_KEYS:
        fm = fr.get(h)
        if fm is None or not len(fm):
            continue
        core = [FZH.get(f, f) for f, c in zip(fm["factor"], fm["cat"]) if c == "core"]
        bad = [FZH.get(f, f) for f, c in zip(fm["factor"], fm["cat"]) if c in ("rev", "rev2", "weak")]
        rev2 = any(c == "rev2" for c in fm["cat"])
        rows.append([f"{HZ[h]}因子", "、".join(core[:4]) or "（沒有同時長期＋近期都有效的）", "、".join(bad[:4]) or "無",
                     "符合 v3.36 規則（連續兩季反向）→ 下一步寫預先宣告的影子模型前瞻比較，不直接改權重" if rev2
                     else "照常；轉弱／反向的先觀察一季（不即時改權重）",
                     f"核心 {len(core)}／觀察 {len(bad)}"])
    cc = (d.get("conc") or {}).get("mid")
    if cc:
        rows.append(["名單集中", "換手慢、交易成本低", f"{cc['lists']} 份中線名單只有 {cc['unique']} 檔，績效由少數股票決定",
                     "看「名單較好比例」與候補名單（進場方式檢驗）；分散靠短中長線與 0050 組合，不硬塞檔數", "見上方集中度"])
    ex = (RES or {}).get("entry") or {}
    for h in ("short", "mid"):
        dc = (ex.get(h) or {}).get("decision") or {}
        if dc:
            rows.append([f"{HZ[h]}進場方式", "", "", ui.esc(dc.get("why", "")), "建議改用" if dc.get("changed") else "維持現行（等拉回＋追價上限）"])
    bo = (RES or {}).get("beat0050") or {}
    ok = [x for x in (bo.get("cands") or []) if x.get("pass")]
    if bo:
        rows.append(["和 0050 搭配", "", "", ("門檻通過：" + "、".join(f"{x['key']} {x['name']}" for x in ok)) if ok else
                     "8 個組合目前沒有全部門檻通過 → 怕回撤以 0050 核心為主", f"前瞻追蹤從 {bo.get('fwd_start', '')}"])
    if not rows:
        return
    st.markdown(ui.section("截長補短（不改選股模型）", "把長處留著、短處用配置與進場方式補；選股模型的任何改變都要先預先宣告、影子模型前瞻比較"),
                unsafe_allow_html=True)
    st.markdown(ui.table(["面向", "長處", "短處", "補法（不動選股）", "證據／狀態"], rows, left=(0, 1, 2, 3, 4)), unsafe_allow_html=True)


def forward_panel():
    """v3.42：改用 live_section（已到期／持有中分開、照名單操作的淨值）。"""
    live_section(compact=True)


def auto_research_tab():
    st.markdown(ui.panel("今日選股用的就是這裡的結果，不需要手動調整", ui.bullets([
        "每個交易日 15:13 起每 30 分鐘檢查（有新資料才更新；21:07 起補融資券），GitHub Actions 自動：①下載最新資料 ②在 30 個母池中<b>自動挑出最佳母池</b> ③<b>自動估計因子權重</b>"
        "（每天用全部資料重估）④<b>冠軍／挑戰者比較</b>：把目前模型和鄰近設定（因子數、假說比例、續抱倍數、持股檔數）在五種換股日上比較，"
        "挑戰者連續 10 個交易日明顯勝出就<b>自動換上</b> ⑤產生名單與完整報告。",
        "分數只用開發期（歷史留出期不參與挑選），並檢查 2019–20 這段沒用過的期間不可明顯退步，避免越調越貼歷史。",
        "新增「因子」（新的資料或算法）仍需改程式並做預先宣告的研究。v1.9 測了 11 個新因子，只有「營收年增相對同業」通過，"
        "以固定 15% 加入三個期間的分數；其餘照常計算、不進模型（docs/v1.9_protocol.md）。",
        "「自行試驗」分頁只給想自己測參數的人用，不會影響每日名單。"])), unsafe_allow_html=True)
    if not RES:
        st.info("尚無每日研究結果。")
        return
    pr = RES.get("protocol", {})
    st.markdown(f"<div class='kq-muted'>資料至 {pr.get('last_date')}｜樣本外起點 {pr.get('first_oos')}｜歷史留出起點 {pr.get('holdout_start')}｜"
                f"權重重估日：{'、'.join(pr.get('retrain_points', [])[-4:])}…</div>", unsafe_allow_html=True)
    auto_panel()
    forward_panel()
    st.markdown(ui.section("各期間的自動研究結果", "母池、模型、回測、目前權重"), unsafe_allow_html=True)
    for h in [x for x in HORIZON_KEYS if x in RES["horizons"]]:
        hb = RES["horizons"][h]
        ev, cp = hb["eval"], hb["chosen_pool"]
        gates = (hb.get("validation") or {}).get("gates")
        npass = f"{int(gates['通過'].sum())}/{len(gates)}" if gates is not None and len(gates) else "–"
        w = (hb.get("latest") or {}).get("weights", {})
        ws = sorted(w.items(), key=lambda kv: -abs(kv[1]))
        wtxt = "、".join(f"{FZH.get(f, f)} {x:+.0%}" for f, x in ws[:8])
        mon = hb.get("monitor")
        mtxt = ("沒有挑戰者同時在開發期與歷史留出期勝出 → 維持目前模型" if not mon else
                "；".join(f"{ui.esc(m['variant'])}（開發 {m['d_dev']:+.1%}、歷史留出 {m['d_hold']:+.1%}）" for m in mon)) \
            if mon is not None else "（下次每日研究後提供）"
        ph = phase_stats(h)
        phtxt = (f"{ui.pct(ph['樣本外年化_平均'], 1)}（{ui.pct(ph['樣本外年化_最低'], 0)}～{ui.pct(ph['樣本外年化_最高'], 0)}）／"
                 f"{ui.pct(ph['近一年_平均'], 1)}" if ph else "（下次每日研究後提供）")
        st.markdown(ui.panel(f"{HZ[h]}｜自動選出母池 {cp['rule']}{cp['size']}（{RULE_ZH.get(cp['rule'], '')}）", ui.kv([
            ("模型", ui.esc(hb["chosen"]["variant"])),
            ("本次回測 樣本外年化／近一年／最大回撤", f"{ui.pct(ev.get('oos_cagr'), 1)}／{ui.pct(ev.get('hold_cagr'), 1)}／{ui.pct(ev.get('oos_mdd'), 1)}"),
            ("五種換股日平均 樣本外（範圍）／近一年", phtxt),
            ("驗收閘門通過", npass)]) + KY.fold(f"{ui.esc(wtxt)}", "目前因子權重（前 8）") + KY.fold(mtxt, "模型監控：有沒有更好的挑戰者")), unsafe_allow_html=True)


def snapshot_html() -> str:
    """v3.14 這份名單是哪一版：快照編號、雜湊鏈、資料包與研究結果是否一致。"""
    from kosto import snapshot as SN
    if not RES:
        return "<div class='kq-muted'>尚無每日研究結果。</div>"
    sn = RES.get("snapshot") or {}
    chain = ((RES.get("auto") or {}).get("snapshots")) or []
    ok, bad = SN.verify(chain)
    issues = SN.consistency(B.meta, RES)
    items = [("快照編號", f"<span class='kq-mono'>{ui.esc(sn.get('id', '–'))}</span>",
              f"資料日 {ui.esc(sn.get('data_asof', '–'))}｜模型 v{ui.esc(sn.get('model_version', '–'))}"),
             ("發布時間", ui.esc(str(sn.get("published_at", "–"))[:16].replace("T", " ")),
              f"同一天第 {chain[-1]['seq']} 版" if chain else "（v3.14 以前沒有快照）"),
             (ui.light("green" if ok and chain else "amber", "雜湊鏈"), f"{len(chain)} 筆",
              "完整（舊紀錄沒有被改動）" if ok and chain else (f"第 {bad} 筆斷開" if chain else "從 v3.14 開始累積")),
             (ui.light("green" if not issues else "amber", "資料包＝研究結果"), "一致" if not issues else "注意",
              "；".join(ui.esc(x) for x in issues) or f"設定雜湊 {ui.esc(sn.get('config_hash', '')[:8])}")]
    return ui.cards(items, raw=True)


def validate_html() -> str:
    """v3.14「模型驗證」（回應獨立同儕評審）：證據等級、三種基準、風險與成本、穩健性、消融、統計、可解釋性、評審對照。"""
    from kosto import review as rv
    f2 = lambda v: f"{v:+.2f}" if isinstance(v, (int, float)) else ui.esc(v)          # noqa: E731
    f1 = lambda v: f"{v:+.1f}" if isinstance(v, (int, float)) else ui.esc(v)          # noqa: E731
    h = f"<div class='kq-panel' style='margin-bottom:10px'>{ui.esc(rv.V314_NOTE)}</div>"
    h += ui.section("1. 證據等級", "回測數字不能都當成「樣本外」：只有上線後每天的前瞻紀錄是真正獨立的")
    h += ui.table(["等級", "期間", "能證明什麼"], [[f"<b>{ui.esc(a)}</b>", ui.esc(b), ui.esc(c)] for a, b, c in rv.V314_TIERS], left=(0, 1, 2))
    h += ui.section("2. 三種基準與歸因", "開發期、第一種換股日、年化 %；選股範圍＝同母池等權 − 0050，選股＝模型 − 同母池等權")
    h += ui.table(["期間／母池", "模型", "同母池等權", "0050", "選股範圍", "選股", "α（扣掉市場、規模、動能）", "動能係數", "規模係數", "最近 12 月 α t"],
                  [[f"<b>{ui.esc(n)}</b>", f"{m:.1f}", f"{e:.1f}", f"{b:.1f}", f1(sc), f1(se), f"{al:.1f}%（t {at:.2f}）", f"{bm:.2f}（t {tm:.1f}）",
                    f"{bs:.2f}", f"{ht:.2f}"] for n, m, e, b, sc, se, al, at, bm, tm, bs, ht in rv.V314_ATTR], left=(0,))
    h += ("<div class='kq-muted'>母池本身（中小型股等權）每年落後 0050；超額全部來自選股。選股有很強的動能與小型股傾向"
          "（動能係數約 1）。扣掉之後開發期 α 仍顯著，最近 12 個月期間太短、還不顯著。</div>")
    h += ui.section("3. 風險與成本壓力", "五種換股日平均、超額 %；v3.14 起回測一律「跌停賣不掉」")
    h += ui.table(["期間", "情境", "開發期超額", "開發期回撤", "最近 12 個月", "整段", "每年成本拖累"],
                  [[f"<b>{a}</b>", ui.esc(b), f"{c:.2f}", f"{d:.1f}", f2(e), f"{g:.2f}", f"{i:.1f}"] for a, b, c, d, e, g, i in rv.V314_STRESS],
                  left=(0, 1))
    h += "<div class='kq-muted'>短線換手最快、對成交成本最敏感：滑價 0.5% 時最近 12 個月轉為負。短線請用限價、避開流動性差的股票。</div>"
    h += ui.section("4. 穩健性", "營收相對同業的同業定義（預先宣告規則：中線開發期不少於現行 − 1pp 就改用前視風險較低的版本）")
    h += ui.table(["", "同業定義", "中線開發期", "IR", "回撤", "最近 12 個月", "整段", "短線 開發／整段", "長線 開發／整段", "IC 開發／最近 12 月", "判定"],
                  [[f"<b>{k}</b>", ui.esc(n), f"{a:.2f}", f"{b:.3f}", f"{c:.1f}", f"{d:.2f}", f"{e:.2f}", ui.esc(g), ui.esc(i), ui.esc(j), ui.esc(m)]
                   for k, n, a, b, c, d, e, g, i, j, m in rv.V314_B1], left=(0, 1, 10))
    h += "<div class='kq-muted' style='margin:8px 0 2px'><b>月營收可用日延後</b>（第一種換股日、新模型，超額 %）</div>"
    h += ui.table(["情境", "短線開發期", "中線開發期", "中線最近 12 個月", "中線整段", "長線開發期"],
                  [[ui.esc(n), f"{a:.2f}", f"{b:.2f}", f"{c:.2f}", f"{d:.2f}", f"{e:.2f}"] for n, a, b, c, d, e in rv.V314_B2], left=(0,))
    h += "<div class='kq-muted' style='margin:8px 0 2px'><b>五種換股日的範圍</b>（新模型，超額 %）</div>"
    h += ui.table(["期間／母池", "開發期 平均", "最差", "最好", "最近 12 個月 平均", "最差"],
                  [[f"<b>{ui.esc(n)}</b>", f"{a:.1f}", f"{b:.1f}", f"{c:.1f}", f"{d:.1f}", f"{e:.1f}"] for n, (a, b, c), (d, e) in rv.V314_PHASE], left=(0,))
    h += ui.section("5. 結構消融與集中度", "五種換股日平均、超額 %：拿掉一部分後還剩多少")
    h += ui.table(["版本", "短線開發期", "中線開發期", "中線回撤", "中線最近 12 個月", "中線整段", "長線開發期"],
                  [[ui.esc(n), f"{a:.2f}", f"{b:.2f}", f"{c:.1f}", f2(d), f"{e:.2f}", f"{g:.2f}"] for n, a, b, c, d, e, g in rv.V314_ABL], left=(0,))
    mx = rv.V314_MIX
    h += (f"<div class='kq-muted'>固定假說與稀疏模型各自都差很多，合在一起才是現在的水準。0050＋中線各半（開發期）：年化 {mx['mix'][0]:.1f}%、"
          f"回撤 {mx['mix'][1]:.1f}%、夏普 {mx['mix'][2]:.2f}（模型 {mx['model'][0]:.1f}%／{mx['model'][1]:.1f}%／{mx['model'][2]:.2f}；"
          f"0050 {mx['0050'][0]:.1f}%／{mx['0050'][1]:.1f}%／{mx['0050'][2]:.2f}）→ 怕回撤的人，各半的回撤接近 0050、夏普接近模型。</div>")
    h += ui.section("6. 統計", "Newey–West t、20 日區塊自助法 90% 區間（年化超額 %）、Deflated Sharpe（以 1,800 次試驗計）")
    h += ui.table(["母池", "開發期 t", "開發期 90% 區間", "整段 t", "整段 90% 區間", "最近 12 個月 90% 區間", "開發期為正機率", "Deflated Sharpe"],
                  [[f"<b>{ui.esc(n)}</b>", f"{a:.2f}", ui.esc(b), f"{c:.2f}", ui.esc(d), ui.esc(e), f"{g:.0%}",
                    f"<b style='color:{'var(--ok)' if i >= 0.95 else 'var(--warn)'}'>{i:.2f}</b>"] for n, a, b, c, d, e, g, i in rv.V314_STATS], left=(0,))
    h += "<div class='kq-muted'>Deflated Sharpe ≥ 0.95 才算統計上確定；目前 0.68～0.88：有優勢的機會較大，但還不能排除運氣。</div>"
    cr = rv.V314_CORR
    h += ui.section("7. 可解釋性", f"中線 BLEND500：權重 > 1% 的 {cr['n']} 個因子佔 {cr['share']:.0%}；有效因子數 {cr['eff']:.1f}")
    h += ui.table(["因子 A", "因子 B", "相關"], [[ui.esc(a), ui.esc(b), f"{c:.2f}"] for a, b, c in cr["high"]], left=(0, 1))
    h += ui.table(["家族", "IC 開發期", "扣掉動能後", "IC 最近 12 個月", "扣掉動能後"],
                  [[ui.esc(n), f"{a:.3f}", f"{b:.3f}", f"{c:.3f}", f"{d:.3f}"] for n, a, b, c, d in cr["inc"]], left=(0,))
    h += ui.section("8. 評審對照表", "獨立同儕評審（2026-11-19）每一項的處理；預先宣告：docs/v3.14_protocol.md")
    h += ui.table(["評審項目", "優先", "這次怎麼做", "結果"], [[f"<b>{ui.esc(a)}</b>", ui.esc(b), ui.esc(c), ui.esc(d)] for a, b, c, d in rv.V314_REVIEW],
                  left=(0, 2, 3))
    n_ideas = len(rv.IDEAS)
    n_ok = sum(1 for x in rv.IDEAS if x[5].startswith("✅"))
    h += (f"<div class='kq-muted'>試驗紀錄：歷次想法 {n_ideas} 組，其中 {n_ok} 組改變了模型（完整清單在「盤勢儀表板 → 模型體檢」）；"
          "若把每個想法的參數組合都算進去，約 1,800 次，所以統計檢定用 1,800 次試驗校正。</div>")
    return h


def v315_html() -> str:
    """v3.15 綜合第二、三份獨立評審：兩份意見對照、10 個事先固定的候選、0050 核心＋衛星、PBO。"""
    from kosto import review as rv
    f2 = lambda v: "0" if abs(v) < 0.005 else f"{v:+.2f}"          # noqa: E731
    f1 = lambda v: "0" if abs(v) < 0.05 else f"{v:+.1f}"           # noqa: E731
    h = ui.section("v3.15 綜合第二、三份評審", "每個建議寫成一個事先固定的候選，同一套資料與門檻；預先宣告：docs/v3.15_protocol.md")
    h += f"<div class='kq-panel' style='margin-bottom:10px'>{ui.esc(rv.V315_NOTE)}</div>"
    h += ui.table(["議題", "評審二（KOSTO Next）", "評審三（架構重構藍圖）", "這次怎麼處理"],
                  [[f"<b>{ui.esc(a)}</b>", ui.esc(b), ui.esc(c), ui.esc(d)] for a, b, c, d in rv.V315_COMPARE], left=(0, 1, 2, 3))
    b = rv.V315_BASE
    h += (f"<div class='kq-muted' style='margin:10px 0 2px'><b>候選與基準的差</b>（五種換股日平均，百分點；基準 v3.14 開發期超額 短 {b['dev'][0]:.1f}／中 {b['dev'][1]:.1f}／"
          f"長 {b['dev'][2]:.1f}；回撤正＝較淺）</div>")
    rows = []
    for k, n, src, kind, dv, ir, md, oo, hd, cons, q, vd in rv.V315_CAND:
        ok = vd.startswith("門檻全過")
        rows.append([f"<b>{k}</b>", ui.esc(n) + (ui.evidence("observe") if ok else ""), ui.esc(src), ui.esc(kind),
                     "／".join(f2(x) for x in dv), f"{ir:+.3f}" if ir else "–", "／".join(f1(x) for x in md), "／".join(f1(x) for x in oo),
                     f1(hd) if hd else "–", ui.esc(cons), f"{q:.2f}", f"<b>{ui.esc(vd)}</b>" if ok else ui.esc(vd)])
    h += ui.table(["", "候選", "來源", "類型", "開發期 短／中／長", "中線 IR", "回撤 短／中／長", "整段 短／中／長", "中線最近 12 月", "一致性", "q", "判定"],
                  rows, left=(0, 1, 2, 11))
    h += "<div class='kq-muted' style='margin:10px 0 2px'><b>兩種組合模式：0050 核心＋模型衛星</b>（第一種換股日；年化／最大回撤／夏普）</div>"
    pc = lambda t3: f"{t3[0]:.1f}%／{t3[1]:.1f}%" + (f"／{t3[2]:.2f}" if len(t3) > 2 else "")      # noqa: E731
    h += ui.table(["0050 比例", "中線 開發期", "中線 最近 12 個月", "長線 開發期", "長線 最近 12 個月"],
                  [[f"<b>{c:.0%}</b>", pc(a), pc(b_), pc(d), pc(e)] for c, a, b_, d, e in rv.V315_CORE], left=(0,))
    stt = rv.V315_STATS
    h += (f"<div class='kq-muted'>0050 七成＋模型三成的回撤比只買 0050 還淺、年化多約 12 個百分點：怕回撤時調整組合比例，比改選股模型有效（報酬型候選都沒有過關）。"
          f"短中線名單平均重疊 {stt['overlap']:.0%}（兩者擇一操作）。回測過度擬合機率 PBO {stt['pbo']:.2f}（{stt['pbo_cfg']} 個變體、CSCV 16 段）。</div>")
    return h


def v316_html() -> str:
    """v3.16 盤前日報的歷史驗證與前瞻命中率。"""
    from kosto import review as rv
    h = ui.section("盤前日報的歷史驗證（v3.16）", "2019～2023 估計、2024 年後檢驗；預先宣告：docs/v3.16_protocol.md")
    h += ui.table(["", "規則", "檢驗期結果", "門檻", "證據"], [[f"<b>{a}</b>", ui.esc(b), ui.esc(c), ui.esc(d), ui.evidence(e)] for a, b, c, d, e in rv.V316_RULES],
                  left=(0, 1, 2, 3))
    h += ui.table(["預估開盤", "天數", "實際開盤平均", "開盤→收盤（大型股）"],
                  [[ui.esc(a), str(b), f"{c:+.2f}%", f"{d:+.2f}%"] for a, b, c, d in rv.V316_BUCKETS], left=(0,))
    _, hist = morning_files()
    if hist:
        from kosto import morning as M
        sc = morning_score(BID, M.dumps(hist))
        if sc.get("n"):
            lt = "日報前瞻：{} 天已有實際開盤，方向命中 {}、平均誤差 {:.2f}%".format(sc["n"], "–" if sc.get("hit") is None else f"{sc['hit']:.0%}", sc["mae"] * 100)
            h += f"<div>{ui.light('green' if (sc.get('hit') or 0) >= 0.65 else 'amber', lt)}</div>"
    h += f"<div class='kq-muted'>{ui.esc(rv.V316_NOTE)}</div>"
    return h


def diagnostics_html() -> str:
    """v3.15 更新後自動異常診斷（第二份評審 9C；kosto/diagnose.py）：只警告、不改名單。"""
    dg = (RES or {}).get("diagnostics")
    h = ui.section("更新後異常診斷", "名單突變、缺值進榜、同產業過半、前瞻長期落後、資料未完整、母池更換；只警告，不改名單")
    if dg is None:
        return h + "<div class='kq-muted'>從 v3.15 的每日研究開始產生。</div>"
    if not dg:
        return h + f"<div>{ui.light('green', '今天沒有發現異常')}</div>"
    return h + "".join(f"<div style='margin:2px 0'>{ui.light('amber' if x['level'] == 'warn' else 'green', x['text'])}</div>" for x in dg)


def replay_section():
    """v3.15 每日歷史名單重現（第二份評審 9B）：當天實際公布的名單，不是用現在的模型回頭重算。"""
    au = (RES or {}).get("auto") or {}
    log = au.get("picks_log") or []
    st.markdown(ui.section("每日歷史名單重現", "選日期，看當天實際公布的名單（前瞻紀錄＋快照；不是用現在的模型回頭重算）"), unsafe_allow_html=True)
    dates = sorted({x["date"] for x in log}, reverse=True)
    if not dates:
        st.markdown("<div class='kq-muted'>還沒有紀錄。</div>", unsafe_allow_html=True)
        return
    d = st.selectbox("公布日期", dates, key="kq_replay")
    rows = [[f"<b>{HZ.get(x['h'], x['h'])}</b>", " ".join(f"{t} {ui.esc(NAMES[TIDX[t]]) if t in TIDX else ''}" for t in x["picks"])]
            for x in log if x["date"] == d]
    snaps = [x for x in (au.get("snapshots") or []) if x.get("data_asof") == d]
    st.markdown(ui.table(["期間", "當天公布的名單"], rows, left=(0, 1))
                + ("<div class='kq-muted'>快照：" + "；".join(f"{ui.esc(x['id'])} 第 {x['seq']} 版（{ui.esc(str(x.get('published_at', ''))[:16].replace('T', ' '))}）"
                                                         for x in snaps) + "</div>" if snaps else
                   "<div class='kq-muted'>這一天沒有快照（v3.14 以前只保存名單）。</div>"), unsafe_allow_html=True)


# ================================================================== v3.32 內部稽核（kosto/audit.py；docs/v3.32_audit.md）
from kosto import audit as AU  # noqa: E402

AUDIT_COL = {"sig": "var(--ok)", "pos": "var(--warn)", "neg": "var(--bad)", "na": "var(--muted)"}


@st.cache_data(show_spinner="稽核：重跑台股三個期間的回測（示範模式約 10 秒）…", max_entries=4)
def tw_navs(bid) -> dict:
    """台股短中長線：每日研究的回測淨值（走勢前進法）；示範模式沒有每日研究 → 用目前的模型設定重跑。"""
    out = {}
    for h in HZ:
        hb = hblock(h)
        if hb is not None and isinstance(hb.get("nav"), pd.DataFrame) and "策略" in hb["nav"]:
            out[h] = (hb["nav"]["策略"], hb["nav"]["0050"])
            continue
        try:
            rule, size, v = default_choice(h)
            R.cfg = CFG0
            ev = R.evaluate(rule, size, h, v, keep=True)
            res = ev["_res"]
            out[h] = (res.nav, res.bench)
        except Exception:  # noqa: BLE001
            continue
    return out


@st.cache_data(ttl=12 * 3600, show_spinner=False, max_entries=4)
def us_mix_navs(day: str) -> dict:
    """美股 ETF 配置（保守／穩健／積極，每日依比重再平衡的近似）與 SPY：Yahoo 10 年還原收盤（含息）。"""
    from kosto import income as INC
    mix = {k: (v.get("w") or {}) for k, v in (UE.research().get("mix") or {}).items() if k != "100% SPY"}
    syms = sorted({s for w in mix.values() for s in w} | {"SPY"})
    raw = INC.fetch_us(syms, timeout=10)
    if "SPY" not in raw:
        return {}
    R_ = pd.DataFrame({s: raw[s]["adj"] for s in syms if s in raw}).sort_index().ffill().pct_change(fill_method=None)
    spy = (1 + R_["SPY"].fillna(0)).cumprod()
    out = {"_SPY": spy}
    for name, w in mix.items():
        if not w or not all(s in R_ for s in w):
            continue
        r = sum(R_[s].fillna(0) * x for s, x in w.items())
        out[name] = (1 + r).cumprod()
    return out


@st.cache_data(ttl=6 * 3600, show_spinner=False, max_entries=4)
def us_audit_json(slot: str) -> dict:
    """美股個股模型的隨機進場檢驗（scripts/us_research.py --audit 每週產生，上傳到研究 release 的 us_audit.json）。"""
    import json
    if not REPO:
        return {}
    try:
        return json.loads(fetch_asset(REPO, RESEARCH_TAG, "us_audit.json", TOKEN).decode("utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def audit_series(bid) -> dict:
    """{名稱: (策略淨值, 基準淨值, 基準名, 類別)}：台股三期間、穩健型（0050＋模型）、台股 ETF 最佳組合（前推樣本外）、美股 ETF 配置。"""
    out = {}
    navs = tw_navs(bid)
    for h, zh in (("short", "台股個股・短線"), ("mid", "台股個股・中線"), ("long", "台股個股・長線")):
        if h in navs:
            out[zh] = (navs[h][0], navs[h][1], "0050", "台股個股")
    if len(navs) == 3:
        w = dict(planlib.PROFILES["穩健型"])
        bl = planlib.blend_nav({**{h: navs[h][0] for h in navs}, "0050": navs["mid"][1]}, w)
        if len(bl):
            out["台股穩健型（0050＋模型）"] = (bl, navs["mid"][1].reindex(bl.index), "0050", "台股配置")
    try:
        from kosto import divcal as DC
        from kosto import income as INC
        cx = etf_ctx()
        if cx is not None:
            cands = DC.universe(cx["t"], cx["tr"], 504, min_amt=0.5, cap=14, must=INC.TW_CORE + INC.TW_DIV)
            if len(cands) >= 3:
                res = etf_mix(bid, tuple(cands), "calmar", 3, False, f"{len(cx['amap'])}")
                wf = res.get("wf") or {}
                if wf.get("oos") and wf.get("bench"):
                    out["台股 ETF 最佳組合（前推樣本外）"] = (wf["oos"]["nav"], wf["bench"]["nav"], "0050", "台股 ETF")
    except Exception:  # noqa: BLE001
        pass
    try:
        um = us_mix_navs(f"{pd.Timestamp.now(tz='Asia/Taipei'):%Y%m%d}")
        for k, v in um.items():
            if not k.startswith("_"):
                out[f"美股 ETF・{k}"] = (v, um["_SPY"], "SPY", "美股 ETF")
    except Exception:  # noqa: BLE001
        pass
    return out


@st.cache_data(show_spinner="稽核：隨機進場（D+O）統計檢定…", max_entries=8)
def audit_matrix(bid, years: float, us_day: str) -> pd.DataFrame:
    ser = audit_series(bid)
    if not ser:
        return pd.DataFrame()
    return AU.matrix(ser, years=years, n_boot=1500)


def audit_heat_html(df: pd.DataFrame) -> str:
    """模型 × O 日的判斷熱圖（每格：平均超額、勝率；顏色＝判斷）。"""
    names = list(dict.fromkeys(df["name"]))
    head = "".join(f"<th>{AU.O_ZH.get(o, o)}<br><span class='kq-sub'>D+{o}</span></th>" for o in AU.OS)
    body = []
    for nm in names:
        g = df[df["name"] == nm].set_index("O")
        cells = []
        for o in AU.OS:
            if o not in g.index:
                cells.append("<td class='na'>–</td>")
                continue
            r = g.loc[o]
            if r["code"] == "na":
                cells.append("<td class='na'>資料不足</td>")
                continue
            tip = (f"平均超額 {r['mean'] * 100:+.2f}%｜中位數 {r['median'] * 100:+.2f}%｜勝率 {r['win']:.0%}｜NW t {r['t']:.2f}｜"
                   f"自助法 p {r['p_boot']:.3f}｜q {r['q']:.3f}｜{int(r['n'])} 個進場日（{r['since']}～{r['end']}）")
            cells.append(f"<td class='{r['code']}' title='{ui.esc(tip)}'><b>{r['mean'] * 100:+.1f}%</b><span>勝率 {r['win']:.0%}</span>"
                         f"<em>{ui.esc(r['verdict'])}</em></td>")
        kind, bn = g["kind"].iloc[0], g["bench"].iloc[0]
        body.append(f"<tr><th class='l'>{ui.esc(nm)}<span class='kq-sub'>{ui.esc(kind)}・對 {ui.esc(bn)}</span></th>{''.join(cells)}</tr>")
    return f"<div class='kq-wrap'><table class='kq-heat'><thead><tr><th class='l'>模型／配置</th>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"


def audit_checks_html(checks: list) -> str:
    icon = {"ok": "✓", "warn": "!", "fail": "✕"}
    rows = "".join(f"<div class='kq-chk2 {c['status']}'><span class='i'>{icon.get(c['status'], '•')}</span><div><b>{ui.esc(c['item'])}</b>"
                   f"<span>{ui.esc(c['detail'])}</span>" + (f"<small>{ui.esc(c['why'])}</small>" if c.get("why") else "") + "</div></div>"
                   for c in checks)
    return f"<div class='kq-chklist'>{rows}</div>"


def audit_conclusion(sm: dict) -> list:
    """依結果自動寫結論（不誇大）。"""
    lines = []
    for nm, s in sm.items():
        tot = s["cells"] - s["na"]
        if not tot:
            continue
        if s["sig"] == tot:
            t = f"<b>{ui.esc(nm)}</b>：{tot} 個持有期間全部「顯著勝出」{ui.esc(s['bench'])}。"
        elif s["neg"] == 0 and s["sig"]:
            t = f"<b>{ui.esc(nm)}</b>：{s['sig']}／{tot} 個期間顯著勝出，其餘勝出但不顯著。"
        elif s["neg"] == 0:
            t = f"<b>{ui.esc(nm)}</b>：平均都贏 {ui.esc(s['bench'])}，但統計上都不顯著。"
        else:
            t = f"<b>{ui.esc(nm)}</b>：{s['neg']}／{tot} 個期間落後 {ui.esc(s['bench'])}" + (f"、{s['sig']} 個顯著勝出" if s["sig"] else "") + "。"
        lines.append(t)
    return lines


def audit_section():
    """v3.32 內部稽核：資料與程式檢查、隨機進場（D+O）回溯驗證（台股、ETF、美股）、結論與改善。"""
    from kosto.charts import audit_hist, nav_figure
    st.markdown(ui.section("內部稽核（v3.32）", "資料來源、程式邏輯、選股正確性；過去 3 年隨機時間點進場、持有 O 日，是否顯著勝過 0050／SPY（預先寫好的判斷：docs/v3.32_audit.md）"),
                unsafe_allow_html=True)
    if B.meta.get("synthetic"):
        st.markdown("<div class='kq-warn'>目前是<b>示範模式（合成資料）</b>：下面的數字只用來展示稽核怎麼算、怎麼看，<b>沒有任何投資意義</b>；"
                    "接上每日研究後會自動改用真實的最新資料重算。</div>", unsafe_allow_html=True)
    per = st.segmented_control("檢驗期間", ["最近 3 年（含開發期）", "最近 1 年（多為歷史留出）"], default="最近 3 年（含開發期）", key="au_per") or "最近 3 年（含開發期）"
    years = 3.0 if per.startswith("最近 3") else 1.0
    day = f"{pd.Timestamp.now(tz='Asia/Taipei'):%Y%m%d}"
    df = audit_matrix(BID, years, day)
    checks = AU.data_checks(B, RES, today=pd.Timestamp.now(tz="Asia/Taipei").tz_localize(None))
    n_ok = sum(1 for c in checks if c["status"] == "ok")
    sm = AU.summary(df) if len(df) else {}
    n_sig = int((df["code"] == "sig").sum()) if len(df) else 0
    n_all = int((df["code"] != "na").sum()) if len(df) else 0
    st.markdown("<div class='kq-hgrid' style='margin-bottom:12px'>"
                + ui.kpi("資料檢查", f"{n_ok}<small>／{len(checks)} 通過</small>", "基準、異常報酬、新舊、檔數、覆蓋率、對齊", "var(--ok)" if n_ok == len(checks) else "var(--warn)")
                + ui.kpi("程式邏輯檢查", f"{len(AU.CODE_CHECKS)}<small> 項自動測試</small>", "不偷看未來、成交時點、含息、成本、漲跌停", "var(--ok)")
                + ui.kpi("本次發現並修正", "2<small> 項</small>", "同業比較的前視；0050 異常日防護", "#2552aa")
                + ui.kpi("隨機進場顯著勝出", f"{n_sig}<small>／{n_all} 格</small>", f"{per}；BH 校正後", "var(--ok)" if n_all and n_sig / n_all >= 0.6 else "var(--warn)")
                + "</div>", unsafe_allow_html=True)
    if len(df):
        st.markdown("<div class='kq-muted' style='margin:2px 0 6px'><b style='color:var(--strong)'>隨機進場（D+O）判斷表</b>　"
                    "每格＝任一天 D 進場、持有 O 個交易日，相對基準的平均超額與勝率；藍＝顯著勝出、琥珀＝勝出但不顯著、紫紅＝落後（滑過看 t、p、q）</div>",
                    unsafe_allow_html=True)
        st.markdown(audit_heat_html(df), unsafe_allow_html=True)
        st.markdown("<div class='kq-panel' style='margin-top:10px'><h4>結論（依上表自動產生）</h4>" + ui.bullets(audit_conclusion(sm)) + "</div>",
                    unsafe_allow_html=True)
        a, b = st.columns([1, 1])
        names = list(dict.fromkeys(df["name"]))
        nm = a.selectbox("看分布：模型", names, index=names.index("台股個股・中線") if "台股個股・中線" in names else 0, key="au_nm")
        o = b.segmented_control("持有天數 O", list(AU.OS), default=20, format_func=lambda x: f"{x} 日（{AU.O_ZH[x]}）", key="au_o") or 20
        row = df[(df["name"] == nm) & (df["O"] == o)]
        if len(row) and row.iloc[0]["code"] != "na":
            r = row.iloc[0]
            c1, c2 = st.columns([1, 1])
            with c1:
                st.plotly_chart(audit_hist(r["sample"], r["mean"], f"隨機 {r['n_random']} 個進場日：持有 {o} 日的超額（對 {r['bench']}）", dark=DARK),
                                width="stretch", theme=None, key="au_hist", config={"displaylogo": False, "displayModeBar": False})
            with c2:
                ser = audit_series(BID).get(nm)
                if ser:
                    since = pd.Timestamp(r["since"])
                    s_, b_ = ser[0][ser[0].index >= since], ser[1].reindex(ser[0].index)[ser[0].index >= since]
                    st.plotly_chart(nav_figure({nm: s_ / s_.iloc[0], ser[2]: b_ / b_.dropna().iloc[0]}, height=260, log=False, dark=DARK),
                                    width="stretch", theme=None, key="au_nav", config={"displaylogo": False, "displayModeBar": False})
            st.markdown(f"<div class='kq-muted'>{int(r['n'])} 個可能的進場日（{r['since']}～{r['end']}）：平均超額 {r['mean'] * 100:+.2f}%"
                        f"（年化約 {r['ann'] * 100:+.1f}%）、中位數 {r['median'] * 100:+.2f}%、勝率 {r['win']:.0%}、最差 5% {r['p05'] * 100:+.1f}%、最好 5% {r['p95'] * 100:+.1f}%；"
                        f"Newey–West t {r['t']:.2f}、區塊自助法 p {r['p_boot']:.3f}、BH q {r['q']:.3f} → <b>{ui.esc(r['verdict'])}</b>。</div>",
                        unsafe_allow_html=True)
    else:
        st.info("還沒有回測淨值可以檢驗（每日研究完成後就會出現）。")
    ua = us_audit_json(day)
    with st.expander("美股個股模型（標普 500 時點成分股、含已下市，2004 起）", expanded=False):
        if ua.get("cells"):
            ud = pd.DataFrame(ua["cells"])
            st.markdown(audit_heat_html(ud), unsafe_allow_html=True)
            st.caption(f"資料：{ua.get('source', '')}｜產生：{ua.get('built', '')}｜最近 3 年與 2004～2021 開發期分開列出。")
        g = pd.DataFrame(UE.research().get("grid") or [])
        if len(g):
            t = g[g["period"].isin(["dev", "val", "blind"])].groupby(["period"])["excess"].agg(["median", lambda x: (x > 0).mean()])
            t.columns = ["超額中位數", "贏 SPY 的比例"]
            st.markdown(ui.table(["期間", "108 組模型的年化超額中位數", "贏 SPY 的組合比例"],
                                 [[{"dev": "開發期 2004–2021", "val": "驗證期 2022–2024", "blind": "歷史留出 2025–2026/11"}.get(k, k),
                                   ui.pct(v["超額中位數"], 1, color=True), f"{v['贏 SPY 的比例']:.0%}"] for k, v in t.iterrows()], left=(0,)),
                        unsafe_allow_html=True)
        st.markdown("<div class='kq-muted'>誠實結論：美股個股模型最近兩年（動能行情）大幅贏 SPY，但 2004～2021 長期沒有贏、預先寫好的門檻沒過；"
                    "「最近 3 年」剛好落在動能最強的期間，不能代表長期。因此美股仍以 ETF 為核心，個股名單只供參考。"
                    + ("" if ua.get("cells") else "隨機進場檢驗由 scripts/us_research.py --audit 每週產生（需加 v3.32 的 us_audit 工作流程，見更新說明）。")
                    + "</div>", unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("<div class='kq-box'><h5>資料檢查 <small>每次開頁面都重新檢查研究資料包</small></h5>" + audit_checks_html(checks) + "</div>",
                    unsafe_allow_html=True)
    with c2:
        st.markdown("<div class='kq-box'><h5>程式邏輯稽核 <small>自動測試，每次修改都會跑</small></h5>"
                    + audit_checks_html([{"item": a, "status": "ok", "detail": b} for a, b in AU.CODE_CHECKS]) + "</div>", unsafe_allow_html=True)
    st.markdown("<div class='kq-panel' style='margin-top:10px'><h4>這次稽核找到、改了什麼</h4>" + ui.bullets([
        "<b>前視（看到未來）</b>：模型使用中的「營收年增相對同業」（15% 權重）在算同業中位數時，納入了「之後才上市」公司的營收（興櫃時期就公布），"
        "而且同業檔數用整段期間出現過的股票決定。已改成只用<b>當天已上市</b>、當天至少 5 檔有值。修正後用「截斷資料重建」比對：截斷日以前的所有排名完全相同。",
        "<b>基準防護</b>：0050 一天最多漲跌 10%，原本只把超過 ±20% 的截掉；若某天分割或除息的參考價沒抓到，可能出現 −20% 的假跌，讓模型看起來贏很多。"
        "現在超過 ±10.5% 一律當資料錯誤（0 報酬）並列在資料檢查。",
        "<b>選股邏輯確認</b>：收盤決定、隔天開盤買（漲停開盤買不到）、持有 H 天後開盤賣（跌停賣不掉就延後）、成本照實際換手扣、每 6 個月只用到期的資料重估權重——都有自動測試。",
        "<b>限制</b>：台股模型的因子、母池、參數是用 2019～2025 選出來的，「最近 3 年」大部分是開發期 → 一定偏樂觀；最近 12 個月歷史留出與上線後的前瞻紀錄才是真的樣本外。"]) + "</div>",
        unsafe_allow_html=True)


CHAPTERS = (("現況", "先看部署之後的真實名單：累積了幾份、該不該停、實際押在哪裡。"), ("研究證據", "每次只動一件事的對照，和每個因子長期、近期的表現。都是歷史歸因，不能拿來證明以後會賺。"),
            ("歷史體檢", "和 0050、台積電一檔、只買 ETF 放在一起比；拆開看風險、成本和集中度。"), ("歷年檢驗", "3.15 到 3.26 每一次先寫規則再跑的檢驗，通過的和沒通過的都留著。"))      # v3.50.0 整頁兩萬八千像素 → 分四章


def page_arena():
    """v3.54.0（RC20）全部因子重新競爭：結論、成績、權重、四種用途的貢獻、外層年度、成本、每天封存、缺口。"""
    header()
    from kosto import arena_page as AP
    from kosto.signals20 import SPEC as S20
    zh = {**dict(zip(B.meta["factors"], B.meta.get("factor_zh") or B.meta["factors"])), **((B.meta.get("x1") or {}).get("names") or {}), **{k: v[1] for k, v in S20.items()}, "X_postopen": "美股衝擊（盤前）"}
    safe_block("重新競爭", AP.render, (RES or {}).get("rc20"), dict(zip(B.tickers, B.meta["names"])), zh, ((RES or {}).get("lines") or {}).get("rows"), ((RES or {}).get("auto") or {}).get("rc20_proposals"))


@st.cache_data(ttl=600, max_entries=8, show_spinner=False)
def remote_json(name: str) -> dict:
    """自動驗效寫好的 JSON：GitHub 模式讀 kosto-research，本機讀 artifacts/。讀不到就是空的，畫面會寫還沒有。"""
    import json
    p = Path("artifacts") / name
    if REPO:
        try:
            return json.loads(fetch_asset(REPO, RESEARCH_TAG, name, TOKEN).decode("utf-8"))
        except Exception:  # noqa: BLE001
            pass
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    except ValueError:
        return {}


def page_history():
    """v3.55.0（RC21）歷史驗效：真實報告、逐日盲走、長歷史、方法與缺口。"""
    header()
    from kosto import history_page as HP
    safe_block("歷史驗效", HP.render, remote_json("rc21.json"), remote_json("rc21_long.json"), remote_json("autopilot.json"))


def page_autopilot():
    """v3.55.0（RC21 第 6 節）自動驗效中心。"""
    header()
    from kosto import autopilot_page as AO
    safe_block("自動驗效", AO.render, remote_json("autopilot.json"), remote_json("forward.json"), remote_json("intraday.json"), RES, now_tpe(), bool(B.meta.get("synthetic")))


def page_validate():
    header()
    safe_block("模型驗證現況", lambda: st.markdown(vstatus_card(False), unsafe_allow_html=True))    # v3.35 驗證還有沒有在持續
    safe_block("驗證報告下載", report_download, "validate")                                     # v3.36 給模型修正參考
    with st.container(key="kq_chap"):
        now, proof, check, past = (KY.within(t, *a) for t, a in zip(st.tabs([k for k, _ in CHAPTERS]), (("v_now", 2), ("v_proof",), ("v_check",), ("v_past", 0, "每一輪研究"))))
    dek = lambda i: st.markdown(f"<p class='kq-chdek'>{CHAPTERS[i][1]}</p>", unsafe_allow_html=True)                                   # noqa: E731
    with now:
        dek(0)
        safe_block("上線以來的真實驗效", live_section)                                              # v3.42 真實數字初步驗效
        safe_block("和 0050 的差", lag_section)                                                     # v3.52.0 落後來源拆成五塊
        safe_block("停用、試行與因子證據", govern_section)                                          # v3.49.8 RC15：停用線、因子總表、增量、逐項差異、封存、多重試驗；v3.50.0 押在哪裡
        safe_block("更新後異常診斷", lambda: st.markdown(diagnostics_html(), unsafe_allow_html=True))
        with st.expander("名單是哪一版、以前每天公布了什麼"):
            safe_block("名單版本", lambda: st.markdown(snapshot_html(), unsafe_allow_html=True))
            safe_block("每日歷史名單重現", replay_section)
    with proof:
        dek(1)
        safe_block("研究證據", evidence_section)                                                    # v3.49.7 RC14：每次只動一件事
        safe_block("前瞻樣本對帳與模型結構", structure_section)                                     # v3.49.5 RC12
        safe_block("因子可參考性", factor_section)                                                  # v3.42 長期 × 近期
    with check:
        dek(2)
        safe_block("模型全面體檢", checkup_section)                                           # v3.34 模型全面體檢（規則選出的組合）
        safe_block("截長補短", bujin_section)                                                       # v3.42 不改選股模型的補法
        st.markdown(validate_html(), unsafe_allow_html=True)
        safe_block("內部稽核", audit_section)
        st.markdown(f"<div class='kq-muted' style='margin:4px 0'>證據徽章：{ui.evidence('tested')} 經過歷史回測與門檻的核心訊號（選股排名）；"
                    f"{ui.evidence('ref')} 輔助資訊（價位尺、價格適合度、環境卡、標籤、持股建議）；{ui.evidence('observe')} 影子模型每天追蹤、尚未進模型</div>",
                    unsafe_allow_html=True)
    with past:
        dek(3)
        st.markdown(ui.section("巴菲特式選股與最佳參數（v3.26）", "好公司合理價、恐懼時貪婪、90/10 對照；現行參數是不是穩健的高原；預先宣告：docs/v3.26_protocol.md"),
                    unsafe_allow_html=True)
        with st.expander("展開 v3.26 結果", expanded=KY.folded()):
            st.markdown(buffett_html(), unsafe_allow_html=True)
            st.markdown("<div class='kq-muted' style='margin:10px 0 2px'><b>參數高原</b>（最佳參數是一整片都好，還是只有一個點特別好？）</div>"
                        + plateau_html(), unsafe_allow_html=True)
        st.markdown(ui.section("籌碼擁擠研究（v3.24）", "主動式 ETF／投信重倉股在大跌日、大漲日與之後的表現；影子模型 W11、W12；預先宣告：docs/v3.24_protocol.md"),
                    unsafe_allow_html=True)
        with st.expander("展開 v3.24 結果", expanded=KY.folded()):
            st.markdown(crowd_html(), unsafe_allow_html=True)
        st.markdown(ui.section("贏 0050 研究（v3.23）", "報酬與回撤都勝過 0050 的組合、為何難贏 0050、短中長線重疊、費氏回撤、知名理論；預先宣告：docs/v3.23_protocol.md"),
                    unsafe_allow_html=True)
        with st.expander("展開 v3.23 結果", expanded=KY.folded()):
            st.markdown(beat0050_html(), unsafe_allow_html=True)
        st.markdown(ui.section("挑戰架構（v3.20）", "機器學習排序、集成、濾網、美股 GBM 都沒有贏過現行線性架構；採用五種換股日共識組合；預先宣告：docs/v3.20_protocol.md"),
                    unsafe_allow_html=True)
        with st.expander("展開 v3.20 挑戰架構結果", expanded=KY.folded()):
            st.markdown(v320_html(), unsafe_allow_html=True)
        st.markdown(ui.section("全方位驗證（v3.19）", "隨機名單對照、統計可信度、壓力測試、逐年穩定度、台美連動、美股第四輪；預先宣告：docs/v3.19_protocol.md"),
                    unsafe_allow_html=True)
        with st.expander("展開 v3.19 全方位驗證結果", expanded=KY.folded()):
            st.markdown(v319_html(), unsafe_allow_html=True)
        st.markdown(ui.section("全天候檢視（v3.18）", "模型在台股／美股各種狀態下的表現、哪些因子有效、會自己調整的候選；預先宣告：docs/v3.18_protocol.md"),
                    unsafe_allow_html=True)
        st.markdown(weather_html(), unsafe_allow_html=True)
        with st.expander("8 個面向的狀態拆解、因子 IC、5 個候選的檢驗、名單曝險（v3.18）", expanded=KY.folded()):
            st.markdown(v318_html(), unsafe_allow_html=True)
        with st.expander("崩跌檢驗（v3.17）：歷史 6 次崩跌、模型表現、急跌選股規則", expanded=KY.folded()):
            st.markdown(crash_history_html(), unsafe_allow_html=True)
        st.markdown(v316_html(), unsafe_allow_html=True)
        st.markdown(v315_html(), unsafe_allow_html=True)


def page_lab():
    header()
    names_lab = ["自動研究結果", "自行試驗（選用）", "母池測試", "因子", "新舊比較", "報告/系統", "3.49 R2′（研究副本）",
                 "實績閉環"]
    jump = {"r349": names_lab[6], "loop": names_lab[7]}                 # v3.49：?tab=r349；v3.49.1：?tab=loop 直接開
    tabs = st.tabs(names_lab, default=jump.get(st.query_params.get("tab", "")))
    with tabs[6]:
        safe_block("3.49 R2′ 研究副本", lab_r349_tab)
    with tabs[7]:
        safe_block("3.49.1 實績閉環", lab_loop_tab)
    with tabs[0]:
        auto_research_tab()
    with tabs[1]:
        st.write("調整設定後按「執行」，直接使用預先算好的因子庫，數秒內完成走勢前進回測（含交易成本）。")
        with st.form("quick_form"):
            a1, a2, a3 = st.columns(3)
            h = a1.selectbox("期間", HORIZON_KEYS, format_func=lambda x: HZ[x], index=1)
            d_rule, d_size, d_v = default_choice(h)
            rule = a2.selectbox("母池規則", list(RULES), index=list(RULES).index(d_rule), format_func=lambda r: f"{r} {RULE_ZH[r]}")
            size = a3.select_slider("母池大小", [100, 150, 200, 300, 400, 500], value=d_size)
            b1, b2, b3 = st.columns(3)
            mode_lab = b1.selectbox("模型", list(MODES), index=list(MODES.values()).index(d_v.mode) if d_v.mode in MODES.values() else 0)
            lam = b2.slider("科斯托蘭尼族群最低權重 λ", 0.0, 0.9, float(d_v.lam if d_v.mode == "opt" else 0.4), 0.05)
            expo = b3.selectbox("市場階段持股水位", list(EXPO), index=list(EXPO).index(d_v.exposure), format_func=lambda x: EXPO[x])
            c0, c1, c2, c3, c4 = st.columns(5)
            stage_on = c0.checkbox("個股雞蛋階段閘門", value=bool(CFG0["kostolany"]["block_stages"]),
                                   help="A3過熱/B1/B2 不買。v1.1 實測拖累績效，預設關閉")
            dtop_on = c1.checkbox("M頭閘門", value=d_v.gates)
            hyst = c2.slider("續抱遲滯倍數", 1.0, 4.0, float(CFG0["horizons"][h]["hysteresis"]), 0.25)
            stop0 = CFG0["horizons"][h]["stop_loss"] or 0.0
            stop = c3.slider("停損（0=不停損）", 0.0, 0.4, float(stop0), 0.01)
            topk = c4.slider("持股檔數", 5, 20, CFG0["research"]["top_k"])
            s1, s2, s3, s4 = st.columns(4)
            sk = s1.slider("精簡因子數 k", 2, 12, int(getattr(d_v, "k", 5)))
            stmin = s2.select_slider("因子 t 值門檻", [0.5, 1.0, 1.5, 2.0, 2.5], value=float(getattr(d_v, "tmin", 1.0)))
            kplus = s3.checkbox("科斯托蘭尼加強(另保留2個K因子30%)", value=bool(getattr(d_v, "kK", 0)))
            WMODES = {"equal": "等權", "rank": "名次加權(1.5→0.5)", "sqrt_cap": "市值平方根加權", "invvol": "波動倒數加權"}
            w0 = getattr(d_v, "weighting", None) or CFG0["horizons"][h].get("weighting", "equal")
            wmode = s4.selectbox("持股權重", list(WMODES), index=list(WMODES).index(w0), format_func=lambda x: WMODES[x])
            t1, t2, t3, t4 = st.columns(4)
            anc = t1.slider("趨勢錨比例(相對強度/動能)", 0.0, 0.6, float(getattr(d_v, "anchor", 0.0)), 0.05)
            gbl = t2.slider("成長動能假說比例(V23.1)", 0.0, 1.0, float(getattr(d_v, "growth_blend", 0.0)), 0.1)
            to50 = t3.checkbox("沒買股票的資金放 0050", value=CFG0["horizons"][h].get("residual", "cash") == "bench")
            ohot = t4.checkbox("不追高(RSI>84/乖離>14%不買)", value=bool(CFG0["kostolany"].get("overheat_gate", False)))
            with st.expander("進階：族群先驗權重 / 成本"):
                fp = CFG0["horizons"][h]["family_prior"]
                e1, e2, e3, e4, e5 = st.columns(5)
                pT = e1.number_input("技術T", 0.0, 1.0, float(fp["T"]), 0.05)
                pC = e2.number_input("籌碼C", 0.0, 1.0, float(fp["C"]), 0.05)
                pF = e3.number_input("基本F", 0.0, 1.0, float(fp["F"]), 0.05)
                pK = e4.number_input("科斯托蘭尼K", 0.0, 1.0, float(fp["K"]), 0.05)
                disc = e5.number_input("手續費折扣", 0.1, 1.0, float(CFG0["costs"]["fee_discount"]), 0.05)
            go = st.form_submit_button("▶ 執行", type="primary", width="stretch")
        if go:
            cfg = copy.deepcopy(CFG0)
            tot = pT + pC + pF + pK or 1
            cfg["horizons"][h]["family_prior"] = {"T": pT / tot, "C": pC / tot, "F": pF / tot, "K": pK / tot}
            cfg["horizons"][h]["hysteresis"] = hyst
            cfg["horizons"][h]["stop_loss"] = stop or None
            cfg["research"]["top_k"] = int(topk)
            cfg["costs"]["fee_discount"] = disc
            v = Variant(f"自訂 {mode_lab} λ={lam:.2f} 水位={expo}", MODES[mode_lab], lam, expo, stage_on or dtop_on,
                        stage_gate=stage_on, dtop_gate=dtop_on, k=int(sk), tmin=float(stmin), kK=2 if kplus else 0,
                        lamK=0.3 if kplus else 0.0, weighting=wmode, anchor=float(anc), growth_blend=float(gbl),
                        residual="bench" if to50 else "cash", overheat=bool(ohot),
                        hyp_blend=float(getattr(d_v, "hyp_blend", 0.0)), hypothesis=getattr(d_v, "hypothesis", None),
                        label_h=getattr(d_v, "label_h", None))
            if v.mode == "sparse":
                v.name = (f"自訂 精簡{sk}因子 t>{stmin:g}{'＋K' if kplus else ''}{f'＋趨勢錨{anc:.0%}' if anc else ''}"
                          f"{f'＋成長假說{gbl:.0%}' if gbl else ''} 水位={expo}")
            R.cfg = cfg
            with st.spinner("回測中…"):
                ev = R.evaluate(rule, size, h, v, keep=True)
                ew = R.pool_ew(rule, size, h)
                lt = R.latest(h, rule, size, v, ev["_res"])
            R.cfg = CFG0
            st.session_state["quick_res"] = {"cfg": cfg, "h": h, "rule": rule, "size": size, "v": v, "ev": ev, "ew": ew, "lt": lt}
        q = st.session_state.get("quick_res")
        if q:
            ev, res = q["ev"], q["ev"]["_res"]
            m = st.columns(4)
            m[0].metric("開發期 CAGR", f"{ev.get('dev_cagr', np.nan):.1%}", f"0050 {ev.get('dev_bench_cagr', np.nan):.1%}")
            m[1].metric("開發期 Sharpe / MDD", f"{ev.get('dev_sharpe', np.nan):.2f}", f"MDD {ev.get('dev_mdd', np.nan):.1%}",
                        delta_color="off")
            m[2].metric("歷史留出 CAGR", f"{ev.get('hold_cagr', np.nan):.1%}", f"0050 {ev.get('hold_bench_cagr', np.nan):.1%}")
            m[3].metric("每次周轉率", f"{res.turnover:.0%}", f"年成本 {res.cost_drag:.1%}", delta_color="off")
            nav = pd.DataFrame({"策略": res.nav, "0050": res.bench, "母池等權": q["ew"].nav.reindex(res.nav.index)})
            st.line_chart(nav, height=320)
            st.caption(f"樣本外 {R.B.sig_dates[R.first_oos].date()} 起；歷史留出 {R.B.sig_dates[R.holdout].date()} 起（歷史留出不參與任何挑選）。")
            from kosto.metrics import yearly_table
            st.dataframe(yearly_table(res.nav, res.bench).style.format("{:.1%}"), width="stretch")
            with st.expander("今日名單（此設定）"):
                st.dataframe(picks_frame(q["lt"]["picks"]), hide_index=True, width="stretch")
            with st.expander("每期名單紀錄"):
                tr = res.tranches.copy()
                tr["picks"] = tr["picks"].map(lambda x: " ".join(x))
                st.dataframe(tr[["date", "stage", "exposure", "n_filled", "ret", "bench", "picks"]], hide_index=True,
                             width="stretch")
            cA, cB = st.columns(2)
            cA.download_button("下載此設定 (config_used.yaml)", dump_yaml(q["cfg"]).encode("utf-8"), "config_used.yaml",
                               width="stretch")
            if cB.button("產生此設定完整報告（含消融，約 30 秒）", width="stretch"):
                R.cfg = q["cfg"]
                with st.spinner("產生報告…"):
                    rep = R.single(q["h"], q["rule"], q["size"], q["v"])
                    st.session_state["quick_zip"] = build_zip(rep, q["cfg"])
                R.cfg = CFG0
            if st.session_state.get("quick_zip"):
                st.download_button("下載報告 ZIP", st.session_state["quick_zip"], "kosto_quick_report.zip", "application/zip",
                                   width="stretch")
    with tabs[2]:
        st.write("比較 5 種母池規則 × 6 種大小（同一模型、只看開發期）。")
        if RES:
            for h in [x for x in HORIZON_KEYS if x in RES["horizons"]]:
                hb = RES["horizons"][h]
                st.subheader(f"{HZ[h]}：選定 {hb['chosen_pool']['rule']}{hb['chosen_pool']['size']}")
                pt = hb["pool_table"]
                piv = pt.pivot_table(index="rule", columns="size", values="score")
                piv.index = [f"{i} {RULE_ZH.get(i, '')}" for i in piv.index]
                st.dataframe(piv.style.format("{:.2f}"), width="stretch")
        else:
            st.info("尚無完整研究結果（GitHub Actions 每日自動產生）。")
    with tabs[3]:
        f1, f2, f3 = st.columns(3)
        hf = f1.selectbox("期間  ", HORIZON_KEYS, format_func=lambda x: HZ[x], index=1)
        d_rule, d_size, d_v = default_choice(hf)
        rf = f2.selectbox("母池  ", list(RULES), index=list(RULES).index(d_rule))
        sf = f3.select_slider("大小  ", [100, 150, 200, 300, 400, 500], value=d_size)
        with st.spinner("計算因子 IC…"):
            ft = cached_factor_table(BID, hf, rf, sf, vkey(d_v))
        ft = ft[ft["horizon_ok"]]
        st.bar_chart(ft.set_index("中文")["ic_dev"], height=320)
        st.dataframe(ft[["factor", "中文", "family", "coverage", "ic_dev", "t_dev", "ic_holdout", "ic_all", "weight"]]
                     .style.format({"coverage": "{:.0%}", "ic_dev": "{:.3f}", "t_dev": "{:.1f}", "ic_holdout": "{:.3f}",
                                    "ic_all": "{:.3f}", "weight": "{:+.3f}"}), hide_index=True, width="stretch")
        st.caption("IC＝因子排名與未來報酬排名的相關；台股 0.02~0.06 已屬有用。")
    with tabs[4]:
        st.write("上傳其他選股系統的名單 CSV／ZIP（含「日期＋股票代號」），用同一引擎、同一進出場與成本比較。")
        up = st.file_uploader("上傳 CSV / ZIP", type=["csv", "zip"])
        if up is not None:
            try:
                ext = parse_external(up.name, up.getvalue())
                st.success(f"讀到 {len(ext)} 筆名單（期間 {sorted(ext['horizon'].unique().tolist())} 日）")
                ours = {}
                with st.spinner("計算本系統同期名單…"):
                    for h in HORIZON_KEYS:
                        H = CFG0["horizons"][h]["days"]
                        if H not in set(ext["horizon"]):
                            continue
                        if RES and h in RES["horizons"]:
                            ours[H] = RES["horizons"][h]["tranches"]
                        else:
                            rule, size, v = default_choice(h)
                            ours[H] = R.evaluate(rule, size, h, v, keep=True)["_res"].tranches
                per, summ = head_to_head(Daily.from_bundle(B), ext, ours, CFG0["costs"])
                st.dataframe(summ, hide_index=True, width="stretch")
                st.dataframe(per, hide_index=True, width="stretch")
                st.download_button("下載逐期比較 CSV", per.to_csv(index=False).encode("utf-8-sig"), "head_to_head.csv")
            except Exception as e:  # noqa: BLE001
                st.error(f"無法解析：{e}")
    with tabs[5]:
        st.subheader("驗證報告（給模型修正參考，v3.36）")
        safe_block("驗證報告下載", report_download, "lab")
        st.subheader("完整測試報告")
        zip_bytes = None
        if REPO:
            try:
                zip_bytes = fetch_asset(REPO, RESEARCH_TAG, "report.zip", TOKEN)
            except Exception:  # noqa: BLE001
                zip_bytes = None
        if zip_bytes is None and Path("artifacts/report.zip").is_file():
            zip_bytes = Path("artifacts/report.zip").read_bytes()
        if zip_bytes:
            st.download_button("下載完整報告 ZIP（HTML＋Excel＋CSV＋設定）", zip_bytes, "kosto_full_report.zip",
                               "application/zip", type="primary", width="stretch")
        elif RES:
            if st.button("由目前結果產生報告"):
                st.session_state["full_zip"] = build_zip(RES, CFG0)
            if st.session_state.get("full_zip"):
                st.download_button("下載報告", st.session_state["full_zip"], "kosto_full_report.zip")
        st.subheader("GitHub Actions")
        if REPO:
            st.write(f"Repo：`{REPO}`")
            runs = latest_runs(REPO, TOKEN)
            if runs:
                st.dataframe(pd.DataFrame(runs), hide_index=True, width="stretch")
            if TOKEN:
                mode = st.selectbox("模式", ["full", "quick", "data-only"])
                if st.button("▶ 立即在 GitHub 執行（資料更新＋研究）"):
                    try:
                        dispatch(REPO, "pipeline.yml", TOKEN, inputs={"mode": mode})
                        st.success("已啟動，約 20~60 分鐘後重新整理本頁。")
                    except Exception as e:  # noqa: BLE001
                        st.error(str(e))
            else:
                st.markdown(f"手動重跑：到 [Actions 頁面](https://github.com/{REPO}/actions/workflows/pipeline.yml) → "
                            "Run workflow → 綠色 Run workflow（平常不需要，系統每天會自動執行）。")
        else:
            st.caption("本機模式：資料與報告存在這台電腦的 kosto-lab 資料夾（data/、artifacts/）。")
        st.subheader("資料品質")
        st.json(B.meta.get("data_quality", {}))
        with st.expander("目前設定 (config/default.yaml)"):
            st.code(dump_yaml(CFG0), language="yaml")
        st.caption(f"{APP_NAME} v{__version__}")


# ================================================================== v3.0 產業鏈地圖（上下游、細族群、AI 伺服器拆解、題材、消息衝擊評估）
@st.cache_data(show_spinner=False, max_entries=2)
def chain_metrics(bid) -> pd.DataFrame:
    from kosto import chainmap as cm
    return cm.metrics(B)


@st.cache_data(show_spinner=False, max_entries=2)
def chain_groups(bid) -> pd.DataFrame:
    from kosto import chainmap as cm
    return cm.group_stats(chain_metrics(bid))


@st.cache_data(show_spinner="計算歷史同類事件…", max_entries=8)
def event_summary_cached(bid, key: str) -> tuple[pd.DataFrame, list]:
    from kosto import impact as I
    ev = I.event_returns(B, I.EVENT_SETS[key][1])
    return I.event_summary(ev), sorted(ev["event"].unique().tolist()) if len(ev) else []


@st.cache_data(show_spinner=False, max_entries=8)
def since_cached(bid, date: str) -> pd.Series:
    from kosto import chainmap as cm
    return cm.since_event(B, date)


@st.cache_data(show_spinner=False, max_entries=2)
def camp_cached(bid):
    """陣營輪動：近 120 日路徑、歷史競爭者利多日的反應（只在該陣營的代表股＋共用）。"""
    from kosto import impact as I
    paths = I.camp_paths(B, 120)
    ev = I.event_returns(B, I.EVENT_SETS["rival"][1], I.camp_index(B))
    sm = I.event_summary(ev)
    return paths, sm, sorted(ev["event"].unique().tolist()) if len(ev) else [], I.us_moves(B)


def camp_section(camps, key: str, title: str = "陣營輪動：輝達失分，誰補位？"):
    """v3.2 AI 晶片陣營輪動：輝達／AMD／ASIC 誰受傷、誰受惠＋近 120 日相對表現＋美國指標股。"""
    from kosto import chainmap as cm
    paths, sm, evs, us = camp_cached(BID)
    cell = lambda t: stock_cell(t) if t in TIDX else ui.esc(t)          # noqa: E731
    rows, mrows = cm.camp_rows(camps, sm, paths, cell)
    st.markdown(ui.section(title, "台灣 AI 供應商多數同時做輝達、AMD、ASIC 三個陣營；"
                           "只在單一陣營的公司才會明顯分化（代表股＝只在該陣營）"), unsafe_allow_html=True)
    st.markdown(ui.resp(ui.table(["陣營", "判斷", "多快反映", "原因", f"歷史競爭者利多日 當天／5 日（{len(evs)} 次）", "近 20 日相對大盤",
                                  "只在這個陣營的代表股"], rows, left=(0, 1, 3, 6)), "".join(mrows)), unsafe_allow_html=True)
    c1, c2 = st.columns([1.6, 1])
    if len(paths):
        c1.plotly_chart(cm.camp_figure(paths, dark=bool(DARK)), width="stretch", theme=None, key=f"{key}_camp",
                        config={"displaylogo": False, "displayModeBar": False})
    if len(us):
        urow = [[f"<b>{ui.esc(k)}</b>", ui.pct(r["r1"], 1, color=True), ui.pct(r["r5"], 1, color=True), ui.pct(r["r20"], 1, color=True)]
                for k, r in us.iterrows()]
        c2.markdown(ui.panel("美國指標股（前一晚、5 日、20 日）", ui.table(["", "前一晚", "5 日", "20 日"], urow, left=(0,))),
                    unsafe_allow_html=True)
    else:
        c2.markdown(ui.panel("美國指標股", "<div class='kq-muted'>輝達、AMD、博通、Alphabet 的報價會在每日更新的國際同業資料中提供。</div>"),
                    unsafe_allow_html=True)
    st.caption("歷史競爭者利多日：" + ("、".join(evs) if evs else "–") + "。只有「明確搶輝達份額」的消息（2025-11-26 Meta 傳採用 Google TPU）"
               "出現分化（ASIC 陣營 5 日 +4.5%、輝達陣營 +1.5%）；「AI 餅變大」的消息（OpenAI 與 AMD／博通合作）三個陣營一起漲。"
               "模型的動能與營收因子會在 1～2 季內跟著陣營輪動換股（中線名單 2025Q4 偏輝達、2026 上半年轉向 ASIC）。")


@st.cache_data(show_spinner=False, max_entries=2)
def betas_cached(bid) -> pd.Series:
    from kosto import impact as I
    return I.betas(B)


@st.cache_data(show_spinner=False, max_entries=8)
def heat_frame(bid, top: int, elec_only: bool) -> pd.DataFrame:
    from kosto import chainmap as cm
    return cm.treemap_frame(B, chain_metrics(bid), CH, top=top, elec_only=elec_only)


def heatmap_section(key: str, height: int | None = None, default_top: int = 300):
    """v3.1 台股熱力圖：面積＝近 20 日均成交金額、顏色＝漲跌（紅漲綠跌，越深越多）；電子依產業鏈層級與細族群分組。
    v3.22：盤中可每 30 秒自動更新（只重畫熱力圖）。"""
    auto = auto_toggle(f"{key}_auto")

    @st.fragment(run_every=30 if auto else None)
    def body():
        stale_guard()
        _heatmap_body(key, height, default_top)
    body()


def _heatmap_body(key: str, height: int | None = None, default_top: int = 300):
    from kosto import chainmap as cm
    c1, c2, c3 = st.columns([1.3, 1.2, 1])
    per = c1.segmented_control("期間", list(cm.PERIODS), format_func=lambda k: cm.PERIODS[k][0], default="r1", key=f"{key}_per") or "r1"
    scope = c2.segmented_control("範圍", ["all", "elec"], format_func=lambda k: {"all": "全市場", "elec": "只看電子"}[k], default="all",
                                 key=f"{key}_scope") or "all"
    top = c3.segmented_control("檔數", [150, 300, 500], format_func=lambda k: f"前 {k}", default=default_top, key=f"{key}_top") or default_top
    df = heat_frame(BID, int(top), scope == "elec")
    if df is None or not len(df):
        st.info("熱力圖需要看盤資料包（下一次每日研究後提供）。")
        return
    live_n = 0
    if per == "r1" and market_phase() in ("盤前試撮", "盤中", "盤後"):     # v3.3：交易日改用證交所即時漲跌（研究資料還沒更新時）
        try:
            q, _ = quotes_for(df["t"].tolist())
            if len(q) and "chg" in q:
                q = q[q["date"].astype(str) > RDAY.strftime("%Y%m%d")] if "date" in q else q
                ch = q["chg"].dropna()
                if len(ch):
                    df = df.copy()
                    m = df["t"].isin(ch.index)
                    df.loc[m, "r1"] = df.loc[m, "t"].map(ch).astype(float)
                    live_n = int(m.sum())
        except Exception:  # noqa: BLE001
            live_n = 0
    fig = cm.treemap_figure(df, per, dark=bool(DARK), height=height or (560 if IS_MOBILE else 660))
    st.plotly_chart(fig, width="stretch", theme=None, key=f"{key}_fig", config={"displaylogo": False, "displayModeBar": False})
    up = df[df[per] > 0]["amt"].sum() / max(df["amt"].sum(), 1e-9)
    g = pd.Series({k: np.average(x[per].fillna(0), weights=x["amt"]) for k, x in df.groupby("group")}, dtype=float).sort_values()
    st.caption((f"今日漲跌：{live_n} 檔用證交所即時報價（15 秒更新），其餘為 {RDAY:%m/%d} 收盤。" if live_n else "")
               + f"成交金額前 {int(top)} 名（{'電子' if scope == 'elec' else '全市場'}）；{cm.PERIODS[per][0]}上漲的成交額占 {up:.0%}。"
               f"最強族群：{'、'.join(f'{k} {v * 100:+.1f}%' for k, v in g.tail(3)[::-1].items())}；"
               f"最弱：{'、'.join(f'{k} {v * 100:+.1f}%' for k, v in g.head(3).items())}。點方塊可放大、點上方路徑可返回。資料到 {data_day(B):%m/%d}。")


def picks_all() -> set:
    return {p["ticker"] for h in HZ for p in latest(h).get("picks", [])}


def rank_mid_map() -> dict:
    try:
        rk = ranks(BID, "mid")
        return {t: int(r) for t, r in rk["rank"].dropna().items()}
    except Exception:  # noqa: BLE001
        return {}


def chain_position_html(t: str) -> str:
    """個股頁：這檔在產業鏈的位置（位置圖 kosto/place.py；底下補題材、AI 晶片陣營、目前重大消息的曝險）。"""
    from kosto import impact as I
    from kosto import place as PL
    from kosto import supply as S
    x = place_data(BID, t)
    gs, lines = S.groups_of(t), []
    if len(gs) > 1:
        lines.append("也在：" + "、".join(f"<a href='./chain?g={g}' target='_self'>{ui.esc(S.group_name(g))}</a>" for g in gs[1:]))
    th = [x for x in S.themes_of(t) if "陣營" not in x]
    if th:
        lines.append("題材：" + "、".join(ui.tag(x) for x in th))
    cp = S.camps_of(t)
    if cp:
        lines.append("AI 晶片陣營：" + "、".join(ui.tag(S.CAMPS[c]["name"].split("（")[0]) for c in cp)
                     + ("（同時供應多個陣營，輝達與競爭者此消彼長時影響較小）" if len(cp) > 1 else "（只在這個陣營，陣營輪動時波動較大）"))
    ex = []
    for sc in I.SCENARIOS:
        dep = [x for x in sc["impacts"] if x[0] in gs and x[1] != 0]
        if dep:
            d0 = min(dep, key=lambda x: x[1]) if any(x[1] < 0 for x in dep) else max(dep, key=lambda x: x[1])
            ex.append(f"{ui.esc(sc['name'].split('（')[0])}：<b style='color:{ui.BEAR if d0[1] < 0 else ui.BULL}'>"
                      f"{'受傷' if d0[1] < 0 else '受惠'}{I.depth_label(d0[1])}</b>")
    if ex:
        lines.append("重大消息曝險：" + "；".join(ex))
    return (PL.page(x) if x else "") + (f"<div class='kq-panel'>{ui.bullets(lines)}</div>" if lines else "")


# ================================================================== v3.22 盤中即時分析（kosto/live.py）
@st.cache_data(show_spinner=False, max_entries=2)
def vol20_series(bid) -> pd.Series:
    """近 20 日平均成交量（張），算量比用。"""
    if "Q_V" not in B.a:
        return pd.Series(dtype=float)
    return pd.DataFrame(B.a["Q_V"].astype(float), columns=list(B.tickers)).tail(20).mean()


def chain_members() -> list:
    from kosto import supply as S
    return list(dict.fromkeys(t for d in S.SUBGROUPS.values() for t, _ in d["members"] if t in TIDX))


def live_today(tickers) -> tuple[pd.DataFrame, str, bool]:
    """(報價表, 說明, 是否為今天的報價)：交易日用證交所即時（盤後＝今日收盤），否則用研究資料最後一天收盤。"""
    from kosto import live as LV
    ph = market_phase()
    if ph in ("盤中", "盤前試撮", "盤後"):
        try:
            q, err = quotes_for(tickers)
            if len(q) and "date" in q:
                q = q[q["date"].astype(str) > RDAY.strftime("%Y%m%d")]
            if len(q) and q["chg"].notna().any():
                tm = str(q["time"].dropna().iloc[-1]) if "time" in q and q["time"].notna().any() else ""
                return q, ("證交所即時（約 5 秒延遲）" if ph != "盤後" else "證交所今日收盤") + (f" {tm}" if tm else ""), True
        except Exception:  # noqa: BLE001
            pass
    return LV.fallback_quotes(chain_metrics(BID)).reindex(tickers), f"{RDAY:%m/%d} 收盤（研究資料；盤中 9:00～13:30 改為即時）", False


def chain_live_data():
    from kosto import live as LV
    from kosto import supply as S
    q, label, is_live = live_today(chain_members())
    frac = LV.session_frac(now_tw()) if is_live and market_phase() == "盤中" else 1.0
    gl = LV.group_live(q, S.SUBGROUPS, chain_metrics(BID), vol20_series(BID) if is_live else None, frac,
                       {t: NAMES[TIDX[t]] for t in q.index if t in TIDX})
    return gl, q, label, is_live


def auto_toggle(key: str, label: str = "盤中每 30 秒自動更新") -> bool:
    return st.toggle(label, value=True, key=key) if market_phase() in ("盤中", "盤前試撮") else False      # v3.57.0 沒開盤就不放這個開關


def chain_live_section():
    """產業鏈地圖「盤中即時」：細族群即時強弱、上下游各層、領漲領跌、量比。"""
    from kosto import live as LV
    from kosto import supply as S
    auto = auto_toggle("cm_live_auto")

    @st.fragment(run_every=30 if auto else None)
    def body():
        stale_guard()
        gl, q, label, is_live = chain_live_data()
        tx = taiex_now()
        br = LV.breadth(q)
        st.markdown(LV.chain_live_html(gl, tx.get("chg") if tx else None, br, S.LAYER_NAME, label), unsafe_allow_html=True)
        st.caption(f"更新 {now_tw():%H:%M:%S}｜細族群＝產業鏈地圖的代表個股；今日＝依近 20 日成交金額加權；"
                   "量比＝到目前的成交量 ÷（近 20 日均量 × 已過的盤中時間）；點族群名稱看拆解。")
    body()


@st.cache_data(show_spinner=False, max_entries=2)
def pulse_data(bid) -> dict:
    """v3.57.0 每個交易日重算：哪一群現在最熱（kosto/pulse.py）。只留畫面要用的，價格矩陣不進快取。"""
    from kosto import pulse as PU
    P = PU.panel(B)
    if not P:
        return {}
    dd = pd.DatetimeIndex(B.meta["q_days"])
    return {"rows": PU.table(P, [str(t) for t in B.tickers], list(NAMES)), "after": PU.after(P), "focus": PU.focus(P), "G": P["G"], "days": [f"{dd[max(0, P['T'] - 1 - PU.STEP * k)]:%m/%d}" for k in range(PU.LOOK - 1, -1, -1)]}


@st.cache_data(ttl=600, show_spinner=False, max_entries=8)
def pulse_news(items: tuple) -> dict:
    """每一群近三天的新聞則數與最新幾則（Google 新聞 RSS，一次最多 100 則）。items＝((代號, 名稱), …)；同時抓，抓不到就是空的。"""
    from concurrent.futures import ThreadPoolExecutor

    from kosto import learn as LN
    from kosto import news as NW
    with ThreadPoolExecutor(8) as ex:
        return dict(zip([i for i, _ in items], ex.map(lambda x: NW.google_news(f"{LN.query(*x)} 台股", n=100, days=3, timeout=5), items)))


@st.cache_data(show_spinner=False, max_entries=64)
def place_data(bid, t: str) -> dict | None:
    from kosto import place as PL
    return PL.locate(B, t, list(SECTORS), list(NAMES))


def chain_members_html(gid: str, G: dict) -> str:
    """一群的成員，由近 20 日強到弱；電子業的格子順便寫它在這裡做什麼。"""
    from kosto import hotview as HV
    from kosto import supply as S
    role = {**(dict(S.SUBGROUPS[gid]["members"]) if gid in S.SUBGROUPS else {}), **(dict(S.theme_members(S.THEME_BY_ID[gid[2:]])) if gid.startswith("t_") else {})}
    met, rk, pk = chain_metrics(BID), rank_mid_map(), picks_all()
    q60 = lens_curves()
    out = []
    for j in (G.get(gid) or {}).get("m", []):
        t = str(B.tickers[j])
        r20 = float(met.loc[t, "r20"]) if t in met.index else np.nan
        out.append({"t": t, "name": NAMES[j], "role": role.get(t) or SECTORS[j], "r20": r20, "trend": RD.trend(q60[:, j]) or "<div></div>", "rank": "名單" if t in pk else str(rk[t]) if t in rk else "–", "rank_zh": "模型選中" if t in pk else "中線名次" if t in rk else "不在母池"})
    out.sort(key=lambda q: -(q["r20"] if q["r20"] == q["r20"] else -9))
    h = HV.members(out[:6])
    if len(out) > 6:
        h += f"<details class='ky-n'><summary>其餘 {len(out) - 6} 檔</summary>{HV.members(out[6:40])}</details>"
    return h


@st.cache_data(show_spinner=False, max_entries=2)
def _curves(bid) -> np.ndarray:
    from kosto.ta import adj_close
    return np.asarray(adj_close(B), float)[-61:]


def lens_curves() -> np.ndarray:
    """全部股票近 61 日還原收盤（給列表上的小走勢圖用）。"""
    return _curves(BID)


def chain_focus(gid: str, D: dict) -> None:
    """拆開看一群：它是什麼、在哪一層、為什麼重要、成員誰強。"""
    from kosto import hotview as HV
    r = next((x for x in D["rows"] if x["id"] == gid), None)
    st.markdown(HV.head(r, gid, D["G"]) + chain_members_html(gid, D["G"]), unsafe_allow_html=True)


def chain_hot_tab():
    """現在最熱：名次怎麼走 → 最熱六群 → 追熱門有沒有用 → 特別分析（前三名輪動＋資安＋自己選）→ 消息面。
    回傳「補新聞」的函式：新聞和公告要連網，等其他分頁都畫好才抓，慢了也不會擋住整頁。"""
    from kosto import hotview as HV
    from kosto import pulse as PU
    D = pulse_data(BID)
    if not D or not D["rows"]:
        st.markdown("<div class='kq-note keep'>研究資料裡沒有成交量，算不出熱度。</div>", unsafe_allow_html=True)
        return None
    rows, G = D["rows"], D["G"]
    top = PU.distinct(rows, 8)
    qp = st.query_params
    want = "t_cyber" if qp.get("tab", "") == "cyber" else qp.get("f", "")
    want = want if want in G else ""
    fc = D.get("focus") or {}
    st.markdown(HV.slots(PU.slots(rows, fc.get("d5") or {}), len(rows)) + HV.truth(D["after"]) + HV.bump_figure(top, D["days"], len(rows)), unsafe_allow_html=True)      # v3.58.0 三個固定位置在最上面；追熱門的歷史結果緊接著，不收起來
    st.markdown(HV.focus(fc, G, rows) + HV.cards(top[:6], want), unsafe_allow_html=True)
    with st.expander(f"全部 {len(rows)} 個族群的熱度"):
        st.markdown(HV.board(rows) + "<div class='kq-muted' style='margin-top:8px'>熱度＝近 20 日漲幅 30%、近 5 日 25%、站上月線比例 20%、成交量放大 15%、法人買超 10%，各自和其他族群比名次；成員少於 3 檔不排。</div>", unsafe_allow_html=True)
    quick = list(dict.fromkeys([x["id"] for x in top[:3]] + (["t_cyber"] if "t_cyber" in G else [])))
    if want and want not in quick:
        quick = [want, *quick]
    st.markdown(ui.section("特別分析", "前三名每天自動換人；資安是自訂，不代表還在熱"), unsafe_allow_html=True)
    c1, c2 = st.columns([2.4, 1])
    g = c1.segmented_control("看哪一群", quick, default=want or quick[0], format_func=lambda x: HV.short(G[x]["name"], 12), key="kq_hot_g", label_visibility="collapsed") or quick[0]
    oth = c2.selectbox("其他族群", [x["id"] for x in rows if x["id"] not in quick], index=None, format_func=lambda x: G[x]["name"], placeholder="選其他族群", key="kq_hot_o", label_visibility="collapsed")
    g = oth or g
    chain_focus(g, D)
    near = st.container()
    if g == "t_cyber":
        st.markdown(cyber_html(), unsafe_allow_html=True)
    far = st.container()
    ids = list(dict.fromkeys([g, *(x["id"] for x in top[:6]), *(["t_cyber"] if "t_cyber" in G else [])]))

    def fill() -> None:
        nw = pulse_news(tuple((i, G[i]["name"]) for i in ids))
        it = nw.get(g) or []
        mt = safe_value(material_today_df)
        me = {str(B.tickers[j]) for j in G[g]["m"]}
        ann = mt[mt["ticker"].astype(str).isin(me)].to_dict("records") if mt is not None and len(mt) else []
        with near:
            if it or ann:
                a, b = st.columns(2) if it and ann else (st.container(), st.container())
                if it:
                    a.markdown(ui.panel(f"{ui.esc(HV.short(G[g]['name'], 14))}：最新消息", headlines_html(it[:4])), unsafe_allow_html=True)
                if ann:
                    b.markdown(ui.panel(f"成員今天的公告 {len(ann)} 則", HV.filings(ann[:5])), unsafe_allow_html=True)
        w = [i for i in ids if i != g or i in {x["id"] for x in top[:6]}]
        if any(nw.values()):
            fx = lambda z: (z[0]["title"], z[0]["link"], z[0].get("source", ""), f"{z[0]['time']:%m/%d %H:%M}" if z[0].get("time") is not None else "") if z else ("", "", "", "")      # noqa: E731
            q = [(i, G[i]["name"], nw.get(i) or []) for i in w]
            far.markdown(ui.section("消息面", "近三天有幾則新聞、最新一則；新聞多不等於會漲") + HV.news([(i, n, min(99, len(z)), len(z) > 99, *fx(z)) for i, n, z in q]), unsafe_allow_html=True)
    return fill


def my_cells() -> dict[str, list[str]]:
    """使用者自己填的持股各在哪一格：{細族群: [代號]}。"""
    from kosto import place as PL
    out: dict[str, list[str]] = {}
    for t in my_holdings():
        g, _ = PL.cell_of(t, str(B.meta["sectors"][TIDX[t]]))
        out.setdefault(g or "", []).append(t)
    return out


def chain_where_tab() -> None:
    """我的股票在哪一格：給沒有科技背景的人看。"""
    from kosto import place as PL
    q, mine, opts = st.query_params.get("s", ""), my_holdings(), [str(t) for t in B.tickers]
    dft = q if q in TIDX else mine[0] if mine else "2330" if "2330" in TIDX else opts[0]
    c1, c2 = st.columns([1.2, 1.8])
    t = c1.selectbox("輸入代號或名稱", opts, index=opts.index(dft), format_func=lambda x: f"{x} {NAMES[TIDX[x]]}", key="kq_where")
    pk = list(dict.fromkeys(mine or [p["ticker"] for h in HZ for p in latest(h).get("picks", [])]))[:6]
    c2.markdown("<div class='pl-q'><span>" + ("你的持股" if mine else "名單上的") + "</span>" + "".join(f"<a href='./chain?s={x}' target='_self'>{ui.esc(NAMES[TIDX[x]])}</a>" for x in pk) + "</div>", unsafe_allow_html=True)
    x = place_data(BID, t)
    st.markdown(PL.page(x), unsafe_allow_html=True)
    cells = my_cells()
    if len(mine) >= 2:
        by: dict[str, int] = {}
        from kosto import supply as S
        for g, ts in cells.items():
            k = S.LAYER_NAME[S.SUBGROUPS[g]["layer"]] if g else "非電子"
            by[k] = by.get(k, 0) + len(ts)
        k = max(by, key=by.get)
        st.markdown(ui.section("你的持股分布在哪幾層", f"{len(mine)} 檔裡有 {by[k]} 檔在「{k}」" + ("，太集中了" if by[k] / len(mine) > .5 and len(mine) >= 4 else "")) + PL.map_(chain_heat(), None, set(cells)), unsafe_allow_html=True)


def chain_heat() -> dict[str, dict]:
    gs = chain_groups(BID)
    return {g: {"x20": float(r["x20"]), "n": int(r["n"])} for g, r in gs.iterrows()}


def page_chain():
    from kosto import chainmap as cm
    from kosto import impact as I
    from kosto import place as PL
    from kosto import supply as S
    header()
    met = chain_metrics(BID)
    gs = chain_groups(BID)
    mk = cm.market_ref(met)
    lead = cm.lead_names(B, met)
    cell = lambda t: stock_cell(t) if t in TIDX else ui.esc(t)          # noqa: E731
    qp = st.query_params
    names_t = ["現在最熱", "我的股票在哪一格", "全景圖", "AI 伺服器拆解", "題材", "消息衝擊", "盤中即時"]
    t_all = st.tabs(names_t, default=names_t[1] if qp.get("s", "") in TIDX else names_t[2] if qp.get("g", "") in S.SUBGROUPS else names_t[0])      # ?s=代號 → 定位；?g=族群 → 全景圖；?f=／?tab=cyber → 特別分析
    with t_all[0]:                                                       # v3.57.0 滾動的特別分析（原本只有資安）
        fill = safe_block("現在最熱", chain_hot_tab)
    with t_all[1]:
        safe_block("我的股票在哪一格", chain_where_tab)
    with t_all[2]:
        q = qp.get("g", "")
        sel = q if q in S.SUBGROUPS else None
        opts = list(S.SUBGROUPS)
        st.markdown("<div class='cm-lg'><span><i class='up'></i>近 20 日比大盤強</span><span><i class='dn'></i>比大盤弱</span><span>數字是百分點；點一格看細節</span></div>" + PL.map_(chain_heat(), sel, set(my_cells())), unsafe_allow_html=True)
        g = st.selectbox("拆開看哪一格", opts, index=opts.index(sel) if sel else opts.index("server"),
                         format_func=lambda x: f"{S.LAYER_NAME[S.SUBGROUPS[x]['layer']]}｜{S.SUBGROUPS[x]['name']}", key="cm_sel")
        if g != sel and (sel or g != "server"):
            st.query_params["g"] = g
        D = pulse_data(BID)
        if D:
            chain_focus(g, D)
        st.caption("公司放在哪一格是依主要營收人工整理，一家可能出現在好幾格；不代表和某客戶有公開的供應關係。")
        with st.expander("文字版：每一格近 20 日漲跌、檔數、白話說明"):
            st.markdown(cm.overview_html(gs, sel), unsafe_allow_html=True)
    tabs = [t_all[2], t_all[6], t_all[3], t_all[4], t_all[5]]
    heat_tab = tabs[1]
    with tabs[2]:
        mob = "".join(ui.mcard(f"<b>{ui.esc(nm)}</b>", ui.pct(gs.loc[g, "r20"], 1, color=True), ui.esc(plain),
                               f"{ui.esc('、'.join(lead.get(g, [])[:4]))}｜<a href='./chain?g={g}' target='_self'>{ui.esc(S.group_name(g))}</a>")
                      for nm, plain, g in cm.CHIP_PARTS[::-1] + cm.RACK_PARTS[::-1])
        st.markdown(cm.CSS + ui.resp(cm.rack_svg(lead), "<div class='kq-muted' style='font-size:12.5px;margin-bottom:6px'>由晶片（最內層）到整櫃（最外層）："
                                     "</div>" + mob), unsafe_allow_html=True)
        st.markdown(ui.panel("怎麼看這張圖", ui.bullets([
            "<b>由內到外</b>：晶片（台積電做）→ 封裝成一顆（CoWoS）→ 裝在載板與主機板 → 加上散熱、電源 → 放進托盤 → 18 盤組成一整櫃 → 交給雲端巨頭。",
            "<b>越靠近晶片，越難替代、毛利越高</b>（台積電、CoWoS、ABF 載板）；<b>越靠近整櫃，量越大、毛利越低</b>（組裝廠），但最先感受到出貨時程變化。",
            "<b>AI 伺服器跟一般伺服器的差別</b>：晶片更燙（要液冷）、更耗電（電源與 BBU 升級）、更重（滑軌與機殼升級）、傳輸更快（高速板材、光通訊）"
            "——這些「升級」就是台廠受惠最多的地方。"])), unsafe_allow_html=True)
        rows = []
        for nm, plain, g in cm.RACK_PARTS + cm.CHIP_PARTS:
            r = gs.loc[g]
            rows.append([f"<b>{ui.esc(nm)}</b>", ui.esc(plain), f"<a href='./chain?g={g}' target='_self'>{ui.esc(S.group_name(g))}</a>",
                         ui.esc("、".join(lead.get(g, [])[:5])), ui.pct(r["r20"], 1, color=True), ui.pct(r["x20"], 1, color=True)])
        st.markdown(ui.resp(ui.table(["零件", "白話", "細族群", "代表公司", "近 20 日", "相對大盤"], rows, left=(0, 1, 2, 3)), ""),
                    unsafe_allow_html=True)
    with tabs[3]:
        from kosto import hotview as HV
        from kosto import impact as I2
        th_, line_ = [], {x["id"]: x["line"] for x in (pulse_data(BID) or {}).get("rows") or []}
        for th in S.THEMES:
            ms = [t for t, _ in S.theme_members(th, set(met.index))]
            if ms and not str(th["id"]).startswith("camp_"):
                r20 = met.loc[ms, "r20"].astype(float)
                th_.append({**{k: th[k] for k in ("id", "name", "stage", "plain", "us")}, "r20": float(r20.mean()), "x20": float(r20.mean()) - float(mk.get("r20", np.nan)), "n": len(ms), "line": line_.get("t_" + th["id"], []), "lead": [{"t": t, "name": NAMES[TIDX[t]], "r20": float(v)} for t, v in r20.sort_values(ascending=False).head(4).items() if t in TIDX]})
        st.markdown(HV.themes(sorted(th_, key=lambda q: -q["r20"])), unsafe_allow_html=True)
        with st.expander("AI 晶片陣營：輝達失分時誰補位"):
            camp_section(I2.SCEN_BY_ID["nvidia_ceo"]["camps"], "cm_theme", "判斷欄＝輝達執行長請辭情境")
    with tabs[4], KY.chapters("impact", 0, "原因與細節"):
        st.markdown("<div class='kq-muted' style='margin-bottom:6px'>即時版（輝達現在漲跌 × 台股族群的輝達特有 β、黃仁勳事件跌幅／反彈排名）在 <a href='./insight?tab=news' target='_self'>盤勢儀表板 → 消息衝擊</a>。</div>", unsafe_allow_html=True)
        names = [sc["name"] for sc in I.SCENARIOS]
        k = st.selectbox("選一個重大消息", range(len(names)), format_func=lambda i: names[i], key="cm_sc")
        sc = I.SCENARIOS[k]
        hist, evs = (event_summary_cached(BID, sc["analog"]) if sc.get("analog") else (None, []))
        since = since_cached(BID, sc["date"])
        from kosto import hotview as HV2
        st.markdown(HV2.impact_map(sc), unsafe_allow_html=True)            # v3.57.0 先看打到哪幾格，原因與歷史收在下面
        st.markdown(ui.section("發生什麼事") + ui.panel("", ui.bullets([ui.esc(x) for x in sc["facts"]])
                             + "<div class='kq-muted' style='font-size:12px'>來源：" + "、".join(
                                 f"<a href='{u}' target='_blank' rel='noopener'>{ui.esc(n)}</a>" for n, u in sc.get("sources", [])) + "</div>"),
                    unsafe_allow_html=True)
        st.markdown(ui.section("影響怎麼傳下去（由快到慢）") + ui.panel("", cm.CSS + cm.steps_html(sc["chain"])), unsafe_allow_html=True)
        rows, mrows = cm.impact_rows(sc, hist, since, met, lead)
        an = I.EVENT_SETS.get(sc.get("analog") or "", ("", [], ""))
        st.markdown(ui.section("各族群受影響深淺：原因、歷史同類、事件後至今", "基本面判斷（人工）＋" + (f"歷史同類事件（{ui.esc(an[0])}，{len(evs)} 次）" if evs else
                                                                         "歷史同類事件：無（看下方族群路徑）") + "＋事件後至今的實際表現（相對大盤）"),
                    unsafe_allow_html=True)
        st.markdown(ui.resp(ui.table(["細族群", "基本面判斷", "多快反映", "原因", "歷史同類 5 日／20 日", "事件後至今", "代表公司"], rows,
                                     left=(0, 1, 3, 6)), "".join(mrows)), unsafe_allow_html=True)
        st.caption(("歷史同類事件：" + "、".join(evs) + "。" if evs else "")
                   + ("「事件後至今」：資料庫還沒有事件日之後的資料（下一次每日更新後自動出現）。" if not len(since) else
                      f"「事件後至今」：{sc['date']} 前一日收盤到 {data_day(B):%m/%d}。") + " " + ui.esc(sc.get("note", "")))
        if sc.get("camps"):
            camp_section(sc["camps"], f"cmsc_{sc['id']}")
        if sc["id"] == "rates":
            ch, _ = event_summary_cached(BID, "cut")
            hk, _ = event_summary_cached(BID, "hike")
            rr = [[ui.esc(S.group_name(g)), ui.pct(hk.loc[g, "d5"], 1, color=True) if g in hk.index else "–",
                   ui.pct(ch.loc[g, "d5"], 1, color=True) if g in ch.index else "–"] for g in hk.index]
            with st.expander("升息日 vs 降息日：各族群之後 5 日相對大盤（2019 年以來）"):
                st.markdown(ui.table(["細族群", "升息後 5 日", "降息後 5 日"], rr, left=(0,)), unsafe_allow_html=True)
                st.caption("單一次升降息決議的影響都很小（多在 ±1% 內）；真正的影響是整段升息循環對高本益比族群的評價壓力（2022 年）。")
        if sc.get("theme"):
            js = I.theme_index(B, sc["theme"])
            p = I.path(B, js, sc["date"], 60, 90)
            if len(p) > 10:
                import plotly.graph_objects as go
                from kosto.charts import THEME
                BG, GRID, TXT, MUTED = THEME[bool(DARK)]
                fig = go.Figure(go.Scatter(x=p.index, y=p.values * 100, mode="lines", line=dict(color=ui.UP, width=2)))
                fig.add_vline(x=0, line_dash="dot", line_color=MUTED)
                fig.update_layout(height=260, margin=dict(l=8, r=40, t=10, b=40), paper_bgcolor=BG, plot_bgcolor=BG,
                                  font=dict(color=TXT, family="Inter, Noto Sans TC, sans-serif"),
                                  xaxis=dict(title="事件前後交易日", gridcolor=GRID), yaxis=dict(title="累積超額 %", gridcolor=GRID, side="right"))
                st.markdown(ui.section(f"{S.THEME_BY_ID[sc['theme']]['name']}族群：事件前後相對大盤的累積表現",
                                       f"代表股等權，事件前一日＝0；{len(js)} 檔"), unsafe_allow_html=True)
                st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False, "displayModeBar": False})
                pre = (1 / (1 + p.get(-60, p.iloc[0])) - 1) if p.index.min() <= -20 else np.nan
                post = {d_: p.get(d_) for d_ in (5, 20, 60) if d_ in p.index}
                st.caption(f"事件前 60 日到事件前一日：相對大盤 {ui.pct(pre, 1)}；事件後 " + "、".join(f"{d_} 日 {ui.pct(v_, 1)}" for d_, v_ in post.items())
                           + "。題材股常見「上市前漲、上市後利多出盡」。")
        ex = []
        cdep = {c: d for c, d, *_ in sc.get("camps", [])}
        for h in HZ:
            for pk in latest(h).get("picks", []):
                t = pk["ticker"]
                hit = [x for x in sc["impacts"] if x[0] in S.groups_of(t) and x[1] != 0]
                cps = S.camps_of(t) if cdep else []
                if hit or cps:
                    d0 = min(hit, key=lambda x: x[1]) if hit else None
                    ex.append((h, t, d0, cps))
        if ex:
            cname = {c: S.CAMPS[c]["name"].split("（")[0] for c in S.CAMPS}
            rows = [[HZ[h], cell(t), ui.esc(S.group_name(d0[0])) if d0 else "–", cm.depth_bar(d0[1]) if d0 else "–"]
                    + ([("、".join(cname[c] for c in cps) + ("（多陣營，一進一出）" if len(cps) > 1 else "")) if cps else "–"] if cdep else [])
                    for h, t, d0, cps in ex]
            st.markdown(ui.section("模型名單在這個消息的曝險"), unsafe_allow_html=True)
            st.markdown(ui.table(["期間", "股票", "所屬細族群", "影響"] + (["AI 晶片陣營"] if cdep else []), rows, left=(0, 1, 2, 4)),
                        unsafe_allow_html=True)
        else:
            st.markdown("<div class='kq-muted'>模型名單沒有直接受這個消息影響的代表股。</div>", unsafe_allow_html=True)
        st.caption("基本面判斷是依營收曝險與傳導順序的人工整理（v3.0 研究），不進選股模型；歷史同類事件樣本少（3～12 次），只看方向與量級。")
    with tabs[4], st.expander("各族群對費半的敏感度，和歷史事件後的表現"):
        bs = betas_cached(BID)
        if len(bs):
            bs = bs.dropna().sort_values()
            rows = [[ui.esc(S.group_name(g)), f"{v:.2f}", f"<span class='cm-bar' style='width:{max(4, v * 160):.0f}px;background:var(--accent2)'></span>"]
                    for g, v in bs.items()]
            st.markdown(ui.section("對費半的敏感度（β）", "2023 年以來：前一晚費半漲跌 1%，隔天這個族群平均漲跌幾 %"), unsafe_allow_html=True)
            st.markdown(cm.CSS + ui.table(["細族群", "β", ""], rows, left=(0, 2)), unsafe_allow_html=True)
            st.caption("β 越高，美股半導體大跌時越容易被拖累（也越容易跟著反彈）。載板、先進封裝、ASIC 最敏感；通路、車用、PC 最不敏感。")
        sets = [k for k in I.EVENT_SETS]
        kk = st.selectbox("歷史事件組", sets, format_func=lambda x: I.EVENT_SETS[x][0], key="cm_es")
        sm, evs = event_summary_cached(BID, kk)
        if len(sm):
            rows = [[ui.esc(S.group_name(g)), ui.pct(r["d0"], 1, color=True), ui.pct(r["d5"], 1, color=True), ui.pct(r["d20"], 1, color=True),
                     f"{r['win5']:.0%}" if np.isfinite(r["win5"]) else "–"] for g, r in sm.iterrows()]
            st.markdown(ui.table(["細族群", "當天", "5 日", "20 日", "5 日勝過大盤比例"], rows, left=(0,)), unsafe_allow_html=True)
            st.caption(f"{I.EVENT_SETS[kk][0]}：{'、'.join(evs)}（{I.EVENT_SETS[kk][2]}）。相對成交金額前 800 名等權；依 5 日由弱到強排序。")
    with t_all[6]:
        chain_live_section()                                             # v3.22 盤中即時；即時與熱力圖最後畫，前面的分頁不會等
    with heat_tab:
        heatmap_section("cm_heat", default_top=150 if IS_MOBILE else 300)
    if fill:
        safe_block("消息面", fill)                                        # 新聞與公告最後補


# ================================================================== navigation
# ================================================================== v3.4 美股選股（與台股模型完全分開）
from kosto.us import data as UD  # noqa: E402
from kosto.us import engine as UE  # noqa: E402
from kosto.us import model as UM  # noqa: E402
from kosto.us import names as UN  # noqa: E402
from kosto.us import view as UV  # noqa: E402

US_ASSET = "us_bundle.pkl.gz"
US_LOCAL = Path("artifacts/us_bundle.pkl.gz")


@st.cache_data(ttl=180, show_spinner=False)
def us_stamp(repo, token):
    info = release_info(repo, RESEARCH_TAG, token)
    return (info.get("assets", {}).get(US_ASSET) or {}).get("updated_at", "")


@st.cache_resource(show_spinner="下載美股資料包…", max_entries=1)
def us_load_github(repo, token, stamp):
    return UE.loads(fetch_asset(repo, RESEARCH_TAG, US_ASSET, token))


@st.cache_resource(show_spinner=False, max_entries=1)
def us_load_local(mtime):
    return UE.loads(US_LOCAL.read_bytes())


@st.cache_resource(show_spinner="建立美股資料（抓標普 500＋熱門股約 580 檔日線，約 1～2 分鐘，每天只需一次）…", max_entries=1)
def us_build_here(day: str):
    return UE.build(log=None)


def us_expected() -> str:
    """最近一個應該已經收盤的美股交易日（v3.50.0 照 NYSE 行事曆，美國假日不再顯示「落後一天」）。"""
    from kosto import sessions as SS
    et = UD.market_clock()["et"]
    d = et.tz_localize(None).normalize()
    return str(SS.last_open(d if et.hour >= 16 else d - pd.Timedelta(days=1), "US").date())


def us_source() -> tuple[dict | None, str, str]:
    B, src, err = None, "", ""
    if REPO:
        try:
            stamp = us_stamp(REPO, TOKEN)
            if stamp:
                B, src = us_load_github(REPO, TOKEN, stamp), "GitHub 每日美股資料包"
        except Exception as e:  # noqa: BLE001
            err = f"雲端美股資料包讀取失敗：{str(e)[:80]}"
    if B is None and US_LOCAL.is_file():
        B, src = us_load_local(US_LOCAL.stat().st_mtime), "本機美股資料包"
    exp = us_expected()
    want = st.session_state.get("us_build") or B is None
    wait = st.session_state.get("us_retry_at", 0) - time.time()
    if want and wait > 0 and not st.session_state.get("us_build"):
        err = err or f"App 自行建立美股資料剛才失敗（來源沒有回應），{int(wait // 60) + 1} 分鐘後才會再試；也可以按下面的按鈕馬上重試"
    elif want and not os.getenv("KOSTO_US_NOBUILD"):
        try:
            B2 = us_build_here(exp)
            if B is None or B2["asof"] >= B["asof"]:
                B, src = B2, "App 自行建立（Yahoo Finance）"
        except Exception as e:  # noqa: BLE001
            err = f"App 自行建立美股資料失敗：{str(e)[:100]}"
            st.session_state["us_build"] = False
            st.session_state["us_retry_at"] = time.time() + 600                    # v3.49.9 十分鐘內換頁不再重抓
    return B, src, err


def us_slot(fast: bool) -> str:
    now = pd.Timestamp.now(tz="Asia/Taipei")
    return f"{now:%Y%m%d%H}{now.minute // 2}" if fast else f"{now:%Y%m%d%H}{now.minute // 30}"


@st.cache_data(ttl=900, show_spinner=False, max_entries=48)
def us_quotes(syms: tuple, slot: str):
    try:
        q, bars = UD.quotes(list(syms))
    except Exception:  # noqa: BLE001
        return pd.DataFrame(), {}
    return (q.set_index("sym") if len(q) else q), bars


@st.cache_data(ttl=1800, show_spinner=False, max_entries=96)
def us_daily(sym: str, slot: str) -> pd.DataFrame:
    try:
        return UD.daily(sym, "2y")
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


def us_live_now(clk) -> bool:
    return clk["phase"] in ("pre", "regular", "post", "overnight")


def us_strip(clk, iq) -> str:
    ph = UD.PHASE_ZH[clk["phase"]]
    col = {"pre": "#8a5a00", "regular": "#2552aa", "post": "#1f3f8f", "closed": "#0e1a33", "overnight": "#5c667a"}.get(clk["phase"], "#0e1a33")
    night = (f"｜夜盤 {clk['night_tpe']}～{clk['pre_tpe']}" if clk.get("overnight_live")
             else f"｜那斯達克夜盤 12/7 起（台北 {clk.get('night_tpe', '10:00')}～{clk['pre_tpe']}）") if clk.get("night_tpe") else ""
    html = [f"<div class='kq-bar'><span class='kq-pill' style='background:{col};color:#fff'>美股{ph} 台北 {clk['tpe']:%H:%M}</span>",
            f"<span class='kq-item kq-hide-m'>盤前 {clk['pre_tpe']}｜開盤 {clk['open_tpe']}｜收盤 {clk['close_tpe']}{night}"
            f"（{'夏令' if clk['dst'] else '冬令'}）</span>"]
    for s, lab in (("ES=F", "標普期"), ("NQ=F", "那指期"), ("^GSPC", "標普"), ("^IXIC", "那指"), ("^SOX", "費半"), ("^VIX", "VIX")):
        if len(iq) and s in iq.index:
            r = iq.loc[s]
            html.append(f"<span class='kq-item{' kq-hide-m' if s in ('^IXIC', '^VIX') else ''}'>{lab}<b>"
                        f"{ui.num(r.get('price'), 1) if s == '^VIX' else ui.chg(r.get('chg'), px=r.get('price'), digits=0 if ui.ok(r.get('price')) and r.get('price') >= 10000 else 1)}</b></span>")
    html.append("</div>")
    return "".join(html)


def heavy_universe(UB: dict, n: int = 20) -> list[str]:
    """v3.38 權值股＝標普 500／那斯達克 100 成分中，近 60 日平均成交金額前 n 大（和市值排名高度重疊；資料包裡沒有市值）。"""
    sm, info = UB.get("summary"), UB.get("info")
    if sm is None or not len(sm):
        return []
    if info is not None and len(info) and ("sp500" in info or "ndx" in info):
        f = pd.Series(False, index=info.index)
        for c in ("sp500", "ndx"):
            if c in info:
                f |= info[c].fillna(False).astype(bool)
        mem = set(info.index[f])
    else:
        mem = set(sm.index)
    t = sm[sm.index.isin(mem)]["adv60"].dropna().sort_values(ascending=False)
    return list(t.index[:n])


def us_heavy_tab(UB: dict, clk):
    """v3.38 權值股：美股成交金額前 20 大的即時報價（價格 ▲點 %）、趨勢、模型排名、台股最連動的個股。"""
    from kosto import uslink as UL
    st.markdown(ui.panel("美股個股能不能當主力？", ui.bullets([
        "可以看、但個股不建議當主力：美股個股模型（含「巨型股趨勢」4 種）用 2004–2021 沒有倖存者偏差的資料測過，"
        "<b>沒有一種長期贏 SPY 3 個百分點以上</b>；「即時精選」盤中會用即時價重算，仍只當少量衛星。",
        "核心放大盤 ETF（VOO／IVV；想多一點科技就 QQQ）；這一頁看權值股的即時強弱、趨勢，以及它們會怎麼牽動台股。",
        "權值股＝標普 500／那斯達克 100 中近 60 日平均成交金額前 20 大（和市值排名高度重疊）。"])), unsafe_allow_html=True)
    top = heavy_universe(UB, 20)
    if not top:
        st.info("美股資料包沒有成交金額摘要，暫時無法列出權值股。")
        return
    q, _ = us_quotes(tuple(top), us_slot(us_live_now(clk)))
    sm, C = UB["summary"], UB.get("C")
    try:
        lk = uslink_study(BID).get("links")
    except Exception:  # noqa: BLE001
        lk = None
    rows = []
    for t in top:
        x = q.loc[t] if len(q) and t in q.index else {}
        px = x.get("price") if len(x) else np.nan
        hi = x.get("high52") if len(x) else np.nan
        ma = float(C[t].tail(200).mean()) if C is not None and t in C and C[t].notna().sum() >= 150 else np.nan
        last_c = float(C[t].dropna().iloc[-1]) if C is not None and t in C and C[t].notna().any() else np.nan
        ranks = [f"{zh}{(UB['picks'].get(h) or {}).get('rank', {}).get(t)}" for h, zh in (("mid", "中"), ("long", "長"))
                 if (UB.get("picks", {}).get(h) or {}).get("rank", {}).get(t)]
        tw = UL.heavy_table(lk, t, 2) if lk is not None and len(lk) else pd.DataFrame()
        rows.append([UV.chip(UB, t), ui.quote(px, x.get("chg") if len(x) else np.nan, digits=2),
                     (f"{ui.esc(x.get('ext_label'))} {ui.chg(x.get('ext_chg'), px=x.get('ext'), digits=2)}" if len(x) and ui.ok(x.get("ext_chg")) and x.get("ext_label") else "–"),
                     ui.pct(sm.at[t, "r20"], 1, color=True) if t in sm.index else "–", ui.pct(sm.at[t, "r60"], 1, color=True) if t in sm.index else "–",
                     ui.pct(px / hi - 1, 1) if ui.ok(px) and ui.ok(hi) and hi > 0 else "–",
                     ("站上" if last_c >= ma else "跌破") + f" {ui.pct(last_c / ma - 1, 1)}" if ui.ok(ma) and ui.ok(last_c) else "–",
                     "、".join(ranks) or "–",
                     " ".join(ui.schip(r_["ticker"], NAMES[TIDX[r_["ticker"]]]) for _, r_ in tw.iterrows()) or "–"])
    st.markdown(ui.table(["股票", "最新價 ▲漲跌點（漲跌幅）", "盤前／盤後／夜盤", "近 1 月", "近 3 月", "距 52 週高", "200 日線", "模型排名（前 60）",
                          "台股最連動"], rows, left=(0, 8)), unsafe_allow_html=True)
    st.caption("台股最連動＝研究資料包裡有的美股（輝達、蘋果、微軟、博通、超微、美光、台積電 ADR…）才算得出來；"
               "完整的連動表與檢驗在「台美同步走勢」頁最下面。只顯示，不進選股模型。")


@st.cache_data(show_spinner=False, max_entries=2)
def us_leaders(asof: str) -> dict:
    """指數龍頭的名單：資料包裡有就直接用；舊的資料包沒有，就用同一份規則現算（kosto/us/leaders.py）。"""
    from kosto.us import leaders as LD
    B_, _, _ = us_source()
    x = (B_ or {}).get("leaders") or {}
    if x.get("pools"):
        return x
    if B_ is None:
        return {}
    tk = B_["tickers"]
    info = UE.universe_table(False, None).reindex(tk)
    return LD.today(B_["C"][tk].astype(float), B_["V"][tk].astype(float), B_["RAW"][tk].astype(float), info)


@st.cache_data(show_spinner=False, max_entries=2)
def us_lead_record(asof: str) -> dict:
    from kosto.us import leaders as LD
    B_, _, _ = us_source()
    return LD.record(B_) if B_ and B_.get("leaders_log") else {}


def us_lead_tab(B, clk):
    """v3.57.0 指數龍頭：標普 500、那斯達克 200、費半三個母池，各四種挑法；預設顯示歷史上最不容易出錯的那一種（docs/v3.57.0_protocol.md 2.5）。"""
    from kosto.us import leaders as LD
    from kosto.us import leadview as LV2
    L, RR = safe_value(us_leaders, B["asof"]) or {}, LD.research()
    if not L.get("pools"):
        st.info("美股資料包還沒有指數龍頭；下一次更新就會出現。")
        return
    keys = [k for k in LD.APP if L["pools"].get(k, {}).get("tickers")]
    pool = st.session_state.get("us_pool") if st.session_state.get("us_pool") in keys else keys[0]
    top = st.container()
    with st.container(key="kq_bar_us"):
        c1, c2 = st.columns([1.35, 1], vertical_alignment="center")
        pool = c1.segmented_control("指數", keys, default=pool, format_func=lambda k: LD.APP[k]["zh"], key="us_pool", label_visibility="collapsed") or keys[0]
        d = L["pools"][pool]["default"]
        view = c2.segmented_control("挑法", list(LD.CANDS), default=d, format_func=lambda v: LD.CANDS[v][2:], key=f"us_view_{pool}", label_visibility="collapsed") or d
    top.markdown(LV2.cards(B, L, RR, pool), unsafe_allow_html=True)
    nm = [t for t in L["pools"][pool]["views"][view]["names"]]
    q, _ = us_quotes(tuple(nm), us_slot(us_live_now(clk)))
    st.markdown(LV2.board(B, L, pool, view, q), unsafe_allow_html=True)
    st.markdown(LX.pair(LX.card("這種挑法，過去真的有用嗎", LD.CANDS[view], LV2.truth(RR, pool, view)), LX.card("上線以後", "隔天開盤買、抱 20 個交易日", LV2.forward(safe_value(us_lead_record, B["asof"]) or {}, pool, view)
                + ui.bullets(["換成大公司，名字熟了，<b>不代表會贏</b>：36 種組合沒有一種過關。", "主力放 ETF，這裡只當<b>少量衛星</b>。", "剛上市不到一年的不排，因為算不出一年動能。"]))), unsafe_allow_html=True)


def us_now_tab(B, clk):
    """盤前・盤中：名單上的股票現在在動什麼、成交最熱的 20 檔；舊的參考名單仍繼續記錄，收在下面。"""
    v = st.segmented_control("看什麼", ["盤前盤後異動", "成交最熱 20 檔", "舊的參考名單"], default="盤前盤後異動", key="us_now_v", label_visibility="collapsed") or "盤前盤後異動"
    if v == "盤前盤後異動":
        q, _ = us_quotes(tuple(UE.candidates(B, 30)), us_slot(us_live_now(clk)))
        st.markdown(ui.panel("盤前、盤後動最多的", UV.movers(B, q)), unsafe_allow_html=True)
        st.caption("大型股很少在盤前跳空 4% 以上，歷史樣本太少、沒有一致結論：大漲別追，大跌先看消息。")
    elif v == "成交最熱 20 檔":
        us_heavy_tab(B, clk)
    else:
        st.markdown(us_validation_banner(UE.research()), unsafe_allow_html=True)
        (us_live_tab if clk["phase"] == "regular" else us_pre_tab)(B, clk)


def us_validation_banner(R: dict) -> str:
    return ("<div class='kq-panel' style='border-left:4px solid var(--warn)'><b>美股個股模型沒有通過驗證，名單只供參考；美股先看「ETF 整理」。</b>"
            "<div class='kq-muted' style='margin-top:4px'>用沒有倖存者偏差的標普 500 時點成分股（含下市公司）、2004–2021 共 18 年，"
            "測了三輪：4 種母池 × 9 種模型，再加大盤濾網、熊市濾網、巨型股趨勢 4 種——<b>沒有一種長期贏 SPY 3 個百分點以上</b>。"
            "動能類 2022 年後每年多 10～15 個百分點，但 2004–2021 每年少 3～10 個，另列「動能觀察名單」。"
            "建議<b>核心放 VOO／IVV，名單只當少量衛星</b>。詳見「驗證與說明」。</div></div>")


def us_pre_dict(bars: pd.DataFrame, base: float, clk) -> dict | None:
    """盤前分時（台北時間）→ intraday_figure 格式，平盤＝昨收。"""
    if bars is None or not len(bars) or not ui.ok(base):
        return None
    pre = bars[bars["session"] == "pre"]
    if len(pre) < 2:
        return None
    t = pd.DatetimeIndex(pre["t"]).tz_convert("Asia/Taipei").tz_localize(None)
    v = pre["price"].to_numpy(float)
    d0 = t[0].normalize()
    start = pd.Timestamp(f"{d0.date()} {clk['pre_tpe']}")
    end = pd.Timestamp(f"{d0.date()} {clk['open_tpe']}")
    return {"t": t, "v": v, "vol": pre["volume"].to_numpy(float), "prev": float(base), "last": float(v[-1]),
            "high": float(v.max()), "low": float(v.min()), "open": float(v[0]), "start": start, "end": max(end, t[-1]),
            "date": d0.date(), "time": t[-1], "tz": "Asia/Taipei", "live_point": False}


def us_bundle_daily(B, t: str) -> pd.DataFrame:
    """資料包內的日線（還原價換回實際成交價）。"""
    raw, c = B["RAW"][t].astype(float), B["C"][t].astype(float)
    ratio = (raw / c).where(c > 0)
    df = pd.DataFrame({"open": B["O"][t] * ratio, "high": B["H"][t] * ratio, "low": B["L"][t] * ratio, "close": raw,
                       "adj": c, "volume": B["V"][t].astype(float)})
    df.index = pd.DatetimeIndex(df.index)
    return df.dropna(subset=["close"])


def us_name_options(B) -> list[str]:
    info = B["info"]
    return list(dict.fromkeys(list(B["tickers"]) + list(B.get("etfs", [])) + list(info.index)))


def us_fmt(B, t: str) -> str:
    nm = UV.label(B, t)
    return f"{t}　{nm}" if nm != t else t


def us_list_section(B, h: str, q, live=None, mode="pre"):
    if h not in B["picks"]:
        return
    title = UV.list_title(B, h)
    note = ("名單依 " + B["asof"] + " 收盤計算" if not live else "以目前價格即時重算（沒有報價的股票視同平盤）")
    st.markdown(ui.section(title, note), unsafe_allow_html=True)
    st.markdown(UV.pick_table(B, h, q, live, mode), unsafe_allow_html=True)


def us_pre_tab(B, clk):
    ph = clk["phase"]
    cands = UE.candidates(B, 30)
    q, bars = us_quotes(tuple(cands), us_slot(ph in ("pre", "regular", "post") or OVN.active()))
    if ph == "pre":
        st.caption(f"盤前報價（Yahoo Finance，可能延遲數分鐘）｜正式開盤 台北 {clk['open_tpe']}。名單依 {B['asof']} 收盤，開盤後再看「即時精選」。")
    elif ph == "regular":
        st.caption("美股已開盤：盤前數字為今天開盤前最後一筆；名單請看「即時精選」。")
    else:
        st.caption(f"目前不是盤前時段（盤前 台北 {clk['pre_tpe']}～{clk['open_tpe']}）；顯示最近收盤與盤後報價。")
    st.markdown(ui.panel("盤前／盤後異動（候選股）", UV.movers(B, q)), unsafe_allow_html=True)
    for h in UV.H_SHOW:
        us_list_section(B, h, q)
    us_watch_section(B, q)
    st.caption("盤前提示：大型股很少盤前跳空 4% 以上，歷史樣本太少、沒有一致結論（v3.5 G1）——大漲別追價、大跌先看消息。")
    us_browse_section(B, q, "pre")


def us_watch_section(B, q, live=None):
    if "watch" not in B["picks"]:
        return
    with st.expander("動能觀察名單（2022 年後大幅領先、但 2004–2021 長期輸 SPY——不是參考名單）", expanded=False):
        us_list_section(B, "watch", q, live)
        st.caption("風險調整動能＝一年漲幅（扣最近一個月）÷ 波動，標普動能指數（SPMO）的選股方法。"
                   "回測：2022–2024 每年多 SPY 約 11 個百分點、2025 後約 20 個；但 2004–2021 每年少約 6 個、最大回撤 −62%（SPY −55%）。"
                   "動能有效的年代可以很強，失效時（2009、2016 年）跌得比大盤兇。")


def us_browse_section(B, q, key: str):
    st.markdown(ui.section("其他母池排行", "那斯達克 100、費半等目前成分股，用同一套模型排名（瀏覽用，不是驗證過的名單）"),
                unsafe_allow_html=True)
    c1, c2 = st.columns([1.3, 1.6])
    sk = c1.segmented_control("範圍", list(UV.SET_ZH), default="ndx", format_func=UV.SET_ZH.get, key=f"us_set_{key}") or "ndx"
    mo = c2.segmented_control("排名方式", ["BAL_REV", "SPMO", "MINVOL", "QTREND"], default="BAL_REV",
                              format_func={"BAL_REV": "平衡動能＋反轉", "SPMO": "風險調整動能", "MINVOL": "最小波動",
                                           "QTREND": "品質趨勢"}.get, key=f"us_mod_{key}") or "BAL_REV"
    st.markdown(UV.set_table(B, sk, mo, q), unsafe_allow_html=True)


def us_live_tab(B, clk):
    ph = clk["phase"]
    auto = st.toggle("盤中每 90 秒自動更新", value=ph == "regular", key="us_auto")

    @st.fragment(run_every=90 if auto and ph == "regular" else None)
    def board():
        stale_guard()
        cands = UE.candidates(B, 30)
        q, bars = us_quotes(tuple(cands), us_slot(ph in ("pre", "regular", "post") or OVN.active()))
        live = None
        if ph == "regular" and len(q):
            prices = {t: float(r["price"]) for t, r in q.iterrows() if ui.ok(r.get("price"))}
            live = UE.live_picks(B, prices)
            st.caption(f"即時重算：{len(prices)} 檔有報價（{pd.Timestamp.now(tz='Asia/Taipei'):%H:%M}）。"
                       "短線（最小波動）與動能觀察名單看的是較長期的資料，盤中漲跌影響不大；中長線會隨今天漲跌小幅變動。")
        else:
            st.info(f"美股盤中（台北 {clk['open_tpe']}～{clk['close_tpe']}）才會即時重算；現在顯示 {B['asof']} 收盤名單與最新報價。")
        if len(q):
            up = q[q["chg"].notna()].sort_values("chg")
            if len(up) >= 4 and ph in ("regular", "post"):
                hot = "".join(UV.chip(B, t, f"{r['chg'] * 100:+.1f}%") for t, r in up.tail(5).iloc[::-1].iterrows())
                cold = "".join(UV.chip(B, t, f"{r['chg'] * 100:+.1f}%") for t, r in up.head(5).iterrows())
                st.markdown(ui.panel("盤中強弱（候選股）", f"<div class='kq-muted'>最強</div><div class='kq-chips'>{hot}</div>"
                                     f"<div class='kq-muted' style='margin-top:6px'>最弱</div><div class='kq-chips'>{cold}</div>"),
                            unsafe_allow_html=True)
        for h in UV.H_SHOW:
            us_list_section(B, h, q, live)
            if live and h in live and (live[h]["new"] or live[h]["out"]):
                st.caption(f"與收盤名單相比：新進 {'、'.join(live[h]['new']) or '無'}；掉出 {'、'.join(live[h]['out']) or '無'}"
                           "（收盤前 30 分鐘的即時名單＝研究中的「當天收盤買進」版本）。")
        us_watch_section(B, q, live)
    board()
    us_browse_section(B, us_quotes(tuple(UE.candidates(B, 30)), us_slot(ph in ("pre", "regular", "post") or OVN.active()))[0], "live")


def us_stock_tab(B, clk):
    opts = us_name_options(B)
    q0 = (st.query_params.get("u", "") or "").upper()
    c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
    sel = c1.selectbox("美股代號或公司名（可直接打字搜尋，例如 NVDA、輝達、Apple）", opts,
                       index=opts.index(q0) if q0 in opts else None, format_func=lambda t: us_fmt(B, t), key="us_sel",
                       placeholder="例：NVDA 或 輝達")
    other = c2.text_input("其他代號（不在清單內）", value="" if (not q0 or q0 in opts) else q0, key="us_other",
                          placeholder="例：BRK-B、SPY")
    t = (other.strip().upper() or sel or "").replace(".", "-")
    if not t:
        st.markdown(ui.panel("使用方式", ui.bullets([
            "輸入美股代號（AAPL）或中文名（蘋果），顯示即時報價、盤前盤後、分時走勢、日 K 與技術分析。",
            "在模型母池內的股票會顯示 6 個候選模型的排名與各因子位置；和台股有關的，會列出台灣供應鏈。",
            "報價來源 Yahoo Finance（美股多為即時或延遲數分鐘）。"])), unsafe_allow_html=True)
        return
    if q0 != t:
        st.query_params["u"] = t
    q, bars = us_quotes((t,), us_slot(us_live_now(clk)))
    snap = q.loc[t] if len(q) and t in q.index else None
    nm = UV.label(B, t)
    desc = UN.zh_desc(t)
    info = B["info"].loc[t] if t in B["info"].index else None
    sub = " ｜ ".join(x for x in [desc, (info["sector"] + ("／" + info["sub"] if info["sub"] else "")) if info is not None else "",
                                   info["name_en"] if info is not None and info["name_en"] else ""] if x)
    if snap is not None:
        ph = UD.PHASE_ZH.get(snap["phase"], "")
        ext = (f"　<span class='kq-muted'>{snap['ext_label']}</span> <b>{UV.money(snap['ext'])}</b> {ui.chg(snap['ext_chg'], px=snap['ext'], digits=2)}"
               if ui.ok(snap.get("ext")) else "")
        tm = snap["time"].strftime("%m/%d %H:%M") if pd.notna(snap.get("time")) else ""
        st.markdown(f"<div class='kq-panel'><div style='font-size:20px'><b>{ui.esc(t)}</b> {ui.esc(nm)}　"
                    f"<b style='font-size:24px'>{UV.money(snap['price'])}</b> {ui.chg(snap['chg'], px=snap['price'], digits=2)}{ext}</div>"
                    f"<div class='kq-muted'>{ui.esc(sub)}｜{ph}｜台北 {tm}｜美元</div></div>", unsafe_allow_html=True)
    else:
        st.warning(no_yahoo(f"抓不到 {t} 的即時報價（代號錯誤或 Yahoo 暫時無法連線）。"))
    # 分時
    pre_d = us_pre_dict(bars.get(t), snap["base"], clk) if snap is not None and snap["phase"] == "pre" else None
    reg = intraday_raw((t,), us_slot(us_live_now(clk)), "2m").get(t)
    a, b = st.columns(2) if (pre_d is not None and reg is not None and not IS_MOBILE) else (st.container(), st.container())
    if pre_d is not None:
        a.markdown(ui.section("盤前分時", "平盤＝昨收"), unsafe_allow_html=True)
        with a:
            intraday_chart(pre_d, key=f"us_pre_{t}", height=220, volume=False)
    if reg is not None and len(reg["v"]) >= 2:
        b.markdown(ui.section("最近一個交易時段分時", f"{reg['date']}（美東）"), unsafe_allow_html=True)
        b.markdown(intraday_stats(reg), unsafe_allow_html=True)
        with b:
            intraday_chart(reg, key=f"us_reg_{t}", height=260)
    # 日 K（Yahoo 抓不到時改用資料包內最近 300 日）
    df = us_daily(t, us_slot(False)[:10])
    if (df is None or df.empty) and t in B["C"].columns:
        df = us_bundle_daily(B, t)
        st.caption("日線暫時抓不到，改用美股資料包內的資料（最近約 300 個交易日）。")
    if df is None or df.empty:
        st.info("抓不到日線資料。")
        return
    ind = UV.indicators(df)
    spy = us_daily("SPY", us_slot(False)[:10])
    if (spy is None or spy.empty) and "SPY" in B["C"].columns:
        spy = us_bundle_daily(B, "SPY")
    g1, g2 = st.columns([1.15, 1]) if not IS_MOBILE else (st.container(), st.container())
    g1.markdown(ui.panel("技術面摘要", ui.kv(UV.analysis_rows(ind, spy["adj"] if len(spy) else None))), unsafe_allow_html=True)
    g2.markdown(ui.panel("模型評分（今日母池）", UV.model_rows(B, t)), unsafe_allow_html=True)
    tw = UV.tw_link_html(t, {c: NAMES[j] for c, j in TIDX.items()})
    if tw:
        st.markdown(ui.panel("和台股的關係（市場常見關聯）", tw), unsafe_allow_html=True)
    rng_opts = {"3個月": 63, "6個月": 126, "1年": 252, "2年": 504}
    r1, r2 = st.columns([1, 2], vertical_alignment="bottom")
    rng = r1.selectbox("區間", list(rng_opts), index=1, key="us_rng")
    pn = r2.multiselect("副圖", ["volume", "kd", "macd"], default=["volume"] if IS_MOBILE else ["volume", "macd"],
                        format_func={"volume": "成交量", "kd": "KD", "macd": "MACD"}.get, key="us_pn")
    from kosto.charts import kline
    fig = kline(ind, dark=DARK, mas=(20, 50, 200), boll=True, panels=pn, bars=rng_opts[rng],
                height=(300 + 95 * len(pn)) if IS_MOBILE else None, vol_label="成交量(股)")
    if IS_MOBILE:
        fig.update_layout(dragmode=False)
    st.plotly_chart(fig, width="stretch", theme=None, key=f"us_k_{t}",
                    config={"displaylogo": False, "scrollZoom": not IS_MOBILE, "displayModeBar": not IS_MOBILE})
    st.caption("均線：20 日（藍）、50 日（綠）、200 日（紫）；價格為還原前的實際成交價。"
               f"[Yahoo Finance](https://finance.yahoo.com/quote/{t})｜"
               f"[Google 新聞](https://news.google.com/search?q={t}%20stock&hl=zh-TW&gl=TW&ceid=TW:zh-Hant)｜"
               f"[SEC 財報](https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&ticker={t})")
    news = news_headlines(f"{t} {nm if nm != t else ''} 美股".strip(), n=6, days=3)
    st.markdown(ui.panel(f"最新新聞｜{t}", headlines_html(news)), unsafe_allow_html=True)


def us_market_tab(B, clk):
    iq, _ = us_quotes(tuple(UN.INDEXES), us_slot(us_live_now(clk)))
    tiles = []
    for s, lab in UN.INDEXES.items():
        if len(iq) and s in iq.index:
            r = iq.loc[s]
            tiles.append(ui.tile(lab, ui.num(r["price"], 2), r.get("chg"), UD.PHASE_ZH.get(r.get("phase"), ""), px=r["price"], digits=2))
    if tiles:
        st.markdown(f"<div class='kq-tiles'>{''.join(tiles)}</div>", unsafe_allow_html=True)
    else:
        st.caption(no_yahoo("指數報價暫時抓不到（Yahoo Finance 無法連線）。"))
    br = UV.breadth(B)
    if br:
        st.markdown(ui.cards([("母池檔數", f"{br['n']}", f"資料至 {B['asof']}"),
                              ("站上 50 日線", f"{br['above50']:.0%}", "短期多空"),
                              ("站上 200 日線", f"{br['above200']:.0%}", "長期多空"),
                              ("接近一年新高（5% 內）", f"{br['near_high']:.0%}", "強勢股比例"),
                              ("最近一日上漲家數", f"{br['up1']:.0%}", "")]), unsafe_allow_html=True)
    per = st.segmented_control("熱力圖期間", ["r1", "r5", "r20", "r60"], default="r1",
                               format_func={"r1": "最近一日", "r5": "5 日", "r20": "20 日", "r60": "60 日"}.get, key="us_heat") or "r1"
    live = None
    if per == "r1" and clk["phase"] == "regular":
        cq, _ = us_quotes(tuple(UE.candidates(B, 30)), us_slot(True))
        if len(cq):
            live = cq["chg"]
    st.plotly_chart(UV.treemap(B, per, DARK, 460 if IS_MOBILE else 600, live), width="stretch", theme=None, key="us_tree",
                    config={"displaylogo": False, "displayModeBar": False})
    st.caption("面積＝近 60 日平均成交金額（代替市值），顏色＝漲跌（紅漲綠跌）。盤中「最近一日」只有候選股換成即時漲跌，其他為前一日收盤。")
    st.markdown(ui.section("類股 ETF", "標普 11 大類股"), unsafe_allow_html=True)
    st.markdown(UV.sector_table(B), unsafe_allow_html=True)


def us_etf_live(B) -> dict:
    """用 App 手上最新的美股收盤算三檔 ETF 離 200 日均線多遠；資料不夠就用研究檔裡的。"""
    from kosto.us import leadview as LV2
    out = {}
    for t in ("SPY", "QQQ", "SOXX"):
        y = np.asarray(LV2.tail(B, t, 253), float)
        y = y[np.isfinite(y)]
        if len(y) >= 253:
            out[t] = {"above": float(y[-1] / y[-200:].mean() - 1), "r12": float(y[-1] / y[0] - 1), "off_high": float(y[-1] / y[-252:].max() - 1)}
    return out


def us_etf_tab(B, clk):
    """v3.6 美股 ETF 整理順序（比照台股「精選 ETF」）：配置範例 → 推薦順序 → 各角色排行。"""
    R = UE.research()
    from kosto.us import etfview as EV
    st.markdown(EV.block(safe_value(us_etf_live, B)), unsafe_allow_html=True)      # v3.58.0 第一屏：三檔 ETF 現在在哪、七個固定規則 0／7
    st.markdown(ui.section("美股 ETF 整理順序", "先依角色排（核心 → 成長 → 避險 → 衛星），角色內依 2004 年起的風險調整報酬（Sharpe）；"
                           "長期數字含息，目前趨勢用最新收盤"), unsafe_allow_html=True)
    st.markdown("<p class='kq-muted keep'>S&P 500 和 0050 的週報酬相關只有 0.50；大盤 ETF 加一點債券或黃金，報酬接近、跌幅少很多。</p>", unsafe_allow_html=True)
    prof = st.segmented_control("你的風險屬性", list(UN.MIX), default="穩健型", key="us_etf_prof") or "穩健型"
    st.markdown(UV.mix_html(R, prof), unsafe_allow_html=True)
    with st.expander("第一次看美股 ETF，照這個順序認識"):                          # v3.58.0 第一屏只留「現在在哪、怎麼配」，逐檔介紹收起來
        st.markdown(UV.etf_starter_html(R, B), unsafe_allow_html=True)
    etf_roles(R, B)
    st.caption(f"長期統計 {R.get('etf_asof', '')} 為止（Johnbrick123/sp500-data，含息）；費用率為 2025 年公開資料（約略，以發行商公告為準）；"
               "與 0050 相關＝2019 年起週報酬（美元計價，未換匯）。台股掛牌的同類 ETF 用台幣買、不用複委託，但費用較高、有追蹤誤差。"
               "以上為研究整理，不構成投資建議。")


def etf_roles(R, B):
    """核心、成長、避險、衛星逐檔數字與配置比較（收在一個摺疊裡）。"""
    box = st.expander("核心、成長、避險、衛星：逐檔數字")
    tabs = box.tabs([UN.ROLE_ZH[r].split("（")[0] for r in UN.ROLE_ORDER] + ["配置比較"])
    for k, r in enumerate(UN.ROLE_ORDER):
        with tabs[k]:
            st.markdown(f"<div class='kq-muted' style='margin-bottom:6px'><b>{ui.esc(UN.ROLE_ZH[r])}</b>：{ui.esc(UN.ROLE_WHY[r])}</div>",
                        unsafe_allow_html=True)
            st.markdown(UV.etf_role_table(R, B, r), unsafe_allow_html=True)
    with tabs[-1]:
        st.markdown(UV.mix_table(R), unsafe_allow_html=True)
        st.caption("加債券、黃金的組合年化少 1～3 個百分點，但最大回撤從 −55% 降到 −19～−36%、Sharpe 反而最高；"
                   "全押 QQQ 報酬最高，但 2008 年跌 42%、2022 年跌 33%。配置每年調回一次即可，不必擇時。")


def us_doc_tab(B, clk):
    R = UE.research()
    st.markdown(ui.section("第二輪研究：標普 500 時點母池（含下市公司）× 9 個模型，對 SPY 的年化超額",
                           "docs/v3.5_protocol.md｜★＝參考名單｜開發期 2004–2021"), unsafe_allow_html=True)
    hz = st.segmented_control("期間", ["short", "mid", "long"], default="long",
                              format_func={"short": "短線（5 日）", "mid": "中線（20 日）", "long": "長線（60 日）"}.get,
                              key="us_doc_h") or "long"
    st.markdown(UV.validation_html(R, hz), unsafe_allow_html=True)
    st.caption("驗收規則（先寫好再跑，和台股一樣以「直接買大盤 ETF」為基準）：開發期與驗證期都要每年多 SPY 3 個百分點以上、資訊比率 ≥ 0.4、"
               "回撤不比 SPY 深 10 個百分點、半年段落勝率 ≥ 50%、成本加倍仍為正。每次 10 檔、名次加權、看到名單後隔日開盤買、單邊成本 0.1%。"
               "108 組沒有一組通過；同母池等權平均對 SPY 開發期 +0.4 個百分點（確認回測正確）。")
    st.markdown(ui.section("第三輪：針對弱點再試 4 種（v3.6）", "docs/v3.6_protocol.md｜大盤濾網、熊市濾網、巨型股趨勢"), unsafe_allow_html=True)
    st.markdown(UV.round3_html(R), unsafe_allow_html=True)
    st.caption("仍然沒有通過。最接近的是「巨型股趨勢」（標普前 20 大中走多頭的才持有，其餘抱 SPY）：2014–2021 每年多約 5 個百分點、"
               "2022–24 多 3～8 個，但 2004–2013 每年少約 2 個、2025 年後也落後，長期只比 SPY 多 0.5～0.7。大盤濾網減少了 2009 年的動能崩盤，"
               "但 2014–2021 動能本身就輸 SPY。")
    st.markdown(ui.section("第四輪：以前沒測過的價量訊號（v3.19）", "docs/v3.19_protocol.md｜隔夜動能、爆量日動能、季節性、動能×流動性加權、多訊號"),
                unsafe_allow_html=True)
    st.markdown(UV.round4_html(R), unsafe_allow_html=True)
    st.caption("仍然沒有通過（30 組都沒有達到開發期 +3 個百分點）。動能類（隔夜動能、爆量日動能、動能加權）在 2025 年後多 10～26 個百分點，"
               "但 2004–2024 輸 SPY——和第二輪一樣，是「最近有效」而不是長期優勢。四輪、160 多組價量訊號的結論一致：美股大型股用價量資料挑股，"
               "長期贏不了 SPY；一直抱 QQQ 在三個期間都多 SPY（+4.6／+0.6／+1.9），但 2022 年後差距很小、回撤也大。"
               "下一步要贏 ETF，需要價量以外的資料（財報、獲利預估）。")
    r5 = UV.round5()
    if r5:
        a, b = UV.round5_html(r5)
        st.markdown(ui.section("第五輪：台灣投資人真正拿到多少（v3.49.9）", "docs/v3.49.9_protocol.md｜台幣與美元兩本帳、股息扣 30% 預扣稅、每邊成本 0.20%、含下市股票"), unsafe_allow_html=True)
        st.markdown(a, unsafe_allow_html=True)
        st.caption(f"四條參考名單和台股模型的價格部位，沒有一條在三個期間都通過。SPY 自己也被股息稅吃掉每年約 {r5['div_drag']['dev'] * 100:.2f} 個百分點。資料到 {r5['asof']}。"
                   "另外要知道：非美國人直接持有美國股票與 ETF，遺產稅免稅額只有 6 萬美元，複委託也一樣；金額大時請先問會計師。")
        st.markdown(b, unsafe_allow_html=True)
        st.caption(f"{r5['tests']} 項檢查有 {r5['supported']} 項支持。台股模型三到四成的權重放在前三個因子，這個假說在美股 22 年的資料裡沒有重現；台股自己的紀錄才算數，但這是不利的證據。"
                   "3.51.0 把算法改成訊號日就鎖定名單（以前隔天缺開盤價的股票會被剔除、由後面的遞補），全部重跑，最大只差 0.005 個百分點，結論不變。")
    r6 = UV.round6()
    if r6:
        st.markdown(ui.section("第六輪：換一批價量因子，結果一樣（v3.50.0；v3.51.0 重跑）", "docs/v3.50.0_protocol.md｜上漲連續性、隔夜、日內、成交衝擊、成交量變動；先寫定規則才執行"), unsafe_allow_html=True)
        st.markdown(UV.round6_html(r6), unsafe_allow_html=True)
        st.caption(f"{r6['tests']} 項檢查有 {r6['supported']} 項支持。扣掉{r6['controls']}之後，{r6['partial_supported']} 項的排序相關站得住（隔夜報酬反向、持有 60 日），"
                   f"但它的前一成報酬全期區間仍然碰到 0，不算通過；試 {r6['tests']} 項碰巧出現一項也不奇怪。資料到 {r6['asof']}。連同第五輪，九個台股價量因子搬到標普 500 沒有一個重現；之後新登錄的台股候選，這些因子合計最多只能占 15%。"
                   "這只代表「標普 500 的前一成沒有穩定贏過母池」，不代表這些因子在台股沒有用；其中成交量變動用的公式和台股不同（美股沒有每日發行股數），只能當代理測試。")
    st.markdown(ui.section("ETF 策略：想簡單操作的人"), unsafe_allow_html=True)
    st.markdown(UV.etf_html(R), unsafe_allow_html=True)
    st.caption("沒有 ETF 策略通過。200 日線趨勢策略把 2008 年的最大回撤從 −55% 降到 −17%，但 2022 年後常常來回被巴；"
               "一直抱 QQQ 在 2004–2021 每年多 SPY 4.6 個百分點，但那是科技股的黃金年代，2022 年後只多 0.6。")
    with st.expander("動能為什麼不穩？持股檔數的影響"):
        rows = [[x["model"], f"{x['k']} 檔", ui.pct(x["dev"], color=True), ui.pct(x["dev2"], color=True), ui.pct(x["val"], color=True)]
                for x in R.get("concentration", [])]
        st.markdown(ui.table(["模型（長線、標普 500）", "持股", "開發期 2004–21", "其中 2014–21", "驗證期 2022–24"], rows), unsafe_allow_html=True)
        st.caption("持股越分散，落後越少，但仍然輸 SPY；動能的超額集中在 2022 年後的 AI 行情。")
    with st.expander("盤前跳空研究（G1）"):
        st.markdown(UV.gap_html(R), unsafe_allow_html=True)
        st.caption("大型股很少盤前跳空 4% 以上，樣本太少，沒有一致結論 → 只提醒，不給方向。")
    with st.expander("第一輪研究（v3.4，舊資料）與因子 IC"):
        st.markdown(UV.round1_html(R), unsafe_allow_html=True)
        st.markdown(UV.ic_html(R.get("round1") or {}), unsafe_allow_html=True)
        st.caption("第一輪資料只有現在還在掛牌的股票（倖存者偏差）、缺 NYSE 大型股，而且是和「等權平均」比；第二輪資料完整、改和 SPY 比，結論更可靠。")
    st.markdown(ui.section("美股經驗 → 台股"), unsafe_allow_html=True)
    st.markdown(ui.bullets([
        "<b>風險調整動能</b>（一年漲幅扣最近一個月 ÷ 波動，標普動能指數的方法）：台股開發期（2021–2025）中線每年多 4.7 個百分點、短線 +4.1、"
        "長線 +2.0，過了門檻；但最近 12 個月 25 種組合<b>全部大幅落後</b>（中線 −27.5），2021–2026 整段平均反而 −0.6 → <b>不採用</b>，台股模型維持 v3.4。",
        "<b>避開暴漲暴跌的投機股</b>：美股最一致的訊號，在台股卻相反（中線 −16.5 個百分點）——台股的強勢飆股之後常續強，不採用。",
        "<b>縮小母池</b>：台股研究每天都在 5 種母池規則 × 6 種大小裡挑，本來就是「精選母池」；美股縮到前 100／200 大比全部好一點，但仍輸 SPY。",
        "<b>測試程式更正</b>：附加新因子的測試把「缺值」（上市未滿一年的新股）排在最前面；更正後重跑 v3.1 殘差動能，結論不變（仍未通過）。"]),
        unsafe_allow_html=True)
    st.markdown(ui.section("模型怎麼選股（白話）"), unsafe_allow_html=True)
    st.markdown(ui.bullets([
        f"<b>{ui.esc(UM.MODEL_ZH[m])}</b>：" + "、".join(f"{UM.FACTOR_ZH[k]} {w:.0%}" for k, w in UM.MODELS[m].items())
        for m in UM.MODELS]), unsafe_allow_html=True)
    st.markdown(ui.section("母池與名單"), unsafe_allow_html=True)
    st.markdown(ui.bullets([
        "參考名單：短線＝標普 500 成交金額前 100 大裡波動最低的 10 檔；中長線＝前 200 大裡「平衡動能＋短期反轉」前 10 檔（各期間開發期第一名）。"
        "股價 ≥ 5 美元、上市滿一年；已入選的股票排名掉到 25 名以外才換掉（中線 20 名）；名次加權（第 1 名 1.5 倍 → 第 10 名 0.5 倍）。",
        "那斯達克 100、費半：沒有可靠的歷史成分股資料，不能做無偏差的回測 → 只提供「目前成分股」排行瀏覽。",
        "每天美股收盤後（台北清晨）由 GitHub 自動更新；資料來源 Yahoo Finance。"]), unsafe_allow_html=True)
    from kosto.us import forward as UF
    t = UF.settle(B)
    if len(t):
        p = lambda v: ui.pct(v, 2, color=True) if v is not None and v == v else "–"                         # noqa: E731
        st.markdown(ui.section("前瞻名單結算（和台股同一套規矩）", "隔天開盤買、期滿開盤賣、買不到留現金；名單與 SPY 每邊都扣 0.20%"), unsafe_allow_html=True)
        st.markdown(ui.table(["期間", "名單數", "到期", "不重疊", "到期平均比 SPY", "判斷"], [[UF.ZH[r["h"]], str(r["listed"]), str(r["matured"]), str(r["independent"]), p(r["diff"]), ui.esc(r["text"])] for r in UF.summary(t)], left=(0, 5)), unsafe_allow_html=True)
        with st.expander("逐份名單（最近 40 份）"):
            st.markdown(ui.table(["名單日", "期間", "狀態", "名單", "SPY", "差距", "買不到"], [[r["date"], UF.ZH.get(r["h"], r["h"]), r["state"], p(r.get("net")), p(r.get("spy")), p(r.get("diff")), str(int(r["missing"])) if r.get("missing") == r.get("missing") and r.get("missing") is not None else "–"]
                                                                     for r in t.iloc[::-1].head(40).to_dict("records")]), unsafe_allow_html=True)
    st.markdown(ui.section("台灣投資人買美股：基本知識"), unsafe_allow_html=True)
    st.markdown(UV.basics_html(clk), unsafe_allow_html=True)


def page_us():
    header(world=False)
    clk = UD.market_clock()
    B, src, err = us_source()
    iq, _ = us_quotes(tuple(UN.INDEXES), us_slot(us_live_now(clk)))
    st.markdown(us_strip(clk, iq), unsafe_allow_html=True)
    if B is None:
        st.error(err or "還沒有美股資料。")
        st.markdown(ui.panel("怎麼開始", ui.bullets([
            "把更新包上傳到 GitHub，並新增 .github/workflows/us.yml（內容同 us_workflow_COPY.txt），Actions 會在美股收盤後自動產生美股資料包。",
            "也可以按下面的按鈕，讓 App 直接從 Yahoo Finance 建立（約 1～2 分鐘）。"])), unsafe_allow_html=True)
        if st.button("在 App 直接建立美股資料", key="us_build_btn"):
            st.session_state["us_build"] = True
            st.rerun()
        return
    exp = us_expected()
    st.markdown(f"<p class='kq-muted keep' style='margin:2px 0 8px'>名單資料到 {B['asof']} 美東收盤</p>", unsafe_allow_html=True)
    if err:
        st.caption(f"{err}")
    if B["asof"] < exp:
        c1, c2 = st.columns([3, 1], vertical_alignment="center")
        c1.warning(f"美股資料停在 {B['asof']}，最近一個收盤日應為 {exp}（美國假日時屬正常）。")
        if c2.button("在 App 直接更新", key="us_rebuild"):
            st.session_state["us_build"] = True
            st.rerun()
    names = {"lead": "個股觀察（0／36 通過）", "etf": "ETF 先看", "now": "盤前・盤中", "stock": "個股查詢", "mkt": "大盤", "doc": "驗證"}      # v3.57.0 七個分頁併成六個；舊的參考名單收進「盤前・盤中」
    order = ["etf", "lead", "now", "stock", "mkt", "doc"]      # v3.58.0 ETF 放第一頁；個股 36 組沒有一組通過，放第二頁並寫在頁籤上
    if st.query_params.get("u"):
        order = ["stock"] + [k for k in order if k != "stock"]
    tabs = dict(zip(order, st.tabs([names[k] for k in order])))
    with tabs["lead"]:
        safe_block("指數龍頭", us_lead_tab, B, clk)
    with tabs["etf"], KY.chapters("usetf", 2):
        us_etf_tab(B, clk)
    with tabs["now"]:
        safe_block("盤前・盤中", us_now_tab, B, clk)
    with tabs["stock"]:
        us_stock_tab(B, clk)
    with tabs["mkt"]:
        us_market_tab(B, clk)
    with tabs["doc"]:
        st.markdown(KY.strip([("0<small>／36 組</small>", "第七輪（指數龍頭）：沒有一組能證明贏過指數"), ("七輪", "換過母池、因子、濾網、持有期間，結論一樣"), ("先看 ETF", "長期最難贏的就是 SPY 和 QQQ")]), unsafe_allow_html=True)
        with KY.chapters("usdoc", 0, "每一輪怎麼測、結果如何"):
            us_doc_tab(B, clk)
    st.caption("美股報價：Yahoo Finance（多為即時或延遲數分鐘）。名單為研究參考，不構成投資建議。")


# ================================================================== v3.6 總覽（第一次使用的人從這裡開始）
def us_bundle_quick():
    """總覽頁用：只讀現成的美股資料包（GitHub／本機），不在這裡花 1～2 分鐘自己建。"""
    try:
        if REPO:
            stamp = us_stamp(REPO, TOKEN)
            if stamp:
                return us_load_github(REPO, TOKEN, stamp)
        if US_LOCAL.is_file():
            return us_load_local(US_LOCAL.stat().st_mtime)
    except Exception:  # noqa: BLE001
        return None
    return None


def hcard(n: int, title: str, body: str, go: str = "") -> str:
    return (f"<div class='kq-hcard'><div class='t'><span class='n'>{n}</span>{ui.esc(title)}</div><div class='b'>{body}</div>"
            + (f"<div class='go'>{go}</div>" if go else "") + "</div>")


def home_live_strip():
    """v3.22 總覽最上方「現在盤勢」：加權、櫃買、成交金額前 300 大漲跌家數、最強／最弱細族群、那指期、重大消息提醒（盤中每 30 秒）。
    v3.25：加一行「現在最值得買」（中線名單 × 即時價位）。"""
    from kosto import live as LV
    live_on = market_phase() in ("盤中", "盤前試撮")

    @st.fragment(run_every=15 if live_on else None)
    def body():
        stale_guard()
        cap = np.nan_to_num(np.asarray(B.a["CAP"][-1], float)) if "CAP" in B.a else np.zeros(len(B.tickers))
        top = [B.tickers[j] for j in np.argsort(-cap)[:300]]
        q, label, is_live = live_today(top)
        br = {**LV.breadth(q), "label": f"成交金額前 {len(top)} 大"}
        gl = None                                                       # v3.57.0 最強與最弱的族群下面就有圖，這裡不再列一次
        tx = taiex_now() or {}
        idx = {"px": tx.get("px", np.nan), "chg": tx.get("chg", np.nan)}
        otc = {}
        if is_live:
            oq, _ = live_quotes((INDEX_CH["櫃買指數"],))
            if len(oq) and ui.ok(oq["price"].iloc[0]):
                otc = {"px": float(oq["price"].iloc[0]), "chg": float(oq["chg"].iloc[0])}
        snap = world_snapshot()
        extra = [x for x in (tx_item(),) if x] + [f"<span class='kq-item'>{lab}<b>{wchg(k, snap[k])}</b></span>"
                                                  for k, lab in (("NQF", "那指期"), ("SOX", "費半"), ("TSM", "台積ADR")) if k in snap]
        if OVN.active():                                               # v3.26 美股夜盤時段：台股盤中看輝達、台積電 ADR
            ov = overnight_html(overnight_rows(_slot(True)), compact=True)
            if ov:
                extra.append(ov)
        nv = (snap.get("NVDA") or {}).get("chg")
        try:                                                           # 輝達用最近一個美股時段的分時（含盤前盤後），比日收盤即時
            di = world_intraday(["NVDA"]).get("NVDA")
            if di and di.get("prev"):
                nv = di["last"] / di["prev"] - 1
        except Exception:  # noqa: BLE001
            pass
        if nv is not None and ui.ok(nv) and abs(nv) >= 0.05:
            extra.append(f"<span class='kq-item'><a href='./insight?tab=news' target='_self' style='color:var(--bad)'>"
                         f"輝達 {nv * 100:+.1f}%：看誰受影響（盤勢儀表板 → 消息衝擊）</a></span>")
        else:
            extra.append("<span class='kq-item'><a href='./insight?tab=news' target='_self'>重大消息衝擊</a>｜"
                         "<a href='./chain' target='_self'>族群即時</a></span>")
        st.markdown(LV.strip_html(idx, otc, br, gl, extra, label + ("｜每 15 秒更新" if live_on else "")), unsafe_allow_html=True)
    body()                                                              # v3.31「現在最值得買」改由下方儀表板呈現


HUB = [("總覽", [("daily", "開盤報", "開盤前十分鐘讀完：美股收盤、三個觀盤重點、族群天氣、路線圖；週一版在美股週五收盤後出刊")]),              # v3.50.0 和上方選單同一套五區
       ("找標的", [("picks", "今日選股", "正式模型的短、中、長線名單：分數從哪幾面來、理由、並排比較、整合候選 KX"),
                   ("stock", "個股診斷", "任一檔台股：走勢、籌碼、估值、研究短評、三個期間的名次"),
                   ("score", "綜合評分排名", "全部因子分族計分；和正式模型是兩套規則"),
                   ("screens", "線型與策略", "K 棒、均線、量價與放風箏策略，每一種都附全市場回測"),
                   ("rebound", "跌深反彈績優股", "品質過關、跌得夠深、已經開始反彈，附同一規則的歷史檢驗"),
                   ("us", "美股", "ETF 先看；個股只供參考，附六輪研究的結果"),
                   ("chain", "產業鏈地圖", "九層上下游、細族群強弱、題材"),
                   ("chain?tab=cyber", "資安股地圖", "分類、台股 20 檔與模型排名、和世界級公司的距離")]),
       ("持有", [("alloc", "錢怎麼分", "個股＋ETF 的比重與零股股數試算；因模型新增的部位有上限"),
                 ("etf?tab=best", "ETF 組合", "前推驗證的組合、每月入帳、本金＋配息"),
                 ("etf?tab=calendar", "ETF 配息日曆", "確切除息日與金額、頻率變更、下一次除息"),
                 ("etf?tab=holdings", "ETF 成分股", "持股與比重、組合穿透：實際買到哪些股票、重疊多少"),
                 ("live", "盤中監控", "只看成交時間夠新的價格；過期會自己消失")]),
       ("驗效", [("validate", "模型驗證・全面體檢", "前瞻紀錄、停用與試行、因子證據、模型與 0050、台積電一檔的比較"),
                 ("history", "歷史驗效", "過去每一天都照著買會怎樣：真實六年、逐日盲走、六種市場、5,000 次抽日"),
                 ("autopilot", "自動驗效", "App 沒開也照跑：封存、對答案、重播、審查、自動補跑與回復"),
                 ("arena", "重新競爭", "全部因子歸零重來：扣成本後的成績、權重、四種用途的貢獻、登錄線"),
                 ("lab", "研究室", "回測、母池、完整報告、成交對帳與實績閉環")]),
       ("資料", [("market", "大盤", "加權指數、成交金額、三大法人、融資與漲跌家數"),
                 ("insight", "盤勢儀表板", "燈號、消息衝擊、急跌應變"),
                 ("insight?tab=link", "台美即時連動", "美股夜盤（台北 10:00 起）× 台股族群：預期與實際、消息換算股價"),
                 ("world", "國際盤", "費半、那指期、台積電 ADR、日韓、匯率"),
                 ("sync", "台美同步走勢", "台股與美股期貨、夜盤放在同一條時間軸（最近 24 小時）"),
                 ("flash", "即時快訊", "指數短時間急漲急跌才提醒，附可能的原因"),
                 ("health", "系統狀態", "資料品質與模型信心、資料來源、前瞻紀錄備份"),
                 ("guide", "操作指南", "每天怎麼看、錢怎麼放、裝在手機上")])]


def hub_html() -> str:
    """v3.30 總覽的分區導覽卡（每一頁在做什麼，點了直接去）。"""
    out = ["<div class='kq-hub'>"]
    for sec, items in HUB:
        out.append(f"<div class='sec'>{ui.esc(sec)}</div>")
        out += [f"<a href='./{k}' target='_self'><b>{ui.esc(t)}</b><span>{ui.esc(d)}</span></a>" for k, t, d in items]
    out.append("</div>")
    return "".join(out)


# ================================================================== v3.33 顯示設定、即時快訊、開盤報（docs/v3.33_notes.md）
from kosto import art as ART  # noqa: E402
from kosto import events as EVT  # noqa: E402
from kosto import flash as FL  # noqa: E402
from kosto import paper as PP  # noqa: E402

PREF_DEFAULT = {"fs": "標準", "density": "舒適", "width": "標準", "fwin": 10, "fsens": "標準", "fbar": "一直顯示", "paper": "米白紙本"}
PREF_OPTS = {"fs": ["小", "標準", "大", "特大"], "density": ["舒適", "精簡"], "width": ["窄", "標準", "寬"], "fwin": [5, 10, 15, 30],
             "fsens": list(FL.SENS), "fbar": ["一直顯示", "只在有快訊時"], "paper": ["米白紙本", "夜間版"]}


def paper_night() -> bool:
    """開盤報的紙張：預設米白紙本（暗色主題下像一份放在桌上的報紙），可改夜間版。"""
    return prefs().get("paper") == "夜間版"
FS_ZOOM = {"小": 0.92, "標準": 1.0, "大": 1.1, "特大": 1.22}


def prefs() -> dict:
    """顯示設定：這次瀏覽（session）＞瀏覽器 cookie（記住一年）＞預設。"""
    import json
    from urllib.parse import unquote
    p = dict(PREF_DEFAULT)
    try:
        ck = st.context.cookies.get("kq_prefs", "") or ""
        if ck:
            p.update({k: v for k, v in json.loads(unquote(ck)).items() if k in PREF_OPTS and v in PREF_OPTS[k]})
    except Exception:  # noqa: BLE001
        pass
    p.update({k: v for k, v in (st.session_state.get("kq_prefs") or {}).items() if k in PREF_OPTS and v in PREF_OPTS[k]})
    return p


def save_prefs(p: dict):
    import json
    from urllib.parse import quote

    import streamlit.components.v1 as components
    st.session_state["kq_prefs"] = dict(p)
    v = quote(json.dumps(p, ensure_ascii=False))
    ck = f"kq_prefs={v}; path=/; max-age=31536000; SameSite=Lax"
    components.html(f"<script>try{{document.cookie='{ck}';}}catch(e){{}}try{{parent.document.cookie='{ck}';}}catch(e){{}}</script>", height=0)


def prefs_css(p: dict) -> str:
    z = FS_ZOOM.get(p["fs"], 1.0)
    css = "<style>"
    if z != 1.0:
        css += (f"[data-testid='stMarkdownContainer'] {{ zoom:{z}; }} "
                f"[data-testid='stWidgetLabel'] p, .stButton button p, [data-testid='stExpander'] summary p, [data-baseweb='tab'] p {{ font-size:{z:.2f}em !important; }}")
    if p["density"] == "精簡":
        css += (".block-container { padding-top:2.6rem !important; } .kq-panel, .kq-box, .kq-kpi, .kq-card { padding:8px 10px !important; } "
                ".kq-h { margin:14px 0 6px !important; } [data-testid='stVerticalBlock'] { gap:.6rem !important; }")
    css += {"窄": ".block-container { max-width:1120px !important; }", "寬": ".block-container { max-width:none !important; }"}.get(p["width"], "")
    return css + "</style>"


def prefs_popover():
    """顯示設定：字級、版面密度、版寬、快訊時間窗與敏感度、快訊列（記在瀏覽器）。"""
    p = prefs()
    with st.popover("顯示設定", width="content"):
        st.markdown("<div class='kq-muted'>依裝置自動調整版面（手機一欄、平板兩欄、電腦三欄）；這裡可以再依習慣微調，會記在這個瀏覽器。</div>",
                    unsafe_allow_html=True)
        q = dict(p)
        q["fs"] = st.segmented_control("字級", PREF_OPTS["fs"], default=p["fs"], key="pf_fs") or p["fs"]
        q["density"] = st.segmented_control("版面密度", PREF_OPTS["density"], default=p["density"], key="pf_den") or p["density"]
        q["width"] = st.segmented_control("版面寬度（電腦）", PREF_OPTS["width"], default=p["width"], key="pf_w") or p["width"]
        q["fwin"] = st.segmented_control("快訊時間窗（分鐘）", PREF_OPTS["fwin"], default=p["fwin"], key="pf_fw") or p["fwin"]
        q["fsens"] = st.segmented_control("快訊敏感度", PREF_OPTS["fsens"], default=p["fsens"], key="pf_fs2",
                                          help="標準：指數 10 分鐘 1%＝警示、2%＝重大；敏感＝門檻 ×0.7；只看大事＝×1.5") or p["fsens"]
        q["fbar"] = st.segmented_control("頁首快訊列", PREF_OPTS["fbar"], default=p["fbar"], key="pf_fb") or p["fbar"]
        q["paper"] = st.segmented_control("開盤報紙張", PREF_OPTS["paper"], default=p["paper"], key="pf_pp") or p["paper"]
        st.caption("亮色／暗色主題：右上角 ⋮ → Settings → Theme（由 Streamlit 控制）。")
        if q != p:
            save_prefs(q)
            st.rerun()


def flash_slot(sec: int = 30) -> str:
    n = now_tw()
    return f"{n:%Y%m%d%H%M}{n.second // sec}"


@st.cache_data(ttl=25, show_spinner=False, max_entries=4)
def flash_data(slot: str) -> dict:
    """12 個指標的 1 分 K（Yahoo，含盤前盤後與期貨近 23 小時）；全站共用、每 30 秒一個快取槽。"""
    try:
        return FL.fetch_all(timeout=3.5)
    except Exception:  # noqa: BLE001
        return {}


@st.cache_resource(show_spinner=False)
def flash_log() -> FL.AlertLog:
    return FL.AlertLog()


@st.cache_data(ttl=240, show_spinner=False, max_entries=6)
def flash_news(slot: str) -> list:
    try:
        return FL.fetch_news(hours=3)
    except Exception:  # noqa: BLE001
        return []


def flash_live_now(now=None) -> bool:
    """美股期貨有在交易，或只是每日休息一小時（快訊列繼續每 30 秒更新）；只有週末停。"""
    return FL.futures_clock(now or now_tw())["why"] != "週末"


def flash_groups(key: str) -> list:
    drv = {"NQF": "IXIC", "ESF": "IXIC", "YMF": "IXIC", "SOXX": "SOX", "NVDA": "NVDA", "TSM": "TSM"}.get(key)
    if not drv:
        return []
    try:
        t = xm_trans(BID)
        t = t[(t["driver"] == drv) & (t["b_day"] > 0)].sort_values("c_day", ascending=False).head(4)
        return [xm_group_name(g) for g in t["group"]]
    except Exception:  # noqa: BLE001
        return []


def flash_ctx(al: list) -> dict:
    ph = market_phase()
    reg, tone, m4 = "normal", "amber", {}
    try:
        rep = morning_now()
        reg = ((rep.get("analysis") or {}).get("regime") or ["normal"])[0]
        m4 = ((rep.get("link") or {}).get("m4")) or ((RES or {}).get("morning_model") or {}).get("m4") or {}
    except Exception:  # noqa: BLE001
        pass
    try:
        _, _, sto = insight_frame(BID)
        tone = (sto or {}).get("tone", "amber")
    except Exception:  # noqa: BLE001
        pass
    main = FL.main_alert(al) if al else None
    nxt = "下一個交易日 09:00"
    try:
        from kosto import morning as M
        d = M.report_date(now_tw())
        nxt = f"{d:%m/%d}（{'一二三四五六日'[d.weekday()]}）09:00"
    except Exception:  # noqa: BLE001
        pass
    return {"phase": ph, "regime": reg, "tone": tone, "m4": m4, "groups": flash_groups(main["key"]) if main else [], "next_open": nxt, "paper": model_cap() <= 0}


def flash_state() -> dict:
    """快訊的完整狀態：各指標掃描、達門檻的快訊、可能原因、怎麼做、觀盤重點。"""
    p = prefs()
    now = now_tw()
    data = flash_data(flash_slot())
    sc = FL.scan(data, int(p["fwin"]), FL.SENS.get(p["fsens"], 1.0), now)
    al = FL.alerts(sc)
    out = {"scan": sc, "alerts": al, "now": now, "prefs": p, "data": data, "near": EVT.near(now, 30, 90),
           "next": EVT.next_event(now), "live": [k for k, v in sc.items() if not v["stale"]]}
    if al:
        news = flash_news(f"{now:%Y%m%d%H}{now.minute // 4}")
        cs = FL.causes(sc, now, news, out["near"])
        ctx = {**flash_ctx(al), "scan": sc, "now": now}
        stc = FL.stance(al, ctx)
        hd = FL.headline(al, cs)
        flash_log().add(al, now, {"headline": hd, "stance": stc["zh"]})
        out.update({"news": news, "causes": cs, "stance": stc, "headline": hd})
    return out


def flash_strip_html(fs: dict) -> str:
    """頁首下方的快訊列：有快訊＝醒目色帶（等級、標題、可能原因、怎麼做）；沒有＝監看中＋主要指標＋下一個大事。"""
    al = fs.get("alerts") or []
    if al:
        a = FL.main_alert(al)
        stc = fs.get("stance") or {}
        lv = a["level"]
        return (f"<a class='kq-flash lv{lv}' href='./flash' target='_self'><span class='fb'>{ART.icon('bolt', 16, 'currentColor', 2.4)}"
                f"{FL.LEVEL_ZH[lv]}快訊</span><span class='ft'>{fs['now']:%H:%M}</span><b class='fh'>{ui.esc(fs.get('headline', ''))}</b>"
                f"<span class='fa' style='--c:{stc.get('color', '#2552aa')}'>{ui.esc(stc.get('zh', ''))}</span><span class='fm'>看原因與怎麼做 →</span></a>")
    if fs["prefs"].get("fbar") == "只在有快訊時":
        return ""
    sc = fs.get("scan") or {}
    live = [k for k in ("NQF", "TWII", "SOXX", "NVDA", "TSM", "VIX", "TNX") if k in sc and not sc[k]["stale"]][:4]
    w = int(fs["prefs"].get("fwin", 10))
    items = "".join(f"<span class='fi'>{ui.esc(FL.ZH[k])}<b class='{'u' if sc[k]['move'] > 0 else 'd' if sc[k]['move'] < 0 else ''}'>{FL.fmt_move(sc[k])}</b></span>"
                    for k in live)
    nx = fs.get("next")
    nxt = f"<span class='fn'>下一個大事：{ui.esc(EVT.when_text(nx['t'], fs['now']))} {ui.esc(nx['name'])}</span>" if nx else ""
    if not live and (globals().get("CUR_PAGE", "home") or "home") not in ("home", "health", "flash"):
        return ""                                                        # v3.52.0 沒有在監看時，其他頁不佔一行
    idle = {} if live else FL.idle_state(fs["now"], fs.get("data"), NS.source_ok("yahoo"))      # v3.49.7：沒有資料不能寫成休市
    state = (f"<span class='fb'><i class='pulse'></i>快訊監看中</span><span class='fw'>{w} 分鐘漲跌</span>{items}" if live else
             f"<span class='fb'><i class='pulse off'></i>{ui.esc(idle['zh'])}</span><span class='fw'>{ui.esc(idle['why'])}</span>")
    return f"<a class='kq-flash calm' href='./flash' target='_self'>{state}{nxt}</a>"


def flash_header():
    """快訊列（每 30 秒自動更新，只重畫這一列）＋顯示設定。"""
    @st.fragment(run_every=30 if flash_live_now() else None)
    def strip():
        stale_guard()
        try:
            st.markdown(flash_strip_html(flash_state()), unsafe_allow_html=True)
        except Exception:  # noqa: BLE001
            pass
    if (globals().get("CUR_PAGE", "home") or "home") not in ("home", "health", "guide"):      # v3.50.0 顯示設定只放在總覽、系統狀態、操作指南；設定全站生效
        strip()
        return
    c1, c2 = st.columns([12, 1.6], vertical_alignment="center")
    with c1:
        strip()
    with c2:
        prefs_popover()


# ------------------------------------------------------------------ ⚡ 即時快訊頁
def flash_chart(d: dict, a: dict, minutes: int = 90):
    """最近 90 分鐘的 1 分 K 走勢；時間窗以色塊標出（紅漲綠跌）。"""
    import plotly.graph_objects as go
    s = d["s"]
    s = s[s.index >= s.index[-1] - pd.Timedelta(minutes=minutes)]
    up = a["move"] >= 0
    col = ui.UP if up else ui.DOWN
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", line=dict(color=col, width=2.2), fill="tozeroy",
                             fillcolor="rgba(211,38,47,.08)" if up else "rgba(18,128,74,.08)", hovertemplate="%{x|%H:%M}　%{y:,.2f}<extra></extra>"))
    fig.add_vrect(x0=a["t0"], x1=a["t1"], fillcolor=col, opacity=0.10, line_width=0)
    fig.add_hline(y=a["base"], line=dict(color="#8791a5", width=1, dash="dot"))
    lo, hi = float(s.min()), float(s.max())
    pad = (hi - lo) * 0.15 or abs(hi) * 0.002
    BG = "#0f141e" if DARK else "#ffffff"
    fig.update_layout(height=230, margin=dict(l=8, r=40, t=8, b=24), paper_bgcolor=BG, plot_bgcolor=BG, showlegend=False,
                      yaxis=dict(range=[lo - pad, hi + pad], side="right", gridcolor="rgba(148,163,184,.18)"),
                      xaxis=dict(showgrid=False, tickformat="%H:%M"))
    return fig


def flash_tiles_html(fs: dict) -> str:
    sc, data = fs["scan"], fs["data"]
    out, na = [], []
    for k, _, zh, kd, dg in FL.INSTR:
        v = sc.get(k)
        d = data.get(k)
        if not v or not d:
            na.append(zh)
            continue
        th = v["thr"]
        frac = min(abs(v["move"]) / th[2], 1.0) * 100
        lvc = FL.LEVEL_COL[v["level"]]
        last = v["last"]
        px = f"{last:,.{dg}f}" + ("%" if kd == "yield" else "")
        tail = d["s"][d["s"].index >= d["s"].index[-1] - pd.Timedelta(minutes=120)].tolist()
        out.append(f"<div class='kq-ftile lv{v['level']}{' stale' if v['stale'] else ''}' style='--lc:{lvc}'>"
                   f"<div class='n'>{ui.esc(zh)}<span>{'無新成交' if v['stale'] else v['level_zh']}</span></div>"
                   f"<div class='v'>{px}</div>"
                   + (f"<div class='dq'>今日 {ui.chg(v['day'], px=last, digits=dg)}</div>" if kd != "yield" and ui.ok(v.get("day")) else
                      f"<div class='dq'>今日 {FL.fmt_day(v)}</div>")
                   + f"<div class='m'><b class='{'u' if v['move'] > 0 else 'd' if v['move'] < 0 else ''}'>{FL.fmt_move(v)}</b>"
                   f"<small>最近 {int(v['window'])} 分 {FL.move_pts(v, dg)}</small></div>"
                   f"<div class='meter'><i style='width:{frac:.0f}%'></i><em style='left:{th[0] / th[2] * 100:.0f}%'></em><em style='left:{th[1] / th[2] * 100:.0f}%'></em></div>"
                   f"{ui.spark(tail, w=200, h=30, fluid=True)}</div>")
    gone = f"<div class='kq-note keep'>{'、'.join(na) + '現在沒有資料' if out else '現在都沒有資料'}。</div>" if na else ""      # v3.57.0 沒資料的寫一行，不放空卡片
    return ("<div class='kq-ftiles'>" + "".join(out) + "</div>" if out else "") + gone


def flash_detail_html(fs: dict) -> str:
    al, cs, stc = fs["alerts"], fs.get("causes") or [], fs.get("stance") or {}
    a = FL.main_alert(al)
    lv = a["level"]
    others = "".join(f"<span class='kq-chip'>{ui.esc(x['zh'])} {FL.fmt_move(x)}（{FL.LEVEL_ZH[x['level']]}）</span>" for x in al if x is not a)
    cause_html = ""
    for k, c in enumerate(cs):
        nw = "".join(f"<li><a href='{ui.esc(x['link'])}' target='_blank' rel='noopener'>{ui.esc(x['title'])}</a>"
                     f"<span class='kq-sub'>　{ui.esc(x.get('source') or '')} {x['time']:%H:%M}</span></li>" if x.get("time") is not None else ""
                     for x in c.get("news") or [])
        cause_html += (f"<div class='kq-cause'><div class='h'><b>{k + 1}</b><span class='c conf{c['conf']}'>{c['conf']}</span>{ui.esc(c['zh'])}</div>"
                       f"<div class='kq-muted'>{ui.esc(c['why'])}</div>" + (f"<ul>{nw}</ul>" if nw else "") + "</div>")
    if not cause_html:
        cause_html = "<div class='kq-muted'>跨資產沒有明顯指紋、附近也沒有排定的數據：看下方同時段新聞，或等 10～30 分鐘新聞跟上。</div>"
    nxt = "".join(f"<li>{ui.esc(x)}</li>" for x in stc.get("next") or [])
    return (f"<div class='kq-falert lv{lv}'><div class='top'><span class='badge'>{ART.icon('bolt', 18, 'currentColor', 2.4)}{FL.LEVEL_ZH[lv]}快訊</span>"
            f"<span class='t'>{now_tw():%m/%d %H:%M}</span></div><div class='big'><span class='nm'>{ui.esc(a['zh'])}</span>"
            f"<b class='{'u' if a['move'] > 0 else 'd'}'>{FL.fmt_move(a)}</b><span class='w'>最近 {int(a['window'])} 分鐘｜今日 {FL.fmt_day(a)}｜"
            f"收復 {a.get('rec', 0):.0%}</span></div>" + (f"<div class='oth'>同時：{others}</div>" if others else "") + "</div>"
            f"<div class='kq-fgrid'><div class='kq-box'><h5>{ART.icon('radar', 18)}可能原因 <small>只是推測：跨資產指紋＋行事曆＋同時段新聞</small></h5>{cause_html}</div>"
            f"<div class='kq-box kq-fact-box'><h5>{ART.icon('compass', 18)}接下來怎麼做 <small>{ui.evidence('ref')} 規則參考，未回測</small></h5>"
            f"<div class='kq-fstance'>{ART.stamp(stc.get('zh', ''), stc.get('color', '#2552aa'), '快訊建議', 112)}<div><b>{ui.esc(stc.get('why', ''))}</b>"
            f"<p>{ui.esc(stc.get('short', ''))}</p><p>{ui.esc(stc.get('long', ''))}</p></div></div>"
            f"<div class='kq-fnext'><b>接下來觀盤重點</b><ol>{nxt}</ol></div></div></div>")


def page_flash():
    header()
    p = prefs()
    c1, c2, c3 = st.columns([1.2, 1.4, 2])
    w = c1.segmented_control("時間窗", PREF_OPTS["fwin"], default=int(p["fwin"]), format_func=lambda x: f"{x} 分", key="fl_w") or int(p["fwin"])
    s = c2.segmented_control("敏感度", PREF_OPTS["fsens"], default=p["fsens"], key="fl_s") or p["fsens"]
    c3.markdown(f"<div class='kq-muted' style='margin-top:26px'>指數門檻（{w} 分鐘）：注意 {FL.thresholds('index', w, FL.SENS[s])[0] * 100:.1f}%｜"
                f"警示 {FL.thresholds('index', w, FL.SENS[s])[1] * 100:.1f}%｜重大 {FL.thresholds('index', w, FL.SENS[s])[2] * 100:.1f}%</div>", unsafe_allow_html=True)
    if w != p["fwin"] or s != p["fsens"]:
        save_prefs({**p, "fwin": w, "fsens": s})

    @st.fragment(run_every=30 if flash_live_now() else None)
    def body():
        stale_guard()
        fs = flash_state()
        if fs["alerts"]:
            st.markdown(flash_detail_html(fs), unsafe_allow_html=True)
            a = FL.main_alert(fs["alerts"])
            if a["key"] in fs["data"]:
                st.plotly_chart(flash_chart(fs["data"][a["key"]], a), width="stretch", theme=None, key="fl_chart",
                                config={"displaylogo": False, "displayModeBar": False})
        else:
            nx = fs.get("next")
            idle = {} if fs["live"] else FL.idle_state(fs["now"], fs.get("data"), NS.source_ok("yahoo"))
            calm = "目前沒有指標超過門檻：照原本的名單與計畫執行。" if fs["live"] else f"{ui.esc(idle['zh'])}：{ui.esc(idle['why'])}。"
            st.markdown(f"<div class='kq-fcalm'>{ART.weather_icon('sunny' if fs['live'] else 'cloudy', 56)}<div><b>{calm}</b>"
                        f"<div class='kq-muted'>每 30 秒檢查一次；超過門檻時，這裡和每一頁上方的快訊列都會變色，並列出可能原因與建議。"
                        + (f"下一個重大事件：<b>{ui.esc(EVT.when_text(nx['t'], fs['now']))} {ui.esc(nx['name'])}</b>（{ui.esc(nx['why'])}）。" if nx else "")
                        + "</div></div></div>", unsafe_allow_html=True)
        st.markdown(ui.section("監看中的 12 個指標", f"最近 {int(fs['prefs']['fwin'])} 分鐘漲跌、今日漲跌、門檻刻度（注意｜警示｜重大）、近 2 小時走勢"),
                    unsafe_allow_html=True)
        st.markdown(flash_tiles_html(fs), unsafe_allow_html=True)
        log = flash_log().recent(fs["now"])
        if log:
            items = "".join(
                f"<div class='kq-flog' style='--lc:{FL.LEVEL_COL[r['level']]}'><span class='t'>{pd.Timestamp(r['time']).tz_convert('Asia/Taipei'):%m/%d %H:%M}</span>"
                f"<span class='lv'>{FL.LEVEL_ZH[r['level']]}</span><b>{ui.esc(r['zh'])} {FL.fmt_move(r)}<small>／{int(r['window'])} 分</small></b>"
                f"<span class='st'>{ui.esc(r.get('stance', ''))}</span><span class='h'>{ui.esc(r.get('headline', ''))}</span></div>" for r in log[:30])
            st.markdown(ui.section("今天的快訊紀錄", "同一指標同方向：等級升高或間隔 30 分鐘以上才再記一筆"), unsafe_allow_html=True)
            st.markdown(f"<div class='kq-flogs'>{items}</div>", unsafe_allow_html=True)
    body()
    now = now_tw()
    st.markdown(ui.section("今天的路線圖與接下來的大事", "台北時間；聯準會、CPI、非農等官方公布時間（來源見最下方）"), unsafe_allow_html=True)
    st.markdown(f"<div class='kp{' night' if paper_night() else ''} kp-lite'>" + PP.route_block({"date": str(now.date())}, now)
                + "<section class='kp-grid2'>" + PP.cal_block(now, 10, "未來 10 天行事曆") + PP.cal_block(now + pd.Timedelta(days=10), 21, "再之後 3 週")
                + "</section></div>", unsafe_allow_html=True)
    with st.expander("門檻怎麼定、可能原因怎麼推測、限制（點開）"):
        rows = [[ui.esc(zh), {"index": "指數／期貨", "stock": "個股", "vix": "VIX", "yield": "殖利率", "fx": "美元", "gold": "黃金", "oil": "原油"}[kd]]
                + [(f"{x:.0f}bp" if kd == "yield" else f"{x * 100:.1f}%") for x in FL.thresholds(kd, int(p["fwin"]), FL.SENS[p["fsens"]])]
                for _, _, zh, kd, _ in FL.INSTR]
        st.markdown(ui.table(["指標", "性質", "注意", "警示", "重大"], rows, left=(0, 1)), unsafe_allow_html=True)
        st.markdown(ui.bullets([
            "門檻：指數 10 分鐘 1%＝警示、2%＝重大（你提的 1～2%）；時間窗越長門檻越高（約 √時間）；敏感度 ×0.7／×1／×1.5。",
            "可能原因＝三種線索加分：①跨資產指紋（例如股跌＋殖利率升＋美元強＝偏鷹；股跌＋VIX 升＋黃金漲＝避險；半導體跌得比大盤多很多＝產業消息）；"
            "②行事曆（CPI、非農、聯準會在前後 90 分鐘內）；③同時段新聞標題的關鍵字（川普／關稅、聯準會、地緣政治、半導體、能源）。",
            "<b>只是推測</b>：價格常比新聞早幾分鐘反應；新聞和價格同時段不代表因果。重大決定前請看原始新聞。",
            "判斷規則（什麼時候算急跌、急漲、收復）是參考、未回測：1 分 K 只有近幾週資料，無法做長期檢驗；"
            "引用的「開低不殺、開高不追」來自盤前日報已回測的統計。",
            "資料：Yahoo Finance 1 分 K（期貨近 23 小時、個股含盤前盤後）；Yahoo 若沒有夜盤成交，個股會顯示休市，期貨仍有。"]), unsafe_allow_html=True)
        st.markdown("<div class='kq-muted'>行事曆來源：" + "、".join(f"<a href='{u}' target='_blank' rel='noopener'>{ui.esc(n)}</a>" for n, u in EVT.SOURCES)
                    + "</div>", unsafe_allow_html=True)


# ------------------------------------------------------------------ 📰 開盤報
def daily_report(auto: bool = True) -> dict:
    """今天（或週一版）的開盤報：GitHub 排程那份 → 本次瀏覽產生的那份 → 都沒有且已過美股收盤 → 自動產生一次。"""
    from kosto import morning as M
    rep = morning_now()
    now = now_tw()
    day = str(M.report_date(now).date())
    if rep.get("date") == day or not auto:
        return rep
    hm = now.hour * 60 + now.minute
    after_us_close = hm >= 5 * 60 + 5 or now.weekday() >= 5               # 美股收盤（台北清晨 04:00～05:00）之後
    key = f"kq_daily_auto_{day}"
    if after_us_close and not st.session_state.get(key):
        st.session_state[key] = True
        with st.spinner("開盤報還沒出刊：正在用最新的美股收盤、期貨、ADR 與新聞即時產生（約 20～40 秒）…"):
            try:
                st.session_state["kq_morning_live"] = M.build((RES or {}).get("morning_model") or {}, M.fetch_live(now), RES or {}, now)
            except Exception:  # noqa: BLE001
                pass
        rep = morning_now()
    return rep


def page_daily():
    """v3.57.0 開盤報改成簡報：先給六個重點，再一張一張播（可朗讀），每天一支短影片；原本那份報紙整份收在下面。"""
    from kosto import morning as M
    from kosto import show as SHW
    from kosto import slides as SLD
    header()
    now = now_tw()
    rep = daily_report()
    day = M.report_date(now)
    off = paused()                                                       # v3.50.0 名單、價位、動作要不要撤下，在 morning_now 就處理好了（下載的版本也一樣）
    regen = lambda: st.button("用最新資料重新產生", key="kq_daily_regen", help="抓最新的美股、期貨、ADR 與新聞（約 20～40 秒；只在這次瀏覽使用）")      # noqa: E731
    if not rep:
        st.info("今天的開盤報還沒出刊。交易日台北 05:43 左右會自動產生。")
        if regen():
            _daily_regen(now)
        return
    if not rep.get("picks") and not off:                                 # 沒有研究結果檔時（本機、示範）用 App 目前的中線名單
        rep = {**rep, "picks": [{"ticker": p_["ticker"], "name": p_.get("name", ""), "kept": bool(p_.get("kept"))} for p_ in ((safe_value(latest, "mid") or {}).get("picks") or [])[:8]]}
    if rep.get("date") != str(day.date()):
        st.info(f"{day:%m/%d} 的開盤報還沒出刊，以下是最近一份（{rep.get('date')}）。")
    sl = SLD.build(rep, {t: SECTORS[j] for t, j in TIDX.items()})
    st.markdown(KY.agenda(SLD.bullets(sl)), unsafe_allow_html=True)
    import streamlit.components.v1 as components
    with st.container(key="kq_show"):                                    # 高度由 kosto/keys.py 的樣式依寬度調整：iframe 自己不會跟著裝置變
        components.html(SHW.player(sl), height=600 if IS_MOBILE else 452)
    v = clip_box().get(str(rep.get("date"))) or {}
    if v.get("asset") and not v.get("b64") and st.session_state.get("kq_clip_want") == rep.get("date"):      # 影片另外放：按了才抓
        try:
            import base64
            v["b64"] = base64.b64encode(fetch_asset(REPO, RESEARCH_TAG, v["asset"], TOKEN)).decode("ascii")
        except Exception as e:  # noqa: BLE001
            st.caption(f"短影片現在抓不到（{type(e).__name__}），文字與簡報不受影響。")
    raw = b""
    with st.container(horizontal=True, key="kq_dl"):
        if v.get("b64"):
            import base64
            raw = base64.b64decode(v["b64"])
            st.download_button(f"下載短影片（{v['sec']:.0f} 秒）", raw, file_name=f"KOSTO開盤報_{rep.get('date', '')}.mp4", mime="video/mp4", key="kq_daily_mp4", help="直式、有字幕、沒有聲音；只講市場，不含個股名單，可以轉傳")
        elif v.get("asset") and st.button(f"載入短影片（{v.get('sec', 0):.0f} 秒）", key="kq_clip_go"):
            st.session_state["kq_clip_want"] = rep.get("date")
            st.rerun()
        st.download_button("下載文字版", PP.document(rep, night=False).encode("utf-8"), file_name=f"KOSTO開盤報_{rep.get('date', '')}.html", mime="text/html", key="kq_daily_dl", help="一份 HTML，可以轉傳或列印")
        again = regen()
    if again:
        _daily_regen(now)
    if raw:
        with st.expander("看今天的短影片"):
            st.columns([1, 1.4, 1])[1].video(raw, format="video/mp4")
    with st.expander("讀完整的一份（報紙版）"):
        st.markdown(PP.paper_html(rep, night=paper_night(), now=now), unsafe_allow_html=True)
    _, hist = morning_files()
    with st.expander("原始數據（美股收盤、夜盤、權值股、新聞、族群與個股預估）"):
        st.markdown(morning_html(rep, hist), unsafe_allow_html=True)


def _daily_regen(now):
    from kosto import morning as M
    with st.spinner("抓取美股、期貨、ADR 與新聞…"):
        st.session_state["kq_morning_live"] = M.build((RES or {}).get("morning_model") or {}, M.fetch_live(now), RES or {}, now)
    st.rerun()


def daily_teaser() -> str:
    """首頁一行：今天的開盤報標題（v3.56.0 收成一行；還沒出刊就不占位置，上面的分頁進得去）。"""
    try:
        rep = morning_now()                                               # v3.50.0 過期或待證時，名單與動作已經撤下
        hl = [str(x) for x in ((rep or {}).get("headline") or [])][:1]
        return f"<p class='kd-nx'><b>開盤報</b><span style='white-space:normal'>{ui.esc(hl[0])}　<a href='./daily' target='_self'>讀全文</a></span></p>" if hl else ""
    except Exception:  # noqa: BLE001
        return ""


# ================================================================== v3.34 模型全面體檢、我有 X 元怎麼買、資安股地圖（docs/v3.34_protocol.md、v3.34_notes.md）
from kosto import allocator as AL  # noqa: E402
from kosto import checkup as CK  # noqa: E402
from kosto import cyber as CY  # noqa: E402

CK_NAMES = {"short": "短線模型", "mid": "中線模型", "long": "長線模型"}


@st.cache_data(show_spinner="體檢：整理模型、0050、台積電的淨值（約 5～15 秒）…", max_entries=4)
def checkup_data(bid) -> dict:
    navs = tw_navs(bid)
    if not navs or "mid" not in navs:
        return {}
    model = {h: v[0].dropna() for h, v in navs.items()}
    bench = navs["mid"][1].dropna()
    tk, j = CK.anchor(B)
    tsmc = CK.stock_nav(B, j)
    ex_r, w_a = CK.cap_index(B, 50, exclude=j)
    ex = CK.nav_from_returns(ex_r)
    start = CK.active_start(model["mid"]) or model["mid"].index[0]
    cut = lambda s: (s[s.index >= start] / s[s.index >= start].iloc[0]) if len(s[s.index >= start]) else s   # noqa: E731
    end = min(model["mid"].index[-1], bench.index[-1])
    cands = CK.candidates({h: cut(v) for h, v in model.items()}, cut(bench), cut(tsmc))
    ev = CK.evaluate(cands, cut(bench))
    pick = CK.choose(ev)
    pick["weights"] = CK.weights_of(pick["key"], model["mid"], bench)
    series = {**{CK_NAMES[h]: cut(model[h]) for h in ("short", "mid", "long") if h in model},
              "0050": cut(bench), f"{NAMES[j]}（{tk}）一檔": cut(tsmc), "0050 去掉台積電（前 50 大市值加權近似）": cut(ex)}
    if "K2" in cands:
        series["穩健型配置"] = cands["K2"]
    if pick["key"] in cands and pick["key"] not in ("K1", "K2"):
        series[f"規則選出的組合（{pick['key']}）"] = cands[pick["key"]]
    wins = {k: CK.window_stats(v[v.index <= end]) for k, v in series.items()}
    d = pd.DatetimeIndex(B.days)
    attr = {k: CK.attribution(B, j, since=d[-1] - pd.Timedelta(days=n)) for k, n in (("1y", 365), ("3y", 365 * 3))}
    roll = CK.rolling_excess(model["mid"], bench).dropna()
    return {"series": series, "wins": wins, "cands": cands, "ev": ev, "pick": pick, "attr": attr, "roll": roll, "anchor": (tk, NAMES[j]),
            "w_now": float(w_a.dropna().iloc[-1]) if w_a.notna().any() else np.nan, "start": str(start.date()), "end": str(end.date())}


def checkup_pick() -> dict:
    try:
        return (checkup_data(BID) or {}).get("pick") or CK.choose(None)
    except Exception:  # noqa: BLE001
        return CK.choose(None)


def checkup_section():
    """模型全面體檢：模型、0050、台積電一檔、0050 去台積電；0050 報酬有多少來自台積電；8 種組合用預先寫好的規則選出一種。"""
    from kosto.charts import nav_figure
    st.markdown(ui.section("模型全面體檢（v3.34）", "最近 0050 比較好、模型是不是不行？是不是都買台積電就好？同一份資料一起比；"
                           "組合調整用預先寫好的規則選（docs/v3.34_protocol.md）"), unsafe_allow_html=True)
    cd = checkup_data(BID)
    if not cd:
        st.info("還沒有回測淨值（每日研究完成後就會出現）。")
        return
    w, series = cd["wins"], cd["series"]
    tk, tn = cd["anchor"]
    a1 = cd["attr"]["1y"]
    mid_w, b_w = w.get("中線模型", {}), w.get("0050", {})
    ts_name = f"{tn}（{tk}）一檔"
    ts_w = w.get(ts_name, {})
    ex_w = w.get("0050 去掉台積電（前 50 大市值加權近似）", {})
    g = lambda d, k, f="ret": (d.get(k) or {}).get(f, np.nan)        # noqa: E731
    pick = cd["pick"]
    st.markdown("<div class='kq-hgrid' style='margin-bottom:12px'>"
                + ui.kpi("近 1 年：中線模型", ui.pct(g(mid_w, "1y"), 1), f"最大回撤 {ui.pct(g(mid_w, '1y', 'mdd'), 1)}", "#2552aa")
                + ui.kpi("近 1 年：0050", ui.pct(g(b_w, "1y"), 1), f"最大回撤 {ui.pct(g(b_w, '1y', 'mdd'), 1)}", "#d4a72c")
                + ui.kpi(f"近 1 年：{tn}一檔", ui.pct(g(ts_w, "1y"), 1), f"最大回撤 {ui.pct(g(ts_w, '1y', 'mdd'), 1)}", "var(--bad)")
                + ui.kpi("規則選出的組合", f"{pick['key']}", ui.esc(pick["zh"]), "var(--ok)" if pick.get("passed") else "var(--muted)")
                + "</div>", unsafe_allow_html=True)
    try:                                                                  # v3.49.1 同儕審查 R-02：規則選出的組合需要的可承受回撤
        from kosto import r349 as _R2
        _p, _ctx = _R2.params(B), account_ctx()
        _mdd = {"mid": _p["model_mdd"], "short": _p["model_mdd"], "long": _p["model_mdd"], "0050": _p["etf_mdd"], "TSMC": _p["etf_mdd"]}
        _mdd.update({k: v for k, v in (_ctx.get("mdd") or {}).items() if k in ("long", "short", "TSMC") and v is not None})   # 中線、0050 用設定檔值
        need = _R2.required_L(pick.get("weights") or {}, _mdd, _p["reserve"], _p["stress_mult"])
        if ui.ok(need):
            (st.warning if need > 0.40 + 1e-9 else st.caption)(
                f"規則選出的 {pick['key']} 的同步壓力跌幅約 {100 * (need - _p['reserve']):.1f}%：要容納它，可承受回撤 L 至少 {100 * need:.1f}%。"
                "L 較低時，請到「研究室 → 3.49 R2′ → 帳戶壓力預算」或「我有 X 元怎麼買」選 L，依同一套規則下修（差額放現金）。")
    except Exception:  # noqa: BLE001
        pass
    # 結論
    lines = []
    if ui.ok(a1.get("total")) and ui.ok(a1.get("anchor_share")):
        sh = a1["anchor_share"]
        head = "大半來自" if sh >= 0.5 else "有不少來自" if sh >= 0.3 else "主要不是來自"
        lines.append(f"<b>0050 的報酬{head}{ui.esc(tn)}</b>：近一年 0050（前 50 大市值加權近似）{ui.pct(a1['total'], 1)}，其中約 "
                     f"<b>{sh:.0%}</b> 是{ui.esc(tn)}貢獻（目前權重約 {a1['w_now']:.0%}）；其他 49 檔合計貢獻 {ui.pct(a1['rest'], 1)}。")
    if ui.ok(g(mid_w, "1y")) and ui.ok(g(ex_w, "1y")):
        gap_b, gap_ex = g(mid_w, "1y") - g(b_w, "1y"), g(mid_w, "1y") - g(ex_w, "1y")
        lines.append(f"<b>模型落後的原因</b>：中線模型近一年比 0050 {'多' if gap_b >= 0 else '少'} {abs(gap_b) * 100:.1f} 個百分點；"
                     f"但和「0050 去掉{ui.esc(tn)}」比，{'多' if gap_ex >= 0 else '少'} {abs(gap_ex) * 100:.1f} 個百分點"
                     + ("——選股本身仍有優勢，落後主要是沒有像 0050 一樣重壓單一權值股。" if gap_ex >= 0 and gap_b < 0 else
                        "——連扣掉權值股的部分也落後，代表最近的選股因子本身表現不佳，需要更長的觀察。" if gap_ex < 0 else "。"))
    if ui.ok(g(ts_w, "3y")) and ui.ok(g(b_w, "3y")):
        tn_ = ui.esc(tn)
        lines.append(f"<b>只買{tn_}？</b>近 3 年{tn_}一檔 {ui.pct(g(ts_w, '3y'), 0)}（期間最大回撤 {ui.pct(g(ts_w, '3y', 'mdd'), 0)}），"
                     f"0050 {ui.pct(g(b_w, '3y'), 0)}（{ui.pct(g(b_w, '3y', 'mdd'), 0)}）。0050 裡已經有約 {cd['w_now']:.0%} 是{tn_}，"
                     f"全押一檔多賺或少賺的只是「另外 {1 - cd['w_now']:.0%}」的差額，代價是單一公司風險（地緣政治、景氣循環、客戶集中）全部自己扛"
                     + ("；2026 年 2 月到 12 月初就是台積電落後 0050 的例子（外部統計：台積電 +29.5%、0050 +34.2%）。" if tk == "2330" else "。"))
    lines.append(f"<b>調整</b>：{ui.esc(pick['why'])} 選股因子不變（要改因子必須經過每日研究的走勢前進檢驗）；"
                 "改的是「組合怎麼配」——規則選出的比例可以在資金配置頁試算；實際能放多少看「停用與試行」的上限。每次每日研究更新都會重算、規則不變。")
    st.markdown("<div class='kq-panel'><h4>體檢結論（依最新資料自動產生）</h4>" + ui.bullets(lines) + "</div>", unsafe_allow_html=True)
    # 各期間報酬
    order = ["中線模型", "短線模型", "長線模型", "穩健型配置"] + [k for k in series if k.startswith("規則選出的組合")] + ["0050", ts_name, "0050 去掉台積電（前 50 大市值加權近似）"]
    rows = []
    for k in order:
        if k not in w:
            continue
        cells = []
        for wk, _, _ in CK.WINDOWS:
            x = w[k].get(wk)
            cells.append(f"{ui.pct(x['ret'], 1, color=True)}<span class='sub'><br>回撤 {ui.pct(x['mdd'], 0)}</span>" if x else "–")
        rows.append([f"<b>{ui.esc(k)}</b>"] + cells)
    st.markdown("<div class='kq-muted' style='margin:6px 0 4px'><b style='color:var(--strong)'>各期間報酬與期間內最大回撤</b>　"
                f"資料 {cd['start']}～{cd['end']}（模型從走勢前進回測開始動的那天起）</div>", unsafe_allow_html=True)
    st.markdown(ui.table(["", *[zh for _, zh, _ in CK.WINDOWS]], rows, left=(0,)), unsafe_allow_html=True)
    c1, c2 = st.columns([1.5, 1])
    with c1:
        show = {k: series[k] for k in ["中線模型", "0050", ts_name] + [x for x in series if x.startswith("規則選出的組合")] if k in series}
        cut = pd.Timestamp(cd["end"]) - pd.Timedelta(days=365 * 3)
        show = {k: v[v.index >= cut] for k, v in show.items()}
        st.plotly_chart(nav_figure(show, height=280, log=False, dark=DARK), width="stretch", theme=None, key="ck_nav",
                        config={"displaylogo": False, "displayModeBar": False})
    with c2:
        import plotly.graph_objects as go
        r = cd["roll"]
        r = r[r.index >= pd.Timestamp(cd["end"]) - pd.Timedelta(days=365 * 3)]
        fig = go.Figure(go.Bar(x=r.index, y=r.values * 100, marker_color=np.where(r.values >= 0, ui.UP, ui.DOWN), marker_line_width=0,
                               hovertemplate="%{x|%Y-%m-%d}　%{y:+.1f}%<extra></extra>"))
        BG = "#0f141e" if DARK else "#ffffff"
        fig.update_layout(height=280, margin=dict(l=8, r=30, t=34, b=24), paper_bgcolor=BG, plot_bgcolor=BG, bargap=0,
                          title=dict(text="中線模型 − 0050（滾動半年，%）", font=dict(size=12), x=0, xanchor="left"),
                          yaxis=dict(side="right", gridcolor="rgba(148,163,184,.18)", ticksuffix="%"), xaxis=dict(showgrid=False))
        st.plotly_chart(fig, width="stretch", theme=None, key="ck_roll", config={"displaylogo": False, "displayModeBar": False})
    ev = cd["ev"]
    if len(ev):
        rows = []
        for _, x in ev.iterrows():
            mark = "✓" if x["pass"] and not x["ref_only"] else ("—" if x["ref_only"] else "✗")
            star = " ★" if x["key"] == pick["key"] else ""
            rows.append([f"<b>{x['key']}{star}</b> {ui.esc(x['zh'])}" + (" <span class='sub'>（只當參考）</span>" if x["ref_only"] else ""),
                         ui.pct(x["cagr"], 1, color=True), ui.pct(x["mdd"], 1), ui.num(x["sharpe"]), ui.num(x["calmar"]),
                         ui.pct(x["r1y"], 1, color=True), ui.pct(x["mdd1y"], 1), mark])
        st.markdown("<div class='kq-muted' style='margin:10px 0 4px'><b style='color:var(--strong)'>組合調整候選（同一起點、每月再平衡）</b>　"
                    f"0050 同期年化 {ui.pct(ev['bench_cagr'].iloc[0], 1)}、最大回撤 {ui.pct(ev['bench_mdd'].iloc[0], 1)}、近一年 {ui.pct(ev['b1y'].iloc[0], 1)}；"
                    "過關＝年化不輸 0050、回撤不深超過 2 個百分點、近一年不落後超過 3 個百分點；過關者取 Calmar 最高</div>", unsafe_allow_html=True)
        st.markdown(ui.table(["組合", "年化", "最大回撤", "Sharpe", "Calmar", "近一年", "近一年回撤", "過關"], rows, left=(0,)), unsafe_allow_html=True)
    st.caption("回測含交易成本、每月再平衡；台積電一檔與 0050 去台積電用研究資料包的含息日報酬計算。過去表現不代表未來。")


def _picks_for_mix(wts: dict) -> list[dict]:
    """規則選出的組合：個股部分：各期間名單依名次權重 × 子帳戶比例合併。"""
    agg = {}
    tot = sum(v for k, v in wts.items() if k in HZ) or 0.0
    for h in HZ:
        if wts.get(h, 0) <= 0:
            continue
        picks = [p for p in latest(h).get("picks", []) if p["ticker"] in TIDX]
        ws = planlib.stock_weights(len(picks), h, CFG0["horizons"][h].get("weighting"))
        for k, (p, wt) in enumerate(zip(picks, ws)):
            a = agg.setdefault(p["ticker"], {"w": 0.0, "src": [], "rank": 99})
            a["w"] += wts[h] / tot * wt
            a["src"].append(f"{HZ[h]}第 {k + 1} 名")
            a["rank"] = min(a["rank"], k + 1)
    out = []
    for t, a in sorted(agg.items(), key=lambda kv: (-kv[1]["w"], kv[1]["rank"])):
        j = TIDX[t]
        out.append({"code": t, "name": NAMES[j], "price": last_close(j)[0], "w": a["w"], "why": "模型名單：" + "、".join(a["src"])})
    return out


def etf_price(code: str) -> float:
    try:
        cx = etf_ctx()
        if cx is not None and code in cx["close"]:
            return float(cx["close"][code])
    except Exception:  # noqa: BLE001
        pass
    return np.nan


def money_section():
    """我有 X 元，怎麼放？v3.51.0：先講模型現在可以新增多少；要看比例與股數，自己選一種假設來試算（RC17 7.2：上限 0% 時不寫 0050 該放 100%）。"""
    st.markdown(ui.section("我有多少錢，可以怎麼放", "先看模型現在可以動多少；想看比例與股數，自己選一種假設來試算"), unsafe_allow_html=True)
    cap0 = model_cap()
    pick = checkup_pick()
    c1, c2, c3, c4 = st.columns([1, 2.5, .9, .9])
    amt = c1.number_input("投資金額（元）", min_value=10_000, max_value=100_000_000, value=100_000, step=10_000, key="mn_amt")
    LIMIT, RULE = "照現在的上限", "規則選出的組合（試算）"
    modes = {LIMIT: {"mid": 1.0} if cap0 > 0 else {}, RULE: None, "只放 0050（試算）": {"0050": 1.0}, "0050 七成＋模型三成（試算）": {"0050": 0.7, "mid": 0.3},
             "全部模型個股（試算）": {"mid": 1.0}}
    mode = c2.segmented_control("方式", list(modes), default=LIMIT, key="mn_mode") or LIMIT
    if mode == LIMIT and cap0 <= 0:
        st.markdown(f"<div class='kq-panel kq-rule'>{cap_text()}。<br><span class='kq-muted'>這筆錢怎麼放，模型現在沒有意見。想知道某種比例要買幾股、手續費多少，從上面選一種試算；試算不是建議。</span></div>"
                    + DK.tiles([DK.tile(f"這 {amt:,.0f} 元裡，此刻因為模型可以動用", DK.gates(cap_state().get("mid")), "六道關卡", "./validate")]), unsafe_allow_html=True)
        return
    disc = c3.number_input("手續費折扣", min_value=0.1, max_value=1.0, value=0.6, step=0.05, key="mn_disc", help="例：6 折填 0.6")
    minfee = c4.selectbox("最低手續費", [1, 20], index=0, key="mn_minfee", help="多數券商零股最低 1 元；整股多為 20 元，依你的券商")
    wts = dict(modes[mode] or pick.get("weights") or CK.weights_of(CK.FALLBACK))
    adj_cash = 1 - cap0 if mode == LIMIT else 0.0                         # 照上限：只算模型那一份，其餘不在模型範圍
    try:                                                                  # v3.49.1 同儕審查 R-02：配置與帳戶壓力預算用同一套規則
        from kosto import r349 as _R2
        _ctx = account_ctx()
        _p = _R2.params(B)
        _mdd = {"mid": _p["model_mdd"], "short": _p["model_mdd"], "long": _p["model_mdd"], "0050": _p["etf_mdd"], "TSMC": _p["etf_mdd"]}
        _mdd.update({k: v for k, v in (_ctx.get("mdd") or {}).items() if k in ("long", "short", "TSMC") and v is not None})   # 中線、0050 用設定檔值
        need = _R2.required_L(wts, _mdd, _p["reserve"], _p["stress_mult"])
        lopt = st.segmented_control("依可承受回撤 L 調整（不調整＝照配置）", ["不調整"] + [f"{100 * x:.0f}%" for x in _p["l_choices"]],
                                    default="不調整", key="mn_L") or "不調整"
        msg = f"這個配置的同步壓力跌幅約 {100 * (need - _p['reserve']):.1f}%（各資產 1.25 × 歷史最大回撤加權），需要可承受回撤 L ≥ {100 * need:.1f}%。"
        if lopt != "不調整":
            fit = _R2.fit_mix_to_L(wts, float(lopt.rstrip("%")) / 100, _mdd, 0.0, _p["reserve"], _p["stress_mult"])
            if fit["conflict"]:
                adj_cash = max(adj_cash, fit["mix"].get("cash", 0.0))
                wts = {k: v for k, v in fit["mix"].items() if k != "cash" and v > 0}
                tot = sum(wts.values()) or 1.0
                wts = {k: v / tot for k, v in wts.items()}
                msg += f" 你選 L＝{lopt}：依帳戶壓力預算下修，{100 * adj_cash:.1f}% 留現金，其餘照比例。"
            else:
                msg += f" 你選 L＝{lopt}：不衝突。"
        (st.warning if need > 0.40 + 1e-9 and lopt == "不調整" else st.caption)(msg)
    except Exception:  # noqa: BLE001
        adj_cash = 1 - cap0 if mode == LIMIT else 0.0
    amt = float(amt) * (1 - adj_cash)
    tk, j = CK.anchor(B)
    mix = {"0050": wts.get("0050", 0.0), "TSMC": wts.get("TSMC", 0.0), "stocks": sum(v for k, v in wts.items() if k in HZ)}
    stocks = _picks_for_mix(wts) if mix["stocks"] > 0 else []
    if mix["TSMC"] > 0:
        stocks = [s for s in stocks if s["code"] != tk]
    core = {"code": "0050", "name": "元大台灣50", "price": etf_price("0050"), "why": "核心：大盤型 ETF，台積電約占六成；也可用同指數、費用較低的 006208"}
    anc = {"code": tk, "name": NAMES[j], "price": last_close(j)[0], "why": "規則選出的組合裡的權值股部位"}
    pl = AL.plan(float(amt), mix, core, anc, stocks, discount=float(disc), min_fee=float(minfee))
    label = pick["zh"] if mode == RULE else f"因模型新增 {cap0:.0%}（其餘不在模型範圍）" if mode == LIMIT else mode
    st.markdown(f"<div class='kq-muted' style='margin:4px 0 8px'>配置：<b style='color:var(--strong)'>{ui.esc(label)}</b>"
                + (f"（{ui.esc(pick['key'])}；{ui.esc(pick['why'])}）" if mode == RULE else "") + "</div>", unsafe_allow_html=True)
    cards = []
    for r in pl["rows"]:
        px = r["price"]
        sh = (f"{r['lots']} 張＋{r['odd']} 股" if r["lots"] else f"{r['odd']} 股（零股）") if r["shares"] else ("依現價換算" if not ui.ok(px) else "金額不足 1 股")
        role_c = {"核心 ETF": "#ba7f14", "權值股": "var(--ink)", "模型個股": "#2552aa"}[r["role"]]
        cards.append(f"<div class='kq-mrow' style='--rc:{role_c}'><span class='o'>{r['order']}</span><div class='n'><b>{ui.esc(r['code'])} {ui.esc(r['name'])}</b>"
                     f"<span class='role'>{ui.esc(r['role'])}</span><small>{ui.esc(r['why'])}</small></div>"
                     f"<div class='w'><i style='width:{min(r['w_target'], 1) * 100:.0f}%'></i><span>{r['w_target']:.0%}</span></div>"
                     f"<div class='a'><b>{(r['cost'] if r['shares'] else r['budget']):,.0f} 元</b><small>{sh}"
                     + (f"｜{ui.price(px)}" if ui.ok(px) else "") + (f"｜手續費 {r['fee']:,.0f}" if r["fee"] else "") + "</small></div></div>")
    st.markdown("<div class='kq-mlist'>" + "".join(cards) + "</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='kq-muted' style='margin-top:6px'>合計手續費約 {pl['fee_total']:,.0f} 元（占 {pl['fee_drag']:.2%}）；剩餘現金 {pl['cash']:,.0f} 元"
                + (f"（另外 {amt / max(1 - adj_cash, 1e-9) * adj_cash:,.0f} 元{'不在模型範圍' if mode == LIMIT else '依 L 保留現金'}）" if adj_cash > 0 else "") + "。"
                + (f"金額較小，名次較後的 {('、'.join(pl['dropped']))} 先不買（每檔至少 3,000 元，避免手續費比例太高），比例還給前面的名單股。" if pl["dropped"] else "")
                + "參考價＝研究資料最後收盤；實際以成交價為準。ETF 參考價抓不到時只顯示金額。</div>", unsafe_allow_html=True)
    cd = checkup_data(BID)
    if cd:
        w = cd["wins"]
        tk2, tn = cd["anchor"]
        opts = [("只買 0050", "0050"), (f"只買{tn}", f"{tn}（{tk2}）一檔"), ("0050 兩成＋模型八成", "穩健型配置")] + \
               [(k, k) for k in w if k.startswith("規則選出的組合")]
        rows = [[ui.esc(a)] + [ui.pct((w.get(b, {}).get(k) or {}).get("ret"), 1, color=True) + "<span class='sub'><br>回撤 "
                               + ui.pct((w.get(b, {}).get(k) or {}).get("mdd"), 0) + "</span>" for k in ("1y", "3y", "all")]
                for a, b in opts if b in w]
        st.markdown("<div class='kq-muted' style='margin:10px 0 4px'><b style='color:var(--strong)'>個股還是 ETF？同樣的錢，過去會怎樣</b>（回測、含成本）</div>",
                    unsafe_allow_html=True)
        st.markdown(ui.table(["方式", "近 1 年", "近 3 年", "全期"], rows, left=(0,)), unsafe_allow_html=True)
    st.markdown(ui.panel("怎麼看順序", ui.bullets([
        "<b>試算的順序</b>：0050 排第一，因為它最容易買到、成本最低；要不要持有、放多少，是你自己的長期配置，不是模型的輸出。",
        "要不要個股，看「模型驗證 → 停用與試行」：沒過檢查點、沒有核准以前，因模型新增的部位都是 0%；過了也只到 5%，再往上要另外核准、滿 60 筆真實成交。",
        "台積電已占 0050 約六成；組合裡沒有另外加台積電時，你仍透過 0050 持有。",
        "錢少時不要硬分太多檔：每檔至少 3,000 元，手續費才不會吃掉報酬。"])), unsafe_allow_html=True)


def cyber_html() -> str:
    """資安股地圖：顯學嗎？分類、台股標的（含模型排名）、和世界級公司的距離、怎麼參與。"""
    h = ui.section("資安股：是不是顯學？台股有沒有世界級公司？", "資安分類、台股 20 檔（依公開揭露的資安營收占比）、模型排名、與 CrowdStrike／Palo Alto 的規模差距；2026-12 查證")
    h += "<div class='kq-panel'><h4>結論</h4>" + ui.bullets(CY.VERDICT) + "</div>"
    h += ui.table(["類別", "做什麼", "全球代表", "台股代表", "台股的位置"],
                  [[f"<b>{ui.esc(a)}</b>", ui.esc(b), ui.esc(c), ui.esc(d), ui.esc(e)] for a, b, c, d, e in CY.CATS], left=(0, 1, 2, 3, 4))
    rk = {}
    try:
        r = ranks(BID, "mid")
        rk = {t: (float(x["pct"]), int(x["rank"]) if ui.ok(x["rank"]) else None) for t, x in r.iterrows()}
    except Exception:  # noqa: BLE001
        pass
    pk = picks_all()
    R = np.asarray(B.a["R"], float)
    rows = []
    for code, nm, cat, biz, share in CY.TW:
        if code in TIDX:
            j = TIDX[code]
            r1 = float(np.prod(1 + np.nan_to_num(R[-250:, j])) - 1)
            p, rnk = rk.get(code, (np.nan, None))
            cell = f"<a href='./stock?s={code}' target='_self'><b>{code}</b> {ui.esc(nm)}</a>"
            mdl = (f"前 {max(1 - p, 0.01):.0%}" if ui.ok(p) else "–") + (" ★名單" if code in pk else "")
            rows.append([cell, ui.esc(cat), ui.esc(biz), ui.esc(share), mdl, ui.pct(r1, 0, color=True)])
        else:
            rows.append([f"<b>{code}</b> {ui.esc(nm)}", ui.esc(cat), ui.esc(biz), ui.esc(share), "不在研究範圍", "–"])
    h += ("<div class='kq-muted' style='margin:12px 0 4px'><b style='color:var(--strong)'>台股資安相關 20 檔</b>　"
          "資安營收占比＝公司公開揭露（數位時代 2026-12-04 整理）；模型＝中線排名在全市場的位置；近一年＝研究資料的含息報酬</div>")
    h += ui.table(["公司", "類別", "資安業務", "資安營收占比", "模型（中線）", "近一年"], rows, left=(0, 1, 2, 3))
    h += ("<div class='kq-muted' style='margin:12px 0 4px'><b style='color:var(--strong)'>數字與出處</b></div>"
          + ui.table(["項目", "數字", "出處"], [[ui.esc(a), ui.esc(b), f"<a href='{u}' target='_blank' rel='noopener'>{ui.esc(c)}</a>" if u else ui.esc(c)]
                                            for a, b, c, u in CY.FACTS], left=(0, 1, 2)))
    h += "<div class='kq-muted'>題材不是模型因子：這裡不改變選股名單；僅供研究參考，非投資建議。</div>"
    return h


# ================================================================== v3.35 駕駛艙總覽、台美同步走勢、跌深反彈績優股、驗證現況、系統穩定（docs/v3.35_notes.md）
def guarded(fn):
    """頁面保護殼：任何一頁出錯，只在那一頁顯示一行說明＋詳情，不會讓整個 App 變成紅色錯誤畫面（Streamlit 的換頁／重跑例外照常放行）。"""
    import functools

    @functools.wraps(fn)
    def run():
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if NS.is_control(e):
                raise
            NS.record("page", False, 0, NS.short_trace(e))
            st.warning("這一頁有一部分暫時無法顯示（其他頁面不受影響）。通常是外部資料源暫時沒有回應，稍後重新整理即可。")
            with st.expander("技術細節（回報問題時可以附上）"):
                st.code(NS.short_trace(e, 5))
    return run


def safe_block(title: str, fn, *a, **k):
    """區塊保護殼：一塊出錯只顯示一行，不影響同一頁的其他區塊。"""
    try:
        return fn(*a, **k)
    except Exception as e:  # noqa: BLE001
        if NS.is_control(e):
            raise
        NS.record("page", False, 0, f"{title}：{NS.short_trace(e)}")
        st.markdown(f"<div class='kq-note'>「{ui.esc(title)}」暫時無法顯示（資料源沒有回應或資料不足），其他區塊照常。</div>", unsafe_allow_html=True)
        return None


@contextlib.contextmanager
def more_group(key: str, title: str = "想看更多"):
    """v3.57.0 同一頁次要的內容收成一張清單：一行一題，點了才展開。"""
    with st.container(key=f"kq_more_{key}"):
        st.markdown(f"<p class='ky-mh'>{ui.esc(title)}</p>", unsafe_allow_html=True)
        yield


def now_tpe() -> pd.Timestamp:
    from kosto.quotes import now_tw
    return now_tw()


@st.cache_data(ttl=60, show_spinner=False, max_entries=16)
def sync_fetch(syms: tuple, _slot: str) -> dict:
    """台美同步走勢的 5 分 K（60 秒快取；_slot 讓不同分鐘重抓）。"""
    return SY.fetch_many(list(syms), rng="5d")


def sync_window(hours: int = 24):
    return SY.window(now_tpe(), hours)


def sync_section(compact: bool = False):
    """台股大盤 × 美股主要指數（期貨＋夜盤）同一條台北時間軸。"""
    if not compact:
        c1, c2 = st.columns([1, 2])
        hours = c1.segmented_control("時間範圍", [24, 48], default=24, format_func=lambda x: f"最近 {x} 小時", key="sync_h") or 24
        pick = c2.multiselect("要看的商品", [z for _, _, z, _ in SY.INDEX], default=[z for _, _, z, _ in SY.INDEX], key="sync_pick")
        items = [x for x in SY.INDEX if x[2] in pick] or SY.INDEX[:3]
    else:
        hours, items = 24, [x for x in SY.INDEX if x[0] in ("TWII", "NQ", "SOXX", "TSM")]
    start, end = sync_window(hours)
    data = sync_fetch(tuple(s for _, s, _, _ in SY.INDEX), f"{end:%Y%m%d%H%M}")
    if not data:
        st.markdown(f"<div class='kq-note'>{no_yahoo('美股、期貨與台股的分 K 暫時抓不到（Yahoo 沒有回應），稍後重新整理。')}</div>", unsafe_allow_html=True)
        return
    rows = SY.table(data, SY.INDEX, start, end)
    note = SY.lead_note(rows)
    st.markdown(SY.legend_html().replace("相對 24 小時前", f"相對 {hours} 小時前") + (f"<div class='kq-note'>{ui.esc(note)}</div>" if note else ""),
                unsafe_allow_html=True)
    fig = SY.figure(data, items, start, end, dark=_is_dark(), height_row=88 if compact else 112)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False}, key=f"sync_fig_{'c' if compact else 'f'}")
    if not compact:
        st.markdown(ui.table(["商品", "最新價 ▲漲跌點（漲跌幅，相對前一收盤）", f"{hours} 小時", "台股盤中那一段", "美股正規盤那一段", "時間"],
                             [[ui.esc(r["zh"]), ui.quote(r["last"], r["day"], digits=SY.digits_of(r["last"])) if r["ok"] else "–",
                               ui.pct(r["chg24"], 2, color=True), ui.pct(r["tw_seg"], 2, color=True), ui.pct(r["us_seg"], 2, color=True),
                               (f"{r['time']:%m/%d %H:%M}" + ("（延遲）" if r["stale"] and r["stale"] > 300 else "") + ("（累積）" if r.get("acc") else ""))
                               if r["time"] is not None else "–"]
                              for r in rows], left=(0,)), unsafe_allow_html=True)
        st.caption("台指期＝期交所 MIS 近月合約（日盤 08:45～13:45、夜盤 15:00～05:00，漲跌相對該時段參考價）。走勢優先用期交所 1 分 K；"
                   "取不到時用這個 App 執行期間累積的報價點（標「累積」，剛啟動時點數少）。")


def stock_sync_section():
    """關鍵個股同步追蹤：台股（台股時段）與美股（約 23 小時）放在同一條時間軸；配對看台積電 vs ADR 等。"""
    st.markdown(ui.section("關鍵個股同步追蹤", "左邊台股、右邊美股，時間軸和上面一樣；可以加自己的代號"), unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    tw_opts = [f"{c} {n}" for c, n in SY.STOCKS_TW]
    us_opts = [f"{c} {n}" for c, n in SY.STOCKS_US]
    tw_sel = c1.multiselect("台股", tw_opts, default=tw_opts[:4], key="ss_tw")
    us_sel = c2.multiselect("美股", us_opts, default=us_opts[:4], key="ss_us")
    extra = st.text_input("加入其他代號（台股 4 碼或美股代號，用逗號分開，例如 2603, 3008, META）", key="ss_extra")
    tw_items = [(c.split()[0], SY.yahoo_sym(c.split()[0]), c, "tw") for c in tw_sel]
    us_items = [(c.split()[0], c.split()[0], c, "us") for c in us_sel]
    tix = {t: k for k, t in enumerate(B.tickers)}
    for x in [t.strip().upper() for t in (extra or "").replace("，", ",").split(",") if t.strip()][:8]:
        tw = x[:4].isdigit()
        board = BOARDS[tix[x]] if tw and x in tix else ""
        (tw_items if tw else us_items).append((x, SY.yahoo_sym(x, board), x + (f" {NAMES[tix[x]]}" if x in tix else ""), "tw" if tw else "us"))
    start, end = sync_window(24)
    syms = tuple(dict.fromkeys([s for _, s, _, _ in tw_items + us_items] + [SY.yahoo_sym(a) for a, b, _ in SY.PAIRS] + [b for a, b, _ in SY.PAIRS] + ["TWD=X"]))
    data = sync_fetch(syms, f"{end:%Y%m%d%H%M}")
    g1, g2 = st.columns(2)
    if not any(SY.frame(data.get(s), start, end) for s in syms):                                        # v3.49.9 一筆都沒有就不畫空圖框
        st.markdown("<div class='kq-muted'>這兩段要用 Yahoo 的分時資料，目前沒有開啟（系統狀態 → 資料來源授權），所以不畫空圖。</div>", unsafe_allow_html=True)
        return
    if tw_items:
        g1.plotly_chart(SY.figure(data, tw_items, start, end, dark=_is_dark(), height_row=78), use_container_width=True,
                        config={"displayModeBar": False}, key="ss_tw_fig")
    if us_items:
        g2.plotly_chart(SY.figure(data, us_items, start, end, dark=_is_dark(), height_row=78), use_container_width=True,
                        config={"displayModeBar": False}, key="ss_us_fig")
    st.markdown(ui.section("台美配對", "同一條時間軸上看兩邊誰先動；台積電另外換算 ADR 溢價"), unsafe_allow_html=True)
    pair = st.segmented_control("配對", [z for _, _, z in SY.PAIRS], default=SY.PAIRS[0][2], key="ss_pair") or SY.PAIRS[0][2]
    a, b, z = next(p for p in SY.PAIRS if p[2] == pair)
    import plotly.graph_objects as go
    fig = go.Figure()
    for sym, nm, col in ((SY.yahoo_sym(a), a, "#2552aa"), (b, b, "#ba7f14")):
        f = SY.frame(data.get(sym), start, end)
        if f:
            fig.add_trace(go.Scatter(x=f["pct"].index, y=f["pct"].values, name=nm, mode="lines", line=dict(color=col, width=2),
                                     hovertemplate=f"{nm}<br>%{{x|%m/%d %H:%M}}<br>%{{y:+.2f}}%<extra></extra>"))
    for o in SY.sessions(start, end):
        fig.add_vrect(x0=max(o["a"], start), x1=min(o["b"], end), fillcolor=SY.BAND[o["kind"]][1], line_width=0, layer="below")
    fig.update_layout(height=260, margin=dict(l=8, r=8, t=10, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#ccd3e0" if _is_dark() else "#2b3447"), legend=dict(orientation="h", y=1.1), hovermode="x unified")
    fig.update_yaxes(ticksuffix="%", gridcolor="rgba(148,163,184,.16)")
    fig.update_xaxes(range=[start, end], tickformat="%H:%M\n%m/%d", gridcolor="rgba(148,163,184,.16)")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False}, key="ss_pair_fig")
    if a == "2330":
        tw, us, fx = data.get(SY.yahoo_sym("2330")), data.get("TSM"), data.get("TWD=X")
        if tw and us and fx:
            prem = OVN.adr_premium(us["price"], fx["price"], tw["price"])
            if SY.adr_ok(prem):
                st.markdown(f"<div class='kq-note'>台積電 ADR 換算溢價（ADR 最新 × 匯率 ÷ 5 ÷ 2330 最新）：<b>{prem:+.1%}</b>"
                            "　<span class='kq-muted'>兩邊最新成交時間可能不同（台股收盤後 ADR 還在交易），只當參考。</span></div>", unsafe_allow_html=True)


@st.cache_data(show_spinner=False, max_entries=4)
def rebound_data(bid: str, need_bounce: bool, use_outlook: bool = True) -> dict:
    return {"list": QR.latest(B, 30, need_bounce, use_outlook=use_outlook), "funnel": QR.counts(B), "bt": QR.backtest(B)}


def rebound_section(compact: bool = False):
    """跌深反彈的績優股：品質過關、跌得夠深、開始反彈；附同一規則的歷史檢驗。"""
    if compact:
        need, use_g = True, True
    else:
        t1, t2 = st.columns(2)
        need = bool(t1.toggle("只列出已經開始反彈的（從 10 日低點彈 ≥3%、沒有再破底）", value=True, key="rb_need"))
        use_g = bool(t2.toggle("加上「展望佳」（獲利上修、營收驚喜、營收成長…，v3.37）", value=True, key="rb_out"))
    rd = rebound_data(BID, need, use_g)
    bt, fn, lst = rd["bt"], rd["funnel"], rd["list"]
    code, vtxt = bt.get("verdict_g", bt["verdict"]) if use_g else bt["verdict"]
    vcol = {"pass": "var(--ok)", "fail": "var(--bad)", "wait": "var(--warn)"}[code]
    asof = f"{pd.Timestamp(B.days[-1]):%m/%d}"
    if not compact:
        rows = [(fn["universe"], "研究範圍", ""), (fn["drop"], "跌深", "距 60 日高 15% 以上，或 20 日跌 10% 以上"), (fn["drop_q"], "其中績優", "ROE、EPS、營收前段、市值前半")]
        rows += [(fn.get("drop_q_g", 0), "展望佳", "展望分數 0.6 以上"), (fn.get("drop_q_g_b", 0), "開始反彈", "從 10 日低點彈 3% 以上，沒有再破底")] if use_g else [(fn["drop_q_b"], "開始反彈", "從 10 日低點彈 3% 以上，沒有再破底")]
        st.markdown(PL.funnel(rows), unsafe_allow_html=True)
    me = ("drop_q_g" if use_g else "drop_q") + ("_b" if need else "")
    x20 = (bt.get(me) or {}).get("20 日") or {}
    if code == "pass" and ui.ok(x20.get("mean")) and abs(x20["mean"]) < .002:            # 規則說通過，但差不到 0.2 個百分點：照實說沒什麼用（只會降級，不會升級）
        code, vcol, vtxt = "wait", "var(--warn)", f"差別太小，之後 20 日平均只差 {abs(100 * x20['mean']):.1f} 個百分點，等於沒有（{x20.get('dates', 0)} 個換股日）"
    st.markdown(f"<div class='kq-vcard' style='--kc:{vcol}'><div class='t'>這套規則以前有沒有用：{ui.esc(vtxt)}</div>"
                "<div class='kq-muted' style='font-size:12.5px;margin-top:4px'>每個換股日套用同一套條件，看之後的平均超額（相對研究範圍等權平均）；"
                "換股日之間持有期重疊，勝率會被高估一些。只顯示、不進選股模型（docs/v3.35_protocol.md）。</div></div>", unsafe_allow_html=True)
    if not lst:
        st.markdown(f"<div class='kq-note'>{asof} 收盤沒有同時符合條件的股票（市場沒有明顯跌深，或跌深的多半不是績優、展望佳的股票）。</div>", unsafe_allow_html=True)
        return
    q60, cs = lens_curves(), []
    for r in lst[:6]:
        j = TIDX.get(str(r["ticker"]))
        w_ = RD.window(B.meta["q_days"][-len(q60):], q60[:, j], bench_curve(BID)) if j is not None and "q_days" in B.meta else None
        cs.append({"t": r["ticker"], "name": r["name"], "sector": SECTORS[j] if j is not None else r["sector"], "rank": f"第 {r['model_rank']} 名" if r["model_rank"] else "不在前面", "dd60": r["dd60"], "bounce": r["bounce"], "r20": r["ret20"], "quality": r["quality"], "outlook": r.get("outlook"), "chart": SV.small_chart(w_)})
    side = st.columns([1, 1.9]) if len(cs) == 1 and not compact else None                       # 只有一檔時，旁邊放「條件有沒有用」，不留一大片空白
    (side[0] if side else st).markdown(SV.rebound_cards(cs), unsafe_allow_html=True)
    if len(lst) > 6 or not (compact or side):
        rows = [[ui.schip(r["ticker"], r["name"]), ui.esc(r["sector"]), ui.pct(r["dd60"], 1, color=True), ui.pct(r["ret20"], 1, color=True), ui.pct(r["bounce"], 1, color=True), f"{r['quality']:.0%}",
                 f"{r['outlook']:.0%}" if ui.ok(r.get("outlook")) else "–", ui.num(r["rsi"], 0) if ui.ok(r["rsi"]) else "–", f"第 {r['model_rank']} 名" if r["model_rank"] else "–"] for r in lst]
        with st.expander(f"全部 {len(lst)} 檔的數字"):
            st.markdown(ui.table(["股票", "產業", "距 60 日高", "近 20 日", "從 10 日低反彈", "品質分數", "展望分數", "RSI14", "中線模型排名"], rows, left=(0, 1)), unsafe_allow_html=True)
    if not compact:
        x20 = x20.get("mean")
        (side[1] if side else st).markdown(ui.section("多加一個條件，有沒有變好", (f"目前這組條件，20 天後平均比大盤{'多' if x20 >= 0 else '少'} {abs(100 * x20):.2f} 點" if ui.ok(x20) else "績優、展望與反彈訊號有沒有幫上忙"))
                    + SV.variants([(zh, bt[v].get("avg_n", 0), [(bt[v][h]["mean"], bt[v][h]["hit"]) for h in ("5 日", "20 日", "60 日")], bt[v]["20 日"]["dates"], v == me) for v, zh in QR.VARIANTS]), unsafe_allow_html=True)
        with st.expander("條件怎麼定的"):
            st.markdown(ui.bullets([
            "<b>績優</b>＝ROE、EPS 年增、近 3 個月營收年增的全市場百分位平均 ≥55%，ROE 百分位 ≥40%，市值在研究範圍前一半。",
            "<b>跌深</b>＝距 60 日最高收盤跌 ≥15%，或近 20 日跌 ≥10%；<b>開始反彈</b>＝從 10 日最低收盤彈 ≥3%，而且最近一天沒有再破底。",
            "<b>展望佳</b>（v3.37）＝獲利上修、營收驚喜、營收成長加速、營收年增相對同業、營收創新高、EPS 年增的全市場百分位平均 ≥60%（至少 3 項有資料）。",
            "排序＝品質分數一半＋跌深程度一半；加上展望時＝品質、展望、跌深程度各三分之一。跌深反彈是逆勢操作：分批進、設好警戒價；名單只供研究參考。",
            f"盤勢儀表板另有「急跌時的反彈候選」（v2.0 研究的分數）；兩者條件不同，這一頁多了「績優」門檻。資料到 {asof}。"]), unsafe_allow_html=True)


@st.cache_data(show_spinner=False, max_entries=4)
def vstatus_data(bid: str, day: str) -> dict:
    from kosto import forward
    au = (RES or {}).get("auto") or {}
    log = au.get("picks_log") or []
    sm = forward.summary(B, log) if log else pd.DataFrame()
    try:
        wins = (checkup_data(bid) or {}).get("wins") or {}
    except Exception:  # noqa: BLE001
        wins = {}
    try:
        ph = phase_stats("mid")
    except Exception:  # noqa: BLE001
        ph = None
    since = au.get("live_since")
    days = int((pd.DatetimeIndex(B.days) >= pd.Timestamp(since)).sum()) if since else None                    # v3.50.0 真正的交易日數，不含國定假日
    exp = freshness.final_day(now_tpe().tz_localize(None))
    v = VS.status(data_day(B), exp, sm, wins, ph, since, days, signal_date=B.sig_dates[-1])   # v3.49.2：資料日與換股日分開
    def _recent(e):                                                      # 只提示 14 天內的事件（歷史事件留在驗證報告）
        try:
            return now_tpe() - pd.Timestamp(e.get("at")).tz_convert(now_tpe().tz) <= pd.Timedelta(days=14)
        except Exception:  # noqa: BLE001
            return False
    newest = str(pd.Timestamp(B.sig_dates[-1]).date())
    ev = [e for e in (au.get("signal_events") or []) if e.get("type") == "regress" and _recent(e) and newest <= str(e.get("newest_logged") or "")]      # v3.52.0 之後又正常出過更新的名單，就不再提醒
    if ev:                                                               # v3.49.2：換股日倒退（名單未寫入前瞻紀錄）
        e = ev[-1]
        v["lines"] = [f"換股日倒退：{str(e.get('at', ''))[:16]} 那次的名單日 {e.get('run_signal_date')} 早於已公布的 {e.get('newest_logged')}，"
                      "沒有寫入前瞻紀錄；請看 GitHub Actions 紀錄的資料日／名單日"] + list(v.get("lines") or [])
        if v.get("lamp") == "green":
            v["lamp"] = "amber"
    return v


def vstatus_card(compact: bool = False) -> str:
    v = vstatus_data(BID, f"{now_tpe():%Y%m%d%H}")
    col = ui.status_color(v["lamp"])
    lines = v["lines"] if not compact else v["lines"][:3]
    return (f"<div class='kq-vcard' style='--kc:{col}'><div class='t'>{ui.light(v['lamp'], v['title'])}</div><ul>"
            + "".join(f"<li>{ui.esc(x)}</li>" for x in lines) + "</ul>"
            + ("<div style='margin-top:6px'><a href='./validate' target='_self'>→ 模型驗證・全面體檢</a>　<a href='./health' target='_self'>→ 系統狀態</a></div>" if compact else "")
            + "</div>")


def health_section():
    """系統狀態：每個資料源最近一次成功／失敗、耗時；研究資料新鮮度；保護機制說明。"""
    lvl, txt, url, tip = data_status()
    st.markdown(f"<div class='kq-vcard' style='--kc:{ {'green': 'var(--ok)', 'amber': 'var(--warn)', 'red': 'var(--bad)'}.get(lvl, 'var(--faint)') }'>"
                f"<div class='t'>{ui.light(lvl, '每日研究資料：' + txt)}</div>"
                + (f"<div class='kq-muted' style='font-size:12.5px'>{ui.esc(tip)}</div>" if tip else "") + "</div>", unsafe_allow_html=True)
    col = {"ok": "var(--ok)", "warn": "var(--warn)", "bad": "var(--bad)", "idle": "var(--muted)"}
    zh = {"ok": "正常", "warn": "剛剛失敗（用上一筆）", "bad": "失敗", "idle": "這次還沒用到"}
    rows = []
    for h in NS.health():
        state = zh[h["state"]] if not (h["source"] == "page" and h["state"] == "idle") else "沒有出錯"
        rows.append([f"<span class='kq-dot' style='background:{col[h['state']]}'></span>{ui.esc(h['zh'])}", state,
                     f"{h['ms']} ms" if h["ms"] else "–",
                     f"{h['ok_age_min']:.0f} 分鐘前" if h["ok_age_min"] is not None else "–", f"{h['n_ok']}／{h['n_fail']}",
                     f"<span style='white-space:normal;font-size:12px'>{ui.esc(h['err'])}</span>"])
    st.markdown(ui.table(["資料源", "狀態", "耗時", "上次成功", "成功／失敗次數", "最近錯誤"], rows, left=(0, 5)), unsafe_allow_html=True)
    st.markdown(ui.bullets([
        "<b>重試與備援</b>：美股、期貨、國際指數走 Yahoo 兩台主機（query1 → query2），每台最多重試一次；連續失敗 3 次先暫停 2 分鐘再試，避免整頁卡在等待。",
        "<b>上一筆好資料</b>：一時抓不到時沿用上一筆成功的資料，圖上標「延遲 N 分」，不會整塊空白。",
        "<b>台股即時</b>：證交所 MIS 失敗會自動換新連線重試，仍失敗就改用分時資料（約延遲 20 分鐘）或最近收盤價。",
        "<b>頁面保護</b>：任何一頁或一個區塊出錯，只在那一塊顯示一行說明，不會讓整個 App 變成紅色錯誤畫面（v3.34.1 的事件不會再發生）。",
        "<b>每日研究</b>：GitHub Actions 每個交易日 15:13 起每 30 分鐘檢查；設定 GITHUB_TOKEN 後，App 發現該更新卻沒在跑會自動請 GitHub 開始。"]),
        unsafe_allow_html=True)
    st.caption(f"版本 {__version__}｜這裡的紀錄是這個伺服器程序啟動以來的（重新部署後歸零）。")


# ================================================================== v3.38 美股權值股 × 台股個股（kosto/uslink.py）
@st.cache_resource(show_spinner="估計美股權值股 × 台股個股的連動（第一次約 5～20 秒）…", max_entries=1)
def uslink_study(bid) -> dict:
    from kosto import uslink as UL
    return UL.study(B)


def heavy_quotes(slot: str) -> pd.DataFrame:
    from kosto import uslink as UL
    syms = tuple(dict.fromkeys(UL.LIVE.get(k, k) for k, _ in UL.HEAVY + UL.INDEXES))
    q, _ = us_quotes(syms, slot)
    return q


def heavy_section(compact: bool = False):
    """美股權值股即時（價格 ▲點 %）＋台股最連動的個股＋下一次開盤的預估跳空；四個連動模型的檢驗期成績。"""
    from kosto import uslink as UL
    st.markdown(ui.section("美股權值股 × 台股個股（v3.38）",
                           "權值股的即時漲跌、台股裡跟它最連動的個股、依檢驗過的連動模型估下一次開盤跳空；只顯示，不進選股模型"),
                unsafe_allow_html=True)
    r = uslink_study(BID)
    if not r.get("ok"):
        st.markdown(f"<div class='kq-note'>{ui.esc(r.get('why', '連動研究暫時無法計算'))}</div>", unsafe_allow_html=True)
        return
    clk = UD.market_clock()
    q = heavy_quotes(us_slot(us_live_now(clk)))
    links, chosen = r["links"], r["chosen"]
    moves, rows = {}, []
    for k, zh in UL.HEAVY + UL.INDEXES + UL.ETFS:
        sym = UL.LIVE.get(k, k)
        x = q.loc[sym] if len(q) and sym in q.index else None
        if x is None:
            continue
        mv = UL.live_move(x.get("chg"), x.get("ext_chg"))
        moves[k] = mv
    eg = UL.expected_gap(links, moves, chosen)
    eg_by = eg.set_index("ticker") if len(eg) else pd.DataFrame()
    keys = [k for k, _ in UL.HEAVY] if not compact else ["NVDA", "AAPL", "MSFT", "AVGO", "TSM", "AMD", "MU", "TSLA"]
    for k in keys + ([k for k, _ in UL.INDEXES] if not compact else []):
        sym = UL.LIVE.get(k, k)
        if not len(q) or sym not in q.index:
            continue
        x = q.loc[sym]
        ext = (f"{ui.esc(x.get('ext_label') or '')} {ui.chg(x.get('ext_chg'), px=x.get('ext'), digits=2)}"
               if ui.ok(x.get("ext_chg")) and x.get("ext_label") else "–")
        top = UL.heavy_table(links, k, 3)
        chips = []
        for _, t in top.iterrows():
            e = eg_by.loc[t["ticker"], "exp_gap"] if len(eg_by) and t["ticker"] in eg_by.index else np.nan
            chips.append(ui.schip(t["ticker"], NAMES[TIDX[t["ticker"]]]) + (f" {ui.pct(e, 1, color=True)}" if ui.ok(e) else ""))
        rows.append([f"{ui.esc(UL.ZH.get(k, k))} <span class='kq-muted'>{ui.esc(sym)}{'（近似：係數用指數估）' if UL.is_proxy(k, r['keys']) else ''}</span>",
                     ui.quote(x.get("price"), x.get("chg"), digits=2), ext, " ".join(chips) or "<span class='kq-muted'>（台股沒有以它為最連動的大型股）</span>"])
    if rows:
        st.markdown(ui.table(["美股", "最新價 ▲漲跌點（漲跌幅，正規時段）", "盤前／盤後／夜盤", f"台股最連動的個股（預估下一次開盤跳空，{dict(UL.MODELS)[chosen]}）"],
                             rows, left=(0, 3)), unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='kq-note'>{no_yahoo('美股即時報價暫時抓不到（Yahoo 沒有回應），稍後重新整理。')}</div>", unsafe_allow_html=True)
    if len(eg):
        big = eg.dropna(subset=["exp_gap"]).reindex(eg["exp_gap"].abs().sort_values(ascending=False).index).head(10)
        if len(big) and big["exp_gap"].abs().max() >= 0.005:
            st.markdown("<div class='kq-muted' style='margin:6px 0'>預估開盤跳空最大的 10 檔（市值前 300 大）："
                        + "、".join(f"{ui.schip(t['ticker'], NAMES[TIDX[t['ticker']]])} {ui.pct(t['exp_gap'], 1, color=True)}"
                                    f"<span class='kq-muted'>（{ui.esc(t['via'])}）</span>" for _, t in big.iterrows()) + "</div>", unsafe_allow_html=True)
    if compact:
        return
    ev = r["eval"]
    st.markdown(ui.section("連動模型的檢驗（預先寫好的規則，docs/v3.38_protocol.md）",
                           f"訓練 {r['train'][0]}～{r['train'][1]}（{r['n_train']} 天）估係數；選擇期到 {r['select'][1]}（{r['n_select']} 天）挑模型；檢驗 {r['test_from']} 起（{r['n_test']} 天，"
                           f"其中費半漲跌 ≥1.5% 的大夜晚 {r['n_big']} 天）"), unsafe_allow_html=True)
    st.markdown(ui.table(["模型", "開盤跳空 R²", "預測與實際相關", "大夜晚：哪些股票跳得多（等級相關）", "開盤→收盤 R²", "選用"],
                         [[ui.esc(f"{m['model']} {m['zh']}"), ui.pct(m["r2_gap"], 1, sign=False), ui.num(m["corr_gap"], 2), ui.num(m["ric_gap"], 2),
                           ui.pct(m["r2_oc"], 1, sign=False), "★" if m["model"] == chosen else ""] for _, m in ev.iterrows()], left=(0,)),
                unsafe_allow_html=True)
    st.markdown(f"<div class='kq-note'>{ui.esc(UL.verdict(ev, chosen))}</div>", unsafe_allow_html=True)
    st.caption("預估跳空＝美股最近一個交易時段（含盤前／盤後／夜盤）的漲跌 × 訓練期係數，不含常數項；台股盤中時，昨晚美股已在今天開盤反映，"
               "這裡的數字給下一次開盤參考。R² 用檢驗期計算，負值表示比直接猜 0 還差；選模型只看選擇期，較複雜的要多 1 個百分點以上才換。母池固定用訓練期最後一天的市值。")


def page_sync():
    header()
    safe_block("台美同步走勢", sync_section, False)
    safe_block("關鍵個股同步追蹤", stock_sync_section)
    safe_block("美股權值股 × 台股個股", heavy_section, False)                                    # v3.38
    st.caption("資料：Yahoo Finance 5 分 K（可能延遲約 10～20 分鐘；期貨與夜盤以 Yahoo 有提供的成交為準）；台指期＝期交所 MIS。只顯示、不進選股模型。")


# ================================================================== v3.44 放風箏：大盤風度、今日精選、出場檢查（kosto/kite.py）
@st.cache_data(show_spinner=False, max_entries=2)
def kite_market(bid) -> dict:
    from kosto import kite as KT
    out = {}
    try:
        for k, f in KT.market(B).items():
            f = f[f["wind"] != ""]
            if f.empty:
                continue
            out[k] = {"date": str(f.index[-1].date()), "close": float(f["close"].iloc[-1]), "ma20": float(f["ma20"].iloc[-1]),
                      "wind": str(f["wind"].iloc[-1]), "cycle": str(f["cycle"].iloc[-1]),
                      "seq": [(f"{d:%m/%d}", str(w)) for d, w in zip(f.index[-15:], f["wind"].iloc[-15:])]}
    except Exception:  # noqa: BLE001
        pass
    return out


def wind_strip():
    """頁首「今日風度」：上櫃（櫃買代理）為主、加權為輔；近 15 日風度格子＋今天的打法提醒。"""
    from kosto import kite as KT
    km = kite_market(BID)
    if not km:
        return
    cells = []
    for k, lab in (("otc", "櫃買（上櫃等權代理）"), ("twse", "加權指數")):
        x = km.get(k)
        if not x:
            continue
        seq = "".join(f"<i title='{d} {w}' style='background:{KT.WIND_COLOR.get(w, '#ebeef4')}'></i>" for d, w in x["seq"])
        cells.append(f"<div><div class='l'>{lab}</div><b>{x['wind']}</b><span class='c'>{x['cycle']}</span><div class='q'>{seq}</div><div class='e'><span>{x['seq'][0][0]}</span><span>{x['seq'][-1][0]}</span></div></div>")
    play = [f"資料只到 {data_day(B):%m/%d}，今天不判斷。上面是當時的風度。"] if paused() else KT.today_play(km.get("otc"), km.get("twse"))          # v3.50.0 過期不給打法
    st.markdown("<div class='kq-wind'>" + "".join(cells) + f"<div class='p'><div class='l'>{'這種風度，規則怎麼寫' if model_cap() <= 0 else '今天的打法'}</div>" + "".join(f"<p>{ui.esc(p)}</p>" for p in play)
                + "<div class='k'>" + "".join(f"<span><i style='background:{c}'></i>{w}</span>" for w, c in KT.WIND_COLOR.items()) + "</div></div></div>",
                unsafe_allow_html=True)
    st.caption("風度：收盤在 20 日線上＋MACD 柱變長＝強風、線上但柱變短＝亂流、線下但柱變長＝陣風、線下且柱變短＝無風；"
               "循環看近 15 日站上 20 日線的比例與 20 日線方向（估算）。格子由左到右＝近 15 個交易日。")


def top_picks_html(h: str) -> str:
    """今日精選（多重確認）：綜合分過門檻 × 放風箏策略進場條件或正式模型名單 × 沒有偏空線型。只是整理，不另外回測。"""
    from kosto import composite as CP
    o = comp_get(h)
    df = o.get("latest")
    if df is None or not len(df):
        return ""
    T = int(o.get("T", 70))
    L = screens_latest(BID)
    bys = L.get("by_stock") or {}
    model = {}
    for hh in HZ:
        try:
            for p in latest(hh)["picks"]:
                model.setdefault(p["ticker"], []).append(hh)
        except Exception:  # noqa: BLE001
            continue
    fams = [f for f in o.get("fams", []) if f in df.columns]
    cards = []
    for _, r in df[df["pass"]].iterrows():
        t = r["ticker"]
        ks = bys.get(t, [])
        strat = [SC.SCREENS[k][0] for k in ks if k.startswith("s_k_")]
        bear = [SC.SCREENS[k][0] for k in ks if SC.SCREENS[k][1] == "bear"]
        if bear or t not in TIDX or not (strat or model.get(t)):
            continue
        j = TIDX[t]
        px, ch = last_close(j)
        why = [f"綜合分 {r['score']:.0f}（第 {int(r['rank'])} 名）"] + [f"策略：{s}" for s in strat[:2]] + \
              ([f"模型{('、'.join(HZ[x] for x in model[t]))}名單"] if model.get(t) else [])
        cards.append(f"<a class='kq-wc' href='./stock?s={t}' target='_self' style='text-decoration:none'>"
                     f"<div class='top'><span class='nm'>{ui.esc(NAMES[j])}</span><span class='cd2'>{t}</span></div>"
                     f"<div class='pxrow'><span class='big' style='color:{comp_color(r['score'], T)}'>{r['score']:.1f}</span>"
                     f"<span class='ch'>{ui.price(px)} {ui.chg(ch, px=px)}</span></div>"
                     f"<div style='margin:4px 0'>{fam_bars(r, fams, CP.FAM_ZH, CP.FAM_COLOR, w=200, h=26)}</div>"
                     + "".join(f"<div style='font-size:12.5px'>• {ui.esc(w)}</div>" for w in why) + "</a>")
        if len(cards) >= 6:
            break
    if not cards:
        return ("<div class='kq-note'>今天沒有「綜合分過門檻 × 策略進場條件（或模型名單）× 沒有偏空線型」同時成立的股票；"
                "可以看下面的完整排名。</div>")
    return ("<div style='font-weight:800;color:var(--strong);margin:6px 0 4px'>今日精選（多重確認）"
            f"<span class='kq-muted' style='font-weight:400'>　{HZ[h]}綜合分 ≥ {T} × 放風箏策略進場條件或模型名單 × 沒有偏空線型</span></div>"
            f"<div class='kq-wcs'>{''.join(cards)}</div>")


def kite_exit_section():
    from kosto import kite as KT
    st.markdown(ui.section("策略・放風箏出場檢查", "輸入持股，依你選的策略把停利、停損、加碼規則一條一條機械檢查"), unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns([1.2, 1, 1, 1.3])
    code = c1.text_input("股票（代號或名稱）", key="kx_code", placeholder="例：2330")
    bd = c2.date_input("買進日", value=(RDAY - pd.Timedelta(days=7)).date(), key="kx_date")
    px = c3.number_input("買進價", min_value=0.0, value=0.0, step=0.1, key="kx_px")
    sg = c4.selectbox("策略", list(KT.STRATS), format_func=KT.STRATS.get, key="kx_sg")
    codes = resolve_codes(code) if code else []
    if not codes or codes[0] not in TIDX or px <= 0:
        st.markdown("<div class='kq-muted'>填好股票、買進日、買進價後就會檢查。資料到最近一個收盤日；盤中請以收盤後為準。</div>", unsafe_allow_html=True)
        return
    t = codes[0]
    j = TIDX[t]
    km = kite_market(BID)
    board = (B.meta.get("boards") or [""] * len(B.tickers))[j]
    wd = km.get("otc" if board == "TPEX" else "twse") or km.get("twse") or {}
    r = KT.exit_check(raw_frame(BID, j), pd.Timestamp(bd), float(px), sg, wd)
    if not r:
        st.info("資料不足，無法檢查。")
        return
    col = {"dn": "var(--bad)", "warn": "var(--warn)", "up": "var(--ok)"}.get(r["level"], "var(--muted)")
    rows = [[("● " if hit else "○ ") + ui.esc(name), ui.esc(note)] for name, hit, note in r["rows"]]
    st.markdown(f"<div class='kq-tc'><div style='display:flex;gap:14px;align-items:center;flex-wrap:wrap'>"
                f"<b style='font-size:16px;color:var(--strong)'>{ui.esc(NAMES[j])} {t}</b>"
                f"<span>現價 <b>{ui.price(r['last'])}</b>　損益 <b style='color:{ui.color_of(r['pl'])}'>{r['pl']:+.1%}</b>　持有 {r['days']} 個交易日</span>"
                f"<span style='background:{col};color:#fff;padding:3px 12px;font-weight:800'>{ui.esc(r['advice'])}</span>"
                f"<span class='kq-muted'>大盤：{ui.esc(wd.get('wind', '–'))}／{ui.esc(wd.get('cycle', '–'))}</span></div>"
                + ui.table(["規則（●＝已觸發）", "現況"], rows, left=(0, 1)) + "</div>", unsafe_allow_html=True)
    st.caption("依你的策略規則機械檢查，不是投資建議。規則：打工強勢日 3 天 ±2% 內賣、虧 7% 走人、有賺就賣、賺 10% 以上看 5／10 日線；"
               "打工日拉回 3 天沒發動賣、破 5 日線走人；上班族強勢週破 5 日線、4 天 ±3% 內賣；上班族週趨勢看週五收盤與 10 日線（賺 10% 以上看週 MACD）；"
               "老闆型破季線、月 MACD 紅柱縮短停損，成本 −5%～−15% 可加碼。亂流／無風時短線有賺先落袋，無風循環老闆型暫停加碼。")


# ================================================================== v3.44 全因子綜合評分（kosto/composite.py；docs/v3.44_composite_protocol.md）
@st.cache_data(show_spinner="計算綜合分…", max_entries=2)
def comp_fallback(bid) -> dict:
    """每日研究還沒有綜合分時的備援：示範資料直接整套算（含驗證）；正式資料只算最新排名（族等權，不含驗證）。"""
    from kosto import composite as CP
    try:
        if B.meta.get("synthetic") or len(B.tickers) <= 400:
            return CP.run(B, RES)
        return {h: {"latest": CP.quick_latest(B, h), "mode": "C2", "T": 70, "fams": list(CP.family_index(B, h)),
                    "asof": str(pd.Timestamp(B.sig_dates[-1]).date()), "fallback": True} for h in CP.HZ}
    except Exception:  # noqa: BLE001
        return {}


def comp_get(h: str) -> dict:
    c = (RES or {}).get("composite") or {}
    o = c.get(h) if c else None
    if o and o.get("latest") is not None:
        return o
    return (comp_fallback(BID) if HAS_Q or "U" in B.a else {}).get(h) or {}


def comp_color(s, T=70) -> str:
    if not ui.ok(s):
        return "var(--muted)"
    return "var(--ok)" if s >= T else ("var(--warn)" if s >= T - 10 else ("var(--muted)" if s >= 40 else "var(--faint)"))


def fam_bars(row, fams, zh: dict, colors: dict, w: int = 96, h: int = 24) -> str:
    n = max(1, len(fams))
    bw = w / n - 2
    out = []
    for k, f in enumerate(fams):
        v = row.get(f)
        v = float(v) if v is not None and ui.ok(v) else np.nan
        hh = (v / 100 * (h - 2)) if np.isfinite(v) else 0
        out.append(f"<rect x='{k * (bw + 2):.1f}' y='0' width='{bw:.1f}' height='{h}' fill='var(--track)' rx='1'/>"
                   f"<rect x='{k * (bw + 2):.1f}' y='{h - hh:.1f}' width='{bw:.1f}' height='{hh:.1f}' fill='{colors.get(f, 'var(--faint)')}' rx='1'>"
                   f"<title>{zh.get(f, f)} {v:.0f}</title></rect>")
    return f"<svg width='{w}' height='{h}' viewBox='0 0 {w} {h}' style='vertical-align:middle'>{''.join(out)}</svg>"


def fam_legend(fams, zh, colors) -> str:
    return "".join(f"<span style='display:inline-flex;align-items:center;gap:3px;margin-right:10px;font-size:12px'>"
                   f"<i style='width:10px;height:10px;border-radius:2px;background:{colors.get(f, 'var(--faint)')};display:inline-block'></i>"
                   f"{ui.esc(zh.get(f, f))}</span>" for f in fams)


def weight_bar(weights: dict, zh, colors) -> str:
    """權重長條：放得下才寫字（容器查詢），放不下的看底下的圖例。"""
    tot = sum(weights.values()) or 1
    segs = "".join(f"<div title='{ui.esc(zh.get(f, f))} {w / tot:.0%}' style='width:{w / tot * 100:.2f}%;background:{colors.get(f, 'var(--faint)')}'><span>{ui.esc(zh.get(f, f))} {w / tot:.0%}</span><em>{w / tot:.0%}</em></div>" for f, w in weights.items())
    return f"<div class='kq-wbar'>{segs}</div>"


def comp_tags(t: str, model: dict, mat: set) -> str:
    out = [ui.tag(HZ[x]) for x in model.get(t, [])]
    try:
        ks = sorted((screens_latest(BID).get("by_stock") or {}).get(t, []), key=lambda k: (not k.startswith("s_k_"), SC.SCREENS[k][1] != "bear"))
        out += [f"<span class='kq-tt {'warn' if k.startswith('s_k_') else 'up' if SC.SCREENS[k][1] == 'bull' else 'dn'}' "
                f"style='font-size:12px;padding:0 7px'>{'策略・' if k.startswith('s_k_') else ''}{ui.esc(SC.SCREENS[k][0])}</span>" for k in ks[:2]]
    except Exception:  # noqa: BLE001
        pass
    if t in mat:
        out.append("<span class='kq-tt warn' style='font-size:12px;padding:0 7px'>今日重大訊息</span>")
    return " ".join(out)


def comp_tw_section(h: str):
    from kosto import composite as CP
    o = comp_get(h)
    df = o.get("latest")
    if df is None or not len(df):
        st.info("需要每日研究資料（因子）才能計分。")
        return
    T = int(o.get("T", 70))
    fams = [f for f in (o.get("fams") or list(CP.FAM_ZH)) if f in df.columns]
    v = o.get("valid") or {}
    ok = v.get("pass")
    if o.get("fallback"):
        status = "<span class='kq-tt warn'>備援計算（族等權）：每日研究跑完後換成正式權重與驗證</span>"
    elif ok:
        status = f"<span class='kq-tt up'>門檻 {T} 分驗證通過</span>"
    else:
        status = f"<span class='kq-tt' style='color:var(--muted);border-color:var(--muted)'>門檻 {T} 分驗證未通過：分數只當排序參考</span>"
    if B.meta.get("synthetic"):
        st.warning("目前是合成示範資料：分數與驗證數字只用來檢查畫面，沒有投資意義。")
    n_pass = int(df["pass"].sum())
    st.markdown(f"<div class='kq-tc'><div style='display:flex;flex-wrap:wrap;gap:8px;align-items:center'>"
                f"<b style='font-size:15px;color:var(--strong)'>{HZ[h]}綜合分</b>"
                f"<span class='kq-muted'>資料日 {ui.esc(o.get('asof', ''))}（收盤後）｜{len(df):,} 檔計分｜≥ {T} 分 <b>{n_pass}</b> 檔</span>{status}</div>"
                + (weight_bar(o.get("weights") or {}, CP.FAM_ZH, CP.FAM_COLOR) if o.get("weights") else "")
                + f"<div class='kq-muted' style='font-size:12px'>{'權重：族 IC-IR（用已到期的歷史估）與等權各半' if o.get('mode') == 'C1' else '權重：各族等權'}"
                "｜消息面（重大訊息）沒有可回測的歷史，不計分，只在右邊標示｜線型只當標籤</div></div>", unsafe_allow_html=True)
    a1, a2, a3 = st.columns([1.3, 1, 1.4], vertical_alignment="bottom")
    only = a1.toggle(f"只看 ≥ {T} 分", value=False, key=f"cmp_only_{h}")
    n = a2.selectbox("顯示", [10, 30, 50, 100], index=0, format_func=lambda x: f"前 {x} 名", key=f"cmp_n_{h}")
    q = a3.text_input("查個股（代號或名稱）", key=f"cmp_q_{h}", placeholder="例：2330, 聯發科")
    view = df[df["pass"]] if only else df
    if q:
        codes = resolve_codes(q)
        view = df[df["ticker"].isin(codes)]
        if view.empty:
            st.caption("查不到：可能流動性不足（20 日均成交金額 < 1,000 萬元）或資料不足。")
    view = view.head(int(n))
    model = {}
    for hh in HZ:
        try:
            for p in latest(hh)["picks"]:
                model.setdefault(p["ticker"], []).append(hh)
        except Exception:  # noqa: BLE001
            continue
    try:
        mt = material_today_df()
        mat = set(mt["ticker"].astype(str)) if len(mt) else set()
    except Exception:  # noqa: BLE001
        mat = set()
    live_q = None
    if market_phase() in ("盤中", "盤前試撮") and st.toggle("顯示盤中即時價（分數仍是昨天收盤後算的）", value=True, key=f"cmp_live_{h}"):
        try:
            live_q, _ = quotes_for([t for t in view["ticker"] if t in TIDX])
        except Exception:  # noqa: BLE001
            live_q = None
    rows, q60 = [], lens_curves()
    for _, r in view.iterrows():
        t = r["ticker"]
        if t not in TIDX:
            continue
        j = TIDX[t]
        good, bad = CP.reasons(r, fams)
        why = "、".join(f"{CP.FAM_ZH[f]} {r[f]:.0f}" for f in good)
        why += (f"｜<span style='color:var(--muted)'>弱：{CP.FAM_ZH[bad[0]]} {r[bad[0]]:.0f}</span>" if bad else "")
        px, ch = last_close(j)
        if live_q is not None and len(live_q):
            try:
                bq = now_quote(t, None, live_q)
                if bq.get("live"):
                    px, ch = bq["px"], bq["chg"]
            except Exception:  # noqa: BLE001
                pass
        sc = float(r["score"])
        dl = r.get("delta")
        rows.append({"rank": int(r["rank"]), "t": t, "name": NAMES[j], "sector": SECTORS[j], "score": sc, "pass": sc >= T, "delta": float(dl) if ui.ok(dl) else None, "trend": RD.trend(q60[:, j]) or "<div></div>", "bars": fam_bars(r, fams, CP.FAM_ZH, CP.FAM_COLOR, w=132, h=26),
                     "why": why or "沒有特別突出的族", "tags": comp_tags(t, model, mat), "px": ui.price(px) if ui.ok(px) else "–", "r1": ch})
    st.markdown(f"<div style='margin:4px 0 8px'>{fam_legend(fams, CP.FAM_ZH, CP.FAM_COLOR)}</div>" + SV.ranks(rows, T), unsafe_allow_html=True)
    st.caption("綜合分＝各族在全市場的百分位，依權重加總（0～100）；各族分數 100＝全市場最好。5 日變化＝與上一個訊號日（5 個交易日前）比。"
               "只含 20 日均成交金額 ≥ 1,000 萬元的股票。分數是研究參考，不是買賣指令。")
    with st.expander(f"{HZ[h]}綜合分準不準？門檻怎麼來的（歷史驗證）", expanded=False):
        comp_valid_block(h, o)


def comp_valid_block(h: str, o: dict):
    import plotly.graph_objects as go
    from kosto import composite as CP
    from kosto.charts import THEME
    if not o.get("table"):
        st.info("驗證要等每日研究（GitHub Actions）跑完綜合分才會有；現在顯示的是備援計算的排名。")
        return
    v, c = o["valid"], o.get("cmp") or {}
    T = int(o["T"])
    tb = {r["T"]: r for r in o["table"]}
    b = tb.get(T, {})
    st.markdown("<div class='kq-hgrid' style='margin-bottom:8px'>"
                + ui.kpi("權重候選（開發期 IC）", f"{o['mode']}", f"C1 {o['ic_dev'].get('C1', np.nan):.3f}｜C2 {o['ic_dev'].get('C2', np.nan):.3f}", "#2552aa")
                + ui.kpi("選出的門檻", f"{T} 分", f"平均每天 {b.get('n_avg', np.nan):.0f} 檔", "var(--warn)")
                + ui.kpi("歷史留出期（扣成本）", ui.pct(v["hold"]["mean"], 2), f"t={ui.num(v['hold']['t'], 1)}｜{v.get('hold_from', '')} 起",
                         ui.color_of(v["hold"]["mean"]))
                + ui.kpi("分數越高越好嗎", ui.num(v.get("mono"), 2), "十分組等級相關（≥0.8 才算）", "var(--ok)" if (v.get("mono") or 0) >= 0.8 else "var(--muted)")
                + ui.kpi("判定", "通過" if v.get("pass") else "未通過", "三項全過才通過", "var(--ok)" if v.get("pass") else "var(--muted)")
                + "</div>", unsafe_allow_html=True)
    rows = [[f"<b>{r['T']}</b>" + (" ★" if r["T"] == T else ""), ui.num(r["n_avg"], 0), ui.pct(r["dev_gross"], 2, color=True), ui.pct(r["dev"], 2, color=True),
             ui.num(r["dev_t"], 1), ui.pct(r["dev_hit"], 0, sign=False), ui.pct(r["hold"], 2, color=True), ui.num(r["hold_t"], 1),
             ui.pct(r["hold_hit"], 0, sign=False)] for r in o["table"]]
    st.markdown(ui.table(["門檻", "平均檔數", "開發期（未扣）", "開發期（扣成本）", "t", "勝率", "歷史留出（扣成本）", "t", "勝率"], rows), unsafe_allow_html=True)
    BG, GRID, TXT, MUTED = THEME[bool(DARK)]
    d = np.array(o["deciles"], float) * 100
    fig = go.Figure(go.Bar(x=[f"{k + 1}" for k in range(10)], y=d, marker_color=np.where(d >= 0, ui.UP, ui.DOWN), marker_line_width=0,
                           hovertemplate="第 %{x} 組　%{y:+.2f}%<extra></extra>"))
    fig.update_layout(height=230, margin=dict(l=8, r=30, t=30, b=24), paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=TXT, size=12),
                      title=dict(text=f"依分數分 10 組（1＝最低、10＝最高）：持有 {o['H']} 天比全市場平均多幾 %", font=dict(size=12), x=0),
                      yaxis=dict(side="right", gridcolor=GRID, ticksuffix="%"), xaxis=dict(showgrid=False))
    st.plotly_chart(fig, width="stretch", theme=None, key=f"cmp_dec_{h}", config={"displaylogo": False, "displayModeBar": False})
    dm, hm, dc, hc = c.get("dev_main") or {}, c.get("hold_main") or {}, c.get("dev_comp") or {}, c.get("hold_comp") or {}
    st.markdown(ui.panel("和正式模型比（同一批訊號日，未扣成本）", ui.table(
        ["", "開發期平均超額", "t", "勝率", "歷史留出平均超額", "t", "勝率"],
        [[f"綜合分 ≥ {T}", ui.pct(dc.get("mean"), 2, color=True), ui.num(dc.get("t"), 1), ui.pct(dc.get("hit"), 0, sign=False),
          ui.pct(hc.get("mean"), 2, color=True), ui.num(hc.get("t"), 1), ui.pct(hc.get("hit"), 0, sign=False)],
         ["正式模型名單", ui.pct(dm.get("mean"), 2, color=True), ui.num(dm.get("t"), 1), ui.pct(dm.get("hit"), 0, sign=False),
          ui.pct(hm.get("mean"), 2, color=True), ui.num(hm.get("t"), 1), ui.pct(hm.get("hit"), 0, sign=False)]], left=(0,))
        + f"<div class='kq-muted'>超額＝名單平均報酬 − 同一天全部可交易股票平均。兩者每期超額的相關 {ui.num(c.get('corr'), 2)}"
          "（越低代表兩種方法選到的股票越不一樣，可以互補）。正式模型名單只取 8 檔、綜合分名單檔數較多，波動不同。</div>"), unsafe_allow_html=True)
    fi = o.get("fam_ic") or {}
    w = o.get("weights") or {}
    st.markdown(ui.panel("各族的預測力（IC：分數和之後報酬的等級相關，越大越好）", ui.table(
        ["族", "因子數", "開發期 IC", "歷史留出 IC", "目前權重"],
        [[f"<span style='color:{CP.FAM_COLOR.get(f)}'>■</span> {ui.esc(CP.FAM_ZH.get(f, f))}", str((o.get("fam_n") or {}).get(f, "")),
          ui.num(fi.get(f, {}).get("dev"), 3), ui.num(fi.get(f, {}).get("hold"), 3), ui.pct(w.get(f), 0, sign=False)] for f in o.get("fams", [])],
        left=(0,))), unsafe_allow_html=True)
    wr = [r for r in ((RES or {}).get("watch") or {}).get("rows", []) if r.get("key") in ("W15", "W16") and r.get("h") == h]
    if wr:
        st.markdown(ui.panel("影子模型：同母池、同取前 8 名，只把權重換成綜合分（前瞻 120 個交易日才判定）", ui.table(
            ["影子模型", "前瞻天數", "累積報酬", "現行模型", "差距", "開發期超額差", "狀態"],
            [[ui.esc(r["name"]), str(r.get("days", 0)), ui.pct(r.get("ret_var"), 1, color=True), ui.pct(r.get("ret_base"), 1, color=True),
              ui.pct(r.get("d_ret"), 1, color=True), ui.pct(r.get("dev_d_excess"), 1, color=True), ui.esc(r.get("status_zh", ""))] for r in wr],
            left=(0, 6))), unsafe_allow_html=True)
    lg = ((RES or {}).get("auto") or {}).get("composite_log") or []
    if lg:
        try:
            from kosto import livecheck as LC
            s1 = LC.list_stats(B, lg).get(h) or {}
            st.caption(f"前瞻紀錄（{CP.FORWARD_FROM} 起每天記下 ≥ 門檻的前 15 檔）：{s1.get('n', 0)} 份，已到期 {s1.get('matured', 0)} 份"
                       + (f"，兩邊都扣成本平均比 0050 {s1['m_net']:+.2%}" if ui.ok(s1.get("m_net")) else "，還沒有到期的名單"))
        except Exception:  # noqa: BLE001
            pass
    st.caption("規則在看到結果之前寫好（docs/v3.44_composite_protocol.md）：門檻只用開發期選、歷史留出期只報告；"
               "通過＝歷史留出扣成本超額 > 0、t ≥ 1、十分組相關 ≥ 0.8。要換掉正式模型只能走影子模型前瞻 120 個交易日。")


# ================================================================== v3.48 綜合分決策層（kosto/compdecide.py；docs/v3.48_protocol.md）
@st.cache_data(show_spinner="整理今日決策（最多 3 檔或空手）…", max_entries=2)
def decide_fallback(bid) -> dict:
    """每日研究還沒有決策層時：示範或小資料包直接算（含驗證）；正式全市場資料等每日研究算好。"""
    from kosto import compdecide as CD
    try:
        if B.meta.get("synthetic") or len(B.tickers) <= 400:
            return CD.run(B, RES)
    except Exception:  # noqa: BLE001
        pass
    return {}


def decide_get() -> dict:
    d = (RES or {}).get("decide") or {}
    if d and any(isinstance(d.get(h), dict) and d[h].get("today") for h in HZ):
        return d
    return decide_fallback(BID) if "R" in B.a else {}


def _fmt_px(x) -> str:
    return ui.price(x) if ui.ok(x) else "–"


def decide_card(r: dict, o: dict, model: dict) -> str:
    """入選股卡片（v3.57.0 重畫）：分數與名次、有刻度的 60 日走勢、八族長條、價位階梯（跌 7%、月線、收盤、追價上限）。"""
    from kosto import composite as CP
    t = r["ticker"]
    j = TIDX.get(t)
    ks = (screens_latest(BID).get("by_stock") or {}).get(t, [])
    strat, bear = [SV.name(k) for k in ks if k.startswith("s_k_")], [SV.name(k) for k in ks if SC.SCREENS[k][1] == "bear"]
    tags = [ui.tag("多重確認", "g")] if (strat or model.get(t)) and not bear else [ui.tag(f"有偏空線型：{bear[0]}", "gold")] if bear else [ui.tag("缺策略或模型確認")]
    tags += [ui.tag(f"策略・{x}", "gold") for x in strat[:1]] + [ui.tag(HZ[x]) for x in model.get(t, [])]
    px, chg = last_close(j) if j is not None else (r.get("price"), np.nan)
    win = None
    if j is not None and "q_days" in B.meta:
        y = lens_curves()[:, j]
        win = RD.window(B.meta["q_days"][-len(y):], y, bench_curve(BID))
    if data_wait():
        note, pr = "追價上限、停損參考", "<p class='kq-muted keep'>不給價位，等今天定版。</p>"
    elif paused():
        note, pr = "追價上限、停損參考", "<p class='kq-muted keep'>資料過期，暫停。</p>"
    else:
        note = "追價上限（次日開盤）與停損參考"
        pr = SV.ladders(r.get("price"), r.get("stop_7"), r.get("stop_ma20"), r.get("ceiling")) + f"<p class='kq-muted keep' style='font-size:12.5px'>60 日線 {_fmt_px(r.get('ma60'))}，離月線 {ui.pct(r.get('bias20'), 1)}</p>"
    return SV.score_card({"t": t, "name": NAMES[j] if j is not None else r.get("name", t), "sector": SECTORS[j] if j is not None else "", "score": r["score"], "rank": r.get("rank"), "px": ui.price(px) if ui.ok(px) else "–", "r1": chg, "tags": "".join(tags),
                          "chart": SV.small_chart(win), "fam": SV.families(r.get("fam") or {}, CP.FAM_ZH, CP.FAM_COLOR), "prices": pr, "note": note})


def decide_section(h: str):
    """今日決策（3.48）：最多 3 檔或空手；入選股用原本的技術面卡片＋決策細節；接近但未入選的列出排除原因。"""
    d = decide_get()
    o = d.get(h) if d else None
    if not o or o.get("error") or not o.get("today"):
        tp = top_picks_html(h)
        if tp:
            st.markdown(tp, unsafe_allow_html=True)
        if o and o.get("error"):
            st.caption("今日決策暫時無法計算：" + str(o["error"])[:120])
        return
    from kosto import kite as KT
    t = o["today"]
    model = {}
    for hh in HZ:
        try:
            for p_ in latest(hh)["picks"]:
                model.setdefault(p_["ticker"], []).append(hh)
        except Exception:  # noqa: BLE001
            continue
    hb = o["hold"]
    if o.get("pass"):
        status = f"<span class='kq-tt up'>決策規則驗證通過（歷史留出 {hb['n']} 批、保守估計 {ui.pct(hb.get('lower'), 2)}）</span>"
    elif not o.get("calibrated"):
        status = "<span class='kq-tt' style='color:var(--muted);border-color:var(--muted)'>門檻未校準（用 65 分觀察值）：名單只當研究參考</span>"
    else:
        status = (f"<span class='kq-tt' style='color:var(--muted);border-color:var(--muted)'>歷史留出未通過（{hb['n']} 批）"
                  f"{'：' + o['long_note'] if o.get('long_note') else ''}：名單只當研究參考</span>")
    wind = d.get("wind") or ""
    wb = "大盤" + KT.chip(wind) if wind else ""
    g1 = o.get("g1") or {}
    gtxt = ("風度閘門已採用：大盤無風時空手" if g1.get("adopted") else "風度閘門未通過驗證：只當提示") if g1.get("has_wind") else ""
    st.markdown(f"<div class='kq-tc'><div style='display:flex;flex-wrap:wrap;gap:8px;align-items:center'>"
                f"<b style='font-size:16px;color:var(--strong)'>{f'{data_day(B):%m/%d} 當時的決策（回顧）' if paused() else '今日決策'}｜{HZ[h]}</b>{wb}{status}"
                f"<span class='kq-muted'>資料日 {ui.esc(t['date'])}（收盤後）｜門檻 {o['T']} 分｜最多 3 檔，沒有合適的就空手</span></div>"
                f"<div class='kq-muted' style='margin-top:4px;font-size:12px'>綜合分排名不變；入選還要通過合格檢查：60 日線以上、20 日波動 ≤ 5.5%、"
                f"沒有超出追價上限、當日漲跌 < 9.5%、股價 ≥ 10 元。次日開盤跳空 ≥ 3.5% 或超過追價上限就不追（保留現金）。"
                f"{('｜' + gtxt) if gtxt else ''}</div></div>", unsafe_allow_html=True)
    rows = {r["ticker"]: r for r in t["rows"]}
    if not t["picks"]:
        why = "大盤無風，依已驗證的風度閘門空手。" if t.get("gated") else "沒有同時達到門檻又通過合格檢查的股票。"
        near = [r for r in t["rows"] if not r["pick"]][:4]
        st.markdown("<div class='kq-verdict'><b style='font-size:16px'>" + (f"{data_day(B):%m/%d} 當時是空手。" if paused() else "今天可以空手。") + "</b>　" + ui.esc(why)
                    + ("<br><span class='kq-muted'>最接近的：" + "、".join(f"{ui.esc(r['name'] or r['ticker'])} {r['score']:.1f}（{ui.esc(r['state'])}）"
                                                              for r in near) + "</span>" if near else "") + "</div>", unsafe_allow_html=True)
    else:
        st.markdown("<ol class='sv-c'>" + "".join(decide_card(rows[x], o, model) for x in t["picks"]) + "</ol>", unsafe_allow_html=True)
    wait = [r for r in t["rows"] if not r["pick"]][:8]
    if wait:
        tr = [[f"<b>{r.get('rank') or '–'}</b>", f"<a href='./stock?s={r['ticker']}' target='_self' style='text-decoration:none;white-space:nowrap'>"
               f"<span class='cd'>{r['ticker']}</span><span class='nm'>{ui.esc(r.get('name') or '')}</span></a>",
               f"<b style='color:{comp_color(r['score'], o['T'])}'>{r['score']:.1f}</b>", ui.esc(r["state"]),
               _fmt_px(r.get("price")), *([] if paused() else [_fmt_px(r.get("ceiling"))]), _fmt_px(r.get("ma60")), ui.pct(r.get("vol"), 1, sign=False)] for r in wait]      # v3.50.0 過期時不留追價上限
        st.markdown(KY.fold(ui.table(["名次", "股票", "綜合分", "原因", "收盤", *([] if paused() else ["追價上限"]), "60 日線", "20 日波動"], tr, left=(1, 3)), f"高分但這次不選的 {len(tr)} 檔（原因" + (f"；{data_day(B):%m/%d} 當時" if paused() else "") + "）"), unsafe_allow_html=True)
    with st.expander(f"{HZ[h]}今日決策的規則準不準（不重疊批次、扣成本、成交檢查）"):
        decide_valid_block(h, o, d)


def decide_valid_block(h: str, o: dict, d: dict):
    hb, eq, lg = o["hold"], o.get("eq") or {}, o.get("legacy") or {}
    st.markdown("<div class='kq-hgrid' style='margin-bottom:8px'>"
                + ui.kpi("門檻", f"{o['T']} 分", "開發期入選" if o.get("calibrated") else "未校準（固定 65）", "var(--warn)")
                + ui.kpi("歷史留出批次", f"{hb['n']}", f"{o.get('hold_from', '')} 起｜至少 12 批", "#2552aa")
                + ui.kpi("歷史留出費後超額", ui.pct(hb.get("mean"), 2), f"保守估計 {ui.pct(hb.get('lower'), 2)}", ui.color_of(hb.get("mean")))
                + ui.kpi("成交率", ui.pct(hb.get("fill"), 0, sign=False), "跳空或超過追價上限＝沒買到", "var(--muted)")
                + ui.kpi("判定", "通過" if o.get("pass") else "未通過", o.get("long_note") or "六項條件全過才通過",
                         "var(--ok)" if o.get("pass") else "var(--muted)") + "</div>", unsafe_allow_html=True)
    rows = [[f"<b>{r['T']}</b>" + (" ★" if r["T"] == o["T"] else ""), str(r["n"]), str(r["empty"]), ui.pct(r.get("net"), 2, color=True),
             ui.pct(r.get("mean"), 2, color=True), ui.pct(r.get("lower"), 2, color=True), ui.pct(r.get("stress"), 2, color=True),
             ui.pct(r.get("fill"), 0, sign=False), ui.pct(r.get("maxdd"), 1, color=True), "✓" if r.get("ok") else "–"] for r in o["table"]]
    st.markdown(ui.panel("開發期：五種門檻（只在這一段選）", ui.table(
        ["門檻", "有選股批次", "空手批次", "費後報酬", "費後超額", "保守估計", "雙倍成本超額", "成交率", "批次回撤", "合格"], rows)), unsafe_allow_html=True)
    g = o.get("g1") or {}
    cmp_rows = [["今日決策（3 檔＋合格＋成交檢查）", str(hb["n"]), ui.pct(hb.get("mean"), 2, color=True), ui.pct(hb.get("lower"), 2, color=True)],
                ["族等權（C2）同規則", str(eq.get("n", 0)), ui.pct(eq.get("mean"), 2, color=True), ui.pct(eq.get("lower"), 2, color=True)],
                ["v3.44 規則（≥ 門檻前 15 檔、不檢查成交）", str(lg.get("n", 0)), ui.pct(lg.get("mean"), 2, color=True), ui.pct(lg.get("lower"), 2, color=True)]]
    if g.get("has_wind"):
        gh = g.get("hold") or {}
        cmp_rows.append(["候選 G1：大盤無風就空手", str(gh.get("n", 0)), ui.pct(gh.get("mean"), 2, color=True), ui.pct(gh.get("lower"), 2, color=True)])
    st.markdown(ui.panel("歷史留出（最後 12 個月）：和其他做法比", ui.table(["做法", "有選股批次", "費後超額", "保守估計"], cmp_rows, left=(0,))
                         + "<div class='kq-muted'>超額＝名單費後報酬 − 同一天流動性合格股票等權（未扣成本）。v3.44 規則沒有排除開盤漲停買不到，數字會偏高。</div>"),
                unsafe_allow_html=True)
    fw = (d.get("forward") or {}).get(h) or {}
    if fw:
        st.caption(f"前瞻紀錄（{o.get('today', {}).get('date', '')}；2026-12-16 起每天只收第一次）：{fw.get('records', 0)} 筆、"
                   f"不重疊且已到期 {fw.get('n', 0)} 批" + (f"，平均費後超額 {fw['mean']:+.2%}" if ui.ok(fw.get("mean")) else "，還沒有到期的批次"))
    st.caption("規則在看到結果之前寫好（docs/v3.48_protocol.md）：次日開盤進場、第 H＋1 日開盤出場；跳空 ≥ 3.5%、≤ −9% 或超過追價上限不成交，"
               "保留現金不遞補；出場日開盤跌停保守多扣 10%；成本約 0.67%，另報雙倍成本。通過＝批次 ≥ 12、費後報酬 > 0、保守估計 > 0、"
               "雙倍成本超額 > 0、批次回撤 ≥ −20%、成交率 ≥ 75%。")
    safe_block("決策層 3.49.1 對照", lambda: decide3491_block(h))


@st.cache_data(show_spinner="計算決策層 3.49.1 修正版…", max_entries=2)
def decide3491_fallback(bid) -> dict:
    from kosto import compdecide as CD
    try:
        if B.meta.get("synthetic") or len(B.tickers) <= 400:
            return CD.run(B, RES, rules=CD.R3491)
    except Exception:  # noqa: BLE001
        pass
    return {}


def decide3491_block(h: str):
    """v3.49.1 同儕審查 R-08：保守估計改 t 分布＋5 個門檻 Bonferroni、出場跌停改順延、G1 失效停用、雙向跳空對照。"""
    d = (RES or {}).get("decide3491") or (decide3491_fallback(BID) if "R" in B.a else {})
    o = (d or {}).get(h) or {}
    if not o or o.get("error"):
        return
    hb, sg = o.get("hold") or {}, o.get("sym_gap") or {}
    lm = o.get("lcb_mult") or {}
    rows = [["門檻", f"{o['T']} 分" + ("" if o.get("calibrated") else "（未校準）")],
            ["保守估計倍數", f"批次 8 時 {lm.get('dev_n8', '–')}、30 時 {lm.get('dev_n30', '–')}（3.48 固定 2.6）"],
            ["歷史留出費後超額／保守估計", f"{ui.pct(hb.get('mean'), 2)}／{ui.pct(hb.get('lower'), 2)}（{hb.get('n', 0)} 批）"],
            ["判定", "通過" if o.get("pass") else "未通過"],
            ["雙向跳空對照（開盤跌 3.5% 以上也不買）", f"{ui.pct(sg.get('mean'), 2)}（{sg.get('n', 0)} 批；只報告）"],
            ["G1 風度閘門", ("已採用" if (o.get("g1") or {}).get("adopted") else "未採用") + ("；前瞻效果為負已停用" if (o.get("g1") or {}).get("stopped") else "")]]
    fw = (d.get("forward") or {}).get(h) or {}
    if fw:
        rows.append(["前瞻（2026-12-21 起）", f"{fw.get('records', 0)} 筆、不重疊已到期 {fw.get('n', 0)} 批"])
    today = o.get("today") or {}
    rows.append(["今日名單", "、".join(today.get("picks") or []) or "空手"])
    st.markdown(ui.panel("決策層 3.49.1 修正版（同儕審查；與上方 3.48 並列對照）", ui.table(["項目", "內容"], [[a, ui.esc(b)] for a, b in rows], left=(0, 1))
                         + "<div class='kq-muted'>修正：保守估計＝平均 − t(1 − 0.5%／5, n − 1) × 標準誤（小樣本尾端＋5 個門檻多重校正）；出場日開盤跌停改為順延到"
                           "第一個沒跌停的開盤賣出（與正式模型相同），不再假設多扣 10%；G1 採用後前瞻 ≥ 12 批效果為負就停用。docs/v3.49.1_protocol.md</div>"),
                unsafe_allow_html=True)


@st.cache_data(show_spinner=False, max_entries=2)
def comp_us_fallback(asof: str) -> dict:
    """舊的美股資料包沒有綜合分時：用資料包裡近 300 天的資料算最新排名（不含驗證）。"""
    UB = us_bundle_quick()
    if UB is None:
        return {}
    from kosto.us import composite as UC
    from kosto.us import engine as UE2
    tk = UB["tickers"]
    m = UE2.mask(UB, "all").reindex(tk).fillna(False).to_numpy()
    C = UB["C"][tk].astype(float)
    U = pd.DataFrame(np.broadcast_to(m, C.shape), index=C.index, columns=tk)
    out = UC.build(C, UB["V"][tk].astype(float), U)
    out["valid"] = {}
    out["etf"] = UC.etf_build(UB["C"].astype(float), UB.get("etfs") or [])
    return out


def comp_us_section(h: str):
    from kosto.us import composite as UC
    UB = us_bundle_quick()
    if UB is None:
        st.info("美股資料包還沒準備好：請先打開「美股選股」頁（第一次會自己建立，約 1～2 分鐘），再回來這裡。")
        return
    comp = UB.get("composite") or {}
    if not comp.get("latest"):
        comp = comp_us_fallback(UB["asof"])
    if not comp.get("latest"):
        st.info("美股綜合分暫時算不出來。")
        return
    df = comp["latest"][h].copy()
    T = int(comp.get("T", UC.T))
    fams = [f for f in UC.HZ_FAMS[h] if f in df.columns]
    clk = UD.market_clock()
    live = False
    if clk["phase"] == "regular" and st.toggle("盤中即時重算（用即時價重算價量因子）", value=True, key=f"cmp_us_live_{h}"):
        cands = tuple(df.head(80).index)
        q, _ = us_quotes(cands, us_slot(True))
        if len(q):
            prices = {t: float(r["price"]) for t, r in q.iterrows() if ui.ok(r.get("price"))}
            try:
                df = UC.live(UB, prices, h)
                live = True
            except Exception:  # noqa: BLE001
                pass
    info = UB.get("info")
    w = comp.get("hz_w", UC.HZ_W).get(h, {})
    st.markdown(f"<div class='kq-tc'><b style='font-size:15px;color:var(--strong)'>美股{HZ[h]}綜合分</b> "
                f"<span class='kq-muted'>{'盤中即時重算' if live else '資料日 ' + ui.esc(UB['asof']) + '（美股收盤後）'}｜{len(df):,} 檔｜≥ {T} 分 {int(df['pass'].sum())} 檔</span>"
                + weight_bar(w, UC.FAM_ZH, {"mom": "#2552aa", "trend": "#ba7f14", "risk": "#6a86ea", "rev": "#229d91"})
                + "<div class='kq-muted' style='font-size:12px'>只有價量資料（免費來源沒有可靠的財報歷史），權重固定、不擬合</div></div>",
                unsafe_allow_html=True)
    n = st.selectbox("顯示", [10, 30, 50, 100], index=0, format_func=lambda x: f"前 {x} 名", key=f"cmp_us_n_{h}")
    colors = {"mom": "#2552aa", "trend": "#ba7f14", "risk": "#6a86ea", "rev": "#229d91"}
    rows = []
    for t, r in df.head(int(n)).iterrows():
        zh = ""
        if info is not None and t in info.index:
            zh = str(info.at[t, "zh"] if "zh" in info and isinstance(info.at[t, "zh"], str) else info.at[t, "name_en"] if "name_en" in info else "")
        sc = float(r["score"])
        ch = r.get("live_chg") if live else (UB["summary"].at[t, "r1"] if t in UB["summary"].index else np.nan)
        rows.append([f"<b>{int(r['rank'])}</b>", f"<span class='cd'>{ui.esc(t)}</span><span class='nm'>{ui.esc(zh[:16])}</span>",
                     f"<b style='font-size:15px;color:{comp_color(sc, T)}'>{sc:.1f}</b>",
                     (f"<span style='color:{ui.color_of(r.get('delta'))}'>{r['delta']:+.1f}</span>" if ui.ok(r.get("delta")) else "–"),
                     fam_bars(r, fams, UC.FAM_ZH, colors, w=70), ui.pct(ch, 2, color=True)])
    st.markdown(f"<div style='margin:4px 0'>{fam_legend(fams, UC.FAM_ZH, colors)}</div>", unsafe_allow_html=True)
    st.markdown(ui.table(["名次", "股票", "綜合分", "5 日變化", "各族分數", "今日漲跌" if live else "最新一天漲跌"], rows, left=(1,)), unsafe_allow_html=True)
    vv = (comp.get("valid") or {}).get(h) or {}
    with st.expander("美股綜合分驗證（描述性：樣本短、母池是現在的成分股）"):
        if not vv or not vv.get("lists"):
            st.info("美股資料包要在 v3.44 以後重建一次，才會有驗證數字（每天美股收盤後自動更新）。")
        else:
            st.markdown(ui.table(["期間", "名單數", "門檻 70 名單平均超額", "t", "勝率", "平均檔數", "十分組相關"],
                                 [[f"{vv['from']}～{vv['to']}", str(vv["lists"]), ui.pct(vv["ex"], 2, color=True), ui.num(vv["t"], 1),
                                   ui.pct(vv["hit"], 0, sign=False), ui.num(vv["n_avg"], 0), ui.num(vv["mono"], 2)]]), unsafe_allow_html=True)
            st.caption("美股資料包只有約 2 年日線、扣掉一年暖機後只剩約一年；母池是現在的成分股（倖存者偏差）。數字只描述，不用來選門檻。")
    et = comp.get("etf")
    if et is not None and len(et):
        with st.expander("美股 ETF 綜合分（動能、趨勢、穩健三族等權）"):
            st.markdown(ui.table(["名次", "ETF", "綜合分", "動能", "趨勢", "穩健", "近 3 月", "近 1 年"],
                                 [[str(int(r["rank"])), f"<span class='cd'>{ui.esc(t)}</span>", f"<b>{r['score']:.0f}</b>", f"{r['mom']:.0f}",
                                   f"{r['trend']:.0f}", f"{r['risk']:.0f}", ui.pct(r.get("r63"), 1, color=True), ui.pct(r.get("r252"), 1, color=True)]
                                  for t, r in et.head(25).iterrows()], left=(1,)), unsafe_allow_html=True)


@st.cache_data(show_spinner="計算 ETF 綜合分…", max_entries=2)
def comp_etf_data(bid) -> dict:
    from kosto import etfscore as ES
    out = {}
    for h in ("short", "mid", "long"):
        try:
            out[h] = {"latest": ES.latest(B, h), "valid": ES.validate(B, h)}
        except Exception as e:  # noqa: BLE001
            out[h] = {"error": str(e)}
    return out


def comp_etf_section(h: str):
    from kosto import etfscore as ES
    d = comp_etf_data(BID).get(h) or {}
    df = d.get("latest")
    if df is None or not len(df):
        st.info("ETF 資料要等每日研究更新後才有。")
        return
    cats = [c for c in ES.CATS if (df["cat"] == c).any()]
    cat = st.segmented_control("類別", cats, default=cats[0], key=f"cmp_etf_cat_{h}") or cats[0]
    x = df[df["cat"] == cat]
    fams = [f for f in ("mom", "trend", "risk", "inc") if f in ES.W[h] and x[f].notna().any()]
    colors = {"mom": "#2552aa", "trend": "#ba7f14", "risk": "#6a86ea", "inc": "#229d91"}
    st.markdown(f"<div class='kq-tc'><b style='font-size:15px;color:var(--strong)'>{cat} ETF｜{HZ[h]}綜合分</b> "
                f"<span class='kq-muted'>ETF 的{HZ[h].split('(')[0].split('（')[0]}＝持有 <b>{ES.H[h]}</b> 個交易日（和個股的 {H_DAYS[h]} 日不同）｜同類 {len(x)} 檔各自排名｜資料日 {ui.esc(B.meta.get('etf_asof', ''))}</span>"
                + weight_bar({k: v for k, v in ES.W[h].items() if k in fams}, ES.FAM_ZH, colors)
                + "<div class='kq-muted' style='font-size:12px'>含息報酬；上市滿 1 年、日均成交額 ≥ 500 萬元；權重固定、不擬合</div></div>",
                unsafe_allow_html=True)
    lt = {}
    if cat in ("市值型", "台股配息", "台股主題", "主動式") and st.toggle("加算「成分股綜合分」（依持股權重平均中線綜合分；要抓持股，前 10 檔約 10 秒）",
                                                                 value=False, key=f"cmp_etf_lt_{h}"):
        comp = comp_get("mid").get("latest")
        day = f"{now_tpe():%Y%m%d}"
        for t in x.head(10).index:
            try:
                hd = etf_holdings(t, day)
                rws = hd.get("rows")
                if rws is not None and len(rws):
                    lt[t] = ES.look_through(rws.rename(columns={"code": "ticker"}).to_dict("records"), comp)
            except Exception:  # noqa: BLE001
                continue
    rows = []
    for t, r in x.iterrows():
        l_ = lt.get(t) or {}
        rows.append([f"<b>{int(r['rank'])}</b>", f"<span class='cd'>{ui.esc(t)}</span><span class='nm'>{ui.esc(str(r.get('name', ''))[:14])}</span>",
                     f"<b style='font-size:15px;color:{comp_color(r['score'])}'>{r['score']:.1f}</b>",
                     fam_bars(r, fams, ES.FAM_ZH, colors, w=64), ui.pct(r.get("1月"), 1, color=True), ui.pct(r.get("1年"), 1, color=True),
                     ui.pct(r.get("殖利率"), 1, sign=False) if ui.ok(r.get("殖利率")) and r.get("殖利率") > 0 else "–",
                     ui.pct(r.get("最大回撤"), 0), (f"{l_['score']:.0f}<span class='sub'>（涵蓋 {l_['cover']:.0%}）</span>" if l_.get("score") else "–")])
    st.markdown(f"<div style='margin:4px 0'>{fam_legend(fams, ES.FAM_ZH, colors)}</div>", unsafe_allow_html=True)
    st.markdown(ui.table(["名次", "ETF", "綜合分", "各族", "近 1 月", "近 1 年", "殖利率", "最大回撤", "成分股綜合分"], rows[:40], left=(1,)),
                unsafe_allow_html=True)
    vv = d.get("valid") or {}
    with st.expander("ETF 綜合分驗證（選出當天就凍結名單，各分類只和同類比）"):
        if not vv or not vv.get("cats"):
            st.info("資料不足，無法驗證。")
        else:
            rng = lambda x: "–" if x is None or not ui.ok(x.get("mean")) else ui.pct(x["mean"], 2, color=True) + (f"（{x['lo']:+.1%}～{x['hi']:+.1%}）" if ui.ok(x.get("lo")) else "（份數不足）")      # noqa: E731
            hit = lambda x: "–" if x is None else (f"{x['hit']:.0%}" if ui.ok(x.get("hit")) else ui.esc(x.get("why_no_hit", "")))                                                          # noqa: E731
            st.markdown(ui.table(["分類", "名單數（不重疊）", "比同類平均", "勝率", "無法估值席次→再跌 20%", "比 0050", "勝率"],
                                 [[ui.esc(c), f"{x['lists']}（{x['vs_peer']['independent']}）", rng(x["vs_peer"]), hit(x["vs_peer"]),
                                   "無" if not x["unknown"] else f"{x['unknown']} 席 → {x['vs_peer_low']:+.2%}", rng(x["vs_0050"]) if x["vs_0050"] else "不適用", hit(x["vs_0050"]) if x["vs_0050"] else "–"] for c, x in vv["cats"].items()], left=(0,)), unsafe_allow_html=True)
            st.caption(f"{vv['from']}～{vv['to']}，每 5 個交易日選一次、持有 {vv['H']} 個交易日；{vv['entry']}買、扣來回成本 {vv['cost']:.2%}（費用已反映在淨值，不再扣一次）。括號是 90% 區間。"
                       + (f"含 {vv['dead_included']} 檔已下市的 ETF。" if vv["dead_included"] else "資料裡還沒有已下市的 ETF，成績可能偏樂觀。") + "公式固定、沒有用資料調整，但這段歷史已經看過，只能當參考。")
    if B.meta.get("synthetic"):
        st.caption("（合成示範資料）")


def stock_comp_html(t: str) -> str:
    """個股頁：三個期間的綜合分與名次（研究算好的；沒有就不顯示）。"""
    from kosto import composite as CP
    cells = []
    for h in HZ:
        o = comp_get(h)
        df = o.get("latest")
        if df is None or not len(df):
            continue
        r = df[df["ticker"] == t]
        if r.empty:
            cells.append(f"<div><div class='kq-muted'>{HZ[h]}</div><b>–</b></div>")
            continue
        r = r.iloc[0]
        fams = [f for f in o.get("fams", []) if f in r.index]
        T = int(o.get("T", 70))
        cells.append(f"<div><div class='kq-muted'>{HZ[h]}（第 {int(r['rank'])}／{len(df)} 名）</div>"
                     f"<b style='font-size:20px;color:{comp_color(r['score'], T)}'>{r['score']:.1f}</b> "
                     f"{fam_bars(r, fams, CP.FAM_ZH, CP.FAM_COLOR, w=88, h=22)}</div>")
    if not cells:
        return ""
    return (f"<div class='kq-tc'><div style='font-weight:900;font-size:17px;color:var(--ink);margin-bottom:6px'>綜合分 <span class='kq-muted' style='font-weight:400'>"
            f"基本面・營收・籌碼・技術・國際連動・科斯托蘭尼全部計分（0～100）；點「綜合評分」頁看排名與驗證</span></div>"
            f"<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px'>{''.join(cells)}</div></div>")


def page_score():
    header()
    safe_block("今日風度", wind_strip)
    a1, a2 = st.columns([1.2, 1])
    mk = a1.segmented_control("市場", ["台股", "美股", "ETF"], default="台股", key="cmp_mk") or "台股"
    h = a2.segmented_control("期間", list(HZ), default="mid", format_func=HZ.get, key="cmp_h") or "mid"
    if mk == "台股":
        safe_block("今日決策", decide_section, h)                        # v3.48：最多 3 檔或空手（取代今日精選；資料不足時回到今日精選）
        safe_block("台股綜合分", comp_tw_section, h)
    elif mk == "美股":
        safe_block("美股綜合分", comp_us_section, h)
    else:
        safe_block("ETF 綜合分", comp_etf_section, h)
    with st.expander("綜合分是什麼？和「今日選股」有什麼不同？"):
        st.markdown(ui.bullets([
            "<b>綜合分</b>：把 60 多個因子分成 8 族（動能趨勢、短線技術、穩健低波動、籌碼、營收、獲利估值、國際產業連動、科斯托蘭尼），"
            "每一族看這檔股票在全市場排第幾（百分位），再依權重加總成 0～100 分。分數高＝很多面向同時都好。",
            "<b>權重</b>：每 6 個月用「當時已經知道的」歷史資料估一次（哪一族過去比較準就多一點，但一半固定等權，單族最多 35%），不偷看未來。",
            "<b>門檻</b>：用歷史資料比較 60～80 分幾種門檻，在開發期選最好的，再用最後 12 個月（沒用來選）檢查。",
            "<b>今日選股</b>（正式模型）：只用統計上最強的 5～6 個因子、在固定母池裡取前 8 名，是目前驗證最完整的方法。"
            "綜合分要取代它，必須先當影子模型前瞻 120 個交易日、表現更好才會換。",
            "<b>消息面</b>：重大訊息、新聞沒有可回測的歷史，所以不計分，只在排名旁邊標示「今日重大訊息」。",
            "美股只有價量資料、ETF 用含息報酬，權重固定、不擬合，驗證只當參考。"]), unsafe_allow_html=True)
    st.caption("僅供研究參考，非投資建議；系統不會自動下單。")


# ================================================================== v3.44 線型選股（kosto/screens.py；docs/v3.44_protocol.md）
@st.cache_data(show_spinner="整理今天的線型清單…", max_entries=2)
def screens_latest(bid) -> dict:
    """最新一天每個線型的名單（只用最後約 140 天的日 K，幾秒內算完）。"""
    try:
        return SC.latest(B)
    except Exception:  # noqa: BLE001
        return {}


@st.cache_data(show_spinner="全市場線型回測（第一次約 10～40 秒，之後會記住）…", max_entries=1)
def screens_stats_calc(bid) -> dict:
    try:
        return SC.stats(B)
    except Exception:  # noqa: BLE001
        return {}


def screens_stats() -> dict:
    """每日研究有算就用研究的（RES["screens"]），沒有才在 App 裡算（分批累計，記憶體很小）。"""
    sc = (RES or {}).get("screens") or {}
    if (sc.get("stats") or {}).get("rows"):
        return sc["stats"]
    return screens_stats_calc(BID) if HAS_Q else {}


def screen_backtest_line(row: dict | None, short: bool = False) -> str:
    if not row:
        return "<span class='kq-muted'>回測：資料不足</span>"
    v, col = SC.verdict(row)
    ex, hit, t, n = row.get("ex20"), row.get("hit20"), row.get("t20"), row.get("n20", 0)
    badge = f"<span class='kq-tt' style='color:{col};border-color:{col}'>{v}</span>"
    if not ui.ok(ex):
        return f"<span class='kq-muted'>回測：近兩年只出現 {n:,} 次，樣本不足</span>"
    if short:
        return f"20 日 {ex * 100:+.2f}%｜勝率 {hit * 100:.0f}%｜{badge}"
    return (f"回測（近兩年出現 {n:,} 次；隔天開盤買、抱 20 個交易日）：平均比同一天全市場"
            f"{'多' if ex > 0 else '少'} <b style='color:{ui.color_of(ex)}'>{abs(ex) * 100:.2f}%</b>、"
            f"贏過全市場的比例 {hit * 100:.0f}%、t={t:+.1f} → {badge}")


def _screen_label(k: str, cnt: dict) -> str:
    nm, _, grp, _ = SC.SCREENS[k]
    return f"{'K棒・' if grp == 'K棒型態' else ''}{nm}（{cnt.get(k, 0)}）"


def screen_cards(k: str, members: list, limit: int) -> None:
    L = screens_latest(BID)
    model = {}
    for h in HZ:
        try:
            for p in latest(h)["picks"]:
                model.setdefault(p["ticker"], []).append(h)
        except Exception:  # noqa: BLE001
            continue
    dw = "今日" if RDAY.date() == now_tpe().date() else f"{RDAY:%m/%d} "
    cards = []
    for m in members[:limit]:
        t = m["ticker"]
        j = TIDX.get(t)
        if j is None:
            continue
        try:
            ind = ind_frame(BID, j, "D", True)
            s_ = TC.summary(ind)
            r_ = raw_frame(BID, j).iloc[-1]
            focus = SC.focus_tag(ind, {x: float(r_[x]) for x in ("foreign", "trust", "dealer", "volume") if x in r_})
            chart = TC.trend_svg(ind["close"].to_numpy(float), ind["ma5"].to_numpy(float), ind["ma40"].to_numpy(float),
                                 ind["power"].to_numpy(float), h=58)
        except Exception:  # noqa: BLE001
            continue
        px, chg = last_close(j)
        other = [x for x in L.get("by_stock", {}).get(t, []) if x != k]
        extra = " ".join(ui.tag(HZ[x]) for x in model.get(t, []))
        extra += " ".join(f"<span class='kq-tt {'up' if SC.SCREENS[x][1] == 'bull' else 'dn'}' style='font-size:12px;padding:0 7px'>"
                          f"{ui.esc(SC.SCREENS[x][0])}</span>" for x in other[:2])
        cards.append(TC.watch_card(t, NAMES[j], px, chg, None, s_, href=f"./stock?s={t}", extra=extra.strip(), focus=focus,
                                   live=False, day_word=dw, chart_html=chart))
    if cards:
        st.markdown("<div class='kq-wcs'>" + "".join(cards) + "</div>", unsafe_allow_html=True)


def screen_rows(k: str, members: list) -> list[dict]:
    """今天符合的股票 → 一列一檔（60 日走勢、收盤、當天漲跌、模型名單與其他線型）。"""
    L, q60, model = screens_latest(BID), lens_curves(), {}
    for h in HZ:
        for p in latest(h).get("picks", []):
            model.setdefault(p["ticker"], []).append(h)
    out = []
    for m in members:
        j = TIDX.get(m["ticker"])
        if j is None:
            continue
        px, _ = last_close(j)
        oth = [x for x in L.get("by_stock", {}).get(m["ticker"], []) if x != k]
        tg = "".join(ui.tag(f"{HZ[x].split('(')[0].split('（')[0]}名單", "gold") for x in model.get(m["ticker"], [])) + "".join(f"<span class='tg'>{ui.esc(SV.name(x))}</span>" for x in oth[:2])
        out.append({"t": m["ticker"], "name": NAMES[j], "sector": SECTORS[j], "trend": RD.trend(q60[:, j]) or "<div></div>", "px": ui.price(px) if ui.ok(px) else "–", "r1": m["r1"], "tags": tg})
    return out


def screen_order(side: str) -> list[str]:
    ks = [k for k, v in SC.SCREENS.items() if v[1] == side]
    gs = SC.GROUPS[side]
    return sorted(ks, key=lambda k: gs.index(SC.SCREENS[k][2]) if SC.SCREENS[k][2] in gs else 99)


def screen_funnel(k: str, L: dict) -> str:
    """全部上市櫃 → 成交量夠 → 符合這個線型 → 在模型母池 → 也在今天名單。"""
    v, c = np.nanmean(np.asarray(B.a["Q_V"], float)[-20:], axis=0), np.asarray(B.a["Q_C"], float)[-1]
    me, rk, pk = {m["ticker"] for m in (L.get("members") or {}).get(k) or []}, set(rank_mid_map()), set(picks_all())
    liq = int((np.nan_to_num(v) >= 300).__and__(np.nan_to_num(c) >= 10).sum())
    return SV.funnel([("全部上市櫃", len(B.tickers)), ("成交量夠", max(liq, L["counts"].get(k, 0))), ("符合這個線型", L["counts"].get(k, 0)), ("在模型母池", len(me & rk)), ("也在今天名單", len(me & pk))])


def screens_list_section():
    L = screens_latest(BID)
    if not L or not L.get("members"):
        st.info("需要看盤資料包（日 K）才能整理線型清單。")
        return
    rows, cnt = (screens_stats() or {}).get("rows") or {}, L["counts"]
    q = st.query_params.get("k", "")
    q = q if q in SC.SCREENS else ""
    side = st.segmented_control("方向", ["多方", "空方"], default="空方" if q and SC.SCREENS[q][1] == "bear" else "多方", key="scr_side", label_visibility="collapsed") or "多方"
    sd = "bull" if side == "多方" else "bear"
    keys = screen_order(sd)
    best = sorted(keys, key=lambda k: (cnt.get(k, 0) == 0, SV.ORDER.get(SC.verdict(rows[k])[0], 3) if k in rows else 3, -cnt.get(k, 0)))
    k = q if q in keys else best[0]
    st.markdown(SV.gallery(keys, cnt, rows, k) + SV.detail(k, cnt.get(k, 0), rows.get(k)) + (safe_value(screen_funnel, k, L) or ""), unsafe_allow_html=True)
    if SC.SCREENS[k][2] == "投信":
        st.markdown("<div class='kq-muted keep' style='margin:-4px 0 10px'>主動式 ETF 每天的持股沒有穩定的免費來源，用投信買賣超代替。</div>", unsafe_allow_html=True)
    ms = list(L["members"].get(k) or [])
    if not ms:
        st.markdown(f"<div class='kq-note keep'>今天沒有股票符合「{ui.esc(SV.name(k))}」。</div>", unsafe_allow_html=True)
    else:
        rs = screen_rows(k, ms[:60])
        st.markdown(ui.section(f"今天符合的 {len(ms)} 檔", "跌最多的在前面" if sd == "bear" else "營收年增高的在前面" if k == "s_k_b" else "漲最多的在前面") + SV.matches(rs[:12], sd), unsafe_allow_html=True)
        if len(rs) > 12:
            with st.expander(f"其餘 {len(rs) - 12} 檔" + (f"（共 {len(ms)} 檔，只列前 60 檔）" if len(ms) > 60 else "")):
                st.markdown(SV.matches(rs[12:], sd), unsafe_allow_html=True)
        with st.expander("看技術面卡片：均線、多空力道、KD、焦點"):
            screen_cards(k, ms, 12)
    st.caption(f"資料到 {L.get('date', '')} 收盤。股票池：20 日均量 300 張以上、股價 10 元以上。線型清單只是看盤參考，不進選股模型。")


def screens_fig(rows: list, h_: int = 20):
    import plotly.graph_objects as go
    from kosto.charts import THEME
    BG, GRID, TXT, MUTED = THEME[bool(DARK)]
    rs = [r for r in rows if ui.ok(r.get(f"ex{h_}"))]
    rs.sort(key=lambda r: r[f"ex{h_}"])
    cols = [SC.verdict(r, h_)[1] for r in rs]
    fig = go.Figure(go.Bar(y=[r["name"] for r in rs], x=[r[f"ex{h_}"] * 100 for r in rs], orientation="h", marker_color=cols,
                           marker_line_width=0, text=[f"{r[f'ex{h_}'] * 100:+.2f}%" for r in rs], textposition="outside",
                           customdata=[[r[f"n{h_}"], r.get(f"t{h_}", np.nan)] for r in rs],
                           hovertemplate="%{y}　%{x:+.2f}%｜%{customdata[0]:,} 次｜t=%{customdata[1]:.1f}<extra></extra>"))
    fig.update_layout(height=max(220, 24 * len(rs) + 60), margin=dict(l=8, r=40, t=30, b=20), paper_bgcolor=BG, plot_bgcolor=BG,
                      font=dict(color=TXT, size=12), title=dict(text=f"出現之後 {h_} 個交易日，比同一天全市場平均多（少）幾 %", font=dict(size=12), x=0),
                      xaxis=dict(gridcolor=GRID, ticksuffix="%", zeroline=True, zerolinecolor=MUTED), yaxis=dict(automargin=True))
    return fig


def screens_stats_section():
    ss = screens_stats()
    if not ss or not ss.get("rows"):
        st.info("需要看盤資料包（日 K）才能回測。")
        return
    rows = ss["rows"]
    if B.meta.get("synthetic"):
        st.warning("目前是合成示範資料：下面的數字只用來檢查畫面，沒有任何投資意義。真實結果要等每日研究（GitHub Actions）跑完。")
    vd = {k: SC.verdict(r) for k, r in rows.items()}
    st.markdown(SV.truth(rows), unsafe_allow_html=True)
    with st.expander("全部數字：每一種線型的 5 日、20 日、勝率、t 值"):
        screens_table(ss, rows, vd)


def screens_table(ss: dict, rows: dict, vd: dict) -> None:
    """線型的秘密：完整數字（散布圖的表格版）。"""
    h_ = st.segmented_control("持有天數", [20, 5], default=20, format_func=lambda x: f"{x} 天", key="scr_h") or 20
    st.plotly_chart(screens_fig(list(rows.values()), h_), width="stretch", theme=None, key=f"scr_fig_{h_}",
                    config={"displaylogo": False, "displayModeBar": False})
    for sd, title in (("bull", "偏多線型（數字越大越好）"), ("bear", "偏空線型（數字越小＝越準）")):
        tb = []
        for k, r in rows.items():
            if r["side"] != sd:
                continue
            v, col = vd[k]
            tb.append([f"<b>{ui.esc(r['name'])}</b> <span class='sub'>{ui.esc(SC.GROUP_ZH.get(r['group'], r['group']))}</span>",
                       f"{r.get('n20', 0):,}", ui.pct(r.get("ex5"), 2, color=True), ui.pct(r.get("ex20"), 2, color=True),
                       ui.pct(r.get("hit20"), 0, sign=False), ui.num(r.get("t20"), 1),
                       f"{ui.pct(r.get('ex_a20'), 1, color=True)} / {ui.pct(r.get('ex_b20'), 1, color=True)}",
                       f"{ui.pct(r.get('ex_up20'), 1, color=True)} / {ui.pct(r.get('ex_dn20'), 1, color=True)}",
                       f"<span class='kq-tt' style='color:{col};border-color:{col}'>{v}</span>"])
        st.markdown(f"<div style='font-weight:700;margin:10px 0 4px;color:var(--strong)'>{title}</div>"
                    + ui.table(["線型", "次數", "5 日", "20 日", "20 日勝率", "t", "前半／後半", "大盤多頭／空頭", "判讀"], tb, left=(0, 8)),
                    unsafe_allow_html=True)
    st.caption(f"期間 {ss.get('from', '')}～{ss.get('to', '')}；股票池＝20 日均量 ≥ {ss.get('min_lots', SC.MIN_LOTS)} 張、股價 ≥ 10 元；"
               "還原權息價；訊號隔天開盤買、持有 5／20 個交易日，扣掉同一天全池平均（超額）；t 依日期分群，|t| ≥ 2 才有統計意義。"
               "勝率＝超額為正的比例。大盤多頭／空頭＝加權指數在 60 日線之上／之下。判讀規則在看結果之前寫好（docs/v3.44_protocol.md）。"
               "30 多種線型一起比，偶然出現 |t| ≥ 2 的機率不低，所以另外要求前後兩段同方向。")


def screens_overlay_section():
    sc = (RES or {}).get("screens") or {}
    ov = sc.get("overlay") or {}
    if not ov or not any(isinstance(ov.get(h), dict) and ov[h].get("n_lists") for h in HZ):
        st.info("「模型 × 線型」要用每日研究裡模型真正選出的歷史名單，下一次每日研究（GitHub Actions）跑完後就會出現在這裡。")
        return
    st.markdown("<div class='kq-muted' style='margin-bottom:6px'>問題：模型選出來的股票，如果當天剛好出現偏空線型（例如跌破月線、長黑吞噬、投信減碼），"
                "是不是比較容易輸？要不要把它們剔除？規則在看結果之前寫好：每份名單平均多 ≥ 0.3 個百分點、t ≥ 2、前後兩段都為正，"
                "三項全過才開「影子模型」前瞻追蹤，<b>不會直接改選股模型</b>。</div>", unsafe_allow_html=True)
    for h in HZ:
        o = ov.get(h) or {}
        f = o.get("filter") or {}
        if not f:
            continue
        ok_ = f.get("pass")
        st.markdown(f"<div style='font-weight:800;margin:12px 0 4px;color:var(--strong)'>{HZ[h]}｜{o['n_lists']} 份歷史名單、{o['n_picks']:,} 檔次"
                    f"（{ui.esc(f.get('since', ''))} 起）</div>", unsafe_allow_html=True)
        st.markdown("<div class='kq-hgrid' style='margin-bottom:6px'>"
                    + ui.kpi("被偏空線型標到", ui.pct(o.get("share_bear"), 0, sign=False), "名單裡的比例", "var(--muted)")
                    + ui.kpi("那些股票之後", ui.pct(o.get("ex_bear"), 2), f"其他股票 {ui.pct(o.get('ex_clean'), 2)}（超額）", ui.color_of(o.get("ex_bear")))
                    + ui.kpi("剔除後每份名單", ui.pct(f.get("diff"), 2), f"t={ui.num(f.get('t'), 1)}｜前半 {ui.pct(f.get('half_a'), 2)}、後半 {ui.pct(f.get('half_b'), 2)}",
                             "var(--ok)" if ok_ else "var(--muted)")
                    + ui.kpi("判定", "開影子追蹤" if ok_ else "不採用", "依預先寫好的門檻", "var(--warn)" if ok_ else "var(--muted)")
                    + "</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='kq-muted'>{ui.esc(SC.overlay_verdict(o))}</div>", unsafe_allow_html=True)
        bs = [r for r in (o.get("by_screen") or []) if r["n"] >= 10]
        if bs:
            with st.expander(f"{HZ[h]}：各線型標到的股票表現（至少 10 檔次）"):
                st.markdown(ui.table(["線型", "方向", "檔次", "標到的", "沒標到的", "差距", "標到的勝率"],
                                     [[ui.esc(r["name"]), "偏多" if r["side"] == "bull" else "偏空", f"{r['n']:,}", ui.pct(r["ex_in"], 2, color=True),
                                       ui.pct(r["ex_out"], 2, color=True), ui.pct(r["gap"], 2, color=True), ui.pct(r["hit_in"], 0, sign=False)]
                                      for r in bs], left=(0,)), unsafe_allow_html=True)
    st.caption("超額＝持有期間（短 5、中 20、長依設定）比同一天全市場平均多幾 %；名單間有重疊，t 已依重疊程度打折。"
               f"前瞻從 {SC.FORWARD_FROM} 起算。")


def power_demo_svg(vals, w: int = 96, h: int = 34) -> str:
    n = len(vals)
    pm = max(abs(v) for v in vals) or 1
    bw = w / n - 4
    mid = h / 2
    rects = "".join(f"<rect x='{i * (bw + 4) + 2:.1f}' y='{mid - abs(v) / pm * (mid - 2) if v >= 0 else mid:.1f}' width='{bw:.1f}'"
                    f" height='{abs(v) / pm * (mid - 2):.1f}' fill='{ui.UP if v >= 0 else ui.DOWN}' rx='1'/>" for i, v in enumerate(vals))
    return (f"<svg width='{w}' height='{h}' viewBox='0 0 {w} {h}' style='vertical-align:middle'>"
            f"<line x1='0' x2='{w}' y1='{mid}' y2='{mid}' stroke='var(--muted)' stroke-width='0.6'/>{rects}</svg>")


def screens_guide_section():
    from kosto import kite as KT
    wv = [("強風", "收盤在 20 日線上，MACD 柱比昨天長", "強勢股照規則進場"), ("亂流", "收盤在 20 日線上，但 MACD 柱變短", "短線有賺先落袋"),
          ("陣風", "收盤在 20 日線下，但 MACD 柱變長", "可小量試單、只做最強的"), ("無風", "收盤在 20 日線下，MACD 柱變短", "短線不進場")]
    st.markdown(ui.panel("策略・放風箏：風度與循環", ui.table(["風度", "長相", "打法"],
                [[KT.chip(w),
                  ui.esc(a), ui.esc(b)] for w, a, b in wv], left=(0, 1, 2))
                + "<div style='margin-top:6px'>" + ui.bullets([
                    "<b>循環</b>：近 15 天大多在 20 日線上、20 日線往上＝強風循環；大多在線下、線往下＝無風循環；其他＝循環交界。",
                    "<b>老闆型分批</b>：強風循環 3～5 批、循環交界 5～10 批、無風循環 10～15 批；單檔上限＝總資金 × 10%。",
                    "<b>櫃買為主、加權為輔</b>：上櫃股看櫃買（資料包沒有櫃買指數，用上櫃股等權指數代理）、上市股看加權。"]) + "</div>"),
                unsafe_allow_html=True)
    st.markdown(ui.section("趨勢 K 線：一堆指標收成一條線") + ui.panel("", ui.bullets([
        "只留兩條均線：<b style='color:#b07d00'>5MA</b>（短期，大約一週）和 <b style='color:#0f7d75'>40MA</b>（中期，大約兩個月）。",
        "下面的<b>多空力道柱</b>＝5MA 比 40MA 高（紅柱）或低（綠柱）幾 %。<b>顏色看方向，柱子長短看力道</b>。",
        "柱子由綠翻紅＝<b>空翻多</b>（短期均線剛站上中期均線）；由紅翻綠＝<b>多翻空</b>。",
        "柱子靠近 0＝方向可能要變；<b>多方轉弱不等於翻空</b>，只是漲勢在降溫。",
        "個股診斷的 K 線上方可以打開「趨勢 K 線」開關，只看 5MA、40MA 和多空力道。"])), unsafe_allow_html=True)
    demo = [("空翻多", [-3, -2, -1, 1.2], "今天換成紅柱"), ("多方轉強", [1, 2, 3, 4], "紅柱變長"), ("多方轉弱", [4, 3.4, 2.8, 2.2], "紅柱變短（還是多方）"),
            ("多翻空", [3, 2, 1, -1.2], "今天換成綠柱"), ("空方轉強", [-1, -2, -3, -4], "綠柱變長"), ("空方轉弱", [-4, -3.4, -2.8, -2.2], "綠柱變短（還是空方）")]
    st.markdown("<div class='kq-tgrid' style='grid-template-columns:repeat(auto-fill,minmax(180px,1fr))'>" + "".join(
        f"<div class='kq-tc' style='text-align:center'><div style='font-weight:600;color:{ui.BULL if v[-1] > 0 else ui.BEAR}'>{nm}</div>"
        f"{power_demo_svg(v)}<div class='kq-muted'>{d}</div></div>" for nm, v, d in demo) + "</div>", unsafe_allow_html=True)
    st.markdown(ui.section("布林通道：中線通常是月線") + ui.panel("", ui.bullets([
        "中線＝20 日均線（月線），上下軌＝中線 ± 2 個標準差；大部分時間股價在上下軌之間。",
        "<b>開布林</b>＝上下軌從很窄突然張開：沉寂一陣子後開始有大行情。往上張開＋收在中線上＝開布林強勢；往下＝開布林弱勢。",
        "<b>沿著上軌噴</b>：強勢股會貼著上軌一路漲，跌破上軌常是短線賣點——不是每次都準，回測見「線型的秘密」。"])),
        unsafe_allow_html=True)
    ss = (screens_stats() or {}).get("rows") or {}
    st.markdown(ui.section("K 棒型態：長什麼樣子、準不準", "點一格看回測") + SV.glossary([k for k, v in SC.SCREENS.items() if v[2] == "K棒型態"], ss), unsafe_allow_html=True)
    lab = {"up3": "漲幅超過昨收 3%", "dn3": "跌幅超過昨收 3%", "x_prev_up": "由下往上穿過昨收", "x_prev_dn": "由上往下穿過昨收",
           "x_yh": "超過昨天最高價", "x_yl": "低於昨天最低價", "x_h3": "超過近 3 日最高", "x_l3": "低於近 3 日最低",
           "x_h5": "超過近 5 日最高", "x_l5": "低於近 5 日最低", "long_red": "現價比開盤高 3%（以昨收計）", "long_black": "現價比開盤低 3%",
           "vol_y": "今天累計量超過昨天全天", "vol_3": "超過近 3 日最大量", "vol_5": "超過近 5 日最大量", "vol_20": "超過近 20 日最大量",
           "vol_60": "超過近 60 日最大量", "limit_up": "碰到漲停價", "limit_dn": "碰到跌停價", "lu_open": "漲停後又打開（賣壓出籠）",
           "ld_open": "跌停後又打開（有人承接）", "upper3": "從盤中最高點回落 ≥ 3%（長上影線）", "lower3": "從盤中最低點拉回 ≥ 3%（長下影線）",
           "x_ma5_up": "現價站上今天的 5 日均線", "x_ma5_dn": "現價跌破今天的 5 日均線"}
    st.markdown(ui.section("盤中即時訊號（盤中監控、個股診斷）") + ui.panel("", ui.table(["訊號", "什麼時候成立"],
                [[ISG.tag({"label": v[0], "kind": v[1], "valid": True}, small=True), ui.esc(lab.get(k, ""))] for k, v in ISG.LABELS.items()],
                left=(0, 1)) + "<div class='kq-muted' style='margin-top:4px'>每個訊號只記第一次成立的時間；只是事件提示，沒有回測，不進模型。</div>"),
                unsafe_allow_html=True)


def page_screens():
    header()
    safe_block("今日風度", wind_strip)
    tabs = st.tabs(["今日清單", "策略・出場檢查", "線型的秘密（回測）", "模型 × 線型", "指標怎麼看"])
    with tabs[0]:
        safe_block("線型清單", screens_list_section)
    with tabs[1]:
        safe_block("出場檢查", kite_exit_section)
    with tabs[2]:
        safe_block("線型的秘密", screens_stats_section)
    with tabs[3]:
        safe_block("模型 × 線型", screens_overlay_section)
    with tabs[4], KY.chapters("guide"):
        safe_block("指標怎麼看", screens_guide_section)
    st.caption("線型的定義是本系統依公開的看盤 App 說明自行訂出的規則，不保證和其他 App 的名單一樣；僅供研究參考，非投資建議。")


def page_rebound():
    header()
    safe_block("跌深反彈績優股", rebound_section, False)
    st.caption("僅供研究參考，非投資建議；系統不會自動下單。")


@st.cache_data(show_spinner=False, max_entries=2)
def data_sizes(bid) -> dict:
    """研究資料（陣列）與研究結果各占多少記憶體（結果用序列化後的大小估計）。"""
    out = {"bundle": sum(getattr(v, "nbytes", 0) for v in B.a.values()) / 1e6, "res": None, "views": len(getattr(R, "_views", {}))}
    try:
        out["res"] = len(pickle.dumps(RES, protocol=4)) / 1e6 if RES else 0.0
    except Exception:  # noqa: BLE001
        pass
    return out


def memory_section():
    """v3.40 記憶體：現在用了多少、上限、自動回收紀錄；可以手動釋放（只清計算快取，已下載的研究資料保留）。"""
    from kosto import memwatch as MW
    m = MW.snapshot()
    ds = data_sizes(BID)
    st.markdown(ui.section("記憶體（Streamlit Community Cloud：保證約 690 MB、最多約 2.7 GB）",
                           "超過上限 App 會當機、要按 Reboot；v3.40 起偏高時會自動清掉可以重算的快取"), unsafe_allow_html=True)
    f = lambda x: f"{x:,.0f} MB" if x is not None else "–"                  # noqa: E731
    use = m["rss"] / m["limit"] if m.get("rss") and m.get("limit") else None
    col = "var(--ok)" if use is None or use < 0.5 else "var(--warn)" if use < 0.7 else "var(--bad)"
    st.markdown("<div class='kq-hgrid' style='margin-bottom:8px'>"
                + ui.kpi("現在使用", f(m["rss"]), f"上限 {f(m['limit'])}" + (f"（{use:.0%}）" if use is not None else "（讀不到上限）"), col)
                + ui.kpi("開機以來最高", f(m["peak"]), "Reboot 後歸零", "var(--muted)")
                + ui.kpi("自動回收", f"{m['cleaned']} 次", f"門檻 {f(m['threshold'])}"
                         + (f"｜上次釋放 {f(m['freed'])}" if m.get("freed") is not None else ""), "#2552aa")
                + ui.kpi("研究資料換新", f"{m['bid_changes']} 次", "換新時自動清掉舊結果", "var(--muted)")
                + "</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='kq-muted' style='margin:-2px 0 8px'>其中每日研究資料（陣列）約 {ds['bundle']:,.0f} MB"
                + (f"、研究結果約 {ds['res']:,.0f} MB" if ds.get("res") is not None else "")
                + "；其餘是程式本身（約 200 MB）、各頁的計算快取與正在算的暫存。</div>", unsafe_allow_html=True)
    c1, c2 = st.columns([1, 3], vertical_alignment="center")
    if c1.button("釋放記憶體", key="mem_clean"):
        freed = MW.clean(st.cache_data.clear)
        st.toast(f"已清除計算快取" + (f"，釋放約 {freed:,.0f} MB" if freed and freed > 0 else ""))
    c2.markdown("<div class='kq-muted' style='font-size:12.5px'>只清「可以重算的結果」，已下載的每日研究資料保留，不用重新下載；"
                "下一次打開各頁會重新計算（稍慢幾秒）。</div>", unsafe_allow_html=True)


def page_health():
    header()
    a, b, c, d = st.tabs(["今天能不能用", "備份", "報價與來源", "程式與記憶體"])                  # v3.57.0 一頁到底改成四個分頁，先看能不能用
    with a:
        safe_block("資料品質與模型信心", gauges_section)                                       # v3.50.0
        st.markdown(vstatus_card(False), unsafe_allow_html=True)
        safe_block("驗證報告下載", report_download, "health")                                  # v3.36
    with b:
        safe_block("前瞻紀錄保全", vault_section)                                              # v3.49.9
    with c:
        safe_block("即時報價來源", feeds_section)                                              # v3.49.4
        safe_block("系統狀態", health_section)
    with d:
        safe_block("程式版本", version_section)                                                # v3.51.0
        safe_block("記憶體", memory_section)                                                   # v3.40


def version_section():
    """v3.51.0 程式有沒有傳完整、流程檔是不是舊的（.github 是隱藏資料夾，網頁上傳常常漏掉）。沒傳完整時 import kosto 就會先停，走不到這裡。"""
    from kosto import release as RL
    s, fl = RL.status(), RL.stale_flows()
    st.caption(f"程式 {__version__}：{s['n']} 個執行檔都到齊。" + (f"你自己改過 {len(s['edited'])} 個：{'、'.join(f'`{x}`' for x in s['edited'][:5])}。" if s["edited"] else ""))
    from kosto import sessions as SS
    cal = [SS.calendar_state(x) for x in ("TW", "US")]                   # v3.51.0 行事曆到期前要提醒，不然國定假日會被當成交易日
    for x in cal:
        if x["level"] != "ok":
            (st.error if x["level"] == "out" else st.warning)(x["text"] + "。更新程式就會帶到新的行事曆。")
    if all(x["level"] == "ok" for x in cal):
        st.caption("；".join(x["text"] for x in cal) + "。年底前交易所公布下一年的休市日，更新程式就會帶到。")
    if fl:
        st.info("這幾個 GitHub 流程檔還沒有或不是最新的。autopilot.yml 沒貼就不會自動驗效；其他的沒改也能跑，只是少一層保護。到 GitHub 的 .github/workflows 打開（沒有就新增）那個檔，換成右邊那個檔的內容：" + "；".join(f"{a} ← {b}" for a, b in fl))


def gauges_section():
    """v3.50.0 兩個分開的指標：資料品質（DQ）與模型信心（MC）。不相加、不換算成百分比，沒過的項目直接寫出來。"""
    q, m = gauges_now()
    rows = (((RES or {}).get("verdicts") or {}).get("rows") or {})
    st.markdown(ui.section("資料能不能用，值不值得放錢", "兩個問題分開回答：資料壞掉和模型不準是兩回事，所以不合成一個分數"), unsafe_allow_html=True)
    st.markdown(GA.html(q, m, rows, HZ, cap_state()), unsafe_allow_html=True)


def vault_section():
    """v3.49.9 前瞻紀錄：累積幾份、今天有沒有備份、有沒有補回；可以自己下載一份留存。v3.50.0 加上異地備份天數與還原演練。"""
    from kosto import vault as VT
    a, v = (RES or {}).get("auto") or {}, (RES or {}).get("vault") or {}
    st.markdown(ui.section("前瞻紀錄保全", "每天封存的名單是唯一能證明模型有沒有用的東西；另外備份一份，昨天的讀不到就停下來，不會從空白重來"), unsafe_allow_html=True)
    n = VT.counts(a)
    if not n:
        st.info("目前沒有前瞻紀錄。" + ("示範資料不會累積。" if B.meta.get("synthetic") else "第一次每日研究完成後開始累積。"))
        return
    zh = {"picks_log": "正式名單", "seals": "每日封存鏈", "snapshots": "名單快照", "composite_log": "綜合評分", "decide_log": "決策層", "r349_log": "R2′ 影子模型", "sector_log": "官方產業分類（每日）"}
    line = sum(k for q, k in n.items() if q.startswith("lines/"))
    st.markdown(ui.table(["項目", "累積筆數"], [[z, f"{n[k]:,}"] for k, z in zh.items() if n.get(k)] + ([["影子線", f"{line:,}"]] if line else []), left=(0,)), unsafe_allow_html=True)
    if v.get("restored") or v.get("kept") or v.get("source") == "備份":
        st.warning("這一次發現紀錄有缺，已從備份補回：" + "、".join((v.get("restored") or v.get("kept") or [v.get("why", "")])[:6]))
    st.caption((f"最近備份 {v['saved']}（{'、'.join(v.get('files') or [])}）。" if v.get("saved") else "這份結果是 3.49.8 以前產生的，下一次每日研究開始備份。") + "這兩份都在 GitHub 裡；帳號出事就一起不見，所以還要有一份放在 GitHub 以外。")
    back = GA.offsite()
    st.markdown(f"<div class='kq-vcard' style='--kc:var(--{'ok' if back['ok'] else 'bad'})'><div class='t'>異地備份：{ui.esc(back['text'])}</div><div class='kq-muted'>每個月一次，三步：下載備份檔、存到 GitHub 以外的地方、把 App 給的那一行貼到 GitHub 的 "
                f"<code>config/offsite_backup.jsonl</code> 最後面。超過 {GA.OFFSITE_DAYS} 天，資料品質那一項就會變成沒過。</div></div>", unsafe_allow_html=True)
    if st.button("準備前瞻紀錄備份檔", key="vault_btn"):
        st.session_state["vault_raw"] = VT.pack(a, str((RES.get("protocol") or {}).get("last_date", "")), __version__)
    if st.session_state.get("vault_raw"):
        st.download_button("下載前瞻紀錄備份（json.gz）", st.session_state["vault_raw"], f"KOSTO_前瞻紀錄_{now_tpe():%Y%m%d}.json.gz", "application/gzip", key="vault_dl")
        wh = st.text_input("存在哪裡（例如：家裡電腦和隨身碟。不要寫帳號或網址）", value="家裡電腦", max_chars=60, key="vault_where")
        st.markdown("<div class='kq-muted'>存好以後，把這一行貼到 config/offsite_backup.jsonl 的最後面：</div>", unsafe_allow_html=True)
        st.code(GA.offsite_line(st.session_state["vault_raw"], f"{now_tpe():%Y-%m-%d}", wh or "未註明"), language="json")
    with st.expander("還原演練：檢查以前存的備份還能不能用"):
        st.caption("選一個之前下載的備份檔。只檢查打不打得開、雜湊對不對、現在的紀錄有沒有比它少，不會寫入任何東西。")
        up = st.file_uploader("前瞻紀錄備份檔（json.gz）", type=["gz"], key="vault_up")
        if up is not None:
            x = GA.verify_backup(up.getvalue(), a)
            (st.success if x["ok"] else st.error)(x["text"])


def feeds_section():
    """v3.49.4 即時報價來源：證交所與備援來源的最近成功、錯誤種類、每分鐘請求數、觀察到的延遲（盤中實機診斷用）。"""
    from kosto.feeds import FEED_ZH
    hub = quote_hub()
    h = hub.health()
    st.markdown(ui.section("即時報價來源", "證交所被擋時依序改用備援來源；每一筆報價標明來源與幾秒前，舊的不會冒充即時"),
                unsafe_allow_html=True)

    def sec(x):
        return "–" if x is None else f"{x:,.0f} 秒前"
    rows = [["證交所 MIS", sec(h.get("ok_age")), f"{h.get('blocked_for', 0):.0f} 秒" if h.get("blocked_for") else "–",
             str(h.get("per_min", 0)), f"{h.get('n_ok', 0)}／{h.get('n_err', 0)}", "即時快照", ui.esc(h.get("last_err") or "–")]]
    for f in h.get("feeds") or []:
        rows.append([ui.esc(f["zh"]), sec(f["ok_age"]), f"{f['blocked_for']:.0f} 秒" if f["blocked_for"] else "–", str(f["per_min"]),
                     f"{f['n_ok']}／{f['n_err']}", "即時快照" if f["snapshot"] else (f"約延遲 {f['lag']:,.0f} 秒" if f["lag"] else "依來源時間"),
                     ui.esc(f["last_err"] or "–")])
    st.markdown(ui.table(["來源", "最近成功", "退避中", "近 1 分鐘請求", "成功／失敗", "延遲", "最近錯誤（種類｜訊息）"], rows, left=(0, 6)),
                unsafe_allow_html=True)
    ba = h.get("best_age")
    st.caption((f"畫面上的代號目前主要用 {FEED_ZH.get(h.get('best_feed'), h.get('best_feed'))}，中位數約 {ba:,.0f} 秒前。" if ba is not None else "")
               + ("沒有設定 FUGLE_API_KEY：證交所停住時沒有即時備援，現價會留空。富果金鑰可在 Streamlit 的 Secrets 設定。"
                  if not FUGLE_KEY else "已設定 FUGLE_API_KEY：證交所被擋時優先用富果即時（每分鐘最多約 48 次請求）。")
               + "錯誤種類：blocked＝被擋（403／429／HTML 擋頁）、network＝連線逾時、empty＝沒有資料、parse＝格式不符。")
    sources_section()
    monitor_section(hub)


def sources_section():
    """v3.49.6 資料來源授權清冊：每個對外來源的用途、依據與預設；Yahoo 由使用者自己決定開關。"""
    import json as _json
    st.markdown(ui.section("資料來源授權", "全 App 只有一個 Yahoo 開關；關閉時不會送出任何請求"), unsafe_allow_html=True)
    reg = _json.loads((Path(__file__).resolve().parent / "config" / "sources.json").read_text(encoding="utf-8"))["sources"]
    zh = {"on": "開", "off": "關（需使用者開啟）", "needs_key": "需要金鑰", "existing": "沿用既有流程", "manual": "手動觸發"}
    st.markdown(ui.table(["來源", "用途", "預設", "依據", "狀態"], [[ui.esc(r["zh"]), ui.esc(r["use"]), zh.get(r["default"], r["default"]), ui.esc(r["basis"]), ui.esc(r["status"])]
                                                            for r in reg], left=(0, 1, 3, 4)), unsafe_allow_html=True)
    on = NS.source_ok("yahoo")
    if os.environ.get("KOSTO_YAHOO"):
        st.caption(f"Yahoo 目前{'開啟' if on else '關閉'}（由環境變數或 Secrets 的 KOSTO_YAHOO 決定）。")
        return
    ok = st.checkbox("我已自行確認 Yahoo 的服務條款，了解這是未取得書面授權的公開網頁資料，只供個人研究", value=on, key="kq_yahoo_ok")
    if ok != on and st.button("儲存這個選擇", key="kq_yahoo_save"):
        NS.set_consent("yahoo", ok, f"{now_tpe():%Y-%m-%d %H:%M}")
        st.cache_data.clear()
        st.rerun()
    st.caption("選擇只存在這台電腦；雲端版重啟後會忘記，請在 Secrets 加一行 KOSTO_YAHOO = \"1\"。")


def monitor_section(hub):
    """v3.49.6：可用率與延遲由 App 統計；誤亮由獨立程式從原始紀錄重算，App 不給自己打分數。"""
    from kosto import quote_guard as QG
    on = hub.rawlog is not None
    st.markdown(ui.section("報價品質（今天）", "監測已開啟：照開盤前封存的清單每分鐘記一格，不需要有人看畫面" if on else
                           "監測未開啟：只有頁面正在看的代號會更新與記錄，沒人看就沒有紀錄"), unsafe_allow_html=True)
    if not on:
        st.caption("要留下五天完整紀錄，請在 Secrets 或環境變數設 KOSTO_MONITOR=1 後重新啟動；原始封包只存本機 logs/quotes/，不含金鑰、不上傳。")
    elif hub.plan:
        st.caption(f"今日預定清單 {len(hub.plan['targets'])} 檔，{pd.Timestamp(hub.plan['sealed_at'], unit='s', tz='UTC').tz_convert('Asia/Taipei'):%H:%M:%S} 封存"
                   + ("（開盤前）" if hub.plan["ontime"] else "（開盤後才封存，不算盤前）") + f"，指紋 {hub.plan['hash'][:12]}。")
    ob = hub.monitor.frame()
    today = now_tpe().date()
    if len(ob):
        ob = ob[pd.to_datetime(ob["ts"], unit="s", utc=True).dt.tz_convert("Asia/Taipei").dt.date == today]
    g = [x for x in QG.grid(today, int(hub.obs_every)) if x <= now_tpe().timestamp()]
    gaps = QG.grid_gaps(hub.monitor.beats, g)
    n_t = len(hub.plan.get("targets") or []) if on else (max(1, ob["ch"].nunique()) if len(ob) else 0)
    refs = None
    up = st.file_uploader("（選用）匯入券商成交參照價 CSV：ticker, date(YYYYMMDD), time(HH:MM:SS), price[, serial]", type=["csv"], key="qg_ref")
    if up is not None:
        try:
            refs = pd.read_csv(up, dtype={"ticker": str, "date": str, "time": str, "serial": str})
        except Exception as e:  # noqa: BLE001
            st.warning(f"讀不到 CSV：{e}")
    m = QG.metrics(ob, scheduled=(len(ob) + gaps * n_t) if len(ob) else None, refs=refs)
    lat = m.get("latency") or {}

    def p(k):
        x = lat.get(k) or {}
        return "–" if not x.get("n") else f"{x['p50']:.0f}／{x['p95']:.0f}／{x['p99']:.0f} 秒"
    st.markdown(ui.cards([("可用率（合格格數／預定格數）", "–" if m.get("availability") is None else f"{m['availability']:.1%}",
                           f"預定 {m.get('scheduled', 0)} 格、實際記錄 {m.get('observed', 0)} 格"),
                          ("誤亮", "看獨立稽核", "python verification/independent_audit.py logs/quotes/quotes_日期.jsonl"),
                          ("成交距今 P50／P95／P99", p("trade_age"), "快照距今 " + p("vendor_age")),
                          ("收件距今 P50／P95／P99", p("recv_age"), "傳輸（收件−快照）" + p("transport"))]), unsafe_allow_html=True)
    if m.get("cats"):
        st.caption("分類：" + "、".join(f"{k} {v}" for k, v in m["cats"].items()))
    if m.get("ref"):
        r = m["ref"]
        st.caption(f"參照價：配對 {r['matched']}／{r['total']}，中位 {r['bp_p50']:.1f} bp、最大 {r['bp_max']:.1f} bp" if r["state"] == "已比對" else
                   f"參照價：0／{r['total']} 筆配得上 → 無法判定（不代表沒有差異）")
    with st.expander("備援容量上限（計算值，不是實測）"):
        rows = [[f"{n} 檔", f"{QG.capacity(n):.0%}", f"{QG.capacity(n, 2.0):.0%}", f"{o['last_first']:.0f} 秒", f"{o['over60']} 檔", f"{o['qualified']:.2%}"]
                for n in (8, 16, 24, 40, 80) for o in [QG.outage(n)]]
        st.markdown(ui.table(["同時服務", "快照合格時間上限", "加 2 秒延遲", "最後一組首次收到", "首輪等超過 60 秒", "停 2,917 秒全段合格"], rows), unsafe_allow_html=True)
        st.caption("富果每 10 秒 8 檔：16 檔以內才守得住 20 秒規則，所以備援只保證 16 檔，其餘只顯示、不給提示。")


# ================================================================== v3.36 驗證報告下載（給模型修正參考；kosto/vreport.py）
def validation_report_inputs() -> dict:
    """把 App 已算好的驗證結果收成一包（不另外跑新的回測）。每一塊失敗就略過，不影響其他部分。"""
    from kosto import audit as AU
    from kosto import forward
    from kosto import vreport as VR
    au = (RES or {}).get("auto") or {}
    log = au.get("picks_log") or []
    inp = {"version": __version__, "data_last": f"{pd.Timestamp(B.days[-1]):%Y-%m-%d}", "built_at": f"{now_tpe():%Y-%m-%d %H:%M}",
           "synthetic": bool(B.meta.get("synthetic"))}

    def put(key, fn):
        try:
            inp[key] = fn()
        except Exception as e:  # noqa: BLE001
            NS.record("page", False, 0, f"驗證報告 {key}：{NS.short_trace(e)}")
    put("vstatus", lambda: vstatus_data(BID, f"{now_tpe():%Y%m%d%H}"))
    put("checks", lambda: AU.data_checks(B, RES, today=now_tpe().tz_localize(None)))
    put("fwd_summary", lambda: forward.summary(B, log) if log else pd.DataFrame())
    put("fwd_entries", lambda: forward.entry_returns(B, log) if log else pd.DataFrame())
    put("fwd_seats", lambda: __import__("kosto.livecheck", fromlist=["stock_entries"]).stock_entries(B, log) if log else pd.DataFrame())     # v3.49.8 逐席可重算
    put("fwd_tilt", lambda: forward.tilt_table(B, log) if log else [])
    ck = {}
    put("_ck", lambda: checkup_data(BID) or {})
    ck = inp.pop("_ck", {}) or {}
    inp.update({"wins": ck.get("wins") or {}, "ev": ck.get("ev"), "pick": ck.get("pick") or {}, "roll": ck.get("roll")})
    put("crashes", lambda: VR.crash_table(ck.get("series") or {}))                                   # v3.36.1 股災期間表現
    put("bench_windows", lambda: VR.bench_windows(audit_series(BID)))                                # v3.36.1 策略 vs 0050／SPY

    def factors():
        out = {}
        for h in HORIZON_KEYS:
            d_rule, d_size, d_v = default_choice(h)
            ft = cached_factor_table(BID, h, d_rule, d_size, vkey(d_v))
            ic = R.ic_report(d_rule, d_size, h)
            m, t = VR.recent_ic(ic, 50, overlap=R.H(h) / int(CFG0["research"]["signal_step"]))
            mp, _ = VR.recent_ic(ic, 50, lag=13)                                                    # v3.36.1 一季前的近一年 IC
            out[h] = VR.factor_health(ft, m, t, mp, B.factors)
        return out
    put("factors", factors)

    def coverage():                                                      # v3.41 母池內的因子覆蓋率
        pools, wts = {}, {}
        for h in HORIZON_KEYS:
            d_rule, d_size, d_v = default_choice(h)
            ft = cached_factor_table(BID, h, d_rule, d_size, vkey(d_v))
            pools[h] = (d_rule, int(d_size))
            wts[h] = dict(zip(ft["factor"], ft["weight"]))
        return VR.pool_coverage(B, pools, wts)
    put("coverage", coverage)
    put("entry", lambda: {h: d for h, d in (entry_data() or {}).items() if h in HORIZON_KEYS})       # v3.41 進場方式檢驗
    put("live", lambda: live_data(BID))                                                              # v3.42 上線以來真實驗效
    put("lagwhy", lambda: lag_data(BID))                                                             # v3.52.0 和 0050 的差拆成五塊
    put("facet_proof", lambda: facet_proof(BID))                       # v3.52.0 五個面向過去準不準
    put("evidence", lambda: __import__("kosto.proofs", fromlist=["build"]).build(B, RES or {}))      # v3.52.0 可以重算的帳一起放進 ZIP
    put("factor_ref", lambda: factor_ref_data(BID))                                                  # v3.42 因子可參考性
    inp["watch"] = (RES or {}).get("watch") or {}

    def horizons():
        out = {}
        for h, hb in ((RES or {}).get("horizons") or {}).items():
            ev, cp = hb.get("eval") or {}, hb.get("chosen_pool") or {}
            g = (hb.get("validation") or {}).get("gates")
            mon = hb.get("monitor")
            out[h] = {"pool": f"{cp.get('rule', '')}{cp.get('size', '')}", "variant": (hb.get("chosen") or {}).get("variant", ""),
                      "oos_cagr": ev.get("oos_cagr"), "hold_cagr": ev.get("hold_cagr"), "oos_mdd": ev.get("oos_mdd"),
                      "gates": f"{int(g['通過'].sum())}/{len(g)}" if g is not None and len(g) else "–",
                      "gate_rows": g.to_dict("records") if g is not None and len(g) else [],
                      "monitor": ("沒有挑戰者同時勝出" if not mon else "；".join(f"{m['variant']}（開發 {m['d_dev']:+.1%}、歷史留出 {m['d_hold']:+.1%}）" for m in mon)) if mon is not None else "–"}
        return out
    put("horizons", horizons)
    put("audit", lambda: AU.summary(audit_matrix(BID, 3.0, f"{now_tpe():%Y%m%d}")))
    put("rebound", lambda: {k: v for k, v in rebound_data(BID, True)["bt"].items() if k != "per_date"})
    put("schedule", lambda: VR.schedule_info(B, (RES or {}).get("data_status") or {}, au.get("signal_events") or []))   # v3.49.2
    put("r349", lambda: VR.r349_brief((RES or {}).get("r349") or {}))                                   # v3.49.2 R2′ 影子線摘要
    put("loop", lambda: VR.loop_brief((RES or {}).get("loop") or {}, au.get("seals") or []))           # v3.49.2 實績閉環摘要
    put("formal_counts", lambda: __import__("kosto.forward", fromlist=["formal_counts"]).formal_counts(B, log, chain=((RES or {}).get("auto") or {}).get("seals")))   # v3.49.5 RC12 p.4
    put("quote_metrics", lambda: __import__("kosto.quote_guard", fromlist=["metrics"]).metrics(quote_hub().monitor.frame()))  # v3.49.5 RC12 p.11
    return inp


@st.cache_data(show_spinner="整理驗證報告（約 10～30 秒）…", max_entries=2)
def validation_report_zip(bid: str, day: str) -> bytes:
    from kosto import vreport as VR
    return VR.build(validation_report_inputs())


def report_download(where: str):
    """「下載驗證報告」按鈕：先按「產生」（避免每次開頁都算），再出現下載。"""
    key = f"vr_zip_{where}"
    day = f"{now_tpe():%Y%m%d}"
    c1, c2 = st.columns([2, 3])
    if c1.button("產生驗證報告（給模型修正參考）", key=f"vr_btn_{where}"):
        try:
            st.session_state[key] = validation_report_zip(BID, day)
        except Exception as e:  # noqa: BLE001
            NS.record("page", False, 0, f"驗證報告：{NS.short_trace(e)}")
            c2.markdown("<div class='kq-note'>這次沒有成功產生，稍後再試一次。</div>", unsafe_allow_html=True)
    if st.session_state.get(key):
        c1.download_button("下載驗證報告 ZIP", st.session_state[key], f"kosto_validation_{pd.Timestamp(B.days[-1]):%Y%m%d}.zip", "application/zip",
                           key=f"vr_dl_{where}")
    c2.markdown("<div class='kq-muted' style='font-size:12.5px;padding-bottom:16px'>ZIP 內含 HTML 報告（可列印成 PDF）、Excel（每張表一個工作表）、JSON 摘要（可直接交給 AI 協助判讀）"
                "與「模型修正參考」清單：資料管線、前瞻紀錄、各期間報酬、組合候選、因子健康（權重與近一年 IC）、影子模型、回測摘要、稽核。</div>",
                unsafe_allow_html=True)

# ================================================================== v3.49 RC11 研究室（R2′ 影子模型；kosto/r349.py、docs/v3.49_protocol.md）
@st.cache_resource(show_spinner="計算 R2′ 研究名單（約 10～60 秒，只在每日研究還沒產生時）…", max_entries=1)
def r349_fallback(bid: str, _B):
    from kosto import r349
    try:
        return r349.run(_B)
    except Exception as e:  # noqa: BLE001
        return {"halt": f"R2′ 試算失敗：{e}", "contract": []}


def lab_r349_tab():
    """研究室 →「3.49 R2′」分頁（不新增頁面：verification 要求維持 21 頁）。研究副本，不是正式名單；不影響今日選股。"""
    from kosto import r349, r349_page
    out = (RES or {}).get("r349")
    if not out:                                                          # 每日研究還沒產生 → 按鈕才試算（分頁內容每次都會執行，不能自動重算）
        st.info("每日研究還沒有 R2′ 結果（3.49 更新後的第一次 GitHub 每日研究會產生）。下方工具可先使用；名單可按鈕在 App 內試算。")
        if st.session_state.get("r349_try") or st.button("在 App 內試算 R2′ 研究名單（約 10～60 秒）", key="r349_btn"):
            st.session_state["r349_try"] = True
            out = r349_fallback(BID, B)
    r349_page.render(out or {}, bool((RES or {}).get("r349")), r349.params(B), account_ctx())


def account_ctx() -> dict:
    """v3.49.1 R-02：帳戶壓力預算用的組合與各資產歷史最大回撤（取自「模型全面體檢」；沒有就用設定檔預設）。"""
    out = {"rec": {}, "mdd": {}}
    try:
        cd = checkup_data(BID)
    except Exception:  # noqa: BLE001
        cd = {}
    if cd:
        pk = cd.get("pick") or {}
        out["rec"] = {"key": pk.get("key"), "zh": pk.get("zh"), "weights": pk.get("weights") or {}}
        ser = cd.get("series") or {}
        name = {"中線模型": "mid", "短線模型": "short", "長線模型": "long", "0050": "0050"}
        for k, v in ser.items():
            key = name.get(k) or ("TSMC" if k.endswith("一檔") else None)
            if key and v is not None and len(v) > 20:
                x = v.to_numpy(float)
                out["mdd"][key] = float(-(x / np.maximum.accumulate(x) - 1).min())
    return out


def lab_loop_tab():
    """研究室 →「實績閉環」分頁（v3.49.1；不新增頁面）。"""
    from kosto import loop_page
    loop_page.render(RES or {}, B)


def page_desk():
    """v3.48：每日決策（自選池、最多 3 檔或空手、前瞻日誌；計分與手機版逐項相同），套用 KOSTO 原樣式與個股現行細節。"""
    from kosto.desk import main as desk_main
    desk_main(embedded=True)


def start_section():
    """v3.50.0 第一次使用：四件事照順序看。比例、裁決、證據都讀同一個來源，不另外寫死說法（以前寫死的幾句和現在的裁決不一致，見協定第 1e 節）。"""
    g = front_gate()
    b1 = f"<b>現在：{COVER_HEAD[g['mode']]}</b><br><span class='kq-muted'>{ui.esc(g.get('why') or '')}。資料過期、缺件或封存中斷時，全站暫停排名，也不給價位。</span>"
    _, _, sto = insight_frame(BID)
    if not paused():
        b1 += f"<br><span class='kq-muted'>台股：{ui.esc(act_text((sto or {}).get('view', '資料不足')))}</span>"
        b1 += morning_home_line()                                        # v3.16 盤前日報一行摘要
    c1 = hcard(1, "資料能不能用", b1, "<a href='./health' target='_self'>→ 系統狀態</a>　<a href='./insight' target='_self'>→ 盤勢儀表板</a>")
    c2 = hcard(2, "模型可以動多少", cap_text() + "<br><span class='kq-muted'>0050 要不要持有、放多少，是你自己的長期配置，模型不回答這一題。</span>",
               "<a href='./alloc' target='_self'>→ 資金配置</a>　<a href='./etf' target='_self'>→ 台股 ETF</a>")
    lt = latest("mid")
    chips = "".join(ui.schip(it["t"], NAMES[it["j"]], "") for it in pick_items("mid", lt)[:8])
    ph = phase_stats("mid")
    val = (f"2021 年起回測年化 {ui.pct(ph['樣本外年化_平均'], 1)}（0050 {ui.pct(ph['0050樣本外'], 1)}）、近一年 {ui.pct(ph['近一年_平均'], 1)}（0050 {ui.pct(ph['0050近一年'], 1)}）。這是看過的歷史，" if ph else "")
    c3 = hcard(3, "名單怎麼用", f"中線名單（{ui.esc(str(lt.get('date', '')))} 收盤）：<div class='kq-chips' style='margin:6px 0'>{chips}</div>"
               f"<span class='kq-muted'>{val}扣成本以後的前瞻證據：{ui.esc(evidence_text('mid'))}。拿來研究理由與風險，不是買進清單。</span>",
               "<a href='./picks' target='_self'>→ 今日選股</a>　<a href='./validate' target='_self'>→ 模型驗證</a>")
    rk, BU, lines = UV.etf_rank(UE.research()), us_bundle_quick(), []
    for t, role in ([(rk["core"][0], "核心"), (rk["growth"][0], "成長"), (rk["hedge"][0], "避險"), (rk["hedge"][1], "避險"), (rk["sat"][0], "衛星")] if rk.get("core") else []):
        i, tr = UN.ETF_INFO[t], UV.etf_trend(BU, t) if BU else {}
        lines.append(f"<div class='kq-kv'><span><a href='./us?u={t}' target='_self'><b>{ui.esc(UV.etf_label(t))}</b></a> {ui.esc(i['zh'])}<small class='kq-muted'>（{role}）</small></span>"
                     f"<span class='kq-mono'>" + (f"{'站上' if tr['above200'] else '跌破'} 200 日線" if tr else f"費用 {i['er']:.2f}%") + "</span></div>")
    c4 = hcard(4, "美股只看 ETF", "".join(lines) + "<span class='kq-muted'>個股做過六輪研究，沒有一輪證明能長期贏 SPY，所以名單只供參考。</span>", "<a href='./us' target='_self'>→ 美股</a>")
    st.markdown(f"<div class='kq-home'>{c1}{c2}{c3}{c4}</div>", unsafe_allow_html=True)
    st.markdown(ui.section("為什麼是這個順序"), unsafe_allow_html=True)
    st.markdown(ui.bullets([
        "<b>資料先於模型</b>：資料是舊的，再好的排名都不能用。",
        "<b>先看能動多少，再看動什麼</b>：上限是 0% 的時候，名單再漂亮也只是研究材料。",
        "<b>名單先當研究</b>：回測的超額大半來自動能，又是看過的歷史；扣掉成本以後能不能贏 0050，只有之後的前瞻紀錄能回答。",
        "<b>已經持有的人</b>：看「今日選股 → 價位參考 → 持股追蹤」，跌出名單或跌破警戒價時重新檢視理由。回測顯示機械式停損會拖累報酬，所以這裡不自動停損。"]), unsafe_allow_html=True)


def page_home():
    header()
    safe_block("今日狀態", today_status)                                 # v3.52.0 一句結論＋四格
    if paused() and not data_wait():                                     # 過期：名單收起來，標明是回顧，免得和「今日排名暫停」互相打架
        with st.expander(f"{data_day(B):%m/%d} 當時的名單與理由（回顧，不是今天的名單）", expanded=False):
            safe_block("為什麼選它", why_section)
    else:
        safe_block("為什麼選它", why_section)                            # v3.56.0 名單一檔一列；分數與風險的位置圖、這幾檔的共同點
    st.markdown(cockpit() + daily_teaser(), unsafe_allow_html=True)     # 大盤、過去一年、自動驗效、接下來的大事、開盤報一行
    now_open = market_phase() in ("盤中", "盤前試撮")
    header_tail("home", now_open)
    with st.expander(f"{data_day(B):%m/%d} 當時的族群熱度與台美連動（回顧）" if paused() else "盤中價位、族群熱度、台美連動", expanded=now_open and not paused()):       # v3.56.0 盤中才自動打開；其他時間收起來，首頁先看名單
        if not NS.source_ok("yahoo") and not now_open:
            st.caption("分時小圖、美股與國際行情目前關閉：這些資料來自 Yahoo，尚未確認使用條款。要用請到「系統狀態 → 資料來源授權」開啟。")
        safe_block("現在盤勢", home_live_strip)                          # v3.22 現在盤勢（盤中即時）；v3.57.0 大盤先講，再看名單的價位
        safe_block("價位與族群", home_dashboard)                         # v3.31 即時價位、族群熱度、台美連動；過期時裡面不留價位
    if NS.source_ok("yahoo"):
        with st.expander("台美同步走勢（最近 24 小時）", expanded=False):
            safe_block("台美同步走勢", sync_section, True)
    with st.expander("跌深反彈的績優股", expanded=False):
        st.markdown("<div class='kq-muted'>品質過關、跌深、開始反彈；<a href='./rebound' target='_self'>完整清單與歷史檢驗</a></div>", unsafe_allow_html=True)
        safe_block("跌深反彈績優股", rebound_section, True)
    with st.expander("模型驗證現況", expanded=False):
        safe_block("模型驗證現況", lambda: st.markdown(vstatus_card(True), unsafe_allow_html=True))
    with st.expander("買了要承擔什麼（成本、集中度、買不到的情況）", expanded=False):
        safe_block("買了要承擔什麼", risk_section)
    with st.expander("第一次使用：照 ①→④ 的順序看（資料、核心、名單、美股）", expanded=False):
        safe_block("第一次使用", start_section)
    with st.expander("每一頁在做什麼（五區，和上方選單相同）", expanded=False):
        st.markdown(hub_html(), unsafe_allow_html=True)
    st.caption("僅供研究參考，非投資建議；系統不會自動下單。")


pages = {"": [st.Page(guarded(page_home), title="總覽", url_path="home", default=True),   # v3.35 導覽整理成 2＋4 區
              st.Page(guarded(page_daily), title="開盤報", url_path="daily")],
         "市場": [st.Page(guarded(page_sync), title="台美同步走勢", url_path="sync"),          # v3.35 台股 × 美股 23 小時同一時間軸
                    st.Page(guarded(page_flash), title="即時快訊", url_path="flash"),
                    st.Page(guarded(page_live), title="盤中監控", url_path="live"),
                    st.Page(guarded(page_insight), title="盤勢儀表板", url_path="insight"),
                    st.Page(guarded(page_market), title="大盤", url_path="market"),
                    st.Page(guarded(page_world), title="國際盤", url_path="world"),
                    st.Page(guarded(page_chain), title="產業鏈地圖", url_path="chain")],
         "選股": [st.Page(guarded(page_picks), title="今日選股", url_path="picks"),          # v3.48 頁內可切換「每日決策（手機同步）」
                    st.Page(guarded(page_score), title="綜合評分排名", url_path="score"),            # v3.44
                    st.Page(guarded(page_screens), title="線型・策略選股", url_path="screens"),          # v3.44
                    st.Page(guarded(page_rebound), title="跌深反彈績優股", url_path="rebound"),       # v3.35
                    st.Page(guarded(page_stock), title="個股診斷", url_path="stock"),
                    st.Page(guarded(page_us), title="美股選股", url_path="us")],
         "ETF・配置": [st.Page(guarded(page_etf), title="ETF：最佳組合・配息・成分股", url_path="etf"),
                        st.Page(guarded(page_alloc), title="資金配置", url_path="alloc")],
         "研究與說明": [st.Page(guarded(page_validate), title="模型驗證", url_path="validate"),
                       st.Page(guarded(page_history), title="歷史驗效", url_path="history"),             # v3.55.0
                       st.Page(guarded(page_autopilot), title="自動驗效", url_path="autopilot"),         # v3.55.0
                       st.Page(guarded(page_arena), title="重新競爭", url_path="arena"),                 # v3.54.0
                       st.Page(guarded(page_health), title="系統狀態", url_path="health"),             # v3.35
                       st.Page(guarded(page_lab), title="研究室", url_path="lab"),
                       st.Page(guarded(page_guide), title="操作指南", url_path="guide")]}
_nav = st.navigation(five_zones(pages), position="top")              # v3.50.0 收成五區：總覽、找標的、持有、驗效、資料
CUR_PAGE = getattr(_nav, "url_path", "") or "home"
st.markdown(prefs_css(prefs()), unsafe_allow_html=True)                # v3.33 顯示設定（字級、密度、版寬）
try:
    _nav.run()
finally:                                                                 # v3.40：這一頁算完就丟掉母池矩陣（結果已經在快取裡），記憶體還給系統
    try:
        if R.trim():
            from kosto import memwatch as _MW
            _MW.release()
    except Exception:  # noqa: BLE001
        pass
