"""Kosto Lab command line (used by GitHub Actions and for local runs).

  python cli.py demo [--stocks 500] [--quick]            合成資料示範：建資料→bundle→研究→報告
  python cli.py update --group price [--budget 330]       官方/FinMind 資料增量更新（可續傳）
  python cli.py bundle                                    由資料庫建立研究 bundle（因子、母池、報酬）
  python cli.py research [--quick] [--compare old.zip] [--publish CMD]   研究＋報告 ZIP（v3.26：名單先發布、選用研究後補）
  python cli.py status                                    資料庫狀態
  python cli.py auto                                      本機一鍵：建資料(可續傳)→完成後自動研究+報告
  python cli.py progress [--write status/status.json]     資料庫完成度（GitHub 自動續跑用）
  python cli.py pack --group price --out x.tar.gz         打包某資料群組（Actions 用）
  python cli.py unpack x.tar.gz                           解開資料群組
  python cli.py us-build [--prev us_bundle.pkl.gz]        v3.4 美股：抓日線→因子→參考名單（輸出 artifacts/us_bundle.pkl.gz）
  python cli.py morning [--hist h.json] [--prev m.json]   v3.16 台股盤前日報（輸出 artifacts/morning.json、morning_hist.json）
"""
from __future__ import annotations

import argparse
import json
import os
import warnings
import pickle
import sys
import time
from pathlib import Path

from kosto import memwatch
from kosto.config import HORIZON_KEYS, load_config

memwatch.steady()                                             # v3.51.0 大矩陣用完就還給系統
os.environ.setdefault("KOSTO_CONTEXT", "pipeline")            # v3.49.6 每日研究管線：沿用使用者原本啟用的來源（config/sources.json）
ART = Path("artifacts")
warnings.filterwarnings("ignore", category=RuntimeWarning)   # "mean of empty slice" etc. — harmless, keeps logs readable


def tpe_now() -> str:
    """台北時間（GitHub 執行機是 UTC；v3.28 修正：名單幾點算完要用台北時間）。"""
    import datetime as dt
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def cmd_update(a, cfg):
    from kosto.build import build, progress
    token = os.getenv("FINMIND_TOKEN", "")
    budget = a.budget
    try:   # v3.11：資料庫已完整＝每日增量更新 → 時間上限縮短，避免資料源卡住（重試、配額等待）拖到整晚、讓研究排不上
        pg = float(progress(cfg)["groups"].get(a.group, 0.0))
        cap = float(cfg["data"].get("daily_budget_min", 80))
        if pg >= 0.97 and budget > cap:
            log(f"{a.group} 資料庫已完整（{pg:.1%}）→ 每日增量更新，時間上限 {cap:.0f} 分鐘")
            budget = cap
    except Exception as e:  # noqa: BLE001
        log(f"讀不到資料完成度（{e}），用原本的時間上限 {budget:.0f} 分鐘")
    rep = build(cfg, a.group, token, budget, log=log)
    log(f"完成：{rep}")


def cmd_bundle(a, cfg):
    from kosto.bundle import build_bundle
    from kosto.panel import build_panel
    from kosto.store import Store
    st = Store(cfg["data"]["dir"])
    log(st.summary().to_string())
    P = build_panel(st, start=cfg["data"]["start"], end=cfg["data"].get("end"))
    log(f"panel: {len(P.dates)} 日 × {len(P.tickers)} 檔；品質 {P.quality}")
    try:                                                  # v3.55.0（RC21）使用者放的共識檔：蓋上第一次看到的時間，只增不改
        from kosto import rc20_events as EV
        import pandas as pd
        d_, s_ = Path(cfg["data"]["dir"]) / "import", st.raw / "_consensus.jsonl"
        r_ = EV.ingest_consensus(d_ / "consensus.csv", s_)
        P.consensus = [json.loads(x) for x in s_.read_text(encoding="utf-8").splitlines() if x.strip()] if s_.is_file() else []
        P.eps_actual = pd.read_csv(d_ / "eps_actual.csv", dtype={"ticker": str}) if (d_ / "eps_actual.csv").is_file() else None
        log(f"市場共識：{r_['why'] or '新增 ' + str(r_['new']) + ' 筆'}（共 {len(P.consensus)} 筆）")
    except Exception as e:  # noqa: BLE001
        log(f"市場共識略過：{e}")
    B = build_bundle(P, cfg, log=log)
    if not P.synthetic:                                   # v2.1 台股盤中 vs 那斯達克期貨（逐季）；連不到 Yahoo 就略過
        try:
            from kosto.sources import world as W
            B.meta["intraday_link"] = W.intraday_link()
            log(f"盤中連動：{len(B.meta['intraday_link'])} 季")
        except Exception as e:  # noqa: BLE001
            log(f"盤中連動略過：{str(e)[:80]}")
    ART.mkdir(exist_ok=True)
    try:                                                  # v3.54.0 資料覆蓋與缺口（RC20 6.2）
        from kosto import rc20_snapshot
        cov = rc20_snapshot.write(P, st, ART)
        B.meta["coverage20"] = cov.astype(object).where(cov.notna(), None).to_dict("records")
        log("資料覆蓋：" + "、".join(f"{r['來源']} {r['狀態']}" for r in B.meta["coverage20"] if not str(r["狀態"]).startswith("可用")))
    except Exception as e:  # noqa: BLE001
        log(f"資料覆蓋表略過：{e}")
    B.save(ART / "bundle.npz")
    try:                                                  # v3.55.0 今天不是換股日：多建一份「今天剛好是訊號日」的資料包，讓登錄的線每個交易日都能封存一份新買名單
        from kosto import rc20_daily
        k_ = rc20_daily.day_phase(P.dates, cfg["research"]["start"], int(cfg["research"]["signal_step"]))
        if k_:
            build_bundle(P, {**cfg, "research": {**cfg["research"], "signal_phase": k_}}, log=lambda *_: None).save(ART / "bundle_day.npz")
            log(f"今天的訊號資料包：換股起點 {k_}")
        else:
            (ART / "bundle_day.npz").unlink(missing_ok=True)
    except Exception as e:  # noqa: BLE001
        log(f"今天的訊號資料包略過：{e}")
    if a.compare_panel:
        from kosto.compare import Daily
        import numpy as np
        d = Daily.from_panel(P, start=cfg["research"]["start"])
        np.savez_compressed(ART / "daily_all.npz", R=d.R, OC=d.OC, OK=d.OK, bench=d.bench,
                            days=np.array([str(x.date()) for x in d.days]), tickers=np.array(d.tickers))
    log(f"bundle 已存：{ART/'bundle.npz'} ({(ART/'bundle.npz').stat().st_size/1e6:.1f} MB)")


EXTRA_KEYS = ("phases", "consensus", "beat0050", "morning_model", "openday", "shock", "watch", "influence", "crowd", "buffett", "plateau", "entry", "techsig", "live", "evidence", "evidence2", "evidence3", "evidence4", "facet_proof", "weight_bridge", "rc20", "screens")


def load_prev() -> dict:
    """前一次每日研究的完整結果 res（本機 artifacts 或 GitHub release）。v3.26 用來沿用同一天已經算好的選用研究。
    v3.49.9：前瞻紀錄另有備份（kosto.vault）。分得清「第一次執行」和「讀不到昨天的」；讀不到就停下來，不拿空白紀錄覆蓋掉累積的證據。"""
    from kosto import vault as VT
    here = [ART / "results.pkl", ART / VT.NAME]
    if any(p.is_file() for p in here):
        return VT.recover(lambda n: (ART / n).read_bytes(), log=log, tries=1)
    repo = os.getenv("GITHUB_REPOSITORY")
    if not repo:
        return {}
    from kosto.remote import RESEARCH_TAG, fetch_asset, token_from_env
    tok = token_from_env()
    res = VT.recover(lambda n: fetch_asset(repo, RESEARCH_TAG, n, tok), log=log)
    if not res:
        log("沒有前一次的研究結果：當作第一次執行")
    return res


def load_prev_auto() -> dict:
    """前一次每日研究的自動晉級狀態（冠軍、連續領先天數、前瞻紀錄）。"""
    return load_prev().get("auto") or {}


def picks_key(res: dict) -> dict:
    """各期間今日名單（比較「名單有沒有變」用）。"""
    return {h: [p["ticker"] for p in (hb.get("latest") or {}).get("picks", [])] for h, hb in (res.get("horizons") or {}).items()}


def carry_extras(prev_res: dict, res: dict) -> dict:
    """v3.26 先發布名單：選用研究先沿用上一次的結果（App 不會出現空白），之後重算再覆蓋。
    同一個資料日、名單沒變、上一次也完整算完 → 不必重算（補法人、補融資券的那幾次就很快）。"""
    ex = prev_res.get("extras") or {}
    kept = [k for k in EXTRA_KEYS if k in prev_res]
    for k in kept:
        res[k] = prev_res[k]
    if prev_res.get("skipped"):
        res["skipped_prev"] = list(prev_res["skipped"])
    same = (ex.get("date") == res["protocol"]["last_date"] and bool(ex.get("complete"))
            and picks_key(prev_res) == picks_key(res))
    res["extras"] = {"date": ex.get("date"), "complete": bool(ex.get("complete")), "carried": bool(kept), "keys": kept, "fresh": same}
    return res["extras"]


def _app_version() -> str:
    from kosto import __version__
    return __version__


def upgraded(prev_res: dict) -> bool:
    """v3.50.0：上一次的選用研究是別的版本算的（3.49.9 以前沒有記版本，也算）。同一個資料日也要重算一次，不然升級後手動重跑，新章節要等到下一個交易日才出現。"""
    from kosto import __version__
    return bool(prev_res.get("extras")) and (prev_res["extras"].get("version") or "") != __version__


def defer_extras(res: dict, now_hour: int | None = None) -> bool:
    """v3.28：排程（或 App 自動補跑）觸發、今天的資料還沒到齊、台北 14～23 點 → 先不算選用研究（約 1 小時），
    讓 16:00 補法人、21:00 補融資券的那幾次不用排隊等；資料到齊的那一次再算（名單不受影響）。"""
    import datetime as dt
    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=8)))
    h = now_hour if now_hour is not None else now.hour
    if os.getenv("KOSTO_DEFER_EXTRAS") != "1":
        # v3.56.0：上傳新版、手動執行也一樣。下午 1 點以後今天的收盤價還沒進來就開始算一兩個小時的選用研究，會把今天的更新整個擋住
        from kosto.sessions import is_open
        day = str((res.get("data_status") or {}).get("price") or (res.get("protocol") or {}).get("last_date") or "")[:10]
        return os.getenv("KOSTO_DEFER_EXTRAS") == "0" and now_hour is None and 13 <= h < 21 and is_open(now.replace(tzinfo=None)) and day < now.strftime("%Y-%m-%d")
    return not (res.get("data_status") or {}).get("complete", True) and 14 <= h < 23


def save_results(res: dict, cfg_eff: dict, comparison, old_auto: dict | None = None) -> None:
    from kosto import __version__, vault as VT
    from kosto.report import build_zip
    ART.mkdir(exist_ok=True)
    if res.get("auto") is not None:
        _, bad = VT.keep(res["auto"], old_auto)
        if bad:
            log("⚠ 今天的前瞻紀錄比昨天短，已接回：" + "、".join(bad[:6]))
            res.setdefault("vault", {})["kept"] = bad
        vs = VT.save(ART, res["auto"], str((res.get("protocol") or {}).get("last_date", "")), __version__)
        res["vault"] = {**(res.get("vault") or {}), "saved": tpe_now(), "files": [p.name for p in vs], "counts": VT.counts(res["auto"])}
    t = ART / "results.tmp"
    with open(t, "wb") as f:                                           # 先寫暫存檔再換名：寫到一半斷電不會留下壞檔
        pickle.dump({"res": res, "cfg": cfg_eff, "comparison": comparison}, f, protocol=4)
    t.replace(ART / "results.pkl")
    (ART / "report.zip").write_bytes(build_zip(res, cfg_eff, comparison))


def publish_vault() -> bool:
    """前瞻紀錄備份先上傳（在結果檔之前）：結果檔上傳到一半斷線，明天還是接得回來。只在 GitHub 流程裡做；失敗只提醒。"""
    from kosto import vault as VT
    from kosto.remote import RESEARCH_TAG, token_from_env, upload_asset
    repo, tok = os.getenv("GITHUB_REPOSITORY"), token_from_env()
    fs = sorted(ART.glob("evidence_log_*.json.gz"))[-1:] + [ART / VT.NAME]
    if not repo or not tok or not fs[-1].is_file():
        return False
    try:
        for p in fs:
            upload_asset(repo, RESEARCH_TAG, str(p), tok)
        log(f"前瞻紀錄備份已上傳（{len(fs)} 份）")
        return True
    except Exception as e:  # noqa: BLE001
        log(f"⚠ 前瞻紀錄備份上傳失敗：{str(e)[:160]}")
        return False


def publish_receipt(res: dict) -> None:
    """v3.53.0 今天的正式封存另外放一個只能新增的檔，讓 GitHub 伺服器記下收件時間與雜湊（kosto.receipts）。在紀錄備份之後做；失敗只提醒，不影響名單。"""
    from kosto import receipts as RC
    from kosto.remote import SEALS_TAG, list_assets, token_from_env, upload_once
    repo, tok = os.getenv("GITHUB_REPOSITORY"), token_from_env()
    chain = (res.get("auto") or {}).get("seals")
    if repo and tok:
        try:
            have = list_assets(repo, SEALS_TAG, tok)
            row = RC.due(chain, have)
            if row is not None:
                st = upload_once(repo, SEALS_TAG, RC.asset_name(row["data_asof"]), RC.pack(row), tok)
                log(f"封存收件：{row['data_asof']} " + ("已由 GitHub 收件" if st == "ok" else "已經有收件檔，不覆蓋"))
                have = list_assets(repo, SEALS_TAG, tok)
            res["receipts"] = RC.parse(have)
        except Exception as e:  # noqa: BLE001
            log(f"⚠ 封存收件失敗：{str(e)[:160]}")
    m = RC.manifest(chain, res.get("receipts"))
    res.setdefault("proofs", {})["seal_manifest.csv"] = m
    if len(m):
        t = RC.tally(m)
        log("應封清單：" + (f"{t['due']} 個交易日，" + "、".join(f"{k} {n}" for k, n in t["by"].items()) + f"；外部收件時間成立 {t['proved']}" if t["due"] else "封存功能裝好以後，還沒有應封的交易日"))


def publish_lines_receipt(res: dict) -> None:
    """v3.55.0（RC21 第 6 節）登錄線的收件檔：正式封存的收件檔不包含這 40 組（v3.57.0 起；之前是 32 組），另外放一個只能新增的檔，內容是每一組名單與真正配置的雜湊。"""
    from kosto import receipts as RC
    from kosto.remote import SEALS_TAG, token_from_env, upload_once
    row = RC.lines_row((res.get("auto") or {}).get("lines"), str((res.get("protocol") or {}).get("last_date", "")))
    res["lines_receipt"] = {k: v for k, v in (row or {}).items() if k != "rows"}
    repo, tok = os.getenv("GITHUB_REPOSITORY"), token_from_env()
    if not row or not row["complete"] or not repo or not tok:
        return
    try:
        st = upload_once(repo, SEALS_TAG, RC.lines_name(row["date"]), RC.pack(row), tok)
        res["lines_receipt"]["state"] = st
        log(f"登錄線收件：{row['date']} {row['have']}／{row['expected']} 組 " + ("已由 GitHub 收件" if st == "ok" else "已經有收件檔，不覆蓋"))
    except Exception as e:  # noqa: BLE001
        log(f"⚠ 登錄線收件失敗：{str(e)[:160]}")


def load_control() -> dict:
    """自動降級的指示（kosto/autopilot.py control）：只會叫停自動晉級的模型、退回登錄的 B0，不會換上新模型。"""
    p = ART / "control.json"
    if not p.is_file() and os.getenv("GITHUB_REPOSITORY"):
        try:
            from kosto.remote import RESEARCH_TAG, fetch_asset, token_from_env
            return json.loads(fetch_asset(os.environ["GITHUB_REPOSITORY"], RESEARCH_TAG, "control.json", token_from_env()))
        except Exception:  # noqa: BLE001
            return {}
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    except ValueError:
        return {}


def publish_file(p: Path) -> bool:
    """把一個大檔另外放到研究 release（只在 GitHub 流程裡做；失敗只提醒）。"""
    from kosto.remote import RESEARCH_TAG, token_from_env, upload_asset
    repo, tok = os.getenv("GITHUB_REPOSITORY"), token_from_env()
    if not repo or not tok or not p.is_file():
        return False
    try:
        upload_asset(repo, RESEARCH_TAG, str(p), tok)
        log(f"{p.name} 已上傳（{p.stat().st_size / 1e6:.0f} MB）")
        return True
    except Exception as e:  # noqa: BLE001
        log(f"⚠ {p.name} 上傳失敗：{str(e)[:160]}")
        return False


def publish(cmd: str | None) -> bool:
    """v3.26 先發布：核心名單算完、存檔後立刻執行上傳指令（GitHub：gh release upload …），App 幾分鐘內就看得到新名單。"""
    if not cmd:
        return False
    import subprocess
    t = time.time()
    try:
        r = subprocess.run(cmd, shell=True, timeout=900, capture_output=True, text=True)
        ok = r.returncode == 0
        log(("✅ 名單已先發布到 App" if ok else f"⚠ 先發布失敗（{r.returncode}）：{(r.stderr or r.stdout)[-300:]}") + f"（{time.time() - t:.0f} 秒）")
        return ok
    except Exception as e:  # noqa: BLE001
        log(f"⚠ 先發布失敗：{e}")
        return False


def cmd_research(a, cfg):
    """v3.26 兩段式：①核心名單（研究、名單、快照、診斷）→ 存檔 → 先發布；②選用研究（換股日平移、贏 0050、擁擠、
    巴菲特、觀察名單…）→ 再存檔（工作流程最後再上傳一次）。選用研究不影響名單；同一天已算過就沿用。"""
    from kosto import tournament as T
    from kosto.bundle import Bundle
    from kosto.research import Research
    os.environ.setdefault("KOSTO_RUN_STARTED", tpe_now())
    B = Bundle.load(a.bundle)
    try:
        prev_res = load_prev()
    except Exception as e:  # noqa: BLE001
        if os.getenv("KOSTO_ALLOW_FRESH") != "1":
            log(f"⛔ 讀不到昨天的前瞻紀錄（{e}）。先停下來，網站上保留昨天的結果；下一次排程會自動再試。確定要從空白開始才設 KOSTO_ALLOW_FRESH=1。")
            raise SystemExit(3) from None
        log(f"⚠ 讀不到昨天的紀錄（{e}），依 KOSTO_ALLOW_FRESH=1 從空白開始")
        prev_res = {}
    if a.quick:                                                        # 快速模式不沿用昨天算好的選用研究，但前瞻紀錄一定要帶著（v3.49.9 以前會變成空白再覆蓋）
        prev_res = {k: prev_res[k] for k in ("auto", "vault") if k in prev_res}
    prev = prev_res.get("auto") or {}
    old_auto = pickle.loads(pickle.dumps(prev))                        # 存檔前用來檢查紀錄有沒有變短
    if cfg["research"].get("auto_reset") and (prev.get("champions") or prev.get("observe")):
        log("research.auto_reset：回到設定檔模型（清除自動晉級的冠軍與前瞻觀察）")   # v3.15 一鍵回復
        prev = {**prev, "champions": {}, "observe": {}, "leader": {}}
    ctl = load_control()
    if ctl.get("hold_champions") and prev.get("champions"):
        log(f"自動降級：{ctl.get('why') or '觸到紅線'} → 停用自動晉級的模型，回到登錄的 B0")
        prev = {**prev, "champions": {}, "demoted": {"at": tpe_now(), "why": ctl.get("why"), "was": prev["champions"]}}
    cfg_eff = T.apply(cfg, prev.get("champions"))
    if prev.get("champions"):
        log("使用自動晉級後的模型：" + "；".join(f"{h} {T.describe(p)}" for h, p in prev["champions"].items()))
    R = Research(B, cfg_eff, log=log)
    t0 = time.time()
    budget = float(os.environ.get("KOSTO_RESEARCH_BUDGET_MIN") or cfg["research"].get("time_budget_min", 140))

    def room(need: float, what: str) -> bool:
        """v3.25 時間預算：GitHub 研究工作 180 分鐘就會被中止（名單就不會更新）。核心名單一定先算完；
        選用研究（換股日平移、贏 0050、擁擠、消息、觀察名單…）在剩餘時間不夠時略過，記在紀錄裡。"""
        used = (time.time() - t0) / 60
        if used + need <= budget:
            return True
        log(f"⏱ 時間預算（{budget:.0f} 分）不足，已用 {used:.0f} 分 → 略過：{what}")
        res.setdefault("skipped", []).append(what)
        return False
    hz = a.horizons.split(",") if a.horizons else list(HORIZON_KEYS)
    res = R.run_all(hz, quick=a.quick, progress=log, prev_pools=prev.get("pools"))
    # ---------------------------------------------------------------- ① 核心：名單、前瞻紀錄、快照、診斷
    res["data_status"] = data_status(B, res)                          # v3.49.2：先判斷資料是否定版，前瞻紀錄才知道能不能封存
    n_ev = len(prev.get("signal_events") or [])
    res["auto"] = T.log_picks(dict(prev), res)
    ev = res["auto"].get("signal_events") or []
    if len(ev) > n_ev:                                                # v3.49.2：換股日倒退（例如 12-18 之後又算出 12-15）→ 不覆蓋已公布的名單
        res["data_status"]["signal_regress"] = ev[-1]
        log(f"⚠ 換股日倒退：這次的名單日 {ev[-1]['run_signal_date']} 早於紀錄中最新的 {ev[-1]['newest_logged']}，"
            f"不寫入前瞻紀錄（請檢查資料日期與訊號排程）")
    res["auto"]["pools"] = T.pool_state(prev.get("pools"), res)        # v2.4 母池沿用狀態（隔天讀回）
    try:                                                              # v3.14 每日快照＋雜湊鏈（只新增、不覆寫）
        from kosto import __version__, snapshot
        res["snapshot"] = snapshot.make(res, B.meta, cfg_eff, __version__)
        res["auto"]["snapshots"] = snapshot.append(prev.get("snapshots"), res["snapshot"])
        ok, bad = snapshot.verify(res["auto"]["snapshots"])
        log(f"快照 {res['snapshot']['id']}（第 {res['auto']['snapshots'][-1]['seq']} 版）" + ("" if ok else f"｜⚠ 雜湊鏈在第 {bad} 筆斷開"))
    except Exception as e:  # noqa: BLE001
        log(f"快照略過：{e}")
    try:                                                              # v3.15 更新後自動異常診斷（只警告，不改名單）
        from kosto import diagnose, forward
        res["diagnostics"] = diagnose.run(res, res["auto"].get("picks_log"), prev.get("pools"),
                                          forward.summary(B, res["auto"].get("picks_log") or []))
        for x in res["diagnostics"]:
            log(("⚠ " if x["level"] == "warn" else "") + "診斷：" + x["text"])
    except Exception as e:  # noqa: BLE001
        log(f"異常診斷略過：{e}")
    try:
        res["linkage_ic"] = linkage_ic(R, res)                       # v2.1 連動因子逐年有效性（監控用，不進模型）
    except Exception as e:  # noqa: BLE001
        log(f"連動因子監控略過：{e}")
    from kosto import sealtime                                        # v3.51.0 旁支日誌也記寫入時間；已經可以成交了才寫的標 late，不算前瞻
    fin = bool((res.get("data_status") or {}).get("final"))
    try:                                                              # v3.44 全因子綜合評分（每天的排名；不影響正式名單，docs/v3.44_composite_protocol.md）
        from kosto import composite
        res["composite"] = composite.run(B, res, log=log)
        res["auto"]["composite_log"] = sealtime.mark_new(prev.get("composite_log"), composite.log_lists(prev.get("composite_log"), res["composite"]), fin)
    except Exception as e:  # noqa: BLE001
        log(f"綜合評分略過：{e}")
    try:                                                              # v3.50.0 官方產業分類逐日紀錄（只記錄；滿四季才重開同業比較因子的無前視檢驗）
        from kosto import sectorlog
        res["auto"]["sector_log"] = sectorlog.update(prev.get("sector_log"), B.tickers, B.meta.get("sectors") or [], sectorlog.today())
        why = sectorlog.skipped(prev.get("sector_log"), sectorlog.today())
        log("官方產業分類：" + sectorlog.summary(res["auto"]["sector_log"])["text"] + (f"（今天沒有新增：{why}）" if why else ""))
    except Exception as e:  # noqa: BLE001
        log(f"官方產業分類紀錄略過：{e}")
    try:                                                              # v3.48 綜合分決策層（最多 3 檔或空手；docs/v3.48_protocol.md）
        from kosto import compdecide
        res["decide"] = compdecide.run(B, res.get("composite"), log=log)
        res["auto"]["decide_log"] = sealtime.mark_new(prev.get("decide_log"), compdecide.log_decisions(prev.get("decide_log"), res["decide"]), fin)
        res["decide"]["forward"] = compdecide.settle_log(B, res["auto"]["decide_log"])
    except Exception as e:  # noqa: BLE001
        log(f"綜合分決策層略過：{e}")
    try:                                                              # v3.49.1 決策層修正版（同儕審查 R-08；docs/v3.49.1_protocol.md）
        from kosto import compdecide
        old = compdecide.settle_log(B, res["auto"].get("decide_log") or [], compdecide.R3491) or {}
        stop = {h: bool((o or {}).get("g1_stop")) for h, o in old.items()}
        res["decide3491"] = compdecide.run(B, res.get("composite"), log=log, rules=compdecide.R3491, g1_stop=stop)
        was = res["auto"].get("decide_log")
        res["auto"]["decide_log"] = sealtime.mark_new(was, compdecide.log_decisions(was, res["decide3491"], rules=compdecide.R3491), fin)
        res["decide3491"]["forward"] = compdecide.settle_log(B, res["auto"]["decide_log"], compdecide.R3491)
    except Exception as e:  # noqa: BLE001
        log(f"決策層 3.49.1 略過：{e}")
    try:                                                              # v3.49 RC11 R2′ 影子模型（研究副本，不進正式名單；docs/v3.49_protocol.md）
        from kosto import r349
        res["r349"] = r349.run(B, res, log=log, prev_log=prev.get("r349_log"))
        res["auto"]["r349_log"] = sealtime.mark_new(prev.get("r349_log"), r349.log_lists(prev.get("r349_log"), res["r349"]), fin)
        res["r349"]["forward_stats"] = r349.settle(B, res["auto"]["r349_log"])
    except Exception as e:  # noqa: BLE001
        log(f"R2′ 影子模型略過：{e}")
    ex = carry_extras(prev_res, res)
    try:                                                              # v3.49.1 實績驗效閉環：正式封存＋雜湊鏈、停滯、成績榜、燈號、提案（只記錄、只提示）
        from kosto import __version__ as _ver, loop
        res["loop"] = loop.daily(B, res, res["auto"], cfg_eff, _ver, log=log)
        res["auto"]["seals"] = res["loop"].pop("_chain")
        res["auto"]["registry_seen"] = res["loop"].pop("_registry_seen")
        try:                                                          # v3.49.6 當時決策檔（可獨立重算）＋當日根雜湊（有設時間戳機構才送出 32 位元組雜湊）
            from kosto import anchor, contract as CT, decisionfile as DF
            last = (res["auto"].get("seals") or [{}])[-1]
            body = DF.build(R, res, cfg_eff, last.get("payload"))
            dp = DF.save(body, ART / "decisions")
            rt = anchor.root(body["asof"], {"decision": body["sha256"], "seal": last.get("link", ""), "registry": body["proof"]["registry"], "config": body["proof"]["config_file"]})
            res["loop"]["decision"] = {"file": dp.name, "sha256": body["sha256"], "anchor": anchor.stamp(rt, ART / "decisions")}
            if (res.get("r349") or {}).get("contract"):
                res["r349"]["watch"] = CT.watch(B, len(B.sig_dates) - 1, baselines=prev.get("contract_baseline"))
                res["auto"]["contract_baseline"] = {x["factor"]: x["baseline"] for x in res["r349"]["watch"]}      # v3.49.7 凍結底線：第一次建立後沿用，不隨時間滾動
            log(f"當時決策檔：{dp.name}（{dp.stat().st_size / 1024:.0f} KB）｜根雜湊 {rt['root'][:12]}｜{res['loop']['decision']['anchor']['state']}")
        except Exception as e:  # noqa: BLE001
            log(f"當時決策檔略過：{e}")
        try:                                                          # v3.49.7 修正基準 B1b：同規則、只修正輸入；和 B0 平行封存，不影響正式名單
            from kosto import b1b as B1
            if B1.available(B):
                res["b1b"] = B1.run(R, res, log=log)
                res["auto"]["b1b"] = B1.seal(prev.get("b1b"), res["b1b"], res)
                for h, x in res["b1b"]["h"].items():
                    log(f"B1b {h}：名單換 {len(x['in'])} 檔（進 {' '.join(x['in']) or '無'}／出 {' '.join(x['out']) or '無'}）、母池進出各 {x['pool_in']}／{x['pool_out']} 檔")
            else:
                log("B1b 略過：這份資料包是 3.49.6 以前建的，重建後才有修正輸入")
        except Exception as e:  # noqa: BLE001
            log(f"B1b 略過：{e}")
        try:                                                          # v3.49.8 修正基準 B1c：從原始列重做（資料狀態、標籤、漲跌停、缺件閘門）；和 B0 平行封存，不影響正式名單
            from kosto import b1c as C1
            res["b1c"] = C1.run(R, res)
            res["auto"]["b1c"] = C1.seal(prev.get("b1c"), res["b1c"], res)
            for h, x in res["b1c"]["h"].items():
                log(f"B1c {h}：名單換 {len(x['in'])} 檔（進 {' '.join(x['in']) or '無'}／出 {' '.join(x['out']) or '無'}）、因缺件不新買 {x['gated']} 檔")
            for k, x in res["b1c"]["errors"].items():
                log(f"B1c {k}：{x}")
        except Exception as e:  # noqa: BLE001
            log(f"B1c 略過：{e}")
        try:                                                          # v3.49.7 重大訊息首次收件紀錄（公告／收件／可用／決策／最早成交；來源沒回應也記）
            from kosto import firstseen, news
            if not B.meta.get("synthetic"):
                ms = news.material_status()
                mr = firstseen.record_events(Path(cfg["data"]["dir"]) / "raw" / "_first" / "news.jsonl", ms["df"].to_dict("records"), ms["state"], sources=ms["sources"])
                res["loop"]["news_log"] = {**mr, "zh": ms["zh"], "sources": ms["sources"]}
                log(f"重大訊息紀錄：新增 {mr['new']}、修訂 {mr['revised']}｜{ms['zh']}")
        except Exception as e:  # noqa: BLE001
            log(f"重大訊息紀錄略過：{e}")
        try:                                                          # v3.49.6 四帳日結：每天用真實行情自動往前記一天
            from kosto import replay as RPL
            res["books"] = RPL.four_books(B, res, folder=ART / "books", b1b=res["auto"].get("b1b"), b1c=res["auto"].get("b1c"))
            log("四帳日結：" + "、".join(f"{h} {x['state']}" + (f" {x['B0R']['net_pnl']:+,.0f} 元（0050 {x['0050']['net_pnl']:+,.0f}）" if x.get("B0R") else "") for h, x in res["books"]["h"].items()))
        except Exception as e:  # noqa: BLE001
            log(f"四帳日結略過：{e}")
    except Exception as e:  # noqa: BLE001
        log(f"實績閉環略過：{e}")
    try:                                                              # v3.55.0（RC21 第 6 節）每日快線：登錄的線今天的名單先算好、先封存，不等後面的研究
        from kosto import rc20_daily
        dp, D1 = Path(a.bundle).with_name("bundle_day.npz"), None
        if dp.is_file():
            D1 = Bundle.load(dp)
            D1 = D1 if D1.days[-1] == B.days[-1] else None              # 不是同一天的就不用
        res["rc20"] = rc20_daily.fast(B, cfg_eff, res, {"rc20": res.get("rc20")}, log, day=D1)
        res["fastlane"] = {"ok": not res["rc20"]["today"]["missing"], "at": tpe_now(), "have": res["rc20"]["today"]["have"], "expected": res["rc20"]["today"]["expected"], "missing": res["rc20"]["today"]["missing"], "why": ""}
    except Exception as e:  # noqa: BLE001
        res["fastlane"] = {"ok": False, "at": tpe_now(), "have": 0, "expected": None, "missing": [], "why": f"{type(e).__name__}: {e}"}
        log(f"⛔ 每日快線失敗：{e}（自動驗效流程會重跑並通知）")
    seal_lines(B, res, prev, log)                                     # v3.49.8 影子線當日封存（沿用今天已算好的名單；23:00 後定版才算正式）
    log("資料狀態：" + res["data_status"]["text"])
    comparison = run_compare(a.compare, res, B, cfg_eff) if a.compare else None
    core_min = (time.time() - t0) / 60
    res["timing"] = {"core_min": round(core_min, 1), "core_done": tpe_now()}
    save_results(res, cfg_eff, comparison, old_auto)
    log(f"① 核心名單完成（{core_min:.0f} 分）")
    publish_vault()
    publish_receipt(res)
    publish_lines_receipt(res)
    if publish(getattr(a, "publish", None)):
        res["timing"]["published_core"] = tpe_now()
    if ex["fresh"] and upgraded(prev_res):
        ex["fresh"] = False
        log("② 選用研究：程式版本換了，同一個資料日也重算一次")
    if ex["fresh"]:
        log(f"② 選用研究：今天（{ex['date']}）已完整算過、名單沒變 → 沿用（{len(ex['keys'])} 項），不重算")
        save_results(res, cfg_eff, comparison, old_auto)
        log(f"報告：{ART/'report.zip'}  ({res['elapsed']:.0f}s)")
        return
    if defer_extras(res):
        res["extras"]["deferred"] = True
        log("② 選用研究延後：今天的資料還沒到齊（法人／融資券），先沿用上一次的結果；資料到齊的那一次再算（v3.28，讓下一次檢查不用等）")
        save_results(res, cfg_eff, comparison, old_auto)
        return
    # ---------------------------------------------------------------- ② 選用研究（不影響今天的名單）
    res.pop("skipped", None)
    extras(a, cfg, cfg_eff, B, R, res, room)
    seal_lines(B, res, prev, log)
    res["extras"] = {"date": res["protocol"]["last_date"], "complete": not res.get("skipped"), "carried": False,
                     "keys": [k for k in EXTRA_KEYS if k in res], "fresh": True, "version": _app_version()}
    res["timing"]["extras_min"] = round((time.time() - t0) / 60 - core_min, 1)
    save_results(res, cfg_eff, comparison, old_auto)
    log(f"② 選用研究完成（{res['timing']['extras_min']:.0f} 分）｜報告：{ART/'report.zip'}  ({res['elapsed']:.0f}s)")


def seal_lines(B, res, prev, log) -> None:
    """影子線的當日名單封存與正式比較（kosto.shadow）；失敗只記錄，不影響正式名單。"""
    try:
        from kosto import sealtime, shadow
        res["auto"]["lines"] = shadow.seal(res["auto"].get("lines") or prev.get("lines"), (res.get("watch") or {}).get("lists"), res)
        res["auto"]["lines"] = shadow.seal(res["auto"]["lines"], res.get("fastlists"), res)                             # v3.55.0 快線
        dl = res.get("daylists")
        if dl:                                                          # 每日新買名單：用自己的日期過同一道封存資格
            res["auto"]["daylines"] = shadow.seal(res["auto"].get("daylines") or prev.get("daylines"), dl, {**res, "protocol": {**(res.get("protocol") or {}), "last_date": dl["date"]}})
        chain = res["auto"].get("seals")
        res["lines"] = {"rows": shadow.compare(B, res["auto"]["lines"], res["auto"].get("picks_log"), chain), "need": shadow.NEED}
        n = sum(r["sealed"] for r in res["lines"]["rows"])
        log(f"影子線當日封存：{len(res['auto']['lines'])} 條線，累計 {n} 份正式封存")
        from kosto import verdicts
        ok = sealtime.formal(res["auto"].get("picks_log"), chain)                                                              # v3.51.0 只看「能證明早於開盤」的正式封存；舊紀錄沒有時間的另外列，不能當放行依據
        res["verdicts"] = verdicts.assess(B, ok, res)
        log(f"正式名單：標記封存 {sum(bool(e.get('sealed')) for e in res['auto'].get('picks_log') or [])} 份、時間能證明早於開盤 {len(ok)} 份")
        log("停用線：" + "、".join(f"{h} {x['kill']['state']}（不重疊 {x['n']} 份、證據上限 {x['cap']['cap']:.0%}）" for h, x in res["verdicts"]["rows"].items()))
        from kosto import proofs
        res["proofs"] = proofs.build(B, res)
        err = [k for k, v in res["proofs"].items() if hasattr(v, "columns") and "錯誤" in v]
        if err:                                                           # v3.53.0 哪一張算不出來要在日誌看得到，不能只寫在檔案裡
            log("⚠ 可重算的檔案有幾張算不出來：" + "、".join(err))
    except Exception as e:  # noqa: BLE001
        log(f"影子線封存略過：{e}")


def extras(a, cfg, cfg_eff, B, R, res, room) -> None:
    """選用研究：換股日敏感度＋冠軍／挑戰者（自動晉級、明天起生效）、贏 0050、盤前日報模型、消息衝擊、觀察名單、擁擠、巴菲特、參數高原。"""
    from kosto import tournament as T
    prev = res["auto"]
    beat_rows, phase20 = [], []
    if (not a.quick and cfg["research"].get("phase_check", True) and not B.meta.get("synthetic")
            and (Path(cfg["data"]["dir"]) / "raw" / "price").is_dir() and room(35, "換股日敏感度＋冠軍／挑戰者")):
        from kosto.phases import phase_check
        rows = []
        log("冠軍／挑戰者比較：目前資料包…")
        try:
            rows += T.evaluate(R, res, cfg_eff, 0, presample=True, observe=prev.get("observe"))
        except Exception as e:  # noqa: BLE001
            log(f"冠軍／挑戰者比較失敗：{e}")
        log("換股日敏感度＋冠軍／挑戰者：重建 4 個平移起點的研究資料包（約 10～20 分鐘）…")
        books = {}

        def on_bundle(Rk, k):
            rows.extend(T.evaluate(Rk, res, cfg_eff, k, observe=prev.get("observe")))
            if room(25, f"贏 0050 候選（平移 {k} 天）"):
                try:                                                         # v3.23 贏 0050 候選：五種換股日（門檻 6）
                    from kosto import beat0050
                    beat_rows.append(beat0050.phase_row(Rk, res, k))
                except Exception as e:  # noqa: BLE001
                    log(f"贏 0050 候選（平移 {k} 天）略過：{e}")
            try:                                                             # v3.54.0 重新競爭的固定權重線：換股日平移（只在要整套重跑的那一天做）
                from kosto import rc20, rc20_daily
                if rc20_daily.due(res.get("rc20"), B) and room(20, f"重新競爭換股日平移 {k} 天"):
                    phase20.extend(rc20.phase_rows(Rk.B, cfg_eff, res, k))
            except Exception as e:  # noqa: BLE001
                log(f"重新競爭換股日平移 {k} 天略過：{e}")
        res["phases"] = phase_check(cfg_eff, res, log=log, on_bundle=on_bundle, books=books)
        try:                                                                     # v3.20 五種換股日共識組合
            from kosto.phases import consensus
            res["consensus"] = consensus(books)
        except Exception as e:  # noqa: BLE001
            log(f"五種換股日共識組合失敗：{e}")
        if rows:
            res["auto"] = T.update(prev, rows, res, cfg, cfg_eff)        # 同一資料日重跑不重複累加（tournament.update 的 same_day）
            for h, ld in (res["auto"].get("leader") or {}).items():
                if ld:
                    log(f"{h} 領先挑戰者：{T.describe(ld['params'], T.base_params(cfg_eff, h))}（+{ld['d_excess']:.1%}，連續 {ld['streak']} 天）")
            for x in res["auto"].get("log", []):
                if x["date"] == res["protocol"]["last_date"]:
                    ev = x.get("event", "promote")
                    log((f"★ {x['h']} 自動換上新模型（明天起生效）：" if ev == "promote" else f"☆ {x['h']} ") + x["text"])
            try:                                                             # v3.26 參數高原：現行參數附近是不是一樣好
                from kosto import plateau
                res["plateau"] = plateau.summary(rows, res, cfg_eff)
            except Exception as e:  # noqa: BLE001
                log(f"參數高原略過：{e}")
    try:                                                              # v3.23 報酬與回撤都勝過 0050 的組合、費氏回撤、知名理論、重疊
        if not room(12, "贏 0050 研究"):
            raise RuntimeError("時間預算不足")
        from kosto import beat0050
        res["beat0050"] = beat0050.summary(R, res)
        if beat_rows:
            res["beat0050"] = beat0050.attach_phases(res["beat0050"], beat_rows)
        for x in res["beat0050"].get("cands") or []:
            f = x.get("full") or {}
            if f:
                log(f"贏 0050 {x['key']}：年化 {f['cagr']:+.1%}（0050 {f['b_cagr']:+.1%}）、回撤 {f['mdd']:.1%}（0050 {f['b_mdd']:.1%}）"
                    + ("｜✅ 全部門檻通過" if x.get("pass") else ("｜觀察" if x.get("observe") else "")))
        for e in res["beat0050"].get("errors") or []:
            log(f"贏 0050 研究：{e}")
    except Exception as e:  # noqa: BLE001
        log(f"贏 0050 研究略過：{e}")
    try:                                                              # v3.16 盤前日報的歷史驗證模型（隔天清晨 cli morning 使用）
        if not room(4, "盤前日報模型"):
            raise RuntimeError("時間預算不足")
        from kosto import morning
        res["morning_model"] = morning.fit(B, res=res)
        mm = res["morning_model"]
        if mm.get("error"):
            log(f"盤前日報模型略過：{mm['error']}")
        else:
            t1 = mm["m1"]["test"]
            log(f"盤前日報模型：大盤開盤預估（2024 年後）相關 {t1['corr']:.2f}、方向命中 {t1['hit']:.0%}（{t1['n_hit']} 天）")
    except Exception as e:  # noqa: BLE001
        log(f"盤前日報模型略過：{e}")
    try:                                                              # v3.49.8 開盤後還有沒有可執行的優勢（O1～O6，扣成本＋多重比較）
        if not room(3, "開盤後檢驗"):
            raise RuntimeError("時間預算不足")
        from kosto import gapcast
        res["openday"] = gapcast.study(B)
        log("開盤後檢驗：" + (res["openday"].get("text") or res["openday"].get("error") or ""))
    except Exception as e:  # noqa: BLE001
        log(f"開盤後檢驗略過：{e}")
    try:                                                              # v3.21 重大消息衝擊：輝達連動排名、黃仁勳事件區間、消息日研究
        if not room(4, "消息衝擊研究"):
            raise RuntimeError("時間預算不足")
        from kosto import shock
        res["shock"] = shock.summary(B)
        lk = shock.lock_events((prev.get("nvda_events") or {}).get("events"), B)      # v3.49.7 事件名單鎖定：第一次認定的數字保留，之後只列差異
        res["auto"]["nvda_events"] = {"events": lk["events"]}
        res["shock"]["locked"] = {"n": len(lk["events"]), "new": lk["new"], "drift": lk["drift"][:20]}
        sl = res["shock"].get("study") or {}
        if sl.get("summary"):
            a_ = sl["summary"][0]
            log(f"輝達特有消息日 {a_['n']} 次：高連動股當天 {a_['d0']:+.2%}、之後 5 日 {a_['d5']:+.2%}、20 日 {a_['d20']:+.2%}（依消息方向調整）")
    except Exception as e:  # noqa: BLE001
        log(f"消息衝擊研究略過：{e}")
    try:
        if not room(12, "觀察名單前瞻追蹤"):
            raise RuntimeError("時間預算不足")
        from kosto import watch
        res["watch"] = watch.evaluate(R, res)                        # v3.12 觀察名單前瞻追蹤（影子模型；不影響選股）
        for x in res["watch"]["errors"]:
            log(f"觀察名單：{x}")
        if room(8, "三個固定層的 2³ 消融"):
            res["factorial"] = watch.factorial(R, res)                # v3.49.6 歷史歸因，不是前瞻證據
    except Exception as e:  # noqa: BLE001
        log(f"觀察名單前瞻追蹤略過：{e}")
    try:                                                              # v3.50.0 各條線實際押在哪裡：權重寫的比例 vs 對名次變異的貢獻（沒有報酬，不影響選股）
        from kosto import influence
        res["influence"] = influence.run(R, res)
        for h, ls in res["influence"]["h"].items():
            a = ls["B0"]["avg"]
            log(f"影響力 {h}：" + "、".join(f"{n} {a['nominal'][i]:.0%}→{a['actual'][i]:.0%}" for i, n in enumerate(res["influence"]["families"])))
    except Exception as e:  # noqa: BLE001
        log(f"各線影響力略過：{e}")
    try:                                                              # v3.49.7 研究證據：M 頭、簡單對照、十分位、衰減、同規模母池、名次來源（歷史歸因）
        if not room(10, "研究證據"):
            raise RuntimeError("時間預算不足")
        from kosto import evidence
        res["evidence"] = evidence.run_all(R, res, log=log)
        ed = ART / "evidence"
        ed.mkdir(parents=True, exist_ok=True)
        for nm, t in evidence.tables(res["evidence"]).items():
            t.to_csv(ed / f"{nm}.csv", index=False, encoding="utf-8-sig")
        s_ = ((res["evidence"].get("simple") or {}).get("mid") or {})
        log("研究證據：" + (s_.get("verdict") or s_.get("error") or "簡單對照沒有結果") + ("｜失敗：" + "、".join(res["evidence"]["errors"]) if res["evidence"]["errors"] else ""))
    except Exception as e:  # noqa: BLE001
        log(f"研究證據略過：{e}")
    try:                                                              # v3.49.8 第二組：名次斜率、分數分攤、因子增量、籌碼增量、母池配對、短線標籤
        if not room(10, "研究證據第二組"):
            raise RuntimeError("時間預算不足")
        from kosto import evidence2
        res["evidence2"] = evidence2.run_all(R, res, log=log)
        ed = ART / "evidence"
        ed.mkdir(parents=True, exist_ok=True)
        for nm, t in evidence2.tables(res["evidence2"]).items():
            t.to_csv(ed / f"{nm}.csv", index=False, encoding="utf-8-sig")
        t_ = res["evidence2"].get("tilts") or {}
        log("研究證據第二組：" + (t_.get("verdict") or "名次斜率沒有結果") + ("｜失敗：" + "、".join(res["evidence2"]["errors"]) if res["evidence2"]["errors"] else ""))
    except Exception as e:  # noqa: BLE001
        log(f"研究證據第二組略過：{e}")
    try:                                                              # v3.51.0 第三組：相對強度減半與移除、營收疊加的作法、KOSTO 母池逐項移除、集保級距、費半事件三段報酬
        if not room(8, "研究證據第三組"):
            raise RuntimeError("時間預算不足")
        from kosto import evidence3
        res["evidence3"] = evidence3.run_all(R, res, log=log)
        ed = ART / "evidence"
        ed.mkdir(parents=True, exist_ok=True)
        for nm, t in evidence3.tables(res["evidence3"]).items():
            t.to_csv(ed / f"{nm}.csv", index=False, encoding="utf-8-sig")
        log("研究證據第三組完成" + ("｜失敗：" + "、".join(res["evidence3"]["errors"]) if res["evidence3"]["errors"] else ""))
    except Exception as e:  # noqa: BLE001
        log(f"研究證據第三組略過：{e}")
    try:                                                              # v3.53.0 第四組：重估頻率 A–D、逐項與整族移除、選池 × 打分、組合方法、產業分錯的影響；五個面向 27 項一起校正；權重橋
        if not room(8, "研究證據第四組"):
            raise RuntimeError("時間預算不足")
        import pandas as pd
        from kosto import evidence4, facets, weightbridge
        res["evidence4"] = evidence4.run_all(R, res, log=log)
        hs = {h: hb.get("chosen_pool") or {} for h, hb in res["horizons"].items()}
        res["facet_proof"] = facets.pack({h: facets.history(B, h, cp["rule"], int(cp["size"])) for h, cp in hs.items() if cp.get("rule")})
        res["weight_bridge"] = {h: {"rows": (t_ := weightbridge.bridge(cfg, h, res["horizons"][h]["latest"]["weights"], B.factors)).to_dict("records"), "bad": weightbridge.check(cfg, h, t_), "shares": weightbridge.shares(cfg, h),
                                    "focus": weightbridge.concentration(res["horizons"][h]["latest"]["weights"]), "meta": weightbridge.meta(res, h, cfg)} for h in hs if (res["horizons"][h].get("latest") or {}).get("weights")}
        ed = ART / "evidence"
        ed.mkdir(parents=True, exist_ok=True)
        for nm, t in evidence4.tables(res["evidence4"]).items():
            t.to_csv(ed / f"{nm}.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame([{**x, **res["weight_bridge"][h]["meta"]} for h in res["weight_bridge"] for x in res["weight_bridge"][h]["rows"]]).to_csv(ed / "weight_bridge.csv", index=False, encoding="utf-8-sig")
        bad_ = [f"{h}：{b}" for h, x in res["weight_bridge"].items() for b in x["bad"]]
        log("研究證據第四組完成；權重橋" + ("對不平：" + "；".join(bad_) if bad_ else "對平") + ("｜失敗：" + "、".join(res["evidence4"]["errors"]) if res["evidence4"]["errors"] else ""))
    except Exception as e:  # noqa: BLE001
        log(f"研究證據第四組略過：{e}")
    try:                                                              # v3.54.0 全部因子重新競爭（RC20）：每 5 個交易日整套重跑、每 20 個交易日提案，不影響 B0；每天的名單已經在快線做完
        from kosto import rc20_daily
        old = {"rc20": res.get("rc20"), "auto": prev}
        full = bool(rc20_daily.due(old["rc20"], B))
        if not room(12 if full else 3, "重新競爭（RC20）" + ("整套重跑" if full else "每日名單")):
            raise RuntimeError("時間預算不足")
        res["rc20"] = rc20_daily.run(B, cfg_eff, res, old, log=log, budget_min=30.0 if full else 5.0, art=ART, phases=phase20)
        if res["rc20"].get("pack") and (res["rc20"].get("ran") or {}).get("asof") == str(B.sig_dates[-1].date()):
            publish_file(ART / "rc20_pack.npz")                        # 兩個檔要成對：只有整套重跑的那一天才有逐日淨值，隔天的報告裡沒有
            publish_file(ART / "rc20_evidence.zip")
    except Exception as e:  # noqa: BLE001
        log(f"重新競爭略過：{e}")                                        # 上一次的結果還在 res["rc20"]，畫面會寫是哪一天算的
    try:                                                              # v3.24 籌碼擁擠（主動式 ETF／投信重倉股在大跌日）
        if not room(3, "擁擠研究"):
            raise RuntimeError("時間預算不足")
        from kosto import crowd
        res["crowd"] = crowd.summary(R, res)
        dn = [x for x in (res["crowd"].get("down") or {}).get("summary") or [] if x.get("n")]
        if dn:
            log(f"擁擠股在 0050 大跌日（{dn[0]['n']} 天）：當天 {dn[0]['d0']:+.2%}、之後 5 日 {dn[0]['d5']:+.2%}、20 日 {dn[0]['d20']:+.2%}（擁擠 − 其他）")
    except Exception as e:  # noqa: BLE001
        log(f"擁擠研究略過：{e}")
    try:                                                              # v3.26 巴菲特式選股（預先登錄的檢驗；不改模型）
        if not room(4, "巴菲特研究"):
            raise RuntimeError("時間預算不足")
        from kosto import buffett
        res["buffett"] = buffett.summary(R, res)
        for x in res["buffett"].get("rows") or []:
            f = x.get("full") or {}
            if f:
                log(f"巴菲特 {x['key']}：年化 {f['cagr']:+.1%}（0050 {f['b_cagr']:+.1%}）、回撤 {f['mdd']:.1%}（0050 {f['b_mdd']:.1%}）"
                    + ("｜✅ 門檻全過（仍需換股日平移確認）" if x.get("pass") else ""))
    except Exception as e:  # noqa: BLE001
        log(f"巴菲特研究略過：{e}")
    try:                                                              # v3.39 進場方式檢驗（等拉回 vs 開盤買；docs/v3.39_protocol.md）
        if not room(6, "進場方式檢驗"):
            raise RuntimeError("時間預算不足")
        from kosto import entry
        setups = {h: (hb["tranches"], hb["chosen_pool"]["rule"], int(hb["chosen_pool"]["size"]), entry.variant_from(hb["chosen"]),
                      int(cfg_eff["horizons"][h]["days"]))
                  for h, hb in res.get("horizons", {}).items() if hasattr(hb.get("tranches"), "iterrows") and hb.get("chosen")}
        res["entry"] = entry.summary(R, setups)
        for h in setups:
            d = res["entry"].get(h) or {}
            if d.get("decision"):
                log(f"進場方式 {h}：{d['decision']['why']}")
    except Exception as e:  # noqa: BLE001
        log(f"進場方式檢驗略過：{e}")
    try:                                                              # v3.42 技術訊號全市場回測（只顯示，不進模型）
        from kosto import techcard
        res["techsig"] = techcard.signal_stats(B)
        for k, row in (res["techsig"].get("signals") or {}).items():
            log(f"技術訊號 {row['name']}：20 日超額 {row.get('ex20', float('nan')):+.2%}（t={row.get('t20', float('nan')):+.1f}）→ "
                f"{techcard.verdict(row)[0]}")
    except Exception as e:  # noqa: BLE001
        log(f"技術訊號回測略過：{e}")
    try:                                                              # v3.44 線型選股＋線型的秘密＋模型 × 線型（docs/v3.44_protocol.md）
        if not room(3, "線型的秘密"):
            raise RuntimeError("時間預算不足")
        from kosto import screens
        sc = {"stats": screens.stats(B), "latest": screens.latest(B)}
        setups = {h: (hb["tranches"], int(cfg_eff["horizons"][h]["days"]))
                  for h, hb in res.get("horizons", {}).items() if hasattr(hb.get("tranches"), "iterrows")}
        sc["overlay"] = screens.overlay(B, setups) if setups else {}
        res["screens"] = sc
        for k, row in (sc["stats"].get("rows") or {}).items():
            log(f"線型 {row['name']}：20 日超額 {row.get('ex20', float('nan')):+.2%}（t={row.get('t20', float('nan')):+.1f}）→ "
                f"{screens.verdict(row)[0]}")
        for h in setups:
            v = screens.overlay_verdict(sc["overlay"].get(h) or {})
            if v:
                log(f"模型 × 線型 {h}：{v}")
    except Exception as e:  # noqa: BLE001
        log(f"線型研究略過：{e}")
    try:                                                              # v3.42 上線以來的真實驗效（前瞻紀錄）
        from kosto import livecheck
        lg = res["auto"].get("picks_log") or []
        if lg:
            res["live"] = livecheck.summary(B, lg, res["auto"].get("live_since"))
            for x in livecheck.verdict(res["live"]):
                log(f"上線驗效：{x}")
    except Exception as e:  # noqa: BLE001
        log(f"上線驗效略過：{e}")
    try:                                                              # v3.26 美股夜盤（台股盤中時段）紀錄：只收集，滿 120 天再評估
        from kosto import overnight
        res["auto"]["overnight_log"] = overnight.update_log(res["auto"].get("overnight_log"), B)
    except Exception as e:  # noqa: BLE001
        log(f"美股夜盤紀錄略過：{e}")


MARGIN_FACTORS = {"c_margin_chg20", "c_short_ratio", "k_hands", "k_paid", "k_calm", "k_egg"}   # 用到融資券資料的因子


def data_status(B, res) -> dict:
    """v2.1 今日名單是否已定版：融資券（約 21:00 公布）尚未更新時，若各期間模型都沒用到融資相關因子，名單不會再變。"""
    dd = B.meta.get("data_dates") or {}
    price = dd.get("price")
    late = {k: dd.get(k) for k in ("institutional", "margin", "valuation") if dd.get(k) and price and dd.get(k) < price}
    used = {}
    for h, hb in res.get("horizons", {}).items():
        w = (hb.get("latest") or {}).get("weights") or {}
        m = [f for f, x in w.items() if f in MARGIN_FACTORS and abs(x) > 1e-6]
        if m:
            used[h] = m
    complete = not late
    final = complete or (set(late) == {"margin"} and not used)
    try:                                                              # v3.49.2：資料日與換股（訊號）日分開記錄，方便追查排程漂移
        import pandas as pd
        sig = {"signal": str(pd.Timestamp(B.sig_dates[-1]).date()), "data": str(pd.Timestamp(B.days[-1]).date()),
               "first_signal": str(pd.Timestamp(B.sig_dates[0]).date()), "n_signals": int(len(B.sig_dates)), "n_days": int(len(B.days))}
    except Exception:  # noqa: BLE001
        sig = {}
    if complete:
        text = "資料完整（收盤、法人、融資券、本益比都是同一天），名單已定版"
    elif final:
        text = f"融資券資料還沒公布（目前到 {late['margin']}），但模型沒有用到融資因子 → 名單已定版"
    else:
        miss = "、".join({"institutional": "三大法人", "margin": "融資券", "valuation": "本益比"}[k] + f"（到 {v}）" for k, v in late.items())
        text = f"初版：{miss} 還沒更新，到齊後（法人約 16:30 前、融資券約 21:30；每 20～30 分鐘自動檢查）名單可能微調"
    return {"price": price, "late": late, "margin_factors": used, "complete": complete, "final": final, "text": text, "schedule": sig}


LINK_FACTORS = ["g_us_beta", "g_us_lead", "g_asia_lead", "t_ind_mom", "g_seg_mom20", "g_seg_lag5", "g_seg_breadth5"]


def linkage_ic(R, res) -> dict:
    """中線（每日研究選定的母池）：各連動因子與之後 20 日報酬的等級相關（IC），逐年平均。"""
    import numpy as np
    import pandas as pd
    hb = res["horizons"].get("mid")
    if hb is None:
        return {}
    rule, size = hb["chosen_pool"]["rule"], int(hb["chosen_pool"]["size"])
    ic = R.ic_report(rule, size, "mid")
    fac = list(R.B.factors)
    yrs = pd.Series(R.B.sig_dates.year)
    out = {}
    for f in LINK_FACTORS:
        if f in fac:
            s = pd.Series(ic[:, fac.index(f)]).groupby(yrs).mean()
            out[f] = {int(y): (float(v) if np.isfinite(v) else None) for y, v in s.items()}
    return {"pool": f"{rule}{size}", "ic": out}


def run_compare(paths, res, B, cfg):
    import numpy as np
    import pandas as pd
    from kosto.compare import Daily, head_to_head, parse_external
    frames = []
    for p in paths:
        frames.append(parse_external(p, Path(p).read_bytes()))
    ext = pd.concat(frames, ignore_index=True)
    daily = Daily.from_bundle(B)
    if (ART / "daily_all.npz").is_file():
        z = np.load(ART / "daily_all.npz")
        daily = Daily(pd.DatetimeIndex(z["days"]), list(z["tickers"]), z["R"], z["OC"], z["OK"], z["bench"])
    ours = {r["days"]: r["tranches"] for r in res["horizons"].values()}
    per, summ = head_to_head(daily, ext, ours, cfg["costs"])
    log(summ.to_string())
    return per, summ


def cmd_demo(a, cfg):
    from kosto.sources.synthetic import write_demo
    from kosto.store import Store
    d = Path(cfg["data"]["dir"])
    if a.fresh and d.exists():
        import shutil
        shutil.rmtree(d)
    st = Store(d)
    if not (d / "SYNTHETIC_DEMO_DATA").exists():
        log(f"產生合成資料 {a.stocks} 檔…")
        log(str(write_demo(st, a.stocks, a.seed, world=True, holders=True, fin=True)))          # v3.49.8：示範也帶美股、集保、季財報，讓連動與研究候選有東西可算
    a.compare_panel = False
    cmd_bundle(a, cfg)
    a.bundle = str(ART / "bundle.npz")
    a.compare = None
    cmd_research(a, cfg)


def cmd_summary(a, cfg):
    """Markdown summary (GitHub Actions job summary)."""
    with open(ART / "results.pkl", "rb") as f:
        res = pickle.load(f)["res"]
    lines = ["## Kosto Lab 研究摘要", "", f"資料至 {res['protocol']['last_date']}｜歷史留出起點 {res['protocol']['holdout_start']}", "",
             "| 期間 | 母池 | 模型 | 開發期CAGR | 0050 | 歷史留出CAGR | 0050 | 市場階段 | 今日名單 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for h, r in res["horizons"].items():
        e, lt = r["eval"], r["latest"]
        f = lambda x: "–" if x is None or x != x else f"{x:+.1%}"  # noqa: E731
        picks = " ".join(f"{x['ticker']}{x['name']}" for x in lt["picks"][:10])
        lines.append(f"| {r['label']} | {r['chosen_pool']['rule']}{r['chosen_pool']['size']} | {r['chosen']['variant']} | "
                     f"{f(e.get('dev_cagr'))} | {f(e.get('dev_bench_cagr'))} | {f(e.get('hold_cagr'))} | "
                     f"{f(e.get('hold_bench_cagr'))} | {lt['market_stage']} | {picks} |")
    print("\n".join(lines))


def latest_dates(cfg) -> dict:
    """各資料集在本機資料庫的最新日期（只讀近 40 天，很快）。"""
    import pandas as pd
    from kosto.store import Store
    out = {}
    try:
        st = Store(cfg["data"]["dir"])
        since = pd.Timestamp.now(tz="Asia/Taipei").tz_localize(None).normalize() - pd.Timedelta(days=40)
        for ds in ("price", "institutional", "margin", "valuation"):
            try:
                f = st.read(ds, since, None, columns=["date"])
                out[ds] = str(pd.Timestamp(f["date"].max()).date()) if len(f) else None
            except Exception:  # noqa: BLE001
                out[ds] = None
    except Exception:  # noqa: BLE001
        pass
    return out


def write_status(cfg, path, extra=None):
    import json
    from kosto.build import progress
    st = progress(cfg)
    st.update(extra or {})
    st["latest"] = latest_dates(cfg)                       # v1.9.1 備援排程判斷「今天的資料（含融資融券）是否已更新」
    if os.getenv("RUN_STARTED"):
        st["run_started"] = os.getenv("RUN_STARTED")
    if (ART / "results.pkl").is_file():
        try:
            with open(ART / "results.pkl", "rb") as f:
                res = pickle.load(f)["res"]
            st["research"] = {"last_date": res["protocol"]["last_date"], "data_date": str((res.get("data_status") or {}).get("price") or res["protocol"]["last_date"]),
                              "built": res["meta"].get("built"), "synthetic": bool(res["meta"].get("synthetic"))}
            from kosto.sealtime import seal_status
            fl = res.get("fastlane") or {}
            st["fast"] = {"ok": bool(fl.get("ok")), "date": st["research"]["data_date"] if fl else "", **{k: fl.get(k) for k in ("have", "expected", "missing", "why", "at")}}      # v3.55.0 看門狗要知道登錄的線有沒有全部算出來
            st["seal"] = seal_status(res)                 # v3.52.0 排程要知道今天的正式封存做了沒有（scripts/fresh_check.py）
            rtiming = res.get("timing")
        except Exception:  # noqa: BLE001
            rtiming = None
    else:
        rtiming = None
    if os.getenv("RUN_STARTED"):                           # v3.28 這次更新的時間明細（GitHub 延遲、資料、名單、選用研究）
        import json as _json
        from kosto.freshness import run_timing
        jobs = {}
        jp = os.getenv("KOSTO_JOBS_JSON")
        if jp and Path(jp).is_file():
            try:
                jobs = _json.loads(Path(jp).read_text(encoding="utf-8") or "{}")
            except ValueError:
                jobs = {}
        st["last_run"] = run_timing(jobs, os.getenv("RUN_STARTED"), os.getenv("RUN_SCHEDULE"), os.getenv("RUN_EVENT"), rtiming)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    if "research" not in st and "research" in old:
        st["research"] = old["research"]
    say = ""
    if os.getenv("RUN_STARTED"):                           # v3.56.0 接力：今天還缺什麼、同一樣東西連續幾輪沒補到；還要等就請 GitHub 開下一輪去守
        try:
            FC = fresh_check()
            now = FC.dt.datetime.now(FC.TPE)
            hol = FC.local_holidays(now.year) | FC.local_holidays(now.year - 1)
            st["relay"] = FC.tally(st, old.get("relay"), now, hol)
            say = FC.handoff(st, now, hol) if st.get("complete") else ""
        except Exception as e:  # noqa: BLE001                                 接力只是多一層保險，失敗就等定時觸發
            say = f"接力沒有成功：{type(e).__name__}: {str(e)[:80]}"
    p.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    if say:
        log(say)
    return st


def fresh_check():
    """scripts/fresh_check.py（只用標準函式庫，流程檔的 init 也直接跑它）。"""
    import importlib.util
    s = importlib.util.spec_from_file_location("kosto_fresh_check", Path(__file__).resolve().parent / "scripts" / "fresh_check.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def cmd_progress(a, cfg):
    from kosto.build import progress
    st = write_status(cfg, a.write, {"stage": a.stage} if a.stage else None) if a.write else progress(cfg)
    log(f"資料完成度 {st['percent']:.1%}：" + "、".join(f"{k} {v:.0%}" for k, v in st["groups"].items()))
    for k, v in st.get("blocked", {}).items():
        log(f"  ⚠ {k}: {v}")
    if a.github_output and os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"complete={'true' if st['complete'] else 'false'}\n")
    print("COMPLETE" if st["complete"] else "INCOMPLETE")


def cmd_auto(a, cfg):
    """Local one-click: build/continue the database, then research + report when complete."""
    from kosto.build import auto_build
    token = os.getenv("FINMIND_TOKEN", "")
    status = Path("status/status.json")
    write_status(cfg, status, {"stage": "downloading"})
    p = auto_build(cfg, token, a.budget, log=log)
    write_status(cfg, status, {"stage": "downloading" if not p["complete"] else "researching"})
    if not p["complete"] and not a.force_research:
        log(f"資料尚未完整（{p['percent']:.0%}）。再執行一次即可續傳。")
        return
    a.compare_panel = True
    cmd_bundle(a, cfg)
    a.bundle = str(ART / "bundle.npz")
    a.compare = [str(x) for x in Path("compare").glob("*") if x.suffix.lower() in (".csv", ".zip")] or None
    a.horizons = None
    cmd_research(a, cfg)
    write_status(cfg, status, {"stage": "done"})


US_LOG = "evidence_us.json.gz"


def cmd_us_build(a, cfg):
    """v3.4 美股資料包（與台股流程完全分開）。"""
    from kosto.us import engine as UE
    prev = None
    if a.prev and Path(a.prev).is_file():
        try:
            prev = UE.loads(Path(a.prev).read_bytes())
            log(f"讀到前一份美股資料包（{prev.get('asof')}），名單續抱用")
        except Exception as e:  # noqa: BLE001
            log(f"前一份美股資料包無法讀取（{e}），不續抱")
    from kosto import vault as VT
    why = "有"
    if prev is None:                                                   # v3.49.9：流程沒下載到 → 自己再問一次；讀不到就用文字備份，兩份都讀不到就停（不拿空白覆蓋名單紀錄）
        prev, why = VT.bring("us_bundle.pkl.gz", UE.loads, log)
    bak, wb = VT.bring(US_LOG, VT.unpack, log)
    if prev is None and bak is None and not (why == wb == "沒有") and os.getenv("KOSTO_ALLOW_FRESH") != "1":
        raise SystemExit(f"讀不到昨天的美股名單紀錄（資料包：{why}；備份：{wb}），先停下來，保留前一份")
    if bak is not None and len(bak[0].get("picks_log") or []) > len((prev or {}).get("picks_log") or []):
        log("⚠ 美股名單紀錄比備份短，已補回")
        prev = {**(prev or {}), "picks_log": bak[0]["picks_log"]}
    B = UE.build(prev=prev, log=log)
    ART.mkdir(exist_ok=True)
    out = ART / "us_bundle.pkl.gz"
    out.write_bytes(UE.dumps(B))
    (ART / US_LOG).write_bytes(VT.pack({"picks_log": B["picks_log"]}, B["asof"], "US"))
    log(f"美股資料包 {B['asof']}：{len(B['tickers'])} 檔、母池 {int(B['universe'].sum())} 檔、"
        f"失敗 {len(B['fail'])} 檔 → {out}（{out.stat().st_size / 1e6:.1f} MB）")
    for h, p in B["picks"].items():
        log(f"  {h}（{p['model']}）：{'、'.join(p['names'])}")
    if len(B["tickers"]) < 300:
        raise SystemExit("美股日線成功檔數太少（< 300），不發布，保留前一份")
    from kosto.remote import RESEARCH_TAG, token_from_env, upload_asset
    if os.getenv("GITHUB_REPOSITORY") and token_from_env():
        try:
            upload_asset(os.environ["GITHUB_REPOSITORY"], RESEARCH_TAG, str(ART / US_LOG), token_from_env())
        except Exception as e:  # noqa: BLE001
            log(f"⚠ 美股名單紀錄備份上傳失敗：{str(e)[:160]}")


def cmd_status(a, cfg):
    from kosto.store import Store
    print(Store(cfg["data"]["dir"]).summary().to_string())


def cmd_morning(a, cfg):
    """v3.16 每日台股盤前日報：讀前一晚的研究結果（含 morning_model）＋盤前即時行情與新聞 → artifacts/morning.json。"""
    import json

    import pandas as pd

    from kosto import morning as M
    now = pd.Timestamp.now(tz="Asia/Taipei")
    day = str(M.report_date(now).date())
    if a.prev and Path(a.prev).is_file() and not a.force:
        try:
            old = json.loads(Path(a.prev).read_text(encoding="utf-8"))
            same_run_day = str(old.get("generated_at", ""))[:10] == str(now.date())        # v3.33：週六的週一版不會擋掉週一清晨的更新
            if old.get("date") == day and old.get("status") == "complete" and same_run_day:
                log(f"{day} 的盤前日報已完成（{old.get('generated_at', '')[:16]}），略過；要重做請加 --force")
                return
        except Exception:  # noqa: BLE001
            pass
    res = {}
    rp = Path(a.results)
    if rp.is_file():
        try:
            with open(rp, "rb") as f:
                res = pickle.load(f).get("res") or {}
        except Exception as e:  # noqa: BLE001
            log(f"讀取研究結果失敗（日報只整理行情與新聞）：{e}")
    model = res.get("morning_model") or {}
    if not model or model.get("error"):
        log("研究結果沒有盤前日報模型（v3.16 以前，或研究失敗）→ 只整理行情與新聞，不做開盤預估")
    live = M.fetch_live(now)
    rep = M.build(model, live, res, now)
    if not rep["us"]["rows"]:
        log("美股報價全部取不到 → 不發布（App 繼續顯示前一份）")
        return 2
    from kosto import vault as VT
    try:
        hist = M.append_hist(VT.carry(a.hist, "morning_hist.json", log), rep)
    except Exception as e:  # noqa: BLE001
        hist = None                                                    # v3.49.9 讀不到昨天的歷史 → 今天不寫，網站上的保留
        log(f"⚠ 日報歷史讀不到，今天不更新：{e}")
    ART.mkdir(exist_ok=True)
    try:                                                              # v3.49.8 開盤前預測封存（kosto.gapcast）；同一天只認第一份合格的
        from kosto import gapcast
        gp = Path(a.prev).parent / "gapcast.json" if a.prev else ART / "gapcast.json"
        old_ = VT.carry(gp, "gapcast.json", log)
        seals = gapcast.seal(old_, model, live.get("quotes") or {}, day, now, extra=[p["ticker"] for p in rep.get("picks") or []])
        (ART / "gapcast.json").write_text(json.dumps(seals, ensure_ascii=False), encoding="utf-8")
        log(f"開盤前預測封存：{'正式' if seals[-1]['formal'] else '不進評分（' + seals[-1]['why'] + '）'}，{len(seals[-1]['stocks'])} 檔，累計 {len(seals)} 份")
    except Exception as e:  # noqa: BLE001
        log(f"開盤前預測封存略過：{e}")
    from kosto import clip                                             # v3.57.0 每日短影片（只講市場，不放名單）；放進同一個檔，做不出來只寫原因
    tok, repo = os.getenv("GH_TOKEN") or os.getenv("GITHUB_TOKEN"), os.getenv("GITHUB_REPOSITORY")
    put = None
    if tok and repo:                                                   # 流程檔有把權杖交給這一步才能另外上傳；沒有就照舊放在日報裡
        from kosto.remote import upload_asset
        put = lambda p: upload_asset(repo, os.getenv("RESEARCH_TAG") or "kosto-research", str(p), tok)                # noqa: E731
    rep["video"] = clip.attach(M.observe(rep), ART / "morning.mp4", log, put)
    (ART / "morning.json").write_text(M.dumps(rep), encoding="utf-8")
    if hist is not None:
        (ART / "morning_hist.json").write_text(M.dumps(hist), encoding="utf-8")
    for x in rep["headline"]:
        log("日報：" + x)
    miss = [k for k, v in rep["sections_ok"].items() if not v]
    log(f"{day} 盤前日報完成（{rep['status']}" + (f"；缺：{'、'.join(miss)}" if miss else "") + "）")


def _long_cfg(cfg) -> dict:
    import yaml
    from kosto import longhist
    return longhist.config(cfg, yaml.safe_load(Path("config/rc21.yaml").read_text(encoding="utf-8")))


def cmd_long_update(a, cfg):
    """v3.55.0 長歷史（2013 年起）只補缺的交易日；另外的資料夾，不碰正式資料。"""
    from kosto import longhist
    from kosto.build import build
    c = _long_cfg(cfg)
    longhist.seed(Path(cfg["data"]["dir"]), Path(c["data"]["dir"]), log)
    log(f"長歷史 {a.group}：{build(c, a.group, os.getenv('FINMIND_TOKEN', ''), a.budget, log=log)}")


def cmd_long_probe(a, cfg):
    from kosto import longhist
    from kosto.sources.official import Http, Official
    longhist.write_probe(longhist.probe(Official(Http(cfg["data"]["pause_sec"], 2, log=log)), log), Path(a.out))


def cmd_long_progress(a, cfg):
    from kosto import longhist
    from kosto.build import progress
    c = _long_cfg(cfg)
    p = progress(c)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(p, ensure_ascii=False), encoding="utf-8")
    longhist.coverage(Path(c["data"]["dir"])).to_csv(Path(a.out).with_name("long_coverage.csv"), index=False, encoding="utf-8-sig")
    log(f"長歷史完成 {p['percent']:.1%}：" + "、".join(f"{k} {v:.0%}" for k, v in p["groups"].items()))


def cmd_rc21(a, cfg):
    """v3.55.0 歷史逐日盲走（RC21 第 4 節）。只讀資料、只寫 evidence/rc21，不連線、不發布、不改正式名單。--long＝用另外回補的長歷史（data_long）。"""
    import yaml
    from kosto import rc21
    from kosto.bundle import Bundle
    rc = yaml.safe_load(Path(a.rc_config).read_text(encoding="utf-8"))
    out, name = Path(a.out or rc.get("out") or "artifacts/evidence/rc21"), "目前的資料包"
    c2 = json.loads(json.dumps(cfg, default=str))
    if a.long:
        lg = rc["long"]
        c2["data"] |= {"dir": lg["dir"], "start": lg["start"]}
        c2["research"]["start"], name, out = lg["signals"], "長歷史", Path(a.out or str(out) + "_long")
        if not (Path(lg["dir"]) / "raw" / "price").is_dir():
            out.mkdir(parents=True, exist_ok=True)
            (out / "blocked.json").write_text(json.dumps([{"what": "2014 年以前的長歷史", "why": f"{lg['dir']} 還沒有資料；自動驗效流程會分批回補"}], ensure_ascii=False), encoding="utf-8")
            log("長歷史還沒有資料，寫下原因後結束")
            return
        from kosto.bundle import build_bundle
        from kosto.panel import build_panel
        from kosto.store import Store
        P = build_panel(Store(lg["dir"]), start=lg["start"])
        log(f"長歷史 panel：{len(P.dates)} 日 × {len(P.tickers)} 檔，{P.dates[0].date()} → {P.dates[-1].date()}")
        B = build_bundle(P, c2, log=log)
        out.mkdir(parents=True, exist_ok=True)
        B.save(out / "bundle_long.npz")
        res = None
    else:
        p = Path(a.bundle) if a.bundle else ART / "bundle.npz"
        if not p.is_file():
            raise SystemExit(f"找不到 {p}：先跑 python cli.py bundle，或下載 kosto-research 的 bundle.npz")
        B = Bundle.load(p)
        rp = Path(a.results) if a.results else ART / "results.pkl"
        res = None
        if rp.is_file():
            with open(rp, "rb") as f:
                res = pickle.load(f)
            res = res.get("res", res)
    log(f"歷史驗效：{name}，{B.sig_dates[0].date()} → {B.sig_dates[-1].date()}" + ("，合成資料" if B.meta.get("synthetic") else "，真實資料"))
    if a.quick:
        rc |= {"phases": 1, "controls": 200, "draws": 1000, "leak_cuts": 0}
    r = rc21.replay(B, c2, res, rc, out, log=log, budget_min=a.budget)
    if a.long or (rc.get("nested") and a.nested):
        from kosto import rc20
        z = rc20.run_all(B, c2, rc21.pools(res, c2), log=log, budget_min=max(20.0, a.budget / 2), art=None)
        keep = {k: z[k] for k in ("spec", "asof", "synthetic", "verdict", "factors", "errors", "n_pit", "seconds")} | {"h": {h: {q: v.get(q) for q in ("days", "start", "end", "nested", "family", "pbo", "cpcv", "diag", "blocked_designs", "tried", "ablation", "grid", "enabled")} | {"rows": v["rows"]} for h, v in z["h"].items()}}
        (out / "nested.json").write_text(json.dumps(keep, ensure_ascii=False, default=str), encoding="utf-8")
        log("跨年度滾動：" + "；".join(f"{h} {v['text']}" for h, v in z["verdict"].items()))
    for h, z in r["h"].items():
        best = max(z["models"].items(), key=lambda q: q[1]["verdict"]["passed"])
        log(f"{h}：{best[1]['name']} 過 {best[1]['verdict']['passed']}／{best[1]['verdict']['of']} 關；{best[1]['verdict']['text']}")


def main(argv=None):
    p = argparse.ArgumentParser(description="Kosto Lab 科斯托蘭尼量化選股實驗室")
    p.add_argument("--config", default=None, help="自訂 YAML（會覆蓋 config/default.yaml 的同名欄位）")
    p.add_argument("--data-dir", default=None)
    sub = p.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("update"); u.add_argument("--group", required=True); u.add_argument("--budget", type=float, default=330)
    b = sub.add_parser("bundle"); b.add_argument("--compare-panel", action="store_true")
    r = sub.add_parser("research")
    r.add_argument("--bundle", default=str(ART / "bundle.npz")); r.add_argument("--quick", action="store_true")
    r.add_argument("--horizons", default=None); r.add_argument("--compare", nargs="*", default=None)
    r.add_argument("--publish", default=None, help="v3.26：核心名單算完後立刻執行的上傳指令（先發布）")
    d = sub.add_parser("demo")
    d.add_argument("--stocks", type=int, default=500); d.add_argument("--seed", type=int, default=7)
    d.add_argument("--quick", action="store_true"); d.add_argument("--fresh", action="store_true")
    d.add_argument("--horizons", default=None)
    sub.add_parser("status")
    rr = sub.add_parser("rc21-replay"); rr.add_argument("--config", dest="rc_config", default="config/rc21.yaml"); rr.add_argument("--bundle", default=None); rr.add_argument("--results", default=None); rr.add_argument("--out", default=None)
    rr.add_argument("--long", action="store_true"); rr.add_argument("--quick", action="store_true"); rr.add_argument("--nested", action="store_true"); rr.add_argument("--budget", type=float, default=120)
    rr.add_argument("--local-only", action="store_true", help="只用本機檔案（本來就不連線；保留給審查者的指令）"); rr.add_argument("--no-publish", action="store_true", help="不發布（本來就不發布）")
    lu = sub.add_parser("long-update"); lu.add_argument("--group", required=True); lu.add_argument("--budget", type=float, default=320)
    lp = sub.add_parser("long-probe"); lp.add_argument("--out", default="artifacts/source_probe.json")
    lg = sub.add_parser("long-progress"); lg.add_argument("--out", default="artifacts/long_progress.json")
    sub.add_parser("summary")
    pg = sub.add_parser("progress"); pg.add_argument("--write", default=None); pg.add_argument("--stage", default=None)
    pg.add_argument("--github-output", action="store_true")
    au = sub.add_parser("auto"); au.add_argument("--budget", type=float, default=600)
    au.add_argument("--quick", action="store_true"); au.add_argument("--force-research", action="store_true")
    pk = sub.add_parser("pack"); pk.add_argument("--group", required=True); pk.add_argument("--out", required=True)
    up = sub.add_parser("unpack"); up.add_argument("archive", nargs="+")
    ub = sub.add_parser("us-build"); ub.add_argument("--prev", default=None)
    mo = sub.add_parser("morning"); mo.add_argument("--results", default=str(ART / "results.pkl"))
    mo.add_argument("--hist", default=None); mo.add_argument("--prev", default=None); mo.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    over = {"data": {"dir": a.data_dir}} if a.data_dir else None
    if a.cmd == "demo" and not a.data_dir:
        over = {"data": {"dir": "data_demo"}}
    cfg = load_config(a.config, over)
    if a.cmd == "pack":
        from kosto.remote import pack
        print(pack(cfg["data"]["dir"], a.group, a.out))
        return
    if a.cmd == "unpack":
        from kosto.remote import unpack
        for x in a.archive:
            if Path(x).is_file():
                unpack(cfg["data"]["dir"], x)
                log(f"解開 {x}")
        return
    {"update": cmd_update, "bundle": cmd_bundle, "research": cmd_research, "demo": cmd_demo,
     "status": cmd_status, "summary": cmd_summary, "progress": cmd_progress, "auto": cmd_auto,
     "us-build": cmd_us_build, "morning": cmd_morning, "rc21-replay": cmd_rc21, "long-update": cmd_long_update, "long-probe": cmd_long_probe, "long-progress": cmd_long_progress}[a.cmd](a, cfg)


if __name__ == "__main__":
    sys.exit(main())
