"""KOSTO 自動驗效（v3.55.0）：GitHub 定時呼叫，App 沒開也照跑。每個步驟都可以單獨在自己電腦跑一次。

  python autopilot.py plan                看現在該做什麼（寫到 $GITHUB_OUTPUT）
  python autopilot.py track               盤中暫估（只用已封存的名單）
  python autopilot.py settle              封存名單到期對答案、算漂移、確認這份結果能不能當最後一份好的
  python autopilot.py watch               看門狗：漏了就補跑、補不起來才通知
  python autopilot.py done replay|long    歷史重播完成後記一筆
  python autopilot.py review              每季升降級審查
  python autopilot.py rollback            退回上一份好的研究結果（自動判斷；--force 直接退）
狀態、紀錄與結果都是 JSON，放在 kosto-research Release；沒有 GitHub 環境時只讀寫 artifacts/，不連線。"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import pandas as pd

from kosto import autopilot as AP
from kosto import duty as DY

ART, STATUS = Path("artifacts"), Path(os.getenv("KOSTO_STATUS") or "status/status.json")
REPO, TAG = os.getenv("GITHUB_REPOSITORY"), "kosto-research"


def token():
    from kosto.remote import token_from_env
    return token_from_env()


def pull(*names, need: bool = False) -> list[str]:
    """從 Release 取檔到 artifacts/；沒有 GitHub 環境就用本機的。回傳拿不到的。"""
    lost = []
    for n in names:
        if REPO:
            from kosto.remote import fetch_asset
            try:
                ART.mkdir(exist_ok=True)
                (ART / n).write_bytes(fetch_asset(REPO, TAG, n, token()))
                continue
            except FileNotFoundError:
                pass
            except Exception as e:  # noqa: BLE001
                if n == "autopilot.json":                                       # 讀不到狀態不能當成第一次，不然整份紀錄會被空的蓋掉
                    raise SystemExit(f"讀不到 {n}（{str(e)[:120]}），這次先停，下一次排程再試") from None
                print(f"{n} 下載失敗：{str(e)[:120]}")
        if not (ART / n).is_file():
            lost.append(n)
    if need and lost:
        raise SystemExit("缺檔案：" + "、".join(lost))
    return lost


def push(*names) -> None:
    if not REPO or not token():
        return
    from kosto.remote import upload_asset
    for n in names:
        if (ART / n).is_file():
            upload_asset(REPO, TAG, str(ART / n), token())
            print(f"已上傳 {n}")


def results() -> dict:
    with open(ART / "results.pkl", "rb") as f:
        r = pickle.load(f)
    return r.get("res", r)


def out(**kv) -> None:
    p = os.getenv("GITHUB_OUTPUT")
    if p:
        with open(p, "a", encoding="utf-8") as f:
            f.writelines(f"{k}={v}\n" for k, v in kv.items())


def private() -> bool:
    """這個 repo 是不是私人的（問不到就當作是，省著用分鐘數）。"""
    if not REPO or not token():
        return False
    try:
        import requests
        from kosto.remote import API, _headers
        r = requests.get(f"{API}/repos/{REPO}", headers=_headers(token()), timeout=20)
        r.raise_for_status()
        return bool(r.json().get("private"))
    except Exception:  # noqa: BLE001
        return True


def cmd_plan(a, st):
    x = AP.plan(st, AP.read(STATUS), AP.now_tw(), a.job, private())
    for k, v in x.items():
        print(f"要做 {AP.JOB_ZH.get(k, k)}：{v}")
    if not x:
        print("現在沒有要做的事")
    light = [k for k in x if k in ("track", "settle", "review")]
    heavy = next((k for k in ("replay", "long", "backfill") if k in x), "")
    out(light=" ".join(light), heavy=heavy)
    return st


def cmd_track(a, st):
    pull("watchlist.json", "intraday.json")
    w = AP.read(ART / "watchlist.json")
    if not w.get("lists"):
        return AP.record(st, "track", "", "skipped", a.t0, AP.now_tw(), note="還沒有正式封存的名單")
    from kosto.quotes import Quotes, channel
    ts = sorted({t for x in w["lists"].values() for t in x["picks"]})
    ch = [channel("0050", "TWSE"), *[channel(t, w["boards"].get(t, "")) for t in ts]]
    q = Quotes(timeout=10)
    df = q.fetch(ch)
    if not len(df):
        return AP.record(st, "track", "", "failed", a.t0, AP.now_tw(), note=q.error or "沒有報價")
    now = AP.now_tw()
    ok, n = AP.fresh_rate(df, now)
    st = AP.note_quotes(st, now, ok, n)
    AP.dump({**AP.track(w, df, now, AP.read(ART / "intraday.json")), "fresh": [ok, n], "fuse": AP.fuse(st, str(now.date()))}, ART / "intraday.json")
    push("intraday.json")
    st["gates"] = {**(st.get("gates") or {}), "track": AP.now_tw().isoformat()}
    return AP.record(st, "track", "盤中", "ok", a.t0, AP.now_tw(), note=f"{len(df)} 檔報價")


def cmd_settle(a, st):
    from kosto import rc21_forward as F
    from kosto.bundle import Bundle
    pull("results.pkl", "bundle.npz", need=True)
    B, res = Bundle.load(ART / "bundle.npz"), results()
    data = str(B.days[-1].date())
    auto, good = res.get("auto") or {}, st.get("good") or {}
    bad = AP.sane(res, good)
    f = F.build(B, B.meta["config"], auto)
    AP.dump(f, ART / "forward.json")
    AP.dump(AP.watchlist(B, auto), ART / "watchlist.json")
    st["drift"] = AP.drift(B, res)
    st["control"] = AP.control(st, auto, st["drift"])
    AP.dump(st["control"], ART / "control.json")
    push("forward.json", "watchlist.json", "control.json")
    seal = max((str(r.get("data_asof")) for r in auto.get("seals") or [] if r.get("role") in ("official", "official_partial")), default="")
    st["gates"] = {**(st.get("gates") or {}), "settle": data, "settle_seal": seal}
    if bad:
        st["bad"] = {"at": AP.now_tw().isoformat(), "data": data, "why": bad}
        print("這份結果不收為好的版本：" + "；".join(bad))
    else:
        for n in ("results.pkl", "bundle.npz"):                                 # 最後一份好的：之後有壞的可以整組退回
            p = ART / n.replace(".", "_good.", 1)
            p.write_bytes((ART / n).read_bytes())
        push("results_good.pkl", "bundle_good.npz")
        st["good"] = {"data": data, "version": (res.get("meta") or {}).get("version") or (res.get("extras") or {}).get("version"), "seals": len(auto.get("seals") or []), "at": AP.now_tw().isoformat(), "synthetic": bool(B.meta.get("synthetic"))}
        st["bad"] = None
    print(f"結算到 {data}：{len({(r["line"], r["h"]) for r in f["rows"]})} 組名單、已結清且能證明早於開盤 {f['due_today']} 份、前瞻帳 {len(f['accounts'])} 本；漂移 {st['drift']['level']}（{st['drift']['text'][:80]}）")
    return AP.record(st, "settle", f"資料日 {data}", "ok" if not bad else "failed", a.t0, AP.now_tw(), AP.key_of("settle", data, seal), "；".join(bad))


def cmd_done(a, st):
    """重的工作由工作流程執行，做完來這裡記錄（成功才推進閘門；失敗下一次會再做）。"""
    data = str((AP.read(STATUS).get("research") or {}).get("data_date") or AP.last_trading(AP.now_tw()))[:10]
    ok = a.status in ("success", "ok")
    src = {"replay": ("evidence/rc21", "rc21"), "long": ("evidence/rc21_long", "rc21_long")}.get(a.what)
    note = a.note or ""
    if a.what == "backfill":
        p = AP.read(ART / "long_progress.json")
        st["long"] = {**(st.get("long") or {}), "asked": True, "percent": p.get("percent"), "complete": bool(p.get("complete")), "at": AP.now_tw().isoformat(), "groups": p.get("groups"), "probe": AP.read(ART / "source_probe.json") or (st.get("long") or {}).get("probe")}
        note = f"完成 {float(p.get('percent') or 0):.1%}"
    elif ok and src:
        d = ART / src[0]
        x = AP.read(d / "rc21.json")
        if not x:
            ok, note = False, "沒有產生結果檔"
        else:
            if (d / "nested.json").is_file():
                x["nested"] = AP.read(d / "nested.json")
            AP.dump(x, ART / f"{src[1]}.json")
            if (d / "rc21_evidence.zip").is_file():
                (ART / f"{src[1]}_evidence.zip").write_bytes((d / "rc21_evidence.zip").read_bytes())
            push(f"{src[1]}_evidence.zip", f"{src[1]}.json")                       # 先放大檔、最後才換 App 會讀的那一份
            st["gates"] = {**(st.get("gates") or {}), a.what: data}
            lk = [r for r in x.get("leak") or [] if not r.get("ok")]
            note = f"{x.get('signal_days')} 個決策日、{x.get('phases')} 個起點" + (f"；截斷檢查有 {len(lk)} 次不一致" if lk else "")
    return AP.record(st, a.what, note, "ok" if ok else "failed", a.t0, AP.now_tw(), AP.key_of(a.what, data), note)


def cmd_review(a, st):
    pull("results.pkl", need=True)
    pull("forward.json", "rc21.json", "rc21_long.json")
    data = str((AP.read(STATUS).get("research") or {}).get("data_date") or AP.last_trading(AP.now_tw()))[:10]
    r = AP.review(AP.read(ART / "forward.json"), AP.read(ART / "rc21.json"), AP.read(ART / "rc21_long.json"), results().get("auto") or {}, data)
    st["reviews"] = [*(st.get("reviews") or []), r][-12:]
    st["gates"] = {**(st.get("gates") or {}), "review": r["quarter"]}
    print(f"{r['quarter']} 審查：建議升級 {r['promote'] or '沒有'}；停止新封存 {r['stop'] or '沒有'}")
    return AP.record(st, "review", r["quarter"], "ok", a.t0, AP.now_tw(), AP.key_of("review", r["quarter"]))


def cmd_rollback(a, st):
    """研究結果壞了（名單空、日期倒退、封存鏈變短）就整組換回最後一份好的。前瞻紀錄備份（evidence_log）是另外的檔，不受影響。"""
    if not st.get("bad") and not a.force:
        print("目前這一份是好的，不用退")
        return st
    if pull("results_good.pkl", "bundle_good.npz"):
        print("還沒有存過好的版本")
        return AP.record(st, "rollback", "", "failed", a.t0, AP.now_tw(), note="沒有可以退回的版本")
    for n in ("results.pkl", "bundle.npz"):
        (ART / n).write_bytes((ART / n.replace(".", "_good.", 1)).read_bytes())
    push("bundle.npz", "results.pkl")
    why = "；".join((st.get("bad") or {}).get("why") or ["手動"])
    st["rollbacks"] = [*(st.get("rollbacks") or []), {"at": AP.now_tw().isoformat(), "to": st.get("good"), "why": why}][-20:]
    st["bad"] = None
    print(f"已退回 {(st.get('good') or {}).get('data')} 的版本：{why}")
    return AP.record(st, "rollback", why, "ok", a.t0, AP.now_tw())


def cmd_watch(a, st):
    assets, busy = {}, set()
    if REPO and token():
        from kosto.remote import latest_runs, release_info
        assets = {k: v["updated_at"] for k, v in (release_info(REPO, TAG, token()).get("assets") or {}).items()}
        for w in ("pipeline.yml", "morning.yml"):
            if any(r["status"] != "completed" for r in latest_runs(REPO, token(), 5, w)):
                busy.add(w)
    now = AP.now_tw()
    c = AP.check(st, AP.read(STATUS), now, assets)
    st = DY.note(st, c, AP.last_trading(now, (23, 59) if AP.is_trading(now.normalize().tz_localize(None)) else (0, 0)), now)      # v3.58.0 應跑台帳：每天每一項有沒有準時，事後補做不改記
    st, go, ev = AP.react(st, c, now, busy)
    st["checks"], st["heartbeat"] = c, now.isoformat()
    for x in c:
        print(("  好  " if x["ok"] else "  缺  ") + f"{x['name']}：{x['text']}")
    if REPO and token():
        from kosto.remote import dispatch
        ref = os.getenv("GITHUB_REF_NAME") or "main"
        for f in go:
            w, _, job = f.partition(":")
            try:
                dispatch(REPO, w, token(), ref, {"job": job} if job else {"check": "false"} if w == "pipeline.yml" else {})
                print(f"已自動補跑 {f}")
            except Exception as e:  # noqa: BLE001
                print(f"補跑 {f} 失敗：{str(e)[:120]}")
        if "pipeline.yml" not in go and "pipeline.yml" not in busy:        # v3.56.0 交易日中午以後沒有人在守今天的資料 → 請每日流程開始守（多十幾個啟動機會）
            try:
                say = feed(now)
                if say:
                    print(say)
            except Exception as e:  # noqa: BLE001
                print(f"沒有請成：{str(e)[:120]}")
        try:
            issue(st, ev)
        except Exception as e:  # noqa: BLE001
            print(f"通知失敗：{str(e)[:120]}")
    elif go:
        print("（沒有 GitHub 環境，只列出要補跑的）" + "、".join(go))
    return st


def feed(now) -> str:
    """今天還缺東西、又沒有每日流程在跑 → 開一輪去守（scripts/fresh_check.py 的接力）。"""
    import importlib.util
    s = importlib.util.spec_from_file_location("kosto_fresh_check", Path(__file__).resolve().parent / "scripts" / "fresh_check.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    t = now.to_pydatetime()
    return m.handoff(AP.read(STATUS), t, m.local_holidays(t.year) | m.local_holidays(t.year - 1))


def issue(st: dict, ev: dict) -> None:
    """一張 Issue 管全部：有事開、內容變了更新、全好了關。"""
    import requests
    from kosto.remote import API, _headers
    h, t = _headers(token()), AP.issue_text(st)
    n = st.get("issue")
    if t and not n:
        r = requests.post(f"{API}/repos/{REPO}/issues", headers=h, json={"title": t[0], "body": t[1]}, timeout=30)
        r.raise_for_status()
        st["issue"] = r.json()["number"]
    elif t and (ev["open"] or ev["close"]):
        requests.patch(f"{API}/repos/{REPO}/issues/{n}", headers=h, json={"body": t[1]}, timeout=30).raise_for_status()
    elif not t and n:
        requests.patch(f"{API}/repos/{REPO}/issues/{n}", headers=h, json={"state": "closed", "state_reason": "completed"}, timeout=30).raise_for_status()
        st["issue"] = None


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="KOSTO 自動驗效")
    s = p.add_subparsers(dest="cmd", required=True)
    x = s.add_parser("plan"); x.add_argument("--job", default="auto")
    for n in ("track", "settle", "watch", "review"):
        s.add_parser(n)
    x = s.add_parser("done"); x.add_argument("what", choices=["replay", "long", "backfill"]); x.add_argument("--status", default="success"); x.add_argument("--note", default="")
    x = s.add_parser("rollback"); x.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    a.t0 = AP.now_tw()
    pull("autopilot.json")
    st = AP.read(ART / "autopilot.json")
    if (ART / "autopilot.json").is_file() and not st:
        raise SystemExit("autopilot.json 讀不懂，先停；不拿空白狀態蓋掉紀錄")
    st.setdefault("since", str(a.t0.date()))
    try:
        st = globals()[f"cmd_{a.cmd}"](a, st)
        code = 0
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        st = AP.record(st, a.cmd, "", "failed", a.t0, AP.now_tw(), note=f"{type(e).__name__}: {e}")
        print(f"{a.cmd} 失敗：{type(e).__name__}: {e}")
        code = 1
    if a.cmd != "plan":
        from kosto import __version__
        st["version"] = __version__
        if REPO:
            pull("autopilot.json")                                                  # 存之前再讀一次：這段時間別的工作可能也寫了
            st = AP.merge(st, AP.read(ART / "autopilot.json"))
        AP.dump(st, ART / "autopilot.json")
        push("autopilot.json")
    print(json.dumps({"cmd": a.cmd, "at": str(pd.Timestamp(a.t0).floor("s"))}, ensure_ascii=False))
    return code


if __name__ == "__main__":
    sys.exit(main())
