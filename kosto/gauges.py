"""v3.50.0 兩個分開的指標（另一份審查第五節、docs/v3.50.0_protocol.md 第 6 節第 3 條）與異地備份距今天數。

資料品質（DQ）：今天這份資料能不能用。逐項檢查「過／沒過／還不知道」，列幾項過、最重要的一個原因。不換算成百分比，也不拿好的項目抵掉壞的。
模型信心（MC）：模型值不值得放錢。只看前瞻證據的檢查點、停用狀態與試行上限；沒有到第一個檢查點就是「待證」，不給中間分數。
兩個不相加：資料壞掉和模型不準是兩回事。
"""
from __future__ import annotations

import html as _h
import json
from pathlib import Path

import pandas as pd

from .verdicts import STAGES

ROOT = Path(__file__).resolve().parents[1]
OFFSITE = ROOT / "config" / "offsite_backup.jsonl"
OFFSITE_DAYS = 31
LADDER = tuple(c for c, _ in STAGES)                                            # 試行上限的五格
MC_ZH = {"stop": "停用", "wait": "待證", "low": "低", "mid": "中", "high": "高"}


# ---------------------------------------------------------------- 異地備份
def offsite_rows(path: Path | None = None) -> list[dict]:
    """config/offsite_backup.jsonl：一行一次備份 {"date", "sha256", "where"}。格式不對的行略過並回報，不當成有備份。"""
    p = path or OFFSITE
    out = []
    if not p.is_file():
        return out
    for x in p.read_text(encoding="utf-8").splitlines():
        if not x.strip().startswith("{"):
            continue
        try:
            r = json.loads(x)
            pd.Timestamp(r["date"])
            if len(str(r["sha256"])) != 64 or any(c not in "0123456789abcdef" for c in str(r["sha256"])):          # v3.51.0 以前用 assert，python -O 會跳過
                raise ValueError("sha256")
            out.append({"date": str(r["date"]), "sha256": str(r["sha256"]), "where": str(r.get("where", ""))})
        except (ValueError, KeyError, TypeError):
            continue
    return sorted(out, key=lambda r: r["date"])


def offsite(now=None, path: Path | None = None) -> dict:
    """上次異地備份距今幾天。沒有紀錄＝不知道，不當成 0 天。未來的日期不算。"""
    now = (pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="Asia/Taipei").tz_localize(None)).normalize()
    rows = [r for r in offsite_rows(path) if pd.Timestamp(r["date"]) <= now]
    if not rows:
        return {"days": None, "last": None, "ok": False, "text": "還沒有異地備份的紀錄"}
    d = int((now - pd.Timestamp(rows[-1]["date"])).days)
    return {"days": d, "last": rows[-1], "ok": d <= OFFSITE_DAYS, "text": f"上次異地備份距今 {d} 天" + ("" if d <= OFFSITE_DAYS else f"，超過 {OFFSITE_DAYS} 天")}


def offsite_line(raw: bytes, day: str, where: str) -> str:
    """要貼進 config/offsite_backup.jsonl 的那一行；雜湊是整個備份檔的 SHA-256，之後可以用任何工具重算核對。"""
    import hashlib
    return json.dumps({"date": day, "sha256": hashlib.sha256(raw).hexdigest(), "where": where.strip()[:60]}, ensure_ascii=False)


def verify_backup(raw: bytes, now_auto: dict | None) -> dict:
    """還原演練（不寫入任何東西）：打得開、雜湊相符、而且現在的紀錄包含它的每一筆。"""
    from . import vault as VT
    try:
        old, head = VT.unpack(raw)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "text": f"打不開或內容和雜湊不符：{type(e).__name__}"}
    a, b = VT.counts(old), VT.counts(now_auto or {})
    short = [k for k, n in a.items() if b.get(k, 0) < n]
    return {"ok": not short, "asof": head.get("asof"), "saved": head.get("saved"), "n": sum(a.values()),
            "text": f"備份到 {head.get('asof')}，共 {sum(a.values()):,} 筆，雜湊相符" + ("；現在的紀錄都包含它" if not short else f"；現在的紀錄比備份少 {len(short)} 項（{'、'.join(short[:3])}），請用備份補回")}


# ---------------------------------------------------------------- 資料品質
def dq(cutoff, expected, dates: dict | None, data_status: dict | None, chain_stale: bool | None, vault: dict | None, quality: dict | None, back: dict | None, synthetic: bool = False) -> dict:
    """每一項回傳 True／False／None（還不知道）。why＝依重要性第一個沒過的。"""
    d = dates or {}
    base = d.get("price")
    late = [z for k, z in (("institutional", "三大法人"), ("margin", "融資融券"), ("valuation", "本益比")) if d.get(k) and base and d[k] < base]
    ds = data_status or {}
    v = vault or {}
    it = [("研究資料是最新交易日", None if expected is None else pd.Timestamp(cutoff).date() >= pd.Timestamp(expected).date(), f"資料到 {pd.Timestamp(cutoff):%m/%d}" + (f"，應該要有 {pd.Timestamp(expected):%m/%d}" if expected is not None else "")),
          ("各來源同一天到齊", None if not base else not late, "、".join(late) + "比收盤價舊" if late else "收盤、法人、融資、估值同日"),
          ("名單已定版", None if not ds else bool(ds.get("final", ds.get("complete"))), str(ds.get("text") or "23:00 後定版")),
          ("每日封存沒有中斷", None if chain_stale is None else not chain_stale, "最近一個交易日還沒有正式封存" if chain_stale else "封存鏈接續"),
          ("前瞻紀錄有備份、沒有缺漏", None if not v else bool(v.get("saved")) and not (v.get("restored") or v.get("kept")), "這次從備份補回過紀錄" if (v.get("restored") or v.get("kept")) else "每次研究另存一份"),
          ("基準 0050 沒有不可能的報酬", None if quality is None or "bench_bad_days" not in quality else int(quality["bench_bad_days"]) == 0, f"0050 有 {(quality or {}).get('bench_bad_days', 0)} 天超過漲跌幅"),
          (f"{OFFSITE_DAYS} 天內有異地備份", None if back is None else bool(back["ok"]), (back or {}).get("text", ""))]
    items = [{"name": n, "ok": ok, "note": t} for n, ok, t in it]
    good, bad = sum(x["ok"] is True for x in items), [x for x in items if x["ok"] is False]
    return {"ok": good, "n": len(items), "unknown": sum(x["ok"] is None for x in items), "items": items, "why": bad[0]["note"] if bad else "", "text": f"{good}／{len(items)} 項過", "synthetic": bool(synthetic)}


# ---------------------------------------------------------------- 畫面
def html(q: dict, m: dict, rows: dict, zh: dict, gates: dict | None = None) -> str:
    """兩欄：左邊資料品質（幾項過、逐項列出），右邊模型信心（三個期間各走到哪個檢查點、此刻可以新增多少、差哪一關）。gates＝kosto.capgate.gate() 的結果。"""
    e = lambda s: _h.escape(str(s))                                            # noqa: E731
    mk = {True: ("ok", "過"), False: ("no", "沒過"), None: ("na", "不明")}
    li = "".join(f"<li class='{mk[x['ok']][0]}'><b>{mk[x['ok']][1]}</b><span>{e(x['name'])}<small>{e(x['note'])}</small></span></li>" for x in q["items"])
    a = (f"<div><h4>資料品質</h4><div class='n'>{q['ok']}<i>/{q['n']}</i></div><p>{e('先處理：' + q['why'] if q['why'] else '每一項都過')}</p><ul>{li}</ul></div>")
    st = {"停用": "no", "退回基準": "no"}
    g = gates or {}
    now = lambda h: float((g.get(h) or {}).get("addable") or 0)                # noqa: E731
    li = "".join(f"<li class='{st.get(x['kill']['state'], 'na')}'><b>{now(h):.0%}</b><span>{e(zh.get(h, h))}：不重疊的到期名單 {x['n']}／{x['cap']['need']} 份<small>{e((g.get(h) or {}).get('gap') or x['kill']['state'])}</small></span></li>" for h, x in rows.items())
    cap = max((now(h) for h in rows), default=0.0)
    b = (f"<div><h4>模型信心</h4><div class='n'>{e(m['text'].split(' ')[0])}</div><p>{e(m['why'])}。左邊的百分比，是此刻因為模型而能新增的部位；下面的小字是還差哪一關。</p><ul>{li}"
         + "<li class='na'><b>階梯</b><span class='st'>" + "".join(f"<i{' class=on' if abs(s - cap) < 1e-9 else ''}>{s:.0%}</i>" for s in LADDER) + "<small>證據只到 5%；再往上要另外核准、滿 60 筆真實成交；任何一項擋住就回到 0</small></span></li></ul></div>")
    return f"<div class='kq-dqs'>{a}{b}</div>"


# ---------------------------------------------------------------- 模型信心
def mc(row: dict | None) -> dict:
    """row＝kosto.verdicts 中線那一列 {n, cap: {cap, need, …}, kill: {state, …}}。"""
    if not row:
        return {"level": "wait", "text": "待證", "why": "還沒有前瞻紀錄"}
    n, need, cap = int(row.get("n") or 0), int((row.get("cap") or {}).get("need") or 0), float((row.get("cap") or {}).get("cap") or 0)
    st = (row.get("kill") or {}).get("state")
    if st in ("停用", "退回基準"):                                          # v3.51.0（第二份審查）：以前只認「退回基準」，資料污染造成的「停用」會顯示成待證
        return {"level": "stop", "text": "停用", "why": str((row.get("kill") or {}).get("why") or "已觸及停用線") if st == "停用" else "到了檢查點而且比 0050 差，已退回基準"}
    if st == "人工檢視":
        return {"level": "stop", "text": "警戒", "why": "排序能力警戒，要人工檢視；期間不新增"}
    if n < need:
        return {"level": "wait", "text": f"待證 {n}／{need}", "why": f"中線不重疊的到期名單 {n}／{need} 份，還不能判斷"}
    k = "high" if cap >= .40 else "mid" if cap >= .25 else "low"
    return {"level": k, "text": MC_ZH[k], "why": f"不重疊 {n} 份；因模型新增的部位上限 {cap:.0%}"}
