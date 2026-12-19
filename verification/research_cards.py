"""3.47 研究卡：每個「市場 × 分類 × 期間 × 計分模式」一張，列出證據狀態（不是績效保證）。

    python verification/research_cards.py --demo                       # 用合成示範資料產生格式範本
    python verification/research_cards.py --file private/tw.csv --scope TW [--journal artifacts/import-TW.json.gz]

每張卡：資料版本（原始檔 SHA-256）、時點證明方式、首次使用時間（前瞻日誌第一筆）、母池（檔數與代碼雜湊）、成本、
門檻（開發段選出或固定 65）、開發段五個門檻的批次數、後段（只驗證）的有選股批次、空手批次、未解批次、成交率、
費後平均超額、雙倍成本超額、保守值（平均 − 2.6 標準誤）、批次端點最大回撤、前瞻進度（合格封存／至少 12 組不重疊）、
最壞情境（後段單批最差費後報酬）。合成資料一律標「示範，非實證」。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kosto import daily_data as dt, daily_model as dm, daybook as db      # noqa: E402

NEED = {5: 60, 20: 240, 60: 720, 120: 1440}


def pct(x):
    return "—" if x is None else f"{x * 100:+.2f}%"


def rate(x):
    return "—" if x is None else f"{x * 100:.1f}%"


def card(f, h, journal=None, now=None):
    s = dm.run(f, h, now=now)
    hist = s["history"]
    t = hist["test"]
    j = [e for e in (journal or []) if e.get("key") == s["key"]]
    sig = [e for e in j if e["type"] == "signal" and e["eligible"]]
    worst = None
    x = dm.features(f, h)
    split = 120 + max(0, int((len(f.c) - 120) * .60))
    rets = []
    for i in [i for i in range(120, len(f.c) - h, h) if i >= split]:
        names = dm.slate(x, i, s["threshold"])
        idx = x["score"].notna()
        r = dm.settle(f, i, h, names, idx.columns[idx.iloc[i]].tolist(), s["bp"],
                      {k: min(x["ceiling"][k].iloc[i], float(f.raw[k].iloc[i]) * 1.035) for k in names})
        if r and not r["abstain"]:
            rets.append(r["net"])
    worst = min(rets) if rets else None
    n_all = t["n"] + t["empty"] + t["unknown"]
    return dict(
        market=f.scope, group=s["group"], h=h, model=s["model"], demo=bool(f.demo), key=s["key"],
        data_hash=(s.get("data_hash") or "—")[:16], pit=s.get("pit") or ("不適用（價量）" if s["model"] == "價量" else "未逐欄證明"),
        universe=dict(n=len(f.c.columns), id=dm.digest(sorted(f.c.columns))[:12]), cost_bp=s["bp"],
        threshold=s["threshold"], calibrated=hist["calibrated"], dev=[(r["threshold"], r["n"]) for r in hist["table"]],
        test=dict(n=t["n"], empty=t["empty"], unknown=t["unknown"], abstain_rate=(t["empty"] / n_all) if n_all else None,
                  fill=t["fill"], mean=t["mean"], stress=t["stress"], lower=t["lower"], maxdd=t["maxdd"], worst=worst),
        forward=dict(first=sig[0]["recorded"] if sig else None, eligible=len(sig), need=12, min_days=NEED.get(h)),
        blocked=s["blocked"], verdict="示範，非實證" if f.demo else ("歷史條件通過，仍待前瞻" if hist["passed"] else "證據不足或未通過"))


def markdown(cards):
    out = ["# KOSTO 3.47 研究卡", "", "每張卡是一個獨立實驗。分數只在同一市場、同一分類、同一期間內比較。所有數字都不是績效保證。", ""]
    for c in cards:
        t = c["test"]
        out += [f"## {c['market']} · {c['group']} · {c['h']} 日 · {c['model']}{'（示範，非實證）' if c['demo'] else ''}", "",
                "| 項目 | 內容 |", "|---|---|",
                f"| 規則識別碼 | `{c['key']}` |", f"| 資料版本（SHA-256 前 16 碼） | {c['data_hash']} |", f"| 附加因子時點 | {c['pit']} |",
                f"| 母池 | {c['universe']['n']} 檔（代碼雜湊 {c['universe']['id']}） |", f"| 來回成本 | {c['cost_bp']:.0f} 基點 |",
                f"| 門檻 | {c['threshold']}（{'開發段選出' if c['calibrated'] else '固定研究值 65，非歷史通過'}） |",
                f"| 開發段批次數（門檻:批次） | {'、'.join(f'{a}:{b}' for a, b in c['dev'])} |",
                f"| 後段有選股 / 空手 / 未解 | {t['n']} / {t['empty']} / {t['unknown']} |",
                f"| 空手率 / 成交率 | {rate(t['abstain_rate'])} / {rate(t['fill'])} |",
                f"| 費後平均超額 / 雙倍成本 / 保守值 | {pct(t['mean'])} / {pct(t['stress'])} / {pct(t['lower'])} |",
                f"| 批次端點最大回撤 / 單批最差 | {pct(t['maxdd'])} / {pct(t['worst'])} |",
                f"| 前瞻進度 | 合格封存 {c['forward']['eligible']} 批（需 12 組不重疊，最快約 {c['forward']['min_days']} 個交易日）"
                f"{'，首次 ' + c['forward']['first'] if c['forward']['first'] else '，尚未開始'} |",
                f"| 目前阻擋 | {'、'.join(c['blocked']) or '無'} |", f"| 結論 | **{c['verdict']}** |", ""]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--file")
    ap.add_argument("--scope", default="TW")
    ap.add_argument("--journal")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    feeds = []
    if a.demo:
        for sc in dt.LABELS:
            f = dt.demonstration(sc)
            feeds += [f.subset(g) for g in sorted({v["group"] for v in f.info.values()})]
    elif a.file:
        f = dt.csv_feed(a.file, a.scope)
        feeds += [f.subset(g) for g in sorted({v["group"] for v in f.info.values()})]
    else:
        ap.error("請用 --demo 或 --file")
    journal = db.read(Path(a.journal).read_bytes())["journal"] if a.journal else None
    cards = [card(f, h, journal, now="2026-12-15 17:00+08:00" if a.demo else None) for f in feeds for h in ((20, 60, 120) if f.etf else (5, 20, 60))]
    md = markdown(cards)
    if a.out:
        Path(a.out).write_text(md, encoding="utf-8")
        Path(a.out).with_suffix(".json").write_text(json.dumps(cards, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(md[:1500])


if __name__ == "__main__":
    main()
