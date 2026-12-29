#!/usr/bin/env python3
"""v3.53.0：RC18 第 10.1 節指定的檔案 → docs/v3530/pack/，索引寫明每一個是真實、模擬還是合成。
    python verification/rc18_pack.py        # 需要 artifacts/（python cli.py demo --stocks 300 --seed 7）
示範資料只有剛上線的三份名單，沒有到期的；逐席帳與淨值橋改用「同一份資料包往前 60 個換股日、各挑前八名」補出來的名單，
只證明格式與對帳，數字沒有意義。真實的同名檔由使用者的每日研究產生，在報告 ZIP 的 evidence/。"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "docs" / "v3530" / "pack"

NOTE = {"seal_manifest.csv": ("合成", "01 應封清單：每個交易日恰好一個結果"), "seal_audit.json": ("合成", "01 應封幾天、各種結果幾天、外部收件成立幾天"), "pit_lineage.csv": ("規則（真實）", "02 73 個因子的來源、公布時間、可用規則、修訂、時點狀態"),
        "orders.csv": ("合成", "04 紙上委託：每一席預定與實際的買賣日、狀態；真實成交一律待證"), "seat_ledger.csv": ("合成", "04 每一席五塊相加、直接算、對帳差"), "nav_bridge.csv": ("合成", "04 名單平均、帳戶、配對 0050、固定 0050"),
        "benchmark_split.csv": ("合成", "04 「一般股與 0050」再拆：台積電一檔、其他成分股"), "calendar.csv": ("合成", "04 每個交易日：有沒有名單、封存、帳戶與影子線有沒有算進去"), "unfilled.csv": ("合成", "04 沒買到的那幾份：保留現金、假設買到"),
        "gate_matrix.csv": ("規則（真實）", "05 六關 × 三種狀態＝729 列，逐列跑正式程式"), "decision_log.jsonl": ("合成", "05 三個期間這一次的放行決定，一行一筆"), "factor_evidence.csv": ("合成", "07 73 個因子 × 3 個期間的兩段證據、方向、係數"),
        "shadow_registry.csv": ("合成", "07 全部影子線；真實 12/24 的在 ../real/shadow_registry.csv"), "gate_power.csv": ("模擬（答案已知）", "08 單次、全部檢查點、三個期間合計、換版本重來的誤放率"), "protocol.json": ("規則（真實）", "08 放行與換模規則，和誤放率放在一起"),
        "schedule_replay.csv": ("合成", "03 重估頻率 A～D"), "leave_out.csv": ("合成", "07 逐項與整族移除"), "pool_chip.csv": ("合成", "07 選池 × 打分四格"), "pool_chip_effects.csv": ("合成", "07 選池與打分各自的作用"), "construction.csv": ("合成", "07 名次加權、等權、同產業三檔；滑價放大"),
        "sector_noise.csv": ("合成", "02 產業分錯 5%、10%、20% 對結果的影響"), "weight_bridge.csv": ("合成", "03 逐層係數；真實 12/24 的在 ../real/weight_bridge.csv")}


def restore(res: dict) -> None:
    """刪除本機紀錄後，從另外存的備份重建：重建結果要逐字相同；截斷與改過內容的備份要拒絕。"""
    import hashlib

    from kosto import __version__
    from kosto import vault as VT
    auto, log = res["auto"], []
    raw = VT.pack(auto, str(res["protocol"]["last_date"]), __version__)
    old, head = VT.unpack(raw)
    log.append(f"1 打包 {len(raw):,} bytes，SHA-256 {hashlib.sha256(raw).hexdigest()}；打開核對通過，{sum(VT.counts(old).values())} 筆，資料到 {head['asof']}")
    lost = {k: v for k, v in old.items() if k not in ("seals", "picks_log")}
    back, fixed = VT.merge(lost, old)
    js = lambda x: json.dumps(x, sort_keys=True, default=str)                                              # noqa: E731
    assert js(back) == js(old)
    log.append(f"2 刪掉封存鏈與正式名單，再從備份補回：{'、'.join(fixed)}；和原本逐字相同")
    for nm, b in (("截斷", raw[:-30]), ("中間改一個位元組", raw[: len(raw) // 2] + bytes([raw[len(raw) // 2] ^ 1]) + raw[len(raw) // 2 + 1:])):
        try:
            VT.unpack(b)
            raise SystemExit(f"{nm}的備份竟然打得開")
        except SystemExit:
            raise
        except Exception as e:  # noqa: BLE001
            log.append(f"3 {nm}的備份：拒絕（{type(e).__name__}）")
    (OUT / "restore_log.txt").write_text("還原演練（合成資料，同一台機器）。異地空機還原要使用者在另一台電腦做：App 的「系統狀態 → 前瞻紀錄保全」。\n" + "\n".join(log) + "\n", encoding="utf-8")


def main() -> int:
    from kosto import dossier as D
    from kosto import evidence4, proofs
    from kosto.bundle import Bundle
    res = pickle.loads((ROOT / "artifacts" / "results.pkl").read_bytes())["res"]
    B = Bundle.load(ROOT / "artifacts" / "bundle.npz")
    assert B.meta.get("synthetic"), "這支程式只處理示範資料，不能拿真實資料的結果覆蓋"
    OUT.mkdir(parents=True, exist_ok=True)
    out = D.files(B, res, proofs.gates(res))
    from kosto.facets import members
    log = []
    for h, d in (("short", 5), ("mid", 20), ("long", 60)):
        cp = res["horizons"][h]["chosen_pool"]
        for i in range(len(B.sig_dates) - 60, len(B.sig_dates)):
            m = members(B, cp["rule"], int(cp["size"]), i)
            w = [2 * (8 - k) / 72 + .0 for k in range(8)]
            log.append({"date": str(B.sig_dates[i].date()), "h": h, "days": d, "picks": [str(B.tickers[j]) for j in m[:8]], "sealed": True, "w": [x / sum(w) for x in w]})
    more = D.files(B, {**res, "auto": {**res["auto"], "picks_log": log}}, proofs.gates(res))
    for k in ("orders.csv", "seat_ledger.csv", "nav_bridge.csv", "benchmark_split.csv", "calendar.csv", "unfilled.csv"):
        out[k] = more[k]
    if res.get("evidence4"):
        out |= {f"{k}.csv": t for k, t in evidence4.tables(res["evidence4"]).items()}
    if res.get("weight_bridge"):
        out["weight_bridge.csv"] = pd.DataFrame([{**x, **b["meta"]} for b in res["weight_bridge"].values() for x in b["rows"]])
    bad = [k for k, v in out.items() if isinstance(v, pd.DataFrame) and "錯誤" in v]
    L = ["# RC18 指定的檔案（示範版）", "", "「合成」只證明流程、格式與對帳，數字沒有意義。真實的同名檔在使用者每日研究的報告 ZIP `evidence/`；已經能用真實資料重算的在 `../real/`。", "", "| 檔案 | 資料 | 列數 | 內容 |", "|---|---|---:|---|"]
    for k in NOTE:
        v = out.get(k)
        if v is None:
            continue
        if isinstance(v, pd.DataFrame):
            t = v if len(v) <= 1500 else v.iloc[:1500]
            t.to_csv(OUT / k, index=False, encoding="utf-8-sig", float_format="%.10g")
            n = f"{len(v):,}" + ("（只附前 1,500 列）" if len(v) > 1500 else "")
        else:
            (OUT / k).write_text(v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
            n = "—"
        L.append(f"| `{k}` | {NOTE[k][0]} | {n} | {NOTE[k][1]} |")
    L += ["", "| 其他 | 資料 | 內容 |", "|---|---|---|", "| `../real/` | 真實（2026-12-24 報告） | 席數、日曆、三個 0050、11/23、摩擦、權重橋、全部影子線；`verification/real_rc18.py` 重算 |", "| `../family_size.csv` | 模擬（答案已知） | 三個期間合計的誤放率與收緊後的門檻 |",
          "| `../facet_calibration.csv` | 模擬（答案已知） | 三種檢定方法在重疊資料上的實際誤判率 |", "| `../cases.csv`、`../red_on_3.52.0.txt` | 人工反例 | T01～T12 在 3.52.0 與 3.53.0 的結果 |", "| `restore_log.txt` | 合成 | 打包、核對、刪除、從備份補回、拒絕損壞檔 |",
          "| `../ui_decision_contract.md` | 規則 | 哪些字不准出現、每個狀態能顯示什麼 |", "| `../device_test.md` | 空 | 真機與非作者測試的題目；結果 0／30 |", "| `../workorders_rc18.csv` | — | RC18 十個工單各做到哪裡、還差什麼 |"]
    (OUT / "INDEX.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    restore(res)
    d = out["seat_ledger.csv"]
    x = float(d["對帳差"].abs().max()) if len(d) else None
    print(f"{len(L)} 行索引、{len(d)} 席，最大對帳差 {x}；出錯的檔 {bad}")
    return 1 if bad or (x or 0) > 1e-9 else 0


if __name__ == "__main__":
    raise SystemExit(main())
