"""v3.51.0 逐項移除、事件三段報酬、完整權重表（RC17 工單 07、11）。用很小的假資料檢查「只動一件事」與「買不到的報酬不能算進去」。"""
import types

import numpy as np
import pandas as pd
import pytest

from kosto import evidence3 as E3, weightbook as WB


def test_scaling_one_factor_keeps_the_total_weight_and_the_other_ratios():
    W = [None, np.array([.4, -.2, .3, .1], np.float32)]
    a = E3.scale(W, 0, .5)
    assert a[0] is None and np.abs(a[1]).sum() == pytest.approx(1.0) and a[1][0] == pytest.approx(.2)
    assert a[1][1] / a[1][2] == pytest.approx(-.2 / .3) and a[1][2] / a[1][3] == pytest.approx(3)          # 其他欄之間的比例不變
    b = E3.scale(W, 0, 0.0)
    assert b[1][0] == 0 and np.abs(b[1]).sum() == pytest.approx(1.0)
    c = E3.scale([np.array([1.0, 0, 0], np.float32)], 0, 0.0)                                                # 整條線只有這一項：拿掉就沒有東西可排，原樣退回，不亂補
    assert c[0][0] == 1.0
    assert W[1][0] == pytest.approx(.4)                                                                      # 原本的權重沒有被改到


def test_moving_a_weight_moves_all_of_it_and_nothing_else():
    w = E3.move([np.array([.4, -.2, .3], np.float32)], 0, 2)[0]
    assert list(np.round(w, 6)) == [0, -.2, .7]


class _B:
    """六檔、四期、兩個月的小資料包，只放母池重建要用的欄位。"""
    def __init__(self):
        self.meta = {"rules": ["ADV", "KOSTO"]}
        self.factors = ["c_inst2y", "k_paid", "f_roe"]
        self.sig_dates = pd.to_datetime(["2026-01-05", "2026-01-12", "2026-02-02", "2026-02-09"])
        T, N = 4, 6
        self.a = {"RANKS": np.zeros((2, T, N), int), "U": np.ones((T, N, 3))}
        self.a["RANKS"][0] = [[1, 2, 3, 4, 5, 6]] * T
        self.a["RANKS"][1] = [[1, 2, 3, 4, 5, 6]] * T
        self.a["U"][:, :, 0] = [6, 5, 4, 3, 2, 1]
        self.a["U"][:, :, 1] = [1, 2, 3, 4, 5, 6]
        self.a["U"][:, :, 2] = [1, 1, 1, 9, 9, 9]


def test_pool_rebuild_changes_only_on_the_first_rebalance_of_a_month():
    b = _B()
    b.a["U"][1, :, 0] = [1, 2, 3, 4, 5, 60]                                                                  # 月中資料變了，不能換池
    m = E3.rebuild(b, 3)
    assert (m[0] == m[1]).all() and (m[2] == m[3]).all() and m.sum(1).tolist() == [3, 3, 3, 3]


def test_dropping_a_pool_item_removes_that_item_only():
    b = _B()
    full, no_liq = E3.rebuild(b, 3), E3.rebuild(b, 3, "流動性")
    assert full[0, 0] and not (full[0] == no_liq[0]).all()                                                   # 流動性第一名靠流動性進來，拿掉就換人
    assert sum(E3.PARTS.values()) == pytest.approx(1.0) and "階段" not in "".join(E3.PARTS)                  # 母池公式裡沒有階段條件，文件也不能這樣寫


def test_part_scores_ignore_names_that_are_not_eligible():
    x = E3._pct(np.array([1.0, 2.0, np.nan, 4.0]), np.array([True, True, True, False]))
    assert x[0] == 0 and x[1] == 1 and np.isnan(x[2]) and np.isnan(x[3])


def test_short_holder_history_is_listed_but_never_concluded(monkeypatch):
    monkeypatch.setattr(E3, "base", lambda R, res, h: (("KOSTO", 300), None, None, types.SimpleNamespace(Z=None, members=None), None))
    R = types.SimpleNamespace(B=types.SimpleNamespace(factors=["f"], meta={"x1_factors": []}, a={}))
    x = E3.k4(R, {}, "mid")
    assert not x["ok"] and x["weeks"] == 0 and "不推論" in x["text"] and len(x["rows"]) == 4


def test_tables_label_synthetic_data_and_keep_failures_visible():
    ev = {"synthetic": True, "errors": {"revrel": "KeyError: x"}, "rs120": {"pool": "KOSTO300", "rows": [{"version": "原值（B0）", "swap": 0.0}]}, "k1": {"error": "資料包缺 KOSTO 母池或它的組成"}, "k4": {"rows": [], "pool": "KOSTO300"}}
    t = E3.tables(ev)["ablation_real"]
    assert set(t["資料"].dropna()) == {"合成"}
    s = t.to_string()
    assert "KeyError" in s and "缺 KOSTO" in s and "event_windows" not in E3.tables(ev)                       # 算不出來的寫明原因，不悄悄少一列


# ------------------------------------------------------------------ 完整權重表
def _res():
    B = types.SimpleNamespace(factors=["a", "t_rs120", "f_ep"], meta={"factor_zh": ["甲", "相對強度", "本益比"]}, tickers=["1", "2", "3"], a={"U": np.array([[[1, .2, 0], [1, .3, np.nan], [0, .1, .4]]], float)})
    w = {"t_rs120": .6, "f_ep": -.4, "a": 0.0}
    res = {"horizons": {"mid": {"latest": {"date": "2026-12-25", "weights": w}, "factor_table": pd.DataFrame({"factor": ["t_rs120", "f_ep"], "coverage": [.9, .5], "weight": [.5, -.5]})}}}
    return B, res


def test_every_non_zero_coefficient_has_a_row_with_coverage(monkeypatch):
    B, res = _res()
    monkeypatch.setattr("kosto.loop.pool_members", lambda b, r: {"mid": {"members": "1|2|3", "rule": "KOSTO", "size": 300}})
    t = WB.book(B, res)
    fin = t[t["模型層"] == "最終係數"].set_index("代號")
    assert set(fin.index) == {"t_rs120", "f_ep"} and WB.missing(B, res, t) == {}                             # 係數是 0 的不列；不是 0 的一個都不能少
    assert fin.at["t_rs120", "有值檔數"] == 3 and fin.at["f_ep", "有值檔數"] == 1 and fin.at["f_ep", "適用檔數"] == 3
    assert fin["占絕對值"].sum() == pytest.approx(1.0) and set(t["模型層"]) == {"研究估計", "最終係數"}          # 兩層都列、而且分開寫
    assert WB.missing(B, res, t[t["代號"] != "f_ep"]) == {"mid": ["f_ep"]}                                   # 少一列就抓得出來


def test_identical_layers_are_not_listed_twice(monkeypatch):
    B, res = _res()
    res["horizons"]["mid"]["factor_table"]["weight"] = [.6, -.4]
    monkeypatch.setattr("kosto.loop.pool_members", lambda b, r: {})
    assert set(WB.book(B, res)["模型層"]) == {"最終係數"}
