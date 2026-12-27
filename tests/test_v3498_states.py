"""v3.49.8 籌碼狀態代碼：RC15 第 8 頁五個反例。"""
import numpy as np
import pandas as pd
import pytest

from kosto import states as S


def test_streak_does_not_jump_over_a_missing_day():
    assert np.array_equal(S.streak(np.array([[1.], [1.], [np.nan], [0.], [1.]]))[:, 0], [1, 2, np.nan, 0, 1], equal_nan=True)       # RC15 例四：舊算法 1、2、2、2、3
    assert np.array_equal(S.streak(np.array([[1.], [np.nan], [1.], [-1.], [-1.]]))[:, 0], [1, np.nan, 1, -1, -2], equal_nan=True)


def test_ratio_uses_the_same_days_for_both_sides():
    inst, vol = np.full((20, 1), 100.), np.full((20, 1), 10_000.)
    inst[:2], vol[2:4] = np.nan, np.nan                                   # 各有 18 日，共同只有 16 日（RC15 例三）
    r, k = S.ratio(inst, vol, 20, 18)
    assert k[-1, 0] == 16 and np.isnan(r[-1, 0])
    vol[:] = 10_000.
    r, k = S.ratio(inst, vol, 20, 18)
    assert k[-1, 0] == 18 and r[-1, 0] == pytest.approx(.01)


def test_long_absence_never_turns_into_not_eligible():
    raw = np.full((300, 3), np.nan)
    raw[0, 0] = 500                                                       # 出現一次之後空白 250 日以上（RC15 例四上半）
    raw[:, 1] = 500
    st, age = S.margin_state(raw, np.zeros((300, 3), np.int8))
    assert st[-1].tolist() == [S.SUSPENDED, S.OK, S.NOT_LISTED] and age[-1].tolist() == [299, 0, -1]
    st, _ = S.margin_state(raw, np.full((300, 3), S.NO_FILE, np.int8))
    assert st[-1].tolist() == [S.NO_FILE, S.OK, S.NO_FILE]                 # 沒有檔案的日子，不能推論有沒有資格


def test_no_source_record_means_unknown_not_complete():
    d = pd.bdate_range("2026-01-02", periods=5)
    fs = S.file_state(None, d, ["a", "b"], ["TWSE", "TPEX"])
    assert (fs == S.UNKNOWN).all() and (S.inst_state(np.ones((5, 2), bool), fs) == S.UNKNOWN).all()
    assert np.isnan(S.values(np.ones((5, 2)), S.inst_state(np.ones((5, 2), bool), fs), np.ones((5, 2), bool))).all()


def test_file_state_separates_boards_and_partial_files():
    d = pd.bdate_range("2026-01-02", periods=40)
    tk = [f"a{i}" for i in range(10)] + [f"b{i}" for i in range(10)]
    bd = ["TWSE"] * 10 + ["TPEX"] * 10
    r = pd.DataFrame([(x, t) for x in d for t in tk], columns=["date", "ticker"])
    r = r[~((r["date"] == d[30]) & r["ticker"].str.startswith("b"))]                        # 櫃買那天沒有檔案
    r = r[~((r["date"] == d[35]) & r["ticker"].isin([f"a{i}" for i in range(3, 10)]))]      # 證交所那天只有 3 列
    fs = S.file_state(r, d, tk, bd)
    assert (fs[30, 10:] == S.NO_FILE).all() and (fs[30, :10] == S.OK).all() and (fs[35, :10] == S.PARTIAL).all() and (fs[36] == S.OK).all()
    seen = np.ones((40, 20), bool)
    seen[35, 3:10] = False
    seen[20, 0] = False
    st = S.inst_state(seen, fs)
    assert st[20, 0] == S.ZERO and st[35, 5] == S.PARTIAL                                    # 檔案完整、沒列到＝零交易；檔案不完整、沒列到＝未知


def test_endpoints_must_be_really_observed():
    raw = np.full((40, 2), 500.)
    raw[35:, 0] = np.nan                                                  # 末五日缺融資（RC15 例二）；面板會沿用前值，正式端點不行
    st, _ = S.margin_state(raw, np.where(np.isfinite(raw), S.OK, S.NO_FILE).astype(np.int8))
    ch = S.endpoint(raw, st, 20)
    assert np.isnan(ch[-1, 0]) and ch[-1, 1] == 0 and np.isfinite(ch[34, 0])
    f = np.ones((40, 2))
    f[30:, 1] = 1.1
    raw[30:, 1] *= 1.1
    st, _ = S.margin_state(raw, np.where(np.isfinite(raw), S.OK, S.NO_FILE).astype(np.int8))
    assert S.endpoint(raw, st, 20, f)[-1, 1] == pytest.approx(0)          # 配股 10%：不是散戶加碼
