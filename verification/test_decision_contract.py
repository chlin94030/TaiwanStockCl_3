"""Red tests for proposed NEW contracts, run separately from the official tests.
Before refactoring, copy these cases to production interfaces as described in README.
Do not use the frozen JSON as input. All examples operate on live Python functions.
"""
import pytest
import audit_v344 as a

@pytest.fixture(scope='module')
def obs():
    return a.run()

def test_baseline_scope_344(obs):
    # v3.44 control only. Version or retire this guard if the registry changes.
    # v3.49：註冊表多 4 個 R2′ 專用因子（direction 0、inactive，不進綜合分與正式模型）→ 68 + 4；下一行的族計數不變。
    # v3.49.1：再多 1 個 R2′ 專用 f_bp_rc11（負淨值排最後；direction 0、inactive）→ 68 + 5。
    assert obs['registry_n']==68+5
    assert [sum(d.values()) for d in obs['families'].values()]==[26,54,47]

def test_no_immature_labels_in_model_selection(obs):
    q=obs['holdout_test']
    assert q['before']==q['after'], 'P0-02. Mature developed labels before selection.'

def test_holdout_availability_never_selects_cutoff(obs):
    q=obs['holdout_availability']
    assert q['before']['T']==q['after']['T'], 'P0-02. Count only eligible development rows.'

def test_below_cutoff_is_no_selection(obs):
    assert obs['threshold']['in_backtest']==0, 'P0-03. Remove forced top three.'

def test_failed_model_has_no_investable_picks(obs):
    assert obs['threshold']['in_log']==0, 'P0-03. No action for unvalidated model.'

def test_revisions_retained(obs):
    q=obs['threshold']
    assert q['after_second_publication_history_len']==2 and not q['first_overwritten'], 'P0-09'

def test_low_coverage_cannot_create_buyable_90(obs):
    # The proposed 80% gate may return NaN/None or a blocked descriptive record.
    q=obs['missing_families']['full_and_missing_scores'][1]
    assert q is None or not a.np.isfinite(q) or q < 90, 'P1-04. Also assert non-tradability via new decision API.'

def test_historical_schedule_is_immutable(obs):
    q=obs['signal_anchor']
    assert q['old']==q['shared'], 'P0-05. Append-only scheduled signals, separate latest preview.'

def test_split_does_not_change_historical_nominal_qualification(obs):
    q=obs['later_split_can_change_old_eligibility']
    assert q[0] and q[1], 'P0-06. Use nominal prices at original timestamp.'

def test_stale_revenue_expires_by_instrument(obs):
    assert obs['stale_rev_at_2024_08_15'] is None,'P0-06. No cross-name stale carry.'

def test_missing_quotes_not_zero(obs):
    assert obs['US']['not_quoted_with_zero_change']==0, 'P0-07. Unquoted is unknown.'

def test_k7_current_target_matches_the_backtested_schedule(obs):
    q=obs['portfolio']['K7_core_at_same_date']
    assert q['simulated_rule']==pytest.approx(q['display_rule']), 'P0-10'

def test_explicit_reserve_is_kept(obs):
    # This is a new policy for portfolios below 100% invested, not a default K allocation.
    q=obs['portfolio']['hypothetical_cash_reserve']
    assert q['cash_left']>=q['intended']-1e-6,'P0-10. Either leave unallocated funds in cash or reject before plan().'

def test_invalid_price_is_handled(obs):
    assert obs['portfolio']['missing_price']=='handled','P0-10. Return skip reason and preserve finite cash.'

def test_no_final_week_signal_wednesday(obs):
    assert not obs['checks']['wednesday_weekly_trigger'],'P0-11. 2026-12-16 is not the last session of its week.'

def test_costs_versioned(obs):
    assert not obs['checks']['snapshot_cost_change_same_config_hash'],'P0-09'

def test_historical_payload_verified(obs):
    assert not obs['checks']['old_ticker_field_edit_still_verifies'],'P0-09'
