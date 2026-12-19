"""Run separately from the legacy suite. Failures describe desired new behavior.
Adapt each fixture to the new entry point after the UI and ledger refactor.
"""
import pytest
import decision_probes as p

@pytest.fixture(scope='module')
def ui():return p.ui_checks()
def test_route_inventory(ui): assert ui["pages"]==21  # original scope only
def test_fresh_count(ui): assert ui['price_fit_eligible']<=ui['live_rows']
def test_top_actions_require_fresh_quote(ui):
    assert sum(('可買' in v or '可小量買' in v) for v in ui['display'])<=ui['top5_live_count']
def test_not_all_overpriced(ui):assert not ui['all_warnings_claim_too_expensive']
def test_empty_evidence_has_no_green():assert p.home_status()['no_observations']['lamp']!='green'
def test_only_settled_determine_evidence():assert p.home_status()['mature_negative_pending_positive']['lamp']!='green'
def test_open_fill_does_not_depend_on_later_low():
    q=p.entry_timing()
    assert q['open110_low110']==q['open110_low108']
def test_no_partial_fill_if_both_legs_locked():
    assert not p.entry_timing()['delivered_flags_when_all_5_locked']['D']
def test_no_upgrade_on_risk_failure_or_tie(): assert not p.promotion()['new_champion']
def test_mark_date_excluded(): assert p.promotion()['gain_entirely_on_mark_day']==0
@pytest.mark.parametrize("k",['tw_2027_01_01_1030','tw_2027_02_02_1030','us_2026_11_26_1030','us_2026_11_27_1430'])
def test_not_regular_session(k):assert p.calendar_cases()[k] not in ['regular','盤中']
def test_rank_counterexample_is_detected():
    x=p.selection()
    assert x['rank_ic']>0.70 and x['top5_minus_all_pp']<0

