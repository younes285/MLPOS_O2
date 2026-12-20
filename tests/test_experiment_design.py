"""Known-example planning math, feasibility, invalid inputs and protected design constraints."""
import copy
import math
from pathlib import Path

import pytest
from scipy.stats import norm
from statsmodels.stats.power import NormalIndPower
import yaml

from rag_data.experiment_design import (achieved_power, allocation_envelope, cost_proxies, incremental_tokens,
    minimum_detectable_effect, normal_formula, sample_size, validate_config)

ROOT = Path(__file__).parents[1]


def test_known_two_proportion_example_and_closed_normal_formula():
    # Standard two-sided .5 -> .6 example: about 388 per arm for 80% power.
    row = sample_size(.5, .1)
    assert row['participants_per_variant'] == 388
    expected = (norm.ppf(.975) * math.sqrt(2 * .55 * .45)
                + norm.ppf(.8) * math.sqrt(.5 * .5 + .6 * .4)) ** 2 / .1 ** 2
    assert normal_formula(.5, .1) == pytest.approx(expected)
    assert abs(row['normal_formula_n_unrounded'] - row['participants_per_variant']) < 1
    assert achieved_power(.5, .1, 387, 387) < .8 <= achieved_power(.5, .1, 388, 388)


def test_standard_cohen_h_example_independent_variance_stabilized_crosscheck():
    n = NormalIndPower().solve_power(effect_size=.2, alpha=.05, power=.8)
    assert n == pytest.approx(392.443, abs=.002)


def test_actual_pilot_scenario_does_not_claim_capacity_is_powered():
    row = sample_size(.38, 4 / 150)
    assert row['total_participants'] == 10534 and not row['feasible']
    assert row['power_at_capacity'] == pytest.approx(.407698, abs=1e-6)
    assert sample_size(.38, .04)['total_participants'] > 4000
    assert sample_size(.38, .05)['total_participants'] == 3024


def test_mde_inverts_power_and_imbalance_is_not_silently_balanced():
    mde = minimum_detectable_effect(.38, 2000, 2000)
    assert mde == pytest.approx(.04341976626, abs=1e-9)
    assert achieved_power(.38, mde, 2000, 2000) == pytest.approx(.8)
    assert achieved_power(.38, .05, 1919, 2081) != achieved_power(.38, .05, 2000, 2000)
    assert minimum_detectable_effect(.38, 2, 2) is None


def test_hash_allocation_planning_interval_and_independent_capacity():
    result = allocation_envelope(4000)
    assert (result['lower_arm_count'], result['upper_arm_count']) == (1919, 2081)
    assert result['actual_interval_probability'] >= .99
    assert result['lower_arm_count'] + result['upper_arm_count'] == 4000


@pytest.mark.parametrize('baseline,effect,alpha', [(0,.1,.05),(1,.1,.05),(.38,0,.05),(.38,-.1,.05),
    (.9,.2,.05),(.38,.05,0),(.38,.05,1),(float('nan'),.1,.05),(.38,float('inf'),.05),(True,.1,.05)])
def test_invalid_statistical_parameters(baseline, effect, alpha):
    with pytest.raises(ValueError):
        sample_size(baseline, effect, alpha)


@pytest.mark.parametrize('n', [0,-1,2.5,True])
def test_invalid_sample_counts(n):
    with pytest.raises(ValueError):
        achieved_power(.38, .05, n, 2000)


def test_cost_proxy_zero_resolutions_and_incomplete_counts_are_not_zero_cost():
    assert cost_proxies(1000, 10, 0)['tokens_per_resolved'] is None
    assert cost_proxies(1000, 10, 0)['undefined_reason'] == 'zero_resolved_questions'
    value = cost_proxies(1000, 10, 5, False)
    assert value['tokens_per_resolved'] == 200 and value['seconds_per_resolved'] == 2
    assert value['token_proxy_is_lower_bound'] and not value['monetary_cost_claimed']
    assert incremental_tokens(100, 300, 10, 12) == 100
    assert incremental_tokens(100, 300, 10, 10) is None
    assert incremental_tokens(100, 300, 10, 8) is None
    with pytest.raises(ValueError):
        cost_proxies(10, -1, 2)


def test_proposed_configuration_capacity_and_no_self_approval():
    c = yaml.safe_load((ROOT / 'configs/ab_experiment.yaml').read_text(encoding='utf-8'))
    assert validate_config(c, 4000)
    for mutate in (lambda x: x['sample'].update(total=4001), lambda x: x['sample'].update(repeat_questions=True),
                   lambda x: x['approval'].update(design_approved=True), lambda x: x['allocation'].update(B=.6),
                   lambda x: x['primary'].update(resolution_rule='F1 >= 0.5'),
                   lambda x: x['stopping'].update(early_success_stopping=True),
                   lambda x: x['sample'].update(source='pilot'),
                   lambda x: x['approval'].update(final_inference_authorized=True)):
        bad = copy.deepcopy(c)
        mutate(bad)
        with pytest.raises(ValueError):
            validate_config(bad, 4000)


def test_pipeline_fingerprints_remain_frozen():
    import hashlib,json
    frozen=json.loads((ROOT/'reports/phase5_frozen_configurations.json').read_bytes())
    for path,expected in frozen['pipeline_sources'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected
