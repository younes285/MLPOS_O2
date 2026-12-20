import copy
import json
from pathlib import Path
import pytest
import yaml
from rag_data.final_analysis import compare, ratio

ROOT=Path(__file__).parents[1]


def inputs():
    return (json.loads((ROOT/'reports/phase8_v2_summary.json').read_bytes()),
        yaml.safe_load((ROOT/'configs/ab_experiment.yaml').read_bytes()),
        json.loads((ROOT/'reports/phase6_statistical_analysis_plan.json').read_bytes()))


def test_descriptive_evidence_cannot_promote_even_with_positive_effect():
    s,d,p=inputs()
    s['metrics']['B']['all']['resolution_rate']=.99
    result=compare(s,d,p)
    assert result['decision']=='Keep_A'
    assert result['primary_p_value'] is None
    assert result['formal_guardrail_status']=='INCONCLUSIVE'
    assert not result['outcome_significance_tests_performed']


def test_observed_resource_excess_is_not_formal_guardrail_test():
    s,d,p=inputs()
    before=copy.deepcopy(s)
    result=compare(s,d,p)
    assert result['guardrail_point_estimates']['all']['B_mean_tokens']['point_estimate_exceeds_limit']
    assert result['differences']['resolution_percentage_points']==pytest.approx(-.7237379644)
    assert s==before


def test_incomplete_or_wrong_denominator_rejected():
    s,d,p=inputs()
    s['metrics']['A']['all']['assigned']-=1
    with pytest.raises(ValueError):
        compare(s,d,p)


def test_undefined_resource_ratios_are_not_zero():
    assert ratio(2,0) is None
