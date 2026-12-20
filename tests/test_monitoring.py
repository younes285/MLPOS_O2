import json
from pathlib import Path
import pytest
from rag_data.monitoring import render


def test_historical_experiment_and_live_health_are_separate_without_inference():
    summary=json.loads((Path(__file__).parents[1]/'reports/phase8_v2_summary.json').read_bytes())
    output=render(summary,{'api':0,'ollama':1,'qdrant':1})
    assert 'o2_historical_requests{experiment="o2_rag_ab_v2",variant="A",population="all"} 2072' in output
    assert 'o2_live_service_up{service="api"} 0' in output
    assert '# TYPE o2_historical_tokens_total_observed gauge' in output
    assert 'question_id' not in output
    assert 'answer' not in output


def test_nonfinite_metrics_cannot_silently_enter_dashboard():
    summary=json.loads((Path(__file__).parents[1]/'reports/phase8_v2_summary.json').read_bytes())
    summary['metrics']['A']['all']['mean_latency_ms']=float('nan')
    with pytest.raises(ValueError):
        render(summary,{})
