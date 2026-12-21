import copy
import json
from pathlib import Path
import sys

import pytest
import yaml
from rag_data.resource_control import ResourceMonitor

ROOT=Path(__file__).parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from serve_v2 import setup_config,provenance
from final_v2 import make_manifest,C


def reading(ram=4*2**30,disk=4*2**30):
    return dict(ram_available_bytes=ram,disk_free_bytes=disk)


def test_warning_latches_and_recovery_requires_sustained_headroom(tmp_path):
    m=ResourceMonitor(C,tmp_path/'monitor.jsonl')
    for t in range(7):
        m.update(reading(2**30),t)
    assert m.snapshot()['must_pause']
    for t in range(7,67):
        m.update(reading(),t)
    with pytest.raises(RuntimeError):
        m.acknowledge_resume()
    m.update(reading(),67)
    m.acknowledge_resume()
    assert not m.snapshot()['must_pause']


def test_critical_memory_does_not_become_automatic_experiment_failure(tmp_path):
    m=ResourceMonitor(C,tmp_path/'monitor.jsonl')
    for t in range(62):
        result=m.update(reading(400*2**20),t)
    assert result['critical_sustained']and result['must_pause']
    assert 'terminated'not in result


def test_telemetry_gap_resets_recovery_and_does_not_fake_sustained_low_ram(tmp_path):
    m=ResourceMonitor(C,tmp_path/'monitor.jsonl')
    m.update(reading(400*2**20),0)
    result=m.update(reading(400*2**20),100)
    assert result['telemetry_gap']and result['must_pause']and not result['critical_sustained']
    result=m.update(reading(),101)
    assert result['safe_seconds']==0


def test_disk_gate_and_outcomes_cannot_influence_monitor(tmp_path):
    m=ResourceMonitor(C,tmp_path/'monitor.jsonl')
    assert m.update(reading(disk=2**30),0)['must_pause']
    m1=ResourceMonitor(C,tmp_path/'other.jsonl')
    values=[reading()for _ in range(10)]
    assert not any(m1.update(v,t)['must_pause']for t,v in enumerate(values))


def test_scientific_design_unchanged():
    new=setup_config()
    old=yaml.safe_load((ROOT/'configs/ab_experiment.yaml').read_bytes())
    comparable=copy.deepcopy(new)
    comparable.pop('recovery_protocol')
    comparable['experiment_id']=old['experiment_id']
    comparable['assignment']['assignment_salt']=old['assignment']['assignment_salt']
    comparable['status']=old['status']
    comparable['approval']=old['approval']
    assert comparable==old
    assert provenance()['pipeline_fingerprint']==json.loads((ROOT/'reports/phase7_validation.json').read_bytes())['provenance']['pipeline_fingerprint']


@pytest.mark.requires_data
def test_new_namespace_stable_assignment_and_no_ground_truth():
    questions=[dict(question_id=f'fixture-{i:04d}',question=f'Fixture {i}?',answer='unused',
        type='bridge'if i<3196 else'comparison',supporting_facts=[])for i in range(4000)]
    p=dict(experiment_id=C['experiment_id'],salt=C['assignment_salt'])
    a=make_manifest(questions,[],p,'commit')
    b=make_manifest(list(reversed(questions)),[],p,'commit')
    assert a==b
    assert len({r['request_id']for r in a['requests']})==4000
    assert all(r['request_id'].startswith(C['namespace'])for r in a['requests'])
    assert all(set(r)=={'request_id','user_id','question_id','question','variant'}for r in a['requests'])
    old=json.loads((ROOT/'artifacts/phase8/manifest.json').read_bytes())
    assert not {r['request_id']for r in a['requests']}&{r['request_id']for r in old['requests']}


def test_resume_reconciles_completed_records_without_post(tmp_path,monkeypatch):
    import final_v2 as runner
    row=dict(request_id='done',user_id='u',question_id='q',variant='A')
    result={**row,'original':{'status':'answered','total_tokens':100}}
    runner.save(tmp_path/'responses/done.json',result)
    monkeypatch.setattr(runner,'D',tmp_path)
    monkeypatch.setattr(runner,'durable',lambda q:result)
    monkeypatch.setattr(runner,'post',lambda body:pytest.fail('Completed request repeated'))
    assert runner.resume_records({'requests':[row,{**row,'request_id':'pending'}]})==[result]


def test_resume_rejects_changed_original_or_identity(tmp_path,monkeypatch):
    import final_v2 as runner
    row=dict(request_id='done',user_id='u',question_id='q',variant='A')
    result={**row,'original':{'status':'answered','total_tokens':100}}
    runner.save(tmp_path/'responses/done.json',result)
    monkeypatch.setattr(runner,'D',tmp_path)
    monkeypatch.setattr(runner,'durable',lambda q:{**result,'original':{'status':'timeout'}})
    with pytest.raises(AssertionError):
        runner.resume_records({'requests':[row]})
    monkeypatch.setattr(runner,'durable',lambda q:result)
    with pytest.raises(AssertionError):
        runner.resume_records({'requests':[{**row,'variant':'B'}]})


def test_service_pause_counts_toward_cumulative_limit_without_inference(tmp_path,monkeypatch):
    import final_v2 as runner
    monkeypatch.setattr(runner,'D',tmp_path)
    runner.save(tmp_path/'pause_totals.json',{'seconds':10})
    times=iter([100,100,105])
    monkeypatch.setattr(runner.time,'monotonic',lambda:next(times))
    monkeypatch.setattr(runner.time,'sleep',lambda seconds:None)
    answers=iter([RuntimeError('unavailable'),{'status':'ready'}])
    def ready(url):
        answer=next(answers)
        if isinstance(answer,Exception):
            raise answer
        return answer
    monkeypatch.setattr(runner,'json_get',ready)
    monkeypatch.setattr(runner,'checkpoint',lambda *args:None)
    monkeypatch.setattr(runner,'post',lambda *args:pytest.fail('Service pause performed inference'))
    assert runner.wait_service([])==5
    assert json.loads((tmp_path/'pause_totals.json').read_bytes())['seconds']==15
