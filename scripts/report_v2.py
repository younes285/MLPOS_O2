"""Descriptive report of the completed fixed-cohort replication; no outcome tests."""
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np
from final_v2 import D,C
from final_experiment import save
from serve import read


def main():
    summary=json.loads((D/'summary.json').read_bytes())
    audit=json.loads((D/'validation.json').read_bytes())
    complete=json.loads((D/'complete.json').read_bytes())
    replay=json.loads((D/'replay.json').read_bytes())
    metrics=summary['metrics']
    frozen=summary['freeze']
    tests={k:0 for k in ('tests','failures','errors','skipped')}
    for suite in ET.parse(D/'tests.xml').getroot().iter('testsuite'):
        for k in tests:
            tests[k]+=int(suite.get(k,0))
    assert not any(tests[k]for k in ('failures','errors','skipped'))
    first=datetime.fromisoformat(complete['first_assignment'])
    last=datetime.fromisoformat(complete['last_completion'])
    wall=(last-first).total_seconds()
    rows=json.loads((D/'results.json').read_bytes())
    resource_samples=[json.loads(line)for line in (D/'memory_telemetry.jsonl').read_text().splitlines()]
    sessions=[json.loads(p.read_bytes())for p in (D/'sessions').glob('*-finish.json')]
    pauses=json.loads((D/'pause_totals.json').read_bytes())if (D/'pause_totals.json').exists()else {'seconds':0}
    runtime=dict(first_assignment=first.isoformat(),last_completion=last.isoformat(),primary_wall_seconds=wall,
        original_inference_seconds=sum(r['end_to_end_latency_ms']for r in rows if r.get('end_to_end_latency_ms')is not None)/1000,
        session_elapsed_seconds=sum(s['elapsed_seconds']for s in sessions),pause_seconds=pauses['seconds'],
        minimum_sampled_available_ram_bytes=min(s['ram_available_bytes']for s in resource_samples),
        minimum_sampled_disk_free_bytes=min(s['disk_free_bytes']for s in resource_samples),
        memory_samples=len(resource_samples),telemetry_gaps=sum(s['telemetry_gap']for s in resource_samples),
        resource_pause_events=len(list((D/'pauses').glob('*-start.json'))),
        replay_seconds=replay['elapsed_seconds'],replay_throughput=replay['requests_per_second'],
        replay_mean_latency_ms=float(np.mean([r['end_to_end_latency_ms']for r in replay['records']])),
        replay_p95_latency_ms=float(np.percentile([r['end_to_end_latency_ms']for r in replay['records']],95)))
    save(D/'runtime_summary.json',runtime)
    save(ROOT/'reports/phase8_v2_runtime.json',runtime)
    failures=[{k:r.get(k)for k in ('request_id','question_id','variant','status','error','termination_reason',
        'token_source','input_tokens','output_tokens','total_tokens','charged_tokens','budget_violations')}
        for r in rows if r['status']!='answered'or r.get('token_source')=='partial'or r.get('budget_violations')]
    save(D/'failures.json',failures)
    save(ROOT/'reports/phase8_v2_failures.json',failures)
    def num(x,digits=3):
        return 'unknown'if x is None else f'{x:.{digits}f}'
    def table(kind):
        lines=['| Group | Assigned/completed | Resolved | Resolution | EM | Mean F1 | Mean ms | Median ms | p95 ms | Observed tokens |',
               '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for v in ('all','A','B'):
            m=metrics[v][kind]
            lines.append(f"| {v} | {m['assigned']} | {m['resolved']} | {num(m['resolution_rate'])} | {num(m['exact_match'])} | {num(m['mean_f1'])} | {num(m['mean_latency_ms'],2)} | {num(m['median_latency_ms'],2)} | {num(m['p95_latency_ms'],2)} | {m['total_tokens']:,} |")
        return '\n'.join(lines)
    prior=ROOT/'reports/phase8_ab_experiment.md'
    archived=ROOT/'reports/phase8_v1_aborted.md'
    if prior.exists()and not archived.exists():
        shutil.copyfile(prior,archived)
    text=f'''# Phase 8: completed randomized RAG experiment, version 2

The new fixed-horizon experiment completed **4000 fresh primary requests**, A2072/B1928,
through the serving API. Each question ran only its sticky assigned variant. All failures
remain in their assigned denominators. Satisfaction is the simulated EM/F1 resolution
proxy, not feedback from real users. These are descriptive results; no outcome
hypothesis tests, final guardrail inference or deployment recommendation were performed.
Work stops after Phase 8.

## Prior abort, approval and runtime amendment

Version 1 stopped after 70 requests under its original RAM-abort rule. All 219 original
evidence files, their hashes, SQLite backup, three KILLED MLflow runs and the independently
verified ZIP archive remain preserved. The initial report is `phase8_v1_aborted.md`.
None of those 70 responses or scores enters version 2's primary analysis.

The user explicitly approved a new 4000-question experiment, including fresh evaluation
of the previously seen 70. Their prior exposure is disclosed: this is a randomized
comparison conditional on the same fixed benchmark, **not a completely untouched holdout**.
No hypotheses, scientific thresholds or pipelines were tuned after the aborted prefix.
The new preregistered identity/salt and unique request/user namespace produced A2072/B1928
on the first assignment; there was no resalting or rebalancing.

A preliminary development-only loaded soak with the default backend cache crossed the
preventive memory floor after 30 non-primary calls; zero v2 primary requests had run.
The user then explicitly approved an identical **512 MiB RAM prompt-cache cap** for A/B.
The installed backend documents an 8192 MiB default. The actual frontend and model worker
were attested to inherit `LLAMA_ARG_CACHE_RAM=512`. Model weights/digest, prompts,
context8192, output256, temperature0, seed42, retrieval and agent limits did not change.
Cache policy affects latency/compute reuse: pilot/version-1 timing is not directly
comparable solely as a RAG-variant effect. Both version-2 arms shared the capped runtime.

The pre-cap manifest/freeze and failed-soak evidence are retained under `amendments/`.
All 4000 question/user/variant rows stayed byte-identical across the runtime amendment.
Only provenance changed before the first primary exposure. A subsequent **56-request
uncached development/handwritten soak passed**, with loaded RAM about4GiB and stable
headroom above the new admission threshold. No candidate was used in these soaks.

## Frozen design and provenance

- Experiment: `o2_rag_ab_v2`; Git base `{frozen['git_commit']}`.
- Active manifest SHA-256: `{frozen['manifest_hash']}`.
- Original scientific YAML SHA-256: `{frozen['provenance']['design_sha256']}`.
- Pipeline fingerprint: `{frozen['provenance']['pipeline_fingerprint']}`.
- Model digest: `{frozen['provenance']['model_digest']}`.
- Dataset fingerprint: `{frozen['provenance']['dataset_fingerprint']}`.
- Full candidate census, ID-sort then seed42 shuffle, 3196 bridge/804 comparison.
- One unique simulated user/request/question per primary unit; no pilot/development overlap.
- Approved 50/50 sticky SHA-256 assignment, unchanged original hashing specification.
- Resolution `EM == 1 or F1 >= 0.8`, sample4000, alpha.05, power.8, practical gain5pp.
- All original model/prompt/retrieval/scoring/agent budget source fingerprints unchanged.
- Guardrails unchanged: Bp95<=5000ms and B/A<=2; mean tokens<=3000 and B/A<=2;
  operational error<=1% and B-A<=1pp; original statistical tests/multiplicity unchanged.

## Overall descriptive results

{table('all')}

## Bridge

{table('bridge')}

## Comparison

{table('comparison')}

Complete actual token telemetry: {metrics['all']['all']['complete_token_telemetry_n']}/4000.
Observed total tokens are a lower bound: {metrics['all']['all']['tokens_are_lower_bound']}.
Missing/partial telemetry is never fabricated as zero; conservative agent charges are
not relabeled actual consumption. `summary.json` retains input/output tokens, calls,
refusal/error/invalid rates, terminations, budgets and efficiency by variant/type.
`phase8_v2_failures.json` lists every refusal/non-answer, partial-token and budget record.

## Runtime, resource pauses and safe resume

Primary first-assignment to last-completion wall time: **{wall:.2f}s ({wall/3600:.3f}h)**.
Sum of original inference time: {runtime['original_inference_seconds']:.2f}s. Session
elapsed time is {runtime['session_elapsed_seconds']:.2f}s; recorded resource/service
waiting totals {runtime['pause_seconds']:.2f}s, including the initial stability gate.
Pre-dispatch waits and replay are separate from original request latency; full wall time
is retained. The minimum sampled available RAM was
{runtime['minimum_sampled_available_ram_bytes']/2**30:.3f}GiB across {runtime['memory_samples']}
one-second samples; telemetry gaps: {runtime['telemetry_gaps']}.

The outcome-blind resource controller stops dispatch below1.5GiB for5s and requires
3GiB for60s before resuming. The unchanged critical512MiB/60s and disk2GiB conditions
become recoverable pauses when integrity is intact. Active request deadlines and B's
3-search/4-model/20k-token limits are never extended. Integrity failures and the existing
operational-error stop remain terminal. Pause caps are24h per incident/72h cumulative.

Every terminal response and checkpoint is written atomically after its durable SQLite
completion. A single-owner lease prevents duplicate runners. Resume reconciles exact
source/config/model/dataset/manifest identities, skips completed requests and recovers
durable completions without model retries. An ambiguous lost exposure is unresolved
with unknown cost and cannot be silently repeated. Progress was logged every100
completions with ETA, throughput, operational failures, cache and available resources.
Execution never inspected EM/F1 or favorable resolution comparisons.

## Separate cache replay

After primary completion,100 repeated users/questions with new replay request IDs
retained their assigned variant and exact immutable original result. New tokens,
retrieval calls and model calls were all **zero**. Replay took{replay['elapsed_seconds']:.3f}s,
throughput{replay['requests_per_second']:.2f}requests/s; mean/p95 serving latency
{runtime['replay_mean_latency_ms']:.3f}/{runtime['replay_p95_latency_ms']:.3f}ms.
These100 events are excluded from the4000-question sample and original inference metrics.

## Integrity, tests and versioning

The independent audit verified4000 result/cache checksums, exactly one uncached primary
exposure per unit, unchanged assignments/scientific files/data/embeddings, complete
failure accounting and no old results or replay in the new primary sample. The final
preplanned SRM integrity audit: chi-square{audit['srm']['srm_chi_square']:.6f},
p={audit['srm']['srm_p_value']:.6f} against alpha.001; anomaly={audit['srm']['srm_anomaly']}.
This is allocation integrity, not an outcome superiority test. No final resolution,
Welch, subgroup significance test or deployment decision was performed.

**{tests['tests']} full tests passed**, zero failures/errors/skips, including real
Ollama/Qdrant and resource pause, telemetry-gap, resume/no-repeat, scientific-config,
manifest, evaluation and bounded-memory credential-scanner regressions.

The first host-context post-run test attempt failed before publication:43 fixture setup
errors could not access the shared host temporary directory, and one Git fixture could
not read the approved commit in that context. Its original XML and finalizer error log
are preserved under `test_attempts/host_temp_and_git_trust_failure.xml` and
`test_attempts/finalizer_failure.stderr.log`. Revalidation uses a fresh workspace-local
temporary directory and process-scoped Git safe.directory for this exact repository.
No global permissions/configuration or experimental outcomes were changed; no primary
inference was repeated to resolve these test-environment failures.

`O2_RAG_Final_AB_v2` is a separate MLflow experiment; exact run IDs/readback evidence are
in `reports/phase8_v2_mlflow.json`. Previous experiments, including aborted version1,
remain unchanged. Full predictions, trajectories, manifests, resource/progress logs,
SQLite and MLflow snapshots are tracked by `artifacts/phase8_v2.dvc`; the original
`artifacts/phase8.dvc` preserves the abort. Credential review and actual DagsHub/GitHub
publication status are recorded in the corresponding payload/versioning reports.

## Reproduce saved evidence

```powershell
$env:PYTHONPATH = 'src'
uv run --locked dvc pull artifacts/phase8.dvc artifacts/phase8_v2.dvc --remote dagshub
uv run --locked python scripts/verify_v2.py --snapshot
uv run --locked python scripts/report_v2.py
```

Do not regenerate either manifest or rerun completed primary inference. A completed
version2 refuses new primary traffic. Restoring an interrupted version2 requires the
exact source/configuration freeze, the capped/attested backend and serving API, the
intact ledger, and successful resource gates. MLflow snapshots retain original artifact
URIs; use the earlier documented relocation/relogging procedure on a different path.
'''
    (ROOT/'reports/phase8_ab_experiment.md').write_text(text,encoding='utf-8',newline='\n')
    save(ROOT/'reports/phase8_v2_tests.json',tests)
    print(json.dumps(dict(tests=tests,runtime=runtime,failures_or_incomplete_telemetry=len(failures))))


if __name__=='__main__':
    main()
