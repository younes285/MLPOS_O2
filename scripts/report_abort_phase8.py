"""Evidence-backed report for the final experiment's protocol resource abort."""
from pathlib import Path
import json
import sys
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from serve import read
from final_experiment import DIRECTORY,save


def main():
    summary=read('artifacts/phase8/summary.json')
    assert summary['status']=='aborted' and not summary['phase8_complete']
    audit=summary['integrity']
    metrics=summary['metrics_exposed_only']
    tests={k:0 for k in ('tests','failures','errors','skipped')}
    for suite in ET.parse(DIRECTORY/'tests.xml').getroot().iter('testsuite'):
        for k in tests:
            tests[k]+=int(suite.get(k,0))
    assert not any(tests[k] for k in ('failures','errors','skipped'))
    def table(kind):
        lines=['| Group | Exposed/completed | Resolved | EM | Mean F1 | Mean latency ms | p95 ms | Tokens |',
               '|---|---:|---:|---:|---:|---:|---:|---:|']
        for v in ('all','A','B'):
            m=metrics[v][kind]
            lines.append(f"| {v} | {m['assigned']} | {m['resolved']} | {m['exact_match']:.4f} | {m['mean_f1']:.4f} | {m['mean_latency_ms']:.2f} | {m['p95_latency_ms']:.2f} | {m['total_tokens']:,} |")
        return '\n'.join(lines)
    reason=audit['stopping_rule']
    text=f'''# Phase 8: protocol-aborted final experiment

**Phase 8 is incomplete.** The planned 4000-question final experiment stopped after
**{audit['completed']} completed requests**, with **{audit['unexposed']} questions unexposed.
The frozen RAM safeguard triggered: available RAM stayed below 512 MiB for at least
60 seconds. The terminal sample was {reason['resources']['ram_available_bytes']/2**20:.2f} MiB.
The run is **aborted and invalid for final confirmatory inference**. It must not be
reported as a completed or statistically valid 4000-question experiment.

## Protocol and preflight

The user approved Phase 7 and authorized Phase 8 under the unchanged Phase 6 design.
The pre-exposure Git commit was `{summary['freeze']['git_commit']}`. The manifest hash is
`{audit['manifest_hash']}`. All 4000 unique candidate questions were frozen using an
ID-sort then seed42 shuffle, one unique synthetic user/request per question, without
replacement. The planned corpus types remain 3196 bridge and 804 comparison; no pilot
or development question is included. Sticky hash assignment planned A1948/B2052;
these counts were not rebalanced. Only each question's assigned variant was executed.

The shared model digest, 14 pipeline sources, inference dependencies, retrieval,
prompts, corpus/embedding fingerprints, scoring thresholds, agent limits and full
Phase 6 YAML fingerprint matched the approved freeze. No pipeline/configuration was
changed. Ollama and Qdrant were healthy, all prior DVC targets were synchronized, and
the live serving API passed six handwritten original smoke calls plus two zero-compute
cache replays. Ground truth and question-type labels remained outside inference.

After model load, preflight showed approximately 2.53 GB available RAM, 29.0 GB free
disk and 2447/6144 MiB GPU usage. The pilot-based runtime estimate was approximately
2.51 hours for the actual planned allocation. Availability at preflight did not ensure
enough RAM remained available during sustained inference.

## Operational stop and preservation

The resource stop occurred at `{reason['at']}`, {audit['elapsed_seconds_to_abort']:.2f}s
after the first primary assignment. Its disk sample remained
{reason['resources']['disk_free_bytes']/2**30:.2f} GiB; RAM triggered the stop.
The runner applies the exact preapproved 512 MiB/60s threshold. The first periodic
100-question checkpoint was not reached, so preflight and terminal RAM samples are
saved; no complete per-request RAM time series is claimed.

All {audit['completed']} assignment/result records are durable in SQLite, with matching
response files, checksums and immutable cache entries. There are zero repeated primary
exposures, primary cache hits, missing completed results or lost in-flight requests.
The checkpoint explicitly records `aborted_do_not_resume` and all remaining unexposed IDs.
Agent trajectories and failures/refusals are preserved. No existing datasets, embeddings,
cache artifacts, historical evaluation results or prior MLflow runs were regenerated.

The frozen SAP `stopping.aborted_experiment` requires an abort to be reported as
incomplete/invalid. Resource recovery does not silently reverse this protocol event.
No primary traffic was restarted and no completed request was repeated. The later
resource recheck after the user closed applications is preserved as an operational event.
Any later continuation needs explicit scope and cannot erase this abort or be claimed
to have satisfied the original stopping protocol.

## Observed results: incomplete exposed prefix only

These denominators contain only the {audit['completed']} exposed requests, A{audit['allocation_exposed']['A']}
and B{audit['allocation_exposed']['B']}. They are not final 4000-question estimates.
The remaining {audit['unexposed']} questions have no generated outcomes. Satisfaction
is simulated using `EM == 1 or F1 >= 0.8`, not feedback from real users.

{table('all')}

### Bridge exposed prefix

{table('bridge')}

### Comparison exposed prefix

{table('comparison')}

There were two refusals, no model/retrieval operational errors, no invalid outputs,
no request timeouts and no agent budget violations in the observed prefix. Complete
actual token telemetry is available for all {audit['completed']} observations; total
consumption was {metrics['all']['all']['total_tokens']:,} tokens. Original call counts,
latency distributions, termination reasons and descriptive efficiency metrics are in
`summary.json`; per-request scores and trajectories are in the DVC artifact. No
favorable-outcome stopping, configuration tuning, allocation changes or significance
peeking was used.

## Validation, omitted final work and tracking

**{tests['tests']} tests passed**, with zero failures/errors/skips, including real
Ollama/Qdrant integration and synthetic final sampling, split isolation, provenance,
assignment, no-repeat resume, satisfaction, partial telemetry, aggregation and abort
boundary tests. Independent verification checked all exposed records and all 4000
manifest identities, exact split/hash isolation and {audit['historical_files_preserved']}
historical tracked artifact/config hashes. Previous phase artifacts remain unchanged.

The final SRM audit and outcome significance tests were not performed: the completed
final experiment was not reached. The separate primary cache-replay workload was also
not performed. The two preflight smoke replays are non-primary and excluded.

The separate `O2_RAG_Final_AB` MLflow experiment records the exposed prefix with
`execution_status=aborted`, `valid_final_experiment=false`, and **KILLED** runs. Prior
experiments are preserved. Exact run IDs/readback proof are in `phase8_mlflow.json`.
The DVC snapshot retains the frozen manifest, separate evaluation metadata, 70 raw
responses/scores, trajectories, SQLite backup, stop/recovery evidence, test XML and
MLflow backup. Credential review and synchronization are recorded separately; neither
publication nor passing tests changes the aborted experiment's status.

No Phase 9 implementation, final statistical hypothesis test, model training or deployment
recommendation was started. The full Phase 8 completion request remains blocked by the
frozen stopping rule, rather than being represented as completed.
'''
    path=ROOT/'reports/phase8_ab_experiment.md'
    path.write_text(text,encoding='utf-8',newline='\n')
    save(ROOT/'reports/phase8_tests.json',tests)
    save(DIRECTORY/'tests_summary.json',tests)
    print(json.dumps({'status':'aborted','tests':tests,'completed':audit['completed'],'unexposed':audit['unexposed']}))


if __name__=='__main__':
    main()
