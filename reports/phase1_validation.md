# Phase 1 execution record

Executed on 2026-12-19. No subsequent project phase implemented.

## Files

- Environment: `pyproject.toml`, `uv.lock`, `.python-version`, `.gitignore`, `.gitattributes`.
- Implementation: `src/rag_data/__init__.py`, `src/rag_data/prepare.py`.
- Tests: `tests/test_prepare.py`.
- Documentation/provenance: `README.md`, `source.json`, this report.
- DVC: `.dvc/config`, `.dvc/.gitignore`, `.dvcignore`, `dvc.yaml`, `dvc.lock`, `data/raw.dvc`, `data/.gitignore`.
- DVC datasets: `data/raw/validation-00000-of-00001.parquet`,
  `data/processed/{development,pilot,candidate_pool,corpus}.json`.
- Reports: `reports/dataset_summary.json`, `reports/source_exclusions.json`.

## Commands and outcomes

PowerShell environment setup is documented in the README. Commands were run from
the repository except the initial `git init rag-ab-testing-mlops` and Python installation
from its parent workspace. Network downloads required the execution environment's elevated access.

1. `uv --version`, `python --version`, `git --version`: uv 0.12.10, host Python 3.13.7, Git 2.41.0.windows.3.
2. `uv python install 3.11`: initially failed under restricted networking; retry succeeded with Python 3.11.16 installed in workspace `.uv-python`.
3. `git init rag-ab-testing-mlops`: initialized a new local repository.
4. `uv sync`: installed DVC and pytest; repeated after adding PyArrow, updating `uv.lock`.
5. `python src/rag_data/prepare.py`: first acquisition attempt failed because CMU host DNS did not resolve.
6. `Invoke-RestMethod https://huggingface.co/api/datasets/hotpotqa/hotpot_qa`: inspected the authors' mirror revision and file list.
7. `Invoke-WebRequest` downloaded the pinned distractor validation file to `data/raw/validation-00000-of-00001.parquet` (exact URL in `source.json`).
8. `.venv/Scripts/python.exe -m pytest -q`: initial 21 tests passed.
9. `.venv/Scripts/python.exe src/rag_data/prepare.py`: initially failed strict supporting-sentence validation. Source audit found exactly one invalid upstream reference. Added explicit audited exclusion and a regression test.
10. `.venv/Scripts/python.exe -m pytest -q`: 22 passed after the exclusion change.
11. `.venv/Scripts/python.exe src/rag_data/prepare.py`: succeeded; generated all datasets and reports, including full seed-42 reconstruction verification.
12. `dvc init` / `dvc init -f`: initialization encountered system-cache access, sandbox Git-path access and repository ownership errors. Workspace-local site cache, process-local Git safe-directory configuration and elevated DVC execution resolved access for the initialized repository. DVC metadata and operational pipeline were verified.
13. `.venv/Scripts/dvc.exe add data/raw`: succeeded; source cached locally and pointer created.
14. `.venv/Scripts/dvc.exe repro`: succeeded; complete preprocessing stage executed, outputs cached and `dvc.lock` generated.
15. `uv run --locked pytest -q`: **22 passed in 0.40s**, no failed tests.
16. Independent Python artifact reload: schema/mapping validation passed; all artifact SHA-256 hashes and combined fingerprint matched the summary.
17. `dvc status`: reported **Data and pipelines are up to date.**
18. `dvc remote list`: revealed an unrelated inherited user-level DagsHub remote. No push was executed. README now isolates global/system DVC configuration inside the workspace.
19. `git diff --check`: passed.
20. Final isolated `dvc status`: up to date; isolated `dvc remote list`: empty.
21. `git add .`, staged diff review and `git diff --cached --check`: passed. Added `.gitattributes` to preserve LF bytes and reproducible source/report hashes across Windows checkouts.
22. `git commit -m "Complete Phase 1 HotpotQA data preparation"`: initial local project snapshot; final Git status checked after committing.

## Actual dataset results

Original: 7,405 questions, 27,452,575 bytes; 5,918 bridge and 1,487 comparison.
Eligible: 7,404 after one recorded invalid-reference exclusion. Raw bytes are unchanged.

| Split | Count | Bridge | Comparison |
| --- | ---: | ---: | ---: |
| Development | 50 | 40 | 10 |
| Pilot | 150 | 120 | 30 |
| Candidate pool | 4,000 | 3,196 | 804 |

Selected: 4,200 unique IDs, no subset overlap. Paragraph occurrences: 41,819.
Unique corpus documents: 39,369 after deduplication; unique titles: 39,360.
Supporting coverage: 10,194/10,194 facts resolve to original sentences (100%).
Seed-42 reconstruction from reversed source ordering produced identical artifacts.

Combined dataset SHA-256:
`5fcc49d07a213596f311580941b2ade0889c1af7ac9e641be2ec695bad9f3843`.
Raw and individual output fingerprints are recorded in `dataset_summary.json`.

## Limitations and assumptions

- One malformed upstream annotation is excluded instead of inventing a repair.
- Stratification is over eligible source questions, with integer rounding.
- Exact paragraph identity uses the original sentence array; no text normalization.
- Documents can overlap across question subsets because the requested corpus is global.
- A document means a paragraph, not a full Wikipedia article.
- DVC cache is local. No project remote, upload or remote Git repository was created.
- Final experimental sample sizing remains for a future approved phase.

## Official repository publication preparation

The official existing repository is https://github.com/younes285/MLPOS_O2.git.
On 2026-12-19, `git ls-remote --symref ... HEAD` and `git ls-remote --heads ...`
both succeeded with no refs. Configured that repository as `origin` and renamed
the local branch to `main`, retaining the existing validated local commit.
No new remote repository was created and no unrelated remote history was overwritten.

Added root ignore rules for the user-requested local project records and common
secret files. Verified the local records are ignored and absent from the tracked
file list; their contents are not included in this public report.

Before publication, `uv run --locked pytest -q` passed all 22 tests in 0.34s.
`dvc repro --force` reran the full preparation stage successfully with unchanged
dataset statistics and SHA-256 fingerprints. Raw and processed data remain in DVC,
and no project DVC remote is configured. Only code, dependency locks, documentation,
provenance, small reports and DVC pointers/locks are intended for GitHub publication.
