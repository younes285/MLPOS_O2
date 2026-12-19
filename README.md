# rag-ab-testing-mlops

Official GitHub repository: [younes285/MLPOS_O2](https://github.com/younes285/MLPOS_O2).
The local project directory and Python package retain the name `rag-ab-testing-mlops`.

University project O2 will compare Classic RAG and Agentic RAG using HotpotQA.
Only **Phase 1: dataset preparation and versioning**, including Phase 1.1 remote
storage verification, is implemented. The 4,000-question
candidate pool is not the final experiment sample; future power analysis will determine that size.
No embeddings, retrieval systems, inference, serving, experimentation or monitoring are implemented.

## Reproduce Phase 1

Requires Git and uv. From this directory, in PowerShell:

```powershell
# Workspace-local caches avoid restricted user-profile directories.
$env:UV_CACHE_DIR = Join-Path (Split-Path (Get-Location)) '.uv-cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path (Split-Path (Get-Location)) '.uv-python'
$env:DVC_SITE_CACHE_DIR = Join-Path (Get-Location) '.dvc-site-cache'
$env:DVC_NO_ANALYTICS = 'true'
$env:DVC_GLOBAL_CONFIG_DIR = Join-Path (Get-Location) '.dvc-user-config'
$env:DVC_SYSTEM_CONFIG_DIR = Join-Path (Get-Location) '.dvc-system-config'
uv python install 3.11
uv sync --locked
uv run --locked pytest -q
# First acquisition downloads the immutable source if absent, then validates all records.
uv run --locked python src/rag_data/prepare.py
# Raw source is versioned independently; preprocessing outputs are tracked by the DVC stage.
uv run --locked dvc add data/raw
uv run --locked dvc repro
uv run --locked dvc status
```

DVC is initialized with default remote `dagshub` at
`https://dagshub.com/younes285/MLPOS_O2.dvc`. To restore data on another machine,
use the commands below, or download the pinned source and regenerate as above.
`dvc repro --force` reruns the complete preprocessing stage using the local preserved raw file.
The DVC configuration directories above isolate this project from inherited machine/user
remotes. During Phase 1 an unrelated global DagsHub remote was discovered; it is not
used. Phase 1.1 uses the explicitly configured project remote `dagshub`.

## Phase 1.1: restore from DagsHub

After cloning the GitHub repository, set the workspace-local environment variables
above and run `uv sync --locked`. The committed `.dvc/config` contains only the
remote name and endpoint. Authentication belongs in ignored `.dvc/config.local`,
never in `.dvc/config`, a committed URL, source code, reports or shell history.
For an interactive restore, configure Basic authentication locally and request a
hidden password prompt (enter your DagsHub access token when prompted):

```powershell
uv run --locked dvc remote modify --local dagshub auth basic
uv run --locked dvc remote modify --local dagshub user YOUR_DAGSHUB_USERNAME
uv run --locked dvc remote modify --local dagshub ask_password true
uv run --locked dvc pull --remote dagshub
uv run --locked dvc status
uv run --locked dvc status --cloud --remote dagshub
```

For unattended verification, provision credentials in `.dvc/config.local` through
your local credential setup. Do not commit that file or put a literal token into
a command. Existing local authentication is preserved by these project changes.

```powershell
git check-ignore -v .dvc/config.local AGENTS.md MEMORY.md
uv run --locked python scripts/verify_dvc_restore.py --remote dagshub
```

The verification script checks local/remote synchronization, then creates an ignored
temporary workspace under `.dvc/tmp` containing only metadata, code and local
authentication. It downloads the datasets into an independent initially empty cache,
checks all five raw/processed SHA-256 fingerprints and the combined fingerprint,
validates split/corpus/support mappings, and confirms restored local/cloud DVC status.
It does not copy existing dataset files/cache or regenerate the dataset as a substitute
for downloading. The temporary workspace, cache and credential copy are removed on exit.
The original working data and cache are preserved. DVC error output is withheld by
the script to prevent accidental credential disclosure; failures return a nonzero exit.

Verified on 2026-12-19: local/remote synchronization and independent empty-cache
restoration passed; all five dataset files and the combined SHA-256 fingerprint
matched. Restored data contains 4,200 questions, 39,369 corpus documents and
10,194/10,194 available supporting facts. All 22 tests passed. The ignored temporary
workspace was removed, and credential-value checks found no configured secrets in
publication files or existing Git objects. See [restoration evidence](reports/phase11_restoration.json).

## Source and attribution

HotpotQA by Yang, Qi, Zhang, Bengio, Cohen, Salakhutdinov and Manning (EMNLP 2018):
[paper](https://aclanthology.org/D18-1259/), [official homepage](https://hotpotqa.github.io/).
Data is distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/);
derived dataset artifacts retain this license and attribution. Wikipedia paragraphs retain
their source titles. The raw source is the authors' [Hugging Face mirror](https://huggingface.co/datasets/hotpotqa/hotpot_qa),
configuration `distractor`, split `validation`, pinned at commit
`1908d6afbbead072334abe2965f91bd2709910ab`. `source.json` records its exact URL,
revision, original record count, byte size and SHA-256. The original CMU host failed DNS
resolution during this implementation, so the authors' immutable mirror is used.

## Selection and corpus contracts

Questions are sorted by source ID before shuffling with a local Python random generator,
seed 42. Hamilton largest-remainder allocation selects 4,200 questions proportionally
by bridge/comparison type. Development (50), pilot (150), then candidate pool (4,000)
receive proportional allocations from the remaining selected records. Rounding can
move an individual split's type count by one question. All source IDs are validated for uniqueness.
Allocation uses the eligible source population. One original bridge question,
`5ae61bfd5542992663a4f261`, cites sentence 902 of a five-sentence paragraph.
It is excluded before sampling and recorded in `reports/source_exclusions.json`;
the raw source is preserved unchanged. No annotations are repaired or invented.

`data/raw/` preserves the downloaded Parquet bytes. `data/processed/` contains separate
question files and one global `corpus.json`. Future variants must both search this
entire corpus, including distractors, rather than receiving question-specific contexts.
Questions retain associated document IDs and supporting facts with title, original
zero-based sentence index and document ID. They also retain answers and type labels.
Do not expose these evaluation fields to a retriever or inference prompt.

A corpus document is one original paragraph, not a complete Wikipedia article. Exact
identity is defined as the original sentence-string array, without whitespace normalization
or sentence resegmentation. SHA-256 of its canonical UTF-8 JSON determines its document
ID and deduplication key. Identical arrays under multiple titles retain every title alias;
different paragraphs with the same title remain separate. Original sentence indices are
preserved. Corpus records contain only document ID, content hash, titles and indexed
sentences. No answer, type or supporting-fact annotations are added to document content.
Answers may naturally occur in Wikipedia text.

Question subsets are disjoint; their associated Wikipedia documents can overlap by design.
The global corpus is transductive over all selected questions as specified, which must be
kept in mind when interpreting future experiments.

## Validation and artifacts

The pipeline validates raw schema, IDs, types, nonempty questions/answers and source
support indices; then validates sizes, disjointness, corpus identity, hashes, mappings
and complete supporting-fact coverage. It rebuilds from reversed raw order and compares
the complete results to verify seed-42 reproducibility. Existing raw data must match
the recorded checksum. Pytest includes negative validation cases and an offline Parquet
pipeline roundtrip with tamper detection.

`reports/dataset_summary.json` contains actual counts, type distributions, paragraph
deduplication counts, supporting coverage, artifact SHA-256 fingerprints and a combined
dataset fingerprint. JSON serialization is canonical, sorted, UTF-8 with a final newline.
`source.json`, code, tests, `uv.lock`, DVC pointers and summary belong in Git;
raw and processed datasets belong in DVC. DVC uses its own content hashes in addition
to the SHA-256 dataset fingerprints. DagsHub stores the DVC data; credentials remain
local in ignored `.dvc/config.local`. GitHub stores configuration, pointers and reports.

## Verified dataset statistics

The preserved source has 7,405 questions (5,918 bridge / 1,487 comparison),
27,452,575 bytes. After excluding the invalid source reference, 7,404 questions are eligible.

| Split | Questions | Bridge | Comparison |
| --- | ---: | ---: | ---: |
| Development | 50 | 40 | 10 |
| Pilot | 150 | 120 | 30 |
| Candidate pool | 4,000 | 3,196 | 804 |
| Selected total | 4,200 | 3,356 | 844 |

41,819 paragraph occurrences become 39,369 unique corpus documents
(39,360 distinct Wikipedia titles). All 10,194 selected supporting facts resolve
to available original sentences: 100% coverage. Split IDs are disjoint.
The combined SHA-256 fingerprint is
`5fcc49d07a213596f311580941b2ade0889c1af7ac9e641be2ec695bad9f3843`.
Per-file fingerprints are in the summary report.
