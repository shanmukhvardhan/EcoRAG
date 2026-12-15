# EcoRag — Offline Reproducibility

Reference implementation: `54f8e5026ffb1feb93a80183cc1503358170bb84` on `feature/qasper-integration`.

## 1. Environment

The recorded development environment was Windows PowerShell, Python 3.11.9 and a virtual environment. Developer A used a remote Ollama server for inference. Local GPU access is not required when a compatible remote endpoint is available.

```powershell
git clone https://github.com/shanmukhvardhan/EcoRAG.git
cd EcoRAG
git checkout 54f8e5026ffb1feb93a80183cc1503358170bb84
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Recorded regression: 975 passed, 3 skipped. Inspect skip reasons with `python -m pytest -rs -q`. Dependency files are maintained in the repository; this document does not claim a fully locked environment.

## 2. Model configuration

| Setting | Recorded value |
|---|---|
| Language model | qwen2.5:3b |
| Expected LLM digest | `357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b` |
| Embedding model | bge-m3:latest |
| Expected embedding digest | `7907646426070047a77226ac3e684fbbe8410524f7b4a74d02837e43f2146bab` |
| Embedding dimensions | 1024 |
| Normalization | L2 |
| Representation | ecorag-node-semantic-v2-title-path |

Configure the endpoint provided by the model host. The following example assumes a local Ollama installation; replace the URL for an authorized remote server.

```powershell
$env:ECORAG_LLM_BASE_URL = "http://localhost:11434/v1"
$env:ECORAG_EMBEDDING_BASE_URL = "http://localhost:11434/v1"
$env:ECORAG_LLM_API_KEY = "ollama"
$env:ECORAG_EMBEDDING_API_KEY = "ollama"
```

The Ollama key above is a placeholder for the recorded compatible setup, not a security credential. Do not commit actual secrets. Coordinate inference windows on shared hardware. Check the host's `/api/tags` for model digests and `/api/ps` for loaded models and reported context configuration. Model availability checks alone do not verify digest identity or effective context capacity.

## 3. Full PDF indexing

The recorded input was RAPTOR, arXiv:2401.18059v1. Obtain the original PDF from https://arxiv.org/pdf/2401.18059v1 and save it as `data/raw/2401.18059v1.pdf`.

Expected SHA-256: `01319e2e6e6ecfd504ee1bbda41d023f9e060bd3505ab3c161baa1d6d696cf75`.

```powershell
Get-FileHash data/raw/2401.18059v1.pdf -Algorithm SHA256
python scripts/run_real_model_smoke_test.py --pdf data/raw/2401.18059v1.pdf --output data/indexed/raptor_reproduction
```

The historical run used commit `d6feaf5` and produced 449 nodes, 456 passages and 449 embeddings. Later reliability changes and model variability may change results. Use the historical revision for historical reproduction, and a fresh output directory for each run.

## 4. QASPER pilot

Use the official train/dev v0.3 archive: https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz.

```powershell
New-Item -ItemType Directory -Force data/benchmarks/qasper
Invoke-WebRequest -Uri "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz" -OutFile data/benchmarks/qasper/qasper-train-dev-v0.3.tgz
Get-FileHash data/benchmarks/qasper/qasper-train-dev-v0.3.tgz -Algorithm SHA256
tar -xzf data/benchmarks/qasper/qasper-train-dev-v0.3.tgz -C data/benchmarks/qasper
```

Recorded archive SHA-256: `A28FDF966DB827BCEE3D873107D6B6669864FB7CA8FBF73A192F5E39191BDB5A`. Recorded dev JSON SHA-256: `2AE7EE62A65B1C4225791C70DE80C2AAD4E8998CF1FD4F09A53103DB4F21AF93`. These are locally recorded hashes, not publisher attestations.

Use the tracked manifest `configs/benchmarks/qasper_pilot_v0.3.json`.

| Category | Paper ID | Nodes | Passages |
|---|---|---:|---:|
| Short | 1909.09534 | 14 | 19 |
| Medium | 1909.09067 | 59 | 58 |
| Long | 2002.12612 | 101 | 109 |

For comparative evaluation, reuse the original frozen handoff bundles, not newly generated indexes. Verify the handoff checksums and manifest before use. The original handoff archive was `data/qasper_pilot_handoff.zip` and is not tracked in Git.

For a separate reproduction, inspect the actual CLI options before running:

```powershell
python scripts/run_qasper_indexing.py --help
python scripts/audit_qasper_evidence.py --help
python scripts/prepare_qasper_pilot.py --help
```

Select the frozen manifest, validation dataset and a new output directory using the documented options. Do not overwrite the frozen bundles or regenerate the tracked manifest during evaluation. Gold annotations are evaluation-only.

## 5. Controlled Case C validation

```powershell
python scripts/run_case_c_real_model_demo.py --help
python scripts/run_case_c_real_model_demo.py --output data/experiments/case_c_reproduction
```

Historical reference: `b155a84`. The controlled nine-block fixture yielded boundaries at indices 3 and 6. Verify source preservation, inferred section counts, provenance and bundle reload. The boundary result is fixture-specific.

## 6. Bounded enrichment validation

```powershell
python scripts/run_bounded_enrichment_demo.py --help
python scripts/run_bounded_enrichment_demo.py --output data/experiments/bounded_enrichment_reproduction
```

The committed demonstration uses a 3000-character experimental budget, 600 output tokens, one JSON retry and 16 aggregation rounds. Production default character budget is 12000. Experiment 003 used the compression-enabled implementation and passed all three cases.

Historical experiments 001 and 002 used the pre-compression implementation (`b155a84`), with 200 and 600 output tokens respectively. The demonstration script was not tracked at that revision; preserve the archived original script and the 600-token variant or reconstruct the latter by the recorded single constant change. The final committed script alone does not reproduce the earlier configurations. Exact model outputs and timings are not guaranteed.

Inspect `experiment_report.json` and individual trace files. Explicit compression is identified by the instruction `Compress to at most`, not merely the word compression in a child title.

## 7. Artifact preservation and integration

Keep each experiment in a distinct directory. Preserve reports, traces, input hashes, model identities, configuration, code revision and failure records. The `data/` directory is ignored by Git; share required artifacts through an agreed team storage location and verify checksums after transfer.

Each persisted index bundle contains `index.json` and `source_text.json`. Keep both together. Do not mix document versions, embedding configurations or source files. Run the combined regression suite on the reviewed integration branch before merging to main.

## 8. Reproducibility boundaries

The commands describe the recorded workflow and proposed reproduction procedure. They have not been rerun as part of this documentation step. Remote model availability, dependency versions, hardware, runtime context and stochastic model outputs can affect reproduction. Record any deviations rather than replacing historical results.
