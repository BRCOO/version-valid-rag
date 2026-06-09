# Version-Valid RAG

This repository contains the code and experiment scripts for a version-valid
retrieval-augmented generation prototype over software API documentation.

The core hypothesis is that software API generation needs evidence that is not
only semantically relevant, but also valid for the requested package version.
The codebase evaluates stale-document retrieval, version-aware evidence
selection, executable validation, repair, and stale-safe model prompting.

## Repository Contents

- `version_rag/`: retrieval, version parsing, prompting, generation, validation,
  and LLM evaluation utilities.
- `scripts/`: benchmark construction, evaluation, summarization, ablation, and
  plotting scripts.
- `tests/`: unit tests for retrieval, version handling, validation, generation,
  and benchmark audits.
- `data/version_rag/`: lightweight benchmark tasks, evidence chunks, validation
  cases, and example environment configuration.

Generated traces, local virtual environments, manuscript files, figures, and
local environment files are intentionally excluded from the repository.

## Quick Start

Use Python 3.11 or newer.

```powershell
python -m unittest discover -s tests
```

Run the retrieval feasibility evaluation:

```powershell
python scripts\run_version_rag_eval.py
```

Run the oracle-backed mock generation evaluation:

```powershell
python scripts\run_generation_eval.py
```

Run the prompt/backend/trace generation pipeline in deterministic local mode:

```powershell
python scripts\run_llm_generation_eval.py --backend deterministic --use-current-python
```

## Real-Model Evaluation

The OpenAI-compatible backend calls a `/chat/completions` endpoint. Configure
the endpoint with environment variables or command-line arguments. Do not place
API keys in repository files.

```powershell
$env:OPENAI_API_KEY = "..."
$env:OPENAI_BASE_URL = "https://api.openai.com/v1"
python scripts\run_llm_generation_eval.py `
  --backend openai-compatible `
  --model gpt-4o-mini `
  --limit-per-package 2 `
  --strategies direct-llm,version-filtered-rag-llm `
  --use-current-python
```

OpenRouter-style model panels use `OPENROUTER_API_KEY` by default:

```powershell
$env:OPENROUTER_API_KEY = "..."
python scripts\run_stage2_model_panel.py --dry-run
```

Remove `--dry-run` after reviewing the generated commands. Raw prompts,
generations, validation outputs, token counts, and latency are written under
`runs/version_rag/`, which is ignored by git.

## Executable Validation Environments

Some validation cases require package-specific virtual environments. Copy the
example file and edit the Python executable paths for your machine:

```powershell
Copy-Item data\version_rag\environments.example.json data\version_rag\environments.local.json
```

Create validation environments with:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\create_validation_envs.ps1
```

Then run real validation cases:

```powershell
python scripts\run_validation_cases.py `
  --cases data\version_rag\validation_cases.real.jsonl `
  --envs data\version_rag\environments.local.json
```

For a dependency-light smoke test, use the current interpreter:

```powershell
python scripts\run_validation_cases.py --use-current-python
```

## Notes

The code is intentionally dependency-light. Most scripts use only the Python
standard library plus the target package environments used by executable
validation. Plotting scripts may require additional plotting packages such as
Matplotlib when regenerating figures.
