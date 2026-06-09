from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable

DEFAULT_MODELS = (
    "mistralai/mistral-nemo",
    "qwen/qwen-2.5-7b-instruct",
    "qwen/qwen3-coder-30b-a3b-instruct",
    "deepseek/deepseek-v3.2-20251201",
)

EXTRA_BASELINE_STRATEGIES = (
    "docprompting-style-rag-llm",
    "oracle-current-doc-rag-llm",
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Stage2-150 extra documentation baselines into separate traces."
    )
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS))
    parser.add_argument("--strategies", default=",".join(EXTRA_BASELINE_STRATEGIES))
    parser.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    parser.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    parser.add_argument("--max-tokens", type=int, default=900)
    parser.add_argument("--request-timeout", type=int, default=180)
    parser.add_argument("--max-retries", type=int, default=6)
    parser.add_argument("--retry-delay", type=float, default=10.0)
    parser.add_argument("--snippet-timeout", type=int, default=10)
    parser.add_argument("--limit-per-package", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    models = tuple(item.strip() for item in args.models.split(",") if item.strip())
    strategies = tuple(item.strip() for item in args.strategies.split(",") if item.strip())
    api_key = os.environ.get(args.api_key_env)
    if not api_key and not args.dry_run:
        raise SystemExit(
            f"Missing {args.api_key_env}. Set it in the environment before running this script."
        )

    for model in models:
        trace = _trace_path(model, args.limit_per_package)
        command = [
            PYTHON,
            str(ROOT / "scripts" / "run_llm_generation_eval.py"),
            "--backend",
            "openai-compatible",
            "--base-url",
            args.base_url,
            "--model",
            model,
            "--tasks",
            str(ROOT / "data" / "version_rag" / "tasks.stage2-150.jsonl"),
            "--chunks",
            str(ROOT / "data" / "version_rag" / "evidence_chunks.jsonl"),
            "--cases",
            str(ROOT / "data" / "version_rag" / "validation_cases.real.jsonl"),
            "--envs",
            str(ROOT / "data" / "version_rag" / "environments.local.json"),
            "--strategies",
            ",".join(strategies),
            "--trace",
            str(trace),
            "--temperature",
            "0",
            "--max-tokens",
            str(args.max_tokens),
            "--request-timeout",
            str(args.request_timeout),
            "--max-retries",
            str(args.max_retries),
            "--retry-delay",
            str(args.retry_delay),
            "--timeout",
            str(args.snippet_timeout),
        ]
        if args.limit_per_package > 0:
            command.extend(["--limit-per-package", str(args.limit_per_package)])
        if args.resume:
            command.append("--resume-trace")
        if args.dry_run:
            print(_display_command(command))
            continue
        env = os.environ.copy()
        env["OPENAI_API_KEY"] = api_key
        env["OPENAI_BASE_URL"] = args.base_url
        subprocess.run(command, cwd=ROOT, env=env, check=True)


def _trace_path(model: str, limit_per_package: int) -> Path:
    safe_model = model.replace("/", "_").replace(":", "_")
    suffix = "_smoke" if limit_per_package else ""
    return ROOT / "runs" / "version_rag" / f"llm_generation_050_openrouter_{safe_model}_stage2_extra_baselines{suffix}.jsonl"


def _display_command(command: list[str]) -> str:
    return " ".join(_quote(part) for part in command)


def _quote(value: str) -> str:
    if not value or any(char.isspace() for char in value):
        return "'" + value.replace("'", "''") + "'"
    return value


if __name__ == "__main__":
    main()
