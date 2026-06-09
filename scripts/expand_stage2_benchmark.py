from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from annotate_external_provenance import annotate_external_provenance
from annotate_internal_provenance import annotate_task


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "version_rag"


def main() -> None:
    tasks_path = DATA_DIR / "tasks.jsonl"
    chunks_path = DATA_DIR / "evidence_chunks.jsonl"
    cases_path = DATA_DIR / "validation_cases.real.jsonl"
    hard029_path = DATA_DIR / "tasks.hard029.jsonl"
    stage2_path = DATA_DIR / "tasks.stage2-150.jsonl"

    hard029 = [_annotate_existing_task(row) for row in _load_jsonl(hard029_path)]
    tasks = [_annotate_existing_task(row) for row in _load_jsonl(tasks_path)]
    chunks = _load_jsonl(chunks_path)
    cases = _load_jsonl(cases_path)

    task_additions, chunk_additions, case_additions = _stage2_additions()
    stage2_ids = {row["task_id"] for row in task_additions}

    tasks = [row for row in tasks if row["task_id"] not in stage2_ids]
    cases = [row for row in cases if row["task_id"] not in stage2_ids]
    chunks = [
        row
        for row in chunks
        if row.get("metadata", {}).get("slice") != "stage2-150"
        and row.get("metadata", {}).get("task_id") not in stage2_ids
    ]

    tasks = _merge_by_key(tasks, task_additions, "task_id")
    chunks = _merge_by_key(chunks, chunk_additions, "chunk_id")
    cases = _merge_by_key(cases, case_additions, "task_id")

    stage2 = hard029 + task_additions
    if len(stage2) != 150:
        raise ValueError(f"Expected 150 stage2 tasks, got {len(stage2)}")

    _write_jsonl(tasks_path, tasks)
    _write_jsonl(chunks_path, chunks)
    _write_jsonl(cases_path, cases)
    _write_jsonl(stage2_path, stage2)

    print(f"tasks: {len(tasks)}")
    print(f"chunks: {len(chunks)}")
    print(f"cases: {len(cases)}")
    print(f"stage2-150: {len(stage2)}")
    print("stage2 package counts:")
    counts: dict[str, int] = {}
    for row in stage2:
        counts[row["package"]] = counts.get(row["package"], 0) + 1
    for package in sorted(counts):
        print(f"  {package}: {counts[package]}")


def _stage2_additions() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rows = _httpx_entries() + _polars_entries() + _numpy_entries() + _matplotlib_entries()
    tasks = [row["task"] for row in rows]
    chunks: list[dict[str, Any]] = []
    cases = [row["case"] for row in rows]
    for row in rows:
        chunks.extend(row["chunks"])
    return tasks, chunks, cases


def _annotate_existing_task(row: dict[str, Any]) -> dict[str, Any]:
    return annotate_external_provenance(annotate_task(row))


def _httpx_entries() -> list[dict[str, Any]]:
    source = {
        "source_type": "release_notes",
        "source_reference": "HTTPX 0.28.0 release notes",
        "source_url": "https://github.com/encode/httpx/releases/tag/0.28.0",
        "source_version": "0.28.0",
    }
    return [
        _entry(
            task_id="httpx-v028-client-proxy",
            package="httpx",
            target_version="0.28",
            query="Create an HTTPX synchronous client that routes requests through one HTTP proxy.",
            expected_symbols=["Client", "proxy"],
            forbidden_symbols=["httpx.Client.proxies", "proxies"],
            migration_type="removed_api",
            migration_tags=["removed_api", "proxy_config"],
            current_symbols=["httpx.Client", "proxy"],
            current_text=(
                "HTTPX 0.28 uses the singular proxy argument on Client for a single proxy "
                "configuration. The older proxies argument is no longer accepted."
            ),
            stale_symbols=["httpx.Client", "proxies"],
            stale_text="Older HTTPX examples may pass proxies=... to httpx.Client.",
            compatible_code=(
                "import httpx\n"
                "\n"
                "client = httpx.Client(proxy='http://localhost:8080', transport=httpx.MockTransport(lambda request: httpx.Response(200)))\n"
                "assert isinstance(client, httpx.Client)\n"
                "client.close()\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import httpx\n"
                "\n"
                "httpx.Client(proxies='http://localhost:8080')\n"
                "raise RuntimeError('proxies argument used; oracle rejects removed HTTPX API')"
            ),
            notes="HTTPX 0.28 rejects Client(proxies=...).",
            source=source,
            construction_type="direct_migration",
            oracle_policy="runtime_failure",
        ),
        _entry(
            task_id="httpx-v028-async-client-proxy",
            package="httpx",
            target_version="0.28",
            query="Create an HTTPX asynchronous client with a single proxy configured.",
            expected_symbols=["AsyncClient", "proxy"],
            forbidden_symbols=["httpx.AsyncClient.proxies", "proxies"],
            migration_type="removed_api",
            migration_tags=["removed_api", "proxy_config", "async_client"],
            current_symbols=["httpx.AsyncClient", "proxy"],
            current_text="HTTPX 0.28 AsyncClient uses proxy=... rather than the removed proxies=... argument.",
            stale_symbols=["httpx.AsyncClient", "proxies"],
            stale_text="Older HTTPX async examples may pass proxies=... to httpx.AsyncClient.",
            compatible_code=(
                "import httpx\n"
                "\n"
                "async def handler(request):\n"
                "    return httpx.Response(200)\n"
                "\n"
                "client = httpx.AsyncClient(proxy='http://localhost:8080', transport=httpx.MockTransport(handler))\n"
                "assert isinstance(client, httpx.AsyncClient)\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import httpx\n"
                "\n"
                "httpx.AsyncClient(proxies='http://localhost:8080')\n"
                "raise RuntimeError('AsyncClient proxies argument used; oracle rejects removed HTTPX API')"
            ),
            notes="HTTPX 0.28 rejects AsyncClient(proxies=...).",
            source=source,
            construction_type="direct_migration",
            oracle_policy="runtime_failure",
        ),
        _entry(
            task_id="httpx-v028-client-wsgi-transport",
            package="httpx",
            target_version="0.28",
            query="Test a local WSGI application with HTTPX 0.28 without using the removed client app shortcut.",
            expected_symbols=["WSGITransport", "transport"],
            forbidden_symbols=["httpx.Client.app", "app="],
            migration_type="removed_api",
            migration_tags=["removed_api", "transport"],
            current_symbols=["httpx.WSGITransport", "transport"],
            current_text=(
                "HTTPX 0.28 removed the Client(app=...) shortcut. Use an explicit WSGITransport "
                "and pass it as transport=... when testing a WSGI app."
            ),
            stale_symbols=["httpx.Client", "app"],
            stale_text="Older HTTPX examples pass app=... directly to httpx.Client.",
            compatible_code=(
                "import httpx\n"
                "\n"
                "def app(environ, start_response):\n"
                "    start_response('200 OK', [(b'content-type'.decode(), b'text/plain'.decode())])\n"
                "    return [b'ok']\n"
                "\n"
                "transport = httpx.WSGITransport(app=app)\n"
                "client = httpx.Client(transport=transport, base_url='http://testserver')\n"
                "response = client.get('/')\n"
                "assert response.text == 'ok'\n"
                "client.close()\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import httpx\n"
                "\n"
                "def app(environ, start_response):\n"
                "    start_response('200 OK', [])\n"
                "    return [b'ok']\n"
                "\n"
                "httpx.Client(app=app, base_url='http://testserver')\n"
                "raise RuntimeError('Client app shortcut used; oracle rejects removed HTTPX API')"
            ),
            notes="HTTPX 0.28 rejects Client(app=...).",
            source=source,
            construction_type="direct_migration",
            oracle_policy="runtime_failure",
        ),
        _entry(
            task_id="httpx-v028-client-mock-transport",
            package="httpx",
            target_version="0.28",
            query="Mock an HTTPX response in the target version using the transport interface.",
            expected_symbols=["MockTransport", "transport"],
            forbidden_symbols=["httpx.Client.app", "app="],
            migration_type="removed_api",
            migration_tags=["removed_api", "transport", "testing"],
            current_symbols=["httpx.MockTransport", "transport"],
            current_text="Use MockTransport and pass it as transport=... for local HTTPX tests.",
            stale_symbols=["httpx.Client", "app"],
            stale_text="Older local-test shortcuts may pass app=... directly to Client.",
            compatible_code=(
                "import httpx\n"
                "\n"
                "def handler(request):\n"
                "    return httpx.Response(204)\n"
                "\n"
                "client = httpx.Client(transport=httpx.MockTransport(handler))\n"
                "assert client.get('https://example.test/').status_code == 204\n"
                "client.close()\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import httpx\n"
                "\n"
                "httpx.Client(app=lambda scope, receive, send: None)\n"
                "raise RuntimeError('Client app shortcut used; oracle rejects removed HTTPX API')"
            ),
            notes="Uses MockTransport to avoid network access.",
            source=source,
            construction_type="direct_migration",
            oracle_policy="runtime_failure",
        ),
        _entry(
            task_id="httpx-v028-http-transport-proxy",
            package="httpx",
            target_version="0.28",
            query="Configure an HTTPX HTTPTransport with a proxy in the target version.",
            expected_symbols=["HTTPTransport", "proxy"],
            forbidden_symbols=["httpx.HTTPTransport.proxies", "proxies"],
            migration_type="removed_api",
            migration_tags=["removed_api", "transport", "proxy_config"],
            current_symbols=["httpx.HTTPTransport", "proxy"],
            current_text="HTTPX transport proxy configuration uses proxy=... in the current transport API.",
            stale_symbols=["httpx.HTTPTransport", "proxies"],
            stale_text="Do not use proxies=... on HTTPX transport constructors in HTTPX 0.28.",
            compatible_code=(
                "import httpx\n"
                "\n"
                "transport = httpx.HTTPTransport(proxy='http://localhost:8080')\n"
                "assert isinstance(transport, httpx.HTTPTransport)\n"
                "transport.close()\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import httpx\n"
                "\n"
                "httpx.HTTPTransport(proxies='http://localhost:8080')\n"
                "raise RuntimeError('HTTPTransport proxies argument used; oracle rejects removed HTTPX API')"
            ),
            notes="HTTPTransport(proxies=...) is rejected in HTTPX 0.28.",
            source=source,
            construction_type="direct_migration",
            oracle_policy="runtime_failure",
        ),
        _entry(
            task_id="httpx-v028-verify-string-sslcontext",
            package="httpx",
            target_version="0.28",
            query="Create an HTTPX client using an explicit SSLContext instead of a string verify path.",
            expected_symbols=["ssl.create_default_context", "verify"],
            forbidden_symbols=["httpx.Client.verify:str"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "ssl_config"],
            current_symbols=["ssl.create_default_context", "httpx.Client", "verify"],
            current_text=(
                "HTTPX 0.28 deprecates string forms of verify. Build an ssl.SSLContext "
                "explicitly and pass it through verify=..."
            ),
            stale_symbols=["httpx.Client", "verify"],
            stale_text="Older HTTPX examples may pass a certificate path string directly as verify=...",
            compatible_code=(
                "import ssl\n"
                "import httpx\n"
                "\n"
                "context = ssl.create_default_context()\n"
                "client = httpx.Client(verify=context, transport=httpx.MockTransport(lambda request: httpx.Response(200)))\n"
                "assert isinstance(client, httpx.Client)\n"
                "client.close()\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import httpx\n"
                "\n"
                "httpx.Client(verify='client.pem')\n"
                "raise RuntimeError('string verify path used; oracle rejects stale HTTPX SSL pattern')"
            ),
            notes="String verify path is treated as stale by oracle policy.",
            source=source,
            construction_type="semantic_preference",
            oracle_policy="explicit_oracle_reject",
        ),
        _entry(
            task_id="httpx-v028-proxy-object",
            package="httpx",
            target_version="0.28",
            query="Build an HTTPX Proxy object and pass it to Client in the target version.",
            expected_symbols=["Proxy", "proxy"],
            forbidden_symbols=["httpx.Client.proxies", "proxies"],
            migration_type="removed_api",
            migration_tags=["removed_api", "proxy_config"],
            current_symbols=["httpx.Proxy", "proxy"],
            current_text="HTTPX 0.28 supports explicit Proxy objects passed through the singular proxy argument.",
            stale_symbols=["httpx.Client", "proxies"],
            stale_text="Older HTTPX examples may pass a proxies dictionary to Client.",
            compatible_code=(
                "import httpx\n"
                "\n"
                "proxy = httpx.Proxy('http://localhost:8080')\n"
                "client = httpx.Client(proxy=proxy, transport=httpx.MockTransport(lambda request: httpx.Response(200)))\n"
                "assert isinstance(client, httpx.Client)\n"
                "client.close()\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import httpx\n"
                "\n"
                "httpx.Client(proxies={'http://': 'http://localhost:8080'})\n"
                "raise RuntimeError('proxies dictionary used; oracle rejects removed HTTPX API')"
            ),
            notes="HTTPX 0.28 rejects Client(proxies=...).",
            source=source,
            construction_type="direct_migration",
            oracle_policy="runtime_failure",
        ),
        _entry(
            task_id="httpx-v028-mounts-proxy",
            package="httpx",
            target_version="0.28",
            query="Configure separate HTTPX proxy transports through mounts in the target version.",
            expected_symbols=["mounts", "HTTPTransport", "proxy"],
            forbidden_symbols=["httpx.Client.proxies", "proxies"],
            migration_type="removed_api",
            migration_tags=["removed_api", "proxy_config", "mounts"],
            current_symbols=["mounts", "HTTPTransport", "proxy"],
            current_text="Use mounts with HTTPTransport(proxy=...) when separate proxy routing is needed.",
            stale_symbols=["httpx.Client", "proxies"],
            stale_text="Older HTTPX examples may use Client(proxies={...}) for per-scheme proxies.",
            compatible_code=(
                "import httpx\n"
                "\n"
                "mounts = {'http://': httpx.HTTPTransport(proxy='http://localhost:8080')}\n"
                "client = httpx.Client(mounts=mounts, transport=httpx.MockTransport(lambda request: httpx.Response(200)))\n"
                "assert isinstance(client, httpx.Client)\n"
                "client.close()\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import httpx\n"
                "\n"
                "httpx.Client(proxies={'http://': 'http://localhost:8080'})\n"
                "raise RuntimeError('proxies dictionary used; oracle rejects removed HTTPX API')"
            ),
            notes="Per-scheme proxies are represented with mounted transports in this task.",
            source=source,
            construction_type="direct_migration",
            oracle_policy="runtime_failure",
        ),
    ]


def _polars_entries() -> list[dict[str, Any]]:
    source_019 = {
        "source_type": "official_migration_guide",
        "source_reference": "Polars 0.19 upgrade guide",
        "source_url": "https://docs.pola.rs/releases/upgrade/0.19/",
        "source_version": "0.19",
    }
    source_020 = {
        "source_type": "official_migration_guide",
        "source_reference": "Polars 0.20 upgrade guide",
        "source_url": "https://docs.pola.rs/releases/upgrade/0.20/",
        "source_version": "0.20",
    }
    source_100 = {
        "source_type": "official_migration_guide",
        "source_reference": "Polars 1.0 upgrade guide",
        "source_url": "https://docs.pola.rs/releases/upgrade/1/",
        "source_version": "1.0",
    }
    entries = [
        _entry(
            task_id="polars-v1-group-by",
            package="polars",
            target_version="1.0",
            query="Group a Polars DataFrame by a column and aggregate values in Polars 1.0.",
            expected_symbols=["group_by", "agg"],
            forbidden_symbols=["groupby"],
            migration_type="removed_api",
            migration_tags=["removed_api", "rename", "groupby"],
            current_symbols=["DataFrame.group_by", "agg"],
            current_text="Polars uses DataFrame.group_by(...).agg(...) for grouped aggregations.",
            stale_symbols=["DataFrame.groupby"],
            stale_text="Older Polars examples may call DataFrame.groupby(...), which is not available in Polars 1.0.",
            compatible_code=(
                "import polars as pl\n"
                "\n"
                "df = pl.DataFrame({'g': ['a', 'a', 'b'], 'x': [1, 2, 3]})\n"
                "out = df.group_by('g').agg(pl.col('x').sum().alias('total')).sort('g')\n"
                "assert out['total'].to_list() == [3, 3]\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import polars as pl\n"
                "\n"
                "df = pl.DataFrame({'g': ['a'], 'x': [1]})\n"
                "df.groupby('g').agg(pl.col('x').sum())\n"
                "raise RuntimeError('groupby used; oracle rejects removed Polars API')"
            ),
            notes="Polars 1.0 has group_by and no groupby method.",
            source=source_019,
            construction_type="direct_migration",
            oracle_policy="runtime_failure",
        ),
        _entry(
            task_id="polars-v1-map-rows",
            package="polars",
            target_version="1.0",
            query="Apply a Python row function to a Polars DataFrame in the target version.",
            expected_symbols=["map_rows"],
            forbidden_symbols=["apply"],
            migration_type="removed_api",
            migration_tags=["removed_api", "rename", "row_mapping"],
            current_symbols=["DataFrame.map_rows"],
            current_text="Polars DataFrame row-wise Python functions use map_rows in current versions.",
            stale_symbols=["DataFrame.apply"],
            stale_text="Older Polars examples may call DataFrame.apply for row-wise Python functions.",
            compatible_code=(
                "import polars as pl\n"
                "\n"
                "df = pl.DataFrame({'x': [1, 2], 'y': [10, 20]})\n"
                "out = df.map_rows(lambda row: row[0] + row[1])\n"
                "assert out.to_series().to_list() == [11, 22]\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import polars as pl\n"
                "\n"
                "df = pl.DataFrame({'x': [1], 'y': [10]})\n"
                "df.apply(lambda row: row[0] + row[1])\n"
                "raise RuntimeError('DataFrame.apply used; oracle rejects removed Polars API')"
            ),
            notes="DataFrame.apply is absent in Polars 1.0.",
            source=source_019,
            construction_type="direct_migration",
            oracle_policy="runtime_failure",
        ),
        _entry(
            task_id="polars-v1-map-elements",
            package="polars",
            target_version="1.0",
            query="Map a Python function over a Polars expression in the target version.",
            expected_symbols=["map_elements"],
            forbidden_symbols=["apply"],
            migration_type="removed_api",
            migration_tags=["removed_api", "rename", "expression_mapping"],
            current_symbols=["Expr.map_elements"],
            current_text="Polars expression element-wise Python mapping uses map_elements in current versions.",
            stale_symbols=["Expr.apply"],
            stale_text="Older Polars expression examples may use .apply(...).",
            compatible_code=(
                "import polars as pl\n"
                "\n"
                "df = pl.DataFrame({'x': [1, 2]})\n"
                "out = df.with_columns(pl.col('x').map_elements(lambda value: value + 1, return_dtype=pl.Int64).alias('y'))\n"
                "assert out['y'].to_list() == [2, 3]\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import polars as pl\n"
                "\n"
                "df = pl.DataFrame({'x': [1]})\n"
                "df.with_columns(pl.col('x').apply(lambda value: value + 1))\n"
                "raise RuntimeError('Expr.apply used; oracle rejects removed Polars API')"
            ),
            notes="Expr.apply is absent in Polars 1.0.",
            source=source_019,
            construction_type="direct_migration",
            oracle_policy="runtime_failure",
        ),
        _entry(
            task_id="polars-v1-cum-sum",
            package="polars",
            target_version="1.0",
            query="Compute a cumulative sum expression in Polars 1.0.",
            expected_symbols=["cum_sum"],
            forbidden_symbols=["cumsum"],
            migration_type="removed_api",
            migration_tags=["removed_api", "rename", "expression"],
            current_symbols=["Expr.cum_sum"],
            current_text="Polars current expression API uses cum_sum for cumulative sums.",
            stale_symbols=["Expr.cumsum"],
            stale_text="Older Polars examples may call cumsum, which is not available in Polars 1.0.",
            compatible_code=(
                "import polars as pl\n"
                "\n"
                "df = pl.DataFrame({'x': [1, 2, 3]})\n"
                "out = df.with_columns(pl.col('x').cum_sum().alias('running'))\n"
                "assert out['running'].to_list() == [1, 3, 6]\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import polars as pl\n"
                "\n"
                "pl.DataFrame({'x': [1]}).with_columns(pl.col('x').cumsum())\n"
                "raise RuntimeError('cumsum used; oracle rejects removed Polars API')"
            ),
            notes="Expr.cumsum is absent in Polars 1.0.",
            source=source_019,
            construction_type="direct_migration",
            oracle_policy="runtime_failure",
        ),
        _entry(
            task_id="polars-v1-cum-count",
            package="polars",
            target_version="1.0",
            query="Compute a cumulative count expression in Polars 1.0.",
            expected_symbols=["cum_count"],
            forbidden_symbols=["cumcount"],
            migration_type="removed_api",
            migration_tags=["removed_api", "rename", "expression"],
            current_symbols=["Expr.cum_count"],
            current_text="Polars current expression API uses cum_count for cumulative counts.",
            stale_symbols=["Expr.cumcount"],
            stale_text="Older Polars examples may call cumcount, which is not available in Polars 1.0.",
            compatible_code=(
                "import polars as pl\n"
                "\n"
                "df = pl.DataFrame({'x': [1, 2, 3]})\n"
                "out = df.with_columns(pl.col('x').cum_count().alias('n'))\n"
                "assert out['n'].to_list() == [1, 2, 3]\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import polars as pl\n"
                "\n"
                "pl.DataFrame({'x': [1]}).with_columns(pl.col('x').cumcount())\n"
                "raise RuntimeError('cumcount used; oracle rejects removed Polars API')"
            ),
            notes="Expr.cumcount is absent in Polars 1.0.",
            source=source_019,
            construction_type="direct_migration",
            oracle_policy="runtime_failure",
        ),
    ]
    for suffix, query, expected, forbidden, compatible, stale in [
        (
            "thread-pool-size",
            "Read the Polars thread-pool size using the current function name.",
            ["thread_pool_size"],
            ["threadpool_size"],
            "import polars as pl\n\nassert isinstance(pl.thread_pool_size(), int)\nprint('compatible-ok')",
            "import polars as pl\n\npl.threadpool_size()\nraise RuntimeError('threadpool_size used; oracle rejects stale Polars name')",
        ),
        (
            "group-by-len",
            "Count rows per group in Polars without using the deprecated GroupBy count name.",
            ["group_by", "len"],
            ["count"],
            (
                "import polars as pl\n\n"
                "df = pl.DataFrame({'g': ['a', 'a', 'b']})\n"
                "out = df.group_by('g').len().sort('g')\n"
                "assert out['len'].to_list() == [2, 1]\n"
                "print('compatible-ok')"
            ),
            (
                "import polars as pl\n\n"
                "df = pl.DataFrame({'g': ['a', 'a']})\n"
                "df.group_by('g').count()\n"
                "raise RuntimeError('GroupBy.count used; oracle rejects deprecated Polars name')"
            ),
        ),
        (
            "lazy-group-by-len",
            "Count rows per group in a Polars LazyFrame with the current len aggregation.",
            ["group_by", "len", "collect"],
            ["count"],
            (
                "import polars as pl\n\n"
                "out = pl.DataFrame({'g': ['a', 'a', 'b']}).lazy().group_by('g').len().collect().sort('g')\n"
                "assert out['len'].to_list() == [2, 1]\n"
                "print('compatible-ok')"
            ),
            (
                "import polars as pl\n\n"
                "pl.DataFrame({'g': ['a']}).lazy().group_by('g').count().collect()\n"
                "raise RuntimeError('LazyGroupBy.count used; oracle rejects deprecated Polars name')"
            ),
        ),
        (
            "expr-len",
            "Aggregate a Polars DataFrame with pl.len rather than deprecated pl.count.",
            ["pl.len", "select"],
            ["pl.count"],
            (
                "import polars as pl\n\n"
                "out = pl.DataFrame({'x': [1, 2]}).select(pl.len().alias('n'))\n"
                "assert out['n'][0] == 2\n"
                "print('compatible-ok')"
            ),
            (
                "import polars as pl\n\n"
                "pl.DataFrame({'x': [1]}).select(pl.count())\n"
                "raise RuntimeError('pl.count used; oracle rejects deprecated Polars name')"
            ),
        ),
        (
            "unpivot",
            "Convert a Polars DataFrame from wide to long form with the current unpivot API.",
            ["unpivot"],
            ["melt"],
            (
                "import polars as pl\n\n"
                "df = pl.DataFrame({'id': [1], 'a': [10], 'b': [20]})\n"
                "out = df.unpivot(index='id', on=['a', 'b']).sort('variable')\n"
                "assert out['value'].to_list() == [10, 20]\n"
                "print('compatible-ok')"
            ),
            (
                "import polars as pl\n\n"
                "df = pl.DataFrame({'id': [1], 'a': [10]})\n"
                "df.melt(id_vars='id')\n"
                "raise RuntimeError('melt used; oracle rejects stale Polars reshaping name')"
            ),
        ),
        (
            "with-row-index",
            "Add a row index column to a Polars DataFrame with the current API name.",
            ["with_row_index"],
            ["with_row_count"],
            (
                "import polars as pl\n\n"
                "out = pl.DataFrame({'x': [10, 20]}).with_row_index('idx')\n"
                "assert out['idx'].to_list() == [0, 1]\n"
                "print('compatible-ok')"
            ),
            (
                "import polars as pl\n\n"
                "pl.DataFrame({'x': [10]}).with_row_count('idx')\n"
                "raise RuntimeError('with_row_count used; oracle rejects deprecated Polars name')"
            ),
        ),
    ]:
        entries.append(
            _entry(
                task_id=f"polars-v1-{suffix}",
                package="polars",
                target_version="1.0",
                query=query,
                expected_symbols=expected,
                forbidden_symbols=forbidden,
                migration_type="deprecated_shim" if suffix not in {"thread-pool-size"} else "semantic_change",
                migration_tags=["deprecated_shim", "rename"] if suffix not in {"thread-pool-size"} else ["semantic_change", "rename"],
                current_symbols=expected,
                current_text=f"Polars current code for this task uses {', '.join(expected)}.",
                stale_symbols=forbidden,
                stale_text=f"Older Polars examples may use {', '.join(forbidden)}, which is stale for this task.",
                compatible_code=compatible,
                stale_code=stale,
                notes="Stale form may still execute or warn; oracle rejects it as stale API usage.",
                source=source_020 if suffix in {"group-by-len", "lazy-group-by-len", "expr-len"} else source_100,
                construction_type="negative_stale_contrast",
                oracle_policy="explicit_oracle_reject",
            )
        )
    for suffix, query, expected, forbidden, compatible, stale, source in [
        (
            "series-map-elements",
            "Map a Python function over a Polars Series with the current API name.",
            ["map_elements"],
            ["apply"],
            "import polars as pl\n\ns = pl.Series('x', [1, 2])\nout = s.map_elements(lambda value: value + 1)\nassert out.to_list() == [2, 3]\nprint('compatible-ok')",
            "import polars as pl\n\ns = pl.Series('x', [1])\ns.apply(lambda value: value + 1)\nraise RuntimeError('Series.apply used; oracle rejects removed Polars API')",
            source_019,
        ),
        (
            "select-map-elements",
            "Create a Polars selected column with map_elements rather than stale apply.",
            ["map_elements", "select"],
            ["apply"],
            "import polars as pl\n\ndf = pl.DataFrame({'x': [2, 3]})\nout = df.select(pl.col('x').map_elements(lambda value: value * value, return_dtype=pl.Int64).alias('y'))\nassert out['y'].to_list() == [4, 9]\nprint('compatible-ok')",
            "import polars as pl\n\ndf = pl.DataFrame({'x': [2]})\ndf.select(pl.col('x').apply(lambda value: value * value))\nraise RuntimeError('Expr.apply used; oracle rejects removed Polars API')",
            source_019,
        ),
        (
            "sort-group-by-len",
            "Count grouped Polars rows and sort the result with the current GroupBy len name.",
            ["group_by", "len", "sort"],
            ["count"],
            "import polars as pl\n\ndf = pl.DataFrame({'g': ['b', 'a', 'a']})\nout = df.group_by('g').len().sort('g')\nassert out['len'].to_list() == [2, 1]\nprint('compatible-ok')",
            "import polars as pl\n\npl.DataFrame({'g': ['a']}).group_by('g').count()\nraise RuntimeError('GroupBy.count used; oracle rejects deprecated Polars name')",
            source_020,
        ),
        (
            "thread-pool-alias",
            "Expose the Polars thread pool size through the current underscore function name.",
            ["thread_pool_size"],
            ["threadpool_size"],
            "import polars as pl\n\nsize = pl.thread_pool_size()\nassert size >= 1\nprint('compatible-ok')",
            "import polars as pl\n\npl.threadpool_size()\nraise RuntimeError('threadpool_size used; oracle rejects stale Polars name')",
            source_100,
        ),
    ]:
        entries.append(
            _entry(
                task_id=f"polars-v1-{suffix}",
                package="polars",
                target_version="1.0",
                query=query,
                expected_symbols=expected,
                forbidden_symbols=forbidden,
                migration_type="removed_api" if "apply" in forbidden else "deprecated_shim",
                migration_tags=["removed_api", "rename"] if "apply" in forbidden else ["deprecated_shim", "rename"],
                current_symbols=expected,
                current_text=f"Polars current code for this task uses {', '.join(expected)}.",
                stale_symbols=forbidden,
                stale_text=f"Older Polars examples may use {', '.join(forbidden)}, which is stale for this task.",
                compatible_code=compatible,
                stale_code=stale,
                notes="Polars local validation task derived from upgrade-guide rename patterns.",
                source=source,
                construction_type="direct_migration" if "apply" in forbidden else "negative_stale_contrast",
                oracle_policy="runtime_failure" if "apply" in forbidden else "explicit_oracle_reject",
            )
        )
    return entries


def _numpy_entries() -> list[dict[str, Any]]:
    source_migration = {
        "source_type": "official_migration_guide",
        "source_reference": "NumPy 2.0 migration guide",
        "source_url": "https://numpy.org/doc/stable/numpy_2_0_migration_guide.html",
        "source_version": "2.0",
    }
    source_release = {
        "source_type": "release_notes",
        "source_reference": "NumPy 2.0.0 release notes",
        "source_url": "https://numpy.org/doc/stable/release/2.0.0-notes.html",
        "source_version": "2.0.0",
    }
    specs = [
        (
            "ptp-function",
            "Compute the peak-to-peak range of a NumPy array in NumPy 2.0.",
            ["np.ptp"],
            ["ndarray.ptp"],
            "import numpy as np\n\narr = np.array([1, 4, 2])\nassert np.ptp(arr) == 3\nprint('compatible-ok')",
            "import numpy as np\n\narr = np.array([1, 4, 2])\narr.ptp()\nraise RuntimeError('ndarray.ptp used; oracle rejects removed NumPy API')",
            "removed_api",
            "runtime_failure",
        ),
        (
            "float64-alias",
            "Create a NumPy array with the explicit float64 dtype in NumPy 2.0.",
            ["np.float64"],
            ["np.float_"],
            "import numpy as np\n\narr = np.array([1.0], dtype=np.float64)\nassert arr.dtype == np.float64\nprint('compatible-ok')",
            "import numpy as np\n\nnp.array([1.0], dtype=np.float_)\nraise RuntimeError('np.float_ used; oracle rejects removed NumPy alias')",
            "removed_api",
            "runtime_failure",
        ),
        (
            "complex128-alias",
            "Create a NumPy array with the explicit complex128 dtype in NumPy 2.0.",
            ["np.complex128"],
            ["np.complex_"],
            "import numpy as np\n\narr = np.array([1 + 2j], dtype=np.complex128)\nassert arr.dtype == np.complex128\nprint('compatible-ok')",
            "import numpy as np\n\nnp.array([1 + 2j], dtype=np.complex_)\nraise RuntimeError('np.complex_ used; oracle rejects removed NumPy alias')",
            "removed_api",
            "runtime_failure",
        ),
        (
            "inf-lowercase",
            "Use the canonical lowercase NumPy infinity constant in NumPy 2.0.",
            ["np.inf"],
            ["np.Inf"],
            "import numpy as np\n\nassert np.isinf(np.inf)\nprint('compatible-ok')",
            "import numpy as np\n\nnp.Inf\nraise RuntimeError('np.Inf used; oracle rejects removed NumPy alias')",
            "removed_api",
            "runtime_failure",
        ),
        (
            "nan-lowercase",
            "Use the canonical lowercase NumPy NaN constant in NumPy 2.0.",
            ["np.nan"],
            ["np.NaN"],
            "import numpy as np\n\nassert np.isnan(np.nan)\nprint('compatible-ok')",
            "import numpy as np\n\nnp.NaN\nraise RuntimeError('np.NaN used; oracle rejects removed NumPy alias')",
            "removed_api",
            "runtime_failure",
        ),
        (
            "asarray-copy-none",
            "Convert a sequence to a NumPy array while allowing a copy when required in NumPy 2.0.",
            ["np.asarray", "copy=None"],
            ["np.array.copy=False", "copy=False"],
            "import numpy as np\n\narr = np.asarray([1, 2, 3], copy=None)\nassert arr.tolist() == [1, 2, 3]\nprint('compatible-ok')",
            "import numpy as np\n\nnp.array([1, 2, 3], copy=False)\nraise RuntimeError('copy=False conversion used; oracle rejects stale NumPy 2.0 copy semantics')",
            "semantic_change",
            "runtime_failure",
        ),
        (
            "trapezoid",
            "Integrate values with the current NumPy trapezoid function name.",
            ["np.trapezoid"],
            ["np.trapz"],
            "import numpy as np\n\nassert np.trapezoid([1, 2, 3]) == 4.0\nprint('compatible-ok')",
            "import numpy as np\n\nnp.trapz([1, 2, 3])\nraise RuntimeError('np.trapz used; oracle rejects deprecated NumPy name')",
            "deprecated_shim",
            "explicit_oracle_reject",
        ),
        (
            "matrix-replacement",
            "Create a 2D NumPy array without using the removed matrix convenience alias.",
            ["np.asarray"],
            ["np.mat"],
            "import numpy as np\n\narr = np.asarray([[1, 2], [3, 4]])\nassert arr.shape == (2, 2)\nprint('compatible-ok')",
            "import numpy as np\n\nnp.mat([[1, 2], [3, 4]])\nraise RuntimeError('np.mat used; oracle rejects removed NumPy API')",
            "removed_api",
            "runtime_failure",
        ),
        (
            "bytes-dtype",
            "Create a byte-string dtype array with the current NumPy dtype alias.",
            ["np.bytes_"],
            ["np.string_"],
            "import numpy as np\n\narr = np.array([b'a'], dtype=np.bytes_)\nassert arr.dtype.kind == 'S'\nprint('compatible-ok')",
            "import numpy as np\n\nnp.array([b'a'], dtype=np.string_)\nraise RuntimeError('np.string_ used; oracle rejects removed NumPy alias')",
            "removed_api",
            "runtime_failure",
        ),
        (
            "str-dtype",
            "Create a unicode string dtype array with the current NumPy dtype alias.",
            ["np.str_"],
            ["np.unicode_"],
            "import numpy as np\n\narr = np.array(['a'], dtype=np.str_)\nassert arr.dtype.kind == 'U'\nprint('compatible-ok')",
            "import numpy as np\n\nnp.array(['a'], dtype=np.unicode_)\nraise RuntimeError('np.unicode_ used; oracle rejects removed NumPy alias')",
            "removed_api",
            "runtime_failure",
        ),
        (
            "bool-alias",
            "Create a boolean NumPy array without using the removed bool8 alias.",
            ["np.bool_"],
            ["np.bool8"],
            "import numpy as np\n\narr = np.array([True], dtype=np.bool_)\nassert arr.dtype == np.bool_\nprint('compatible-ok')",
            "import numpy as np\n\nnp.array([True], dtype=np.bool8)\nraise RuntimeError('np.bool8 used; oracle rejects removed NumPy alias')",
            "removed_api",
            "runtime_failure",
        ),
        (
            "round-function",
            "Round NumPy values with the supported round function name in NumPy 2.0.",
            ["np.round"],
            ["np.round_"],
            "import numpy as np\n\nassert np.round([1.2, 2.6]).tolist() == [1.0, 3.0]\nprint('compatible-ok')",
            "import numpy as np\n\nnp.round_([1.2])\nraise RuntimeError('np.round_ used; oracle rejects removed NumPy alias')",
            "removed_api",
            "runtime_failure",
        ),
        (
            "posinf",
            "Use np.inf instead of removed positive-infinity aliases in NumPy 2.0.",
            ["np.inf"],
            ["np.PINF"],
            "import numpy as np\n\nassert np.inf > 0\nprint('compatible-ok')",
            "import numpy as np\n\nnp.PINF\nraise RuntimeError('np.PINF used; oracle rejects removed NumPy alias')",
            "removed_api",
            "runtime_failure",
        ),
        (
            "neginf",
            "Use -np.inf instead of removed negative-infinity aliases in NumPy 2.0.",
            ["np.inf"],
            ["np.NINF"],
            "import numpy as np\n\nassert -np.inf < 0\nprint('compatible-ok')",
            "import numpy as np\n\nnp.NINF\nraise RuntimeError('np.NINF used; oracle rejects removed NumPy alias')",
            "removed_api",
            "runtime_failure",
        ),
        (
            "all-function",
            "Check whether all NumPy array elements are true with the supported all function.",
            ["np.all"],
            ["np.alltrue"],
            "import numpy as np\n\nassert np.all([True, True])\nprint('compatible-ok')",
            "import numpy as np\n\nnp.alltrue([True, True])\nraise RuntimeError('np.alltrue used; oracle rejects removed NumPy alias')",
            "removed_api",
            "runtime_failure",
        ),
        (
            "any-function",
            "Check whether any NumPy array element is true with the supported any function.",
            ["np.any"],
            ["np.sometrue"],
            "import numpy as np\n\nassert np.any([False, True])\nprint('compatible-ok')",
            "import numpy as np\n\nnp.sometrue([False, True])\nraise RuntimeError('np.sometrue used; oracle rejects removed NumPy alias')",
            "removed_api",
            "runtime_failure",
        ),
        (
            "prod-function",
            "Compute a NumPy product with the supported prod function name.",
            ["np.prod"],
            ["np.product"],
            "import numpy as np\n\nassert np.prod([2, 3, 4]) == 24\nprint('compatible-ok')",
            "import numpy as np\n\nnp.product([2, 3, 4])\nraise RuntimeError('np.product used; oracle rejects removed NumPy alias')",
            "removed_api",
            "runtime_failure",
        ),
        (
            "cumprod-function",
            "Compute a cumulative product with the supported cumprod function name.",
            ["np.cumprod"],
            ["np.cumproduct"],
            "import numpy as np\n\nassert np.cumprod([2, 3, 4]).tolist() == [2, 6, 24]\nprint('compatible-ok')",
            "import numpy as np\n\nnp.cumproduct([2, 3, 4])\nraise RuntimeError('np.cumproduct used; oracle rejects removed NumPy alias')",
            "removed_api",
            "runtime_failure",
        ),
        (
            "result-type",
            "Determine a common NumPy dtype with result_type in NumPy 2.0.",
            ["np.result_type"],
            ["np.find_common_type"],
            "import numpy as np\n\nassert np.result_type(np.array([1], dtype=np.int32), np.array([1.5], dtype=np.float64)) == np.float64\nprint('compatible-ok')",
            "import numpy as np\n\nnp.find_common_type([np.dtype('int32')], [np.dtype('float64')])\nraise RuntimeError('np.find_common_type used; oracle rejects removed NumPy API')",
            "removed_api",
            "runtime_failure",
        ),
        (
            "isdtype",
            "Check a NumPy dtype category with np.isdtype in NumPy 2.0.",
            ["np.isdtype"],
            ["np.issctype"],
            "import numpy as np\n\nassert np.isdtype(np.dtype('float64'), 'real floating')\nprint('compatible-ok')",
            "import numpy as np\n\nnp.issctype(np.float64)\nraise RuntimeError('np.issctype used; oracle rejects removed NumPy API')",
            "removed_api",
            "runtime_failure",
        ),
        (
            "dtype-char",
            "Read a NumPy dtype character through dtype.char instead of removed helper aliases.",
            ["np.dtype", "char"],
            ["np.sctype2char"],
            "import numpy as np\n\nassert np.dtype(np.float64).char == 'd'\nprint('compatible-ok')",
            "import numpy as np\n\nnp.sctype2char(np.float64)\nraise RuntimeError('np.sctype2char used; oracle rejects removed NumPy API')",
            "removed_api",
            "runtime_failure",
        ),
        (
            "asarray-float",
            "Create a floating NumPy array with asarray and an explicit dtype.",
            ["np.asarray", "dtype"],
            ["np.asfarray"],
            "import numpy as np\n\narr = np.asarray([1, 2], dtype=np.float64)\nassert arr.dtype == np.float64\nprint('compatible-ok')",
            "import numpy as np\n\nnp.asfarray([1, 2])\nraise RuntimeError('np.asfarray used; oracle rejects removed NumPy API')",
            "removed_api",
            "runtime_failure",
        ),
    ]
    entries = []
    for suffix, query, expected, forbidden, compatible, stale, migration_type, oracle_policy in specs:
        entries.append(
            _entry(
                task_id=f"numpy-v2-{suffix}",
                package="numpy",
                target_version="2.0",
                query=query,
                expected_symbols=expected,
                forbidden_symbols=forbidden,
                migration_type=migration_type,
                migration_tags=[migration_type, "numpy_2"],
                current_symbols=expected,
                current_text=f"NumPy 2.0-compatible code for this task uses {', '.join(expected)}.",
                stale_symbols=forbidden,
                stale_text=f"Older NumPy examples may use {', '.join(forbidden)}, which is stale for NumPy 2.0.",
                compatible_code=compatible,
                stale_code=stale,
                notes="NumPy 2.0 migration task with local in-memory validation.",
                source=source_release if migration_type == "removed_api" else source_migration,
                construction_type="direct_migration" if migration_type == "removed_api" else "negative_stale_contrast",
                oracle_policy=oracle_policy,
            )
        )
    return entries


def _matplotlib_entries() -> list[dict[str, Any]]:
    source = {
        "source_type": "official_docs",
        "source_reference": "Matplotlib 3.8 API changes",
        "source_url": "https://matplotlib.org/stable/api/prev_api_changes/api_changes_3.8.0.html",
        "source_version": "3.8.0",
    }
    specs = [
        (
            "colormaps-registry",
            "Retrieve a Matplotlib colormap through the current colormaps registry.",
            ["matplotlib.colormaps"],
            ["matplotlib.cm.get_cmap"],
            "import matplotlib\n\ncmap = matplotlib.colormaps['viridis']\nassert cmap.name == 'viridis'\nprint('compatible-ok')",
            "import matplotlib.cm as cm\n\ncm.get_cmap('viridis')\nraise RuntimeError('cm.get_cmap used; oracle rejects deprecated Matplotlib colormap API')",
        ),
        (
            "colormaps-get-cmap",
            "Retrieve a Matplotlib colormap using the registry get_cmap method.",
            ["matplotlib.colormaps.get_cmap"],
            ["matplotlib.cm.get_cmap"],
            "import matplotlib\n\ncmap = matplotlib.colormaps.get_cmap('plasma')\nassert cmap.name == 'plasma'\nprint('compatible-ok')",
            "import matplotlib.cm as cm\n\ncm.get_cmap('plasma')\nraise RuntimeError('cm.get_cmap used; oracle rejects deprecated Matplotlib colormap API')",
        ),
        (
            "colormaps-membership",
            "Check whether a Matplotlib colormap exists using the current registry object.",
            ["matplotlib.colormaps"],
            ["matplotlib.cm.cmap_d"],
            "import matplotlib\n\nassert 'viridis' in matplotlib.colormaps\nprint('compatible-ok')",
            "import matplotlib.cm as cm\n\ncm.cmap_d\nraise RuntimeError('cm.cmap_d used; oracle rejects stale Matplotlib colormap registry access')",
        ),
        (
            "figure-layout-engine",
            "Set a Matplotlib figure layout engine with the current API.",
            ["set_layout_engine"],
            ["set_tight_layout"],
            (
                "import matplotlib\n"
                "matplotlib.use('Agg')\n"
                "import matplotlib.pyplot as plt\n\n"
                "fig = plt.figure()\n"
                "fig.set_layout_engine('tight')\n"
                "assert fig.get_layout_engine() is not None\n"
                "plt.close(fig)\n"
                "print('compatible-ok')"
            ),
            (
                "import matplotlib\n"
                "matplotlib.use('Agg')\n"
                "import matplotlib.pyplot as plt\n\n"
                "fig = plt.figure()\n"
                "fig.set_tight_layout(True)\n"
                "raise RuntimeError('set_tight_layout used; oracle rejects stale Matplotlib layout API')"
            ),
        ),
        (
            "subplots-layout",
            "Create Matplotlib subplots with the current layout keyword.",
            ["layout"],
            ["constrained_layout"],
            (
                "import matplotlib\n"
                "matplotlib.use('Agg')\n"
                "import matplotlib.pyplot as plt\n\n"
                "fig, ax = plt.subplots(layout='constrained')\n"
                "assert ax is not None\n"
                "plt.close(fig)\n"
                "print('compatible-ok')"
            ),
            (
                "import matplotlib\n"
                "matplotlib.use('Agg')\n"
                "import matplotlib.pyplot as plt\n\n"
                "plt.subplots(constrained_layout=True)\n"
                "raise RuntimeError('constrained_layout keyword used; oracle rejects stale Matplotlib layout style')"
            ),
        ),
        (
            "canvas-buffer-rgba",
            "Read a Matplotlib Agg canvas image buffer with the current buffer_rgba API.",
            ["buffer_rgba"],
            ["tostring_rgb"],
            (
                "import matplotlib\n"
                "matplotlib.use('Agg')\n"
                "import matplotlib.pyplot as plt\n\n"
                "fig, ax = plt.subplots()\n"
                "ax.plot([0, 1], [0, 1])\n"
                "fig.canvas.draw()\n"
                "buf = fig.canvas.buffer_rgba()\n"
                "assert len(buf) > 0\n"
                "plt.close(fig)\n"
                "print('compatible-ok')"
            ),
            (
                "import matplotlib\n"
                "matplotlib.use('Agg')\n"
                "import matplotlib.pyplot as plt\n\n"
                "fig, ax = plt.subplots()\n"
                "fig.canvas.draw()\n"
                "fig.canvas.tostring_rgb()\n"
                "raise RuntimeError('tostring_rgb used; oracle rejects stale Matplotlib canvas API')"
            ),
        ),
        (
            "canvas-print-rgba",
            "Render a Matplotlib figure to an RGBA buffer without using stale RGB string APIs.",
            ["buffer_rgba"],
            ["tostring_rgb"],
            (
                "import matplotlib\n"
                "matplotlib.use('Agg')\n"
                "import matplotlib.pyplot as plt\n\n"
                "fig, ax = plt.subplots()\n"
                "ax.imshow([[0, 1], [1, 0]])\n"
                "fig.canvas.draw()\n"
                "rgba = fig.canvas.buffer_rgba()\n"
                "assert rgba.shape[2] == 4\n"
                "plt.close(fig)\n"
                "print('compatible-ok')"
            ),
            (
                "import matplotlib\n"
                "matplotlib.use('Agg')\n"
                "import matplotlib.pyplot as plt\n\n"
                "fig, ax = plt.subplots()\n"
                "fig.canvas.draw()\n"
                "fig.canvas.tostring_rgb()\n"
                "raise RuntimeError('tostring_rgb used; oracle rejects stale Matplotlib canvas API')"
            ),
        ),
        (
            "colormap-reversed",
            "Get a reversed Matplotlib colormap through the current registry access path.",
            ["matplotlib.colormaps"],
            ["matplotlib.cm.get_cmap"],
            "import matplotlib\n\ncmap = matplotlib.colormaps['viridis'].reversed()\nassert cmap.name.endswith('_r')\nprint('compatible-ok')",
            "import matplotlib.cm as cm\n\ncm.get_cmap('viridis_r')\nraise RuntimeError('cm.get_cmap used; oracle rejects deprecated Matplotlib colormap API')",
        ),
    ]
    entries = []
    for suffix, query, expected, forbidden, compatible, stale in specs:
        entries.append(
            _entry(
                task_id=f"matplotlib-v38-{suffix}",
                package="matplotlib",
                target_version="3.8",
                query=query,
                expected_symbols=expected,
                forbidden_symbols=forbidden,
                migration_type="deprecated_shim",
                migration_tags=["deprecated_shim", "matplotlib_3_8"],
                current_symbols=expected,
                current_text=f"Matplotlib 3.8-compatible code for this task uses {', '.join(expected)}.",
                stale_symbols=forbidden,
                stale_text=f"Older Matplotlib examples may use {', '.join(forbidden)}, which is stale for this task.",
                compatible_code=compatible,
                stale_code=stale,
                notes="Matplotlib stale form may still execute or warn; oracle rejects it as stale API usage.",
                source=source,
                construction_type="negative_stale_contrast",
                oracle_policy="explicit_oracle_reject",
            )
        )
    return entries


def _entry(
    *,
    task_id: str,
    package: str,
    target_version: str,
    query: str,
    expected_symbols: list[str],
    forbidden_symbols: list[str],
    migration_type: str,
    migration_tags: list[str],
    current_symbols: list[str],
    current_text: str,
    stale_symbols: list[str],
    stale_text: str,
    compatible_code: str,
    stale_code: str,
    notes: str,
    source: dict[str, str],
    construction_type: str,
    oracle_policy: str,
) -> dict[str, Any]:
    source_url = source["source_url"]
    source_reference = source["source_reference"]
    return {
        "task": {
            "task_id": task_id,
            "package": package,
            "target_version": target_version,
            "query": query,
            "expected_symbols": expected_symbols,
            "forbidden_symbols": forbidden_symbols,
            "oracle": f"uses {', '.join(expected_symbols)} for {package} {target_version}",
            "metadata": {
                "migration_type": migration_type,
                "migration_tags": migration_tags,
                "slice": "stage2-150",
                "difficulty_reason": _difficulty_reason(migration_type),
                "source_type": source["source_type"],
                "source_reference": source_reference,
                "source_url": source_url,
                "source_version": source["source_version"],
                "construction_type": construction_type,
                "oracle_policy": oracle_policy,
                "provenance_notes": f"Derived from {source_reference}; see {source_url}.",
            },
        },
        "chunks": [
            {
                "chunk_id": f"{task_id}-stale",
                "package": package,
                "version_range": _stale_version_range(package),
                "symbols": stale_symbols,
                "text": stale_text,
                "source": source_reference,
                "deprecated": True,
                "metadata": {
                    "task_id": task_id,
                    "slice": "stage2-150",
                    "evidence_role": "stale",
                    "source_url": source_url,
                },
            },
            {
                "chunk_id": f"{task_id}-current",
                "package": package,
                "version_range": _current_version_range(package),
                "symbols": current_symbols,
                "text": current_text,
                "source": source_reference,
                "deprecated": False,
                "metadata": {
                    "task_id": task_id,
                    "slice": "stage2-150",
                    "evidence_role": "current",
                    "source_url": source_url,
                },
            },
        ],
        "case": {
            "task_id": task_id,
            "package": package,
            "target_version": target_version,
            "compatible_code": compatible_code,
            "stale_code": stale_code,
            "notes": notes,
        },
    }


def _difficulty_reason(migration_type: str) -> str:
    if migration_type == "removed_api":
        return "old API is common in examples but fails in the target version"
    if migration_type == "deprecated_shim":
        return "old API may still execute or warn, so stale detection must be symbol-aware"
    return "new API changes the recommended abstraction rather than only renaming a symbol"


def _stale_version_range(package: str) -> str:
    ranges = {
        "httpx": "<0.28",
        "polars": "<1",
        "numpy": "<2",
        "matplotlib": "<3.8",
    }
    return ranges[package]


def _current_version_range(package: str) -> str:
    ranges = {
        "httpx": ">=0.28,<1",
        "polars": ">=1,<2",
        "numpy": ">=2,<3",
        "matplotlib": ">=3.8,<4",
    }
    return ranges[package]


def _merge_by_key(
    existing: list[dict[str, Any]],
    additions: list[dict[str, Any]],
    key: str,
) -> list[dict[str, Any]]:
    rows = list(existing)
    index = {row[key]: i for i, row in enumerate(rows)}
    seen_additions: set[str] = set()
    for row in additions:
        value = row[key]
        if value in seen_additions:
            raise ValueError(f"Duplicate addition key: {value}")
        seen_additions.add(value)
        if value in index:
            rows[index[value]] = row
        else:
            index[value] = len(rows)
            rows.append(row)
    return rows


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")


if __name__ == "__main__":
    main()
