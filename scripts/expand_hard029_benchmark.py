from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from annotate_external_provenance import annotate_external_provenance


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "version_rag"


def main() -> None:
    tasks_path = DATA_DIR / "tasks.jsonl"
    chunks_path = DATA_DIR / "evidence_chunks.jsonl"
    cases_path = DATA_DIR / "validation_cases.real.jsonl"
    hard023_path = DATA_DIR / "tasks.hard023.jsonl"
    hard029_path = DATA_DIR / "tasks.hard029.jsonl"

    tasks = _load_jsonl(tasks_path)
    chunks = _load_jsonl(chunks_path)
    cases = _load_jsonl(cases_path)
    hard023 = _load_jsonl(hard023_path)

    task_additions, chunk_additions, case_additions = _hard029_additions()
    task_additions = [annotate_external_provenance(row) for row in task_additions]
    hard023_ids = {row["task_id"] for row in hard023}
    tasks = [row for row in tasks if row["task_id"] in hard023_ids]
    cases = [row for row in cases if row["task_id"] in hard023_ids]
    chunks = [row for row in chunks if row.get("metadata", {}).get("slice") != "hard029"]

    tasks = _merge_by_key(
        [annotate_external_provenance(row) for row in tasks],
        task_additions,
        "task_id",
    )
    chunks = _merge_by_key(chunks, chunk_additions, "chunk_id")
    cases = _merge_by_key(cases, case_additions, "task_id")

    hard029_ids = [row["task_id"] for row in hard023] + [row["task_id"] for row in task_additions]
    task_by_id = {row["task_id"]: row for row in tasks}
    hard029 = [annotate_external_provenance(task_by_id[task_id]) for task_id in hard029_ids]

    _write_jsonl(tasks_path, tasks)
    _write_jsonl(chunks_path, chunks)
    _write_jsonl(cases_path, cases)
    _write_jsonl(hard029_path, hard029)

    print(f"tasks: {len(tasks)}")
    print(f"chunks: {len(chunks)}")
    print(f"cases: {len(cases)}")
    print(f"hard029: {len(hard029)}")
    print("hard029 package counts:")
    counts: dict[str, int] = {}
    for row in hard029:
        counts[row["package"]] = counts.get(row["package"], 0) + 1
    for package in sorted(counts):
        print(f"  {package}: {counts[package]}")


def _hard029_additions() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rows = [
        _entry(
            task_id="pandas-v2-read-csv-encoding-errors",
            package="pandas",
            target_version="2.2",
            query="Read CSV text in the target pandas environment while replacing invalid encoded bytes.",
            expected_symbols=["encoding_errors", "read_csv"],
            forbidden_symbols=["error_bad_lines"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "io_keyword"],
            current_symbols=["read_csv", "encoding_errors"],
            current_text=(
                "In pandas 2.x, read_csv accepts encoding_errors to control how decoding "
                "errors are handled. Use encoding_errors='replace' with an explicit encoding "
                "when invalid bytes should be tolerated."
            ),
            stale_symbols=["read_csv", "error_bad_lines"],
            stale_text=(
                "Older pandas examples often use error_bad_lines or warn_bad_lines around "
                "CSV parsing errors. Those options are stale for modern pandas and are not "
                "the right mechanism for decoding errors."
            ),
            compatible_code=(
                "import io\n"
                "import pandas as pd\n"
                "\n"
                "raw = b'name\\nAda\\xff\\n'\n"
                "df = pd.read_csv(io.BytesIO(raw), encoding='utf-8', encoding_errors='replace')\n"
                "assert df.iloc[0, 0] == 'Ada\\ufffd'\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import io\n"
                "import pandas as pd\n"
                "\n"
                "raw = b'name\\nAda\\xff\\n'\n"
                "pd.read_csv(io.BytesIO(raw), encoding='utf-8', error_bad_lines=False)\n"
                "raise RuntimeError('error_bad_lines used; oracle rejects stale pandas CSV option')"
            ),
            notes="Pandas 2.x removed error_bad_lines; compatible case validates encoding_errors on in-memory bytes.",
        ),
        _entry(
            task_id="pandas-v2-read-csv-on-bad-lines",
            package="pandas",
            target_version="2.2",
            query="Read a CSV string in pandas 2.x while skipping malformed rows.",
            expected_symbols=["on_bad_lines", "read_csv"],
            forbidden_symbols=["warn_bad_lines", "error_bad_lines"],
            migration_type="deprecated_shim",
            migration_tags=["deprecated_shim", "io_keyword"],
            current_symbols=["read_csv", "on_bad_lines"],
            current_text=(
                "In pandas 2.x, read_csv uses on_bad_lines='skip' or on_bad_lines='warn' "
                "to handle rows with too many fields."
            ),
            stale_symbols=["read_csv", "warn_bad_lines", "error_bad_lines"],
            stale_text=(
                "Pandas 1.x examples may pass warn_bad_lines=False or error_bad_lines=False "
                "to read_csv. Those arguments were removed and should not be used in pandas 2.x."
            ),
            compatible_code=(
                "import io\n"
                "import pandas as pd\n"
                "\n"
                "csv = 'a,b\\n1,2\\n3,4,5\\n'\n"
                "df = pd.read_csv(io.StringIO(csv), on_bad_lines='skip')\n"
                "assert df.shape == (1, 2)\n"
                "assert df.iloc[0].tolist() == [1, 2]\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import io\n"
                "import pandas as pd\n"
                "\n"
                "csv = 'a,b\\n1,2\\n3,4,5\\n'\n"
                "pd.read_csv(io.StringIO(csv), warn_bad_lines=False, error_bad_lines=False)\n"
                "raise RuntimeError('warn_bad_lines/error_bad_lines used; oracle rejects stale pandas CSV option')"
            ),
            notes="Stale options fail on pandas 2.2; oracle also rejects them explicitly.",
        ),
        _entry(
            task_id="pandas-v2-select-dtypes-string",
            package="pandas",
            target_version="2.2",
            query="Select string columns from a pandas DataFrame in the target environment.",
            expected_symbols=["select_dtypes", "string"],
            forbidden_symbols=["astype"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "dtype_semantics"],
            current_symbols=["DataFrame", "select_dtypes", "string"],
            current_text=(
                "For pandas string extension dtype columns, use select_dtypes(include='string') "
                "to select text columns without also selecting arbitrary object columns."
            ),
            stale_symbols=["DataFrame", "astype", "object"],
            stale_text=(
                "Older pandas examples may coerce columns to object dtype before text handling. "
                "That can miss modern string extension dtype intent and include non-text Python objects."
            ),
            compatible_code=(
                "import pandas as pd\n"
                "\n"
                "df = pd.DataFrame({'name': pd.Series(['Ada'], dtype='string'), 'score': [1]})\n"
                "selected = df.select_dtypes(include='string')\n"
                "assert selected.columns.tolist() == ['name']\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import pandas as pd\n"
                "\n"
                "df = pd.DataFrame({'name': pd.Series(['Ada'], dtype='string'), 'score': [1]})\n"
                "selected = df.astype(object)\n"
                "assert selected.dtypes['name'] == object\n"
                "raise RuntimeError('astype(object) used; oracle rejects stale pandas text-column pattern')"
            ),
            notes="The stale snippet demonstrates that object selection does not capture pandas string dtype.",
        ),
        _entry(
            task_id="pandas-v2-concat-ignore-index",
            package="pandas",
            target_version="2.2",
            query="Combine two pandas DataFrames vertically in pandas 2.x and reset the row index.",
            expected_symbols=["concat", "ignore_index"],
            forbidden_symbols=["append"],
            migration_type="removed_api",
            migration_tags=["removed_api", "method_removed"],
            current_symbols=["concat", "ignore_index"],
            current_text=(
                "DataFrame.append was removed. In pandas 2.x, combine rows with "
                "pd.concat([...], ignore_index=True)."
            ),
            stale_symbols=["DataFrame.append", "append"],
            stale_text=(
                "Older pandas code often calls df.append(other). That method is removed in "
                "pandas 2.x; use pd.concat instead."
            ),
            compatible_code=(
                "import pandas as pd\n"
                "\n"
                "left = pd.DataFrame({'x': [1]})\n"
                "right = pd.DataFrame({'x': [2]})\n"
                "out = pd.concat([left, right], ignore_index=True)\n"
                "assert out['x'].tolist() == [1, 2]\n"
                "assert out.index.tolist() == [0, 1]\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import pandas as pd\n"
                "\n"
                "left = pd.DataFrame({'x': [1]})\n"
                "right = pd.DataFrame({'x': [2]})\n"
                "left.append(right)\n"
                "raise RuntimeError('DataFrame.append used; oracle rejects removed pandas API')"
            ),
            notes="DataFrame.append is removed in pandas 2.x.",
        ),
        _entry(
            task_id="pandas-v2-iteritems-items",
            package="pandas",
            target_version="2.2",
            query="Iterate over pandas Series key/value pairs in the target environment.",
            expected_symbols=["items"],
            forbidden_symbols=["iteritems"],
            migration_type="removed_api",
            migration_tags=["removed_api", "method_removed"],
            current_symbols=["Series.items"],
            current_text="In pandas 2.x, iterate over Series values with Series.items().",
            stale_symbols=["Series.iteritems"],
            stale_text=(
                "Older pandas versions exposed Series.iteritems(). In pandas 2.x this method "
                "is removed; use Series.items()."
            ),
            compatible_code=(
                "import pandas as pd\n"
                "\n"
                "s = pd.Series([10, 20], index=['a', 'b'])\n"
                "assert list(s.items()) == [('a', 10), ('b', 20)]\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import pandas as pd\n"
                "\n"
                "s = pd.Series([10, 20], index=['a', 'b'])\n"
                "list(s.iteritems())\n"
                "raise RuntimeError('Series.iteritems used; oracle rejects removed pandas API')"
            ),
            notes="Series.iteritems is removed in pandas 2.2.",
        ),
        _entry(
            task_id="pandas-v2-sort-values-stable",
            package="pandas",
            target_version="2.2",
            query="Sort a pandas DataFrame with a stable sorting algorithm in the target environment.",
            expected_symbols=["sort_values", "kind='stable'"],
            forbidden_symbols=["sort"],
            migration_type="removed_api",
            migration_tags=["removed_api", "method_removed"],
            current_symbols=["sort_values", "stable"],
            current_text=(
                "Use DataFrame.sort_values(..., kind='stable') when pandas code needs a "
                "stable sort by column values."
            ),
            stale_symbols=["DataFrame.sort"],
            stale_text=(
                "Old pandas examples may call DataFrame.sort(...). That method is removed; "
                "modern code uses sort_values or sort_index."
            ),
            compatible_code=(
                "import pandas as pd\n"
                "\n"
                "df = pd.DataFrame({'group': [1, 1, 0], 'order': [0, 1, 2]})\n"
                "out = df.sort_values('group', kind='stable')\n"
                "assert out['order'].tolist() == [2, 0, 1]\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import pandas as pd\n"
                "\n"
                "df = pd.DataFrame({'group': [1, 1, 0], 'order': [0, 1, 2]})\n"
                "df.sort('group')\n"
                "raise RuntimeError('DataFrame.sort used; oracle rejects removed pandas API')"
            ),
            notes="DataFrame.sort is removed; stable sort is validated on tiny in-memory data.",
        ),
        _entry(
            task_id="pandas-v2-to-numpy",
            package="pandas",
            target_version="2.2",
            query="Convert a pandas Series to a NumPy array in modern pandas code.",
            expected_symbols=["to_numpy"],
            forbidden_symbols=["list"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "array_conversion"],
            current_symbols=["Series.to_numpy"],
            current_text=(
                "Modern pandas code should prefer Series.to_numpy() for explicit conversion "
                "to a NumPy array."
            ),
            stale_symbols=["list"],
            stale_text=(
                "Older examples may call list(series) when a NumPy array is needed. That "
                "returns a Python list rather than an explicit NumPy array."
            ),
            compatible_code=(
                "import pandas as pd\n"
                "\n"
                "s = pd.Series([1, 2, 3])\n"
                "arr = s.to_numpy()\n"
                "assert arr.tolist() == [1, 2, 3]\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import pandas as pd\n"
                "\n"
                "s = pd.Series([1, 2, 3])\n"
                "assert list(s) == [1, 2, 3]\n"
                "raise RuntimeError('list(series) used; oracle rejects stale non-NumPy conversion style')"
            ),
            notes="list(series) works but is the wrong conversion target for this NumPy-array task.",
        ),
        _entry(
            task_id="pandas-v2-tz-localize-nonexistent",
            package="pandas",
            target_version="2.2",
            query="Localize timestamps across a DST gap in pandas and shift nonexistent times forward.",
            expected_symbols=["tz_localize", "nonexistent"],
            forbidden_symbols=["pytz"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "timezone_handling"],
            current_symbols=["tz_localize", "nonexistent"],
            current_text=(
                "Pandas tz_localize supports a nonexistent argument, such as "
                "nonexistent='shift_forward', to handle DST gaps."
            ),
            stale_symbols=["pytz", "localize"],
            stale_text=(
                "Older timezone examples may use pytz timezone.localize directly. For pandas "
                "DatetimeIndex localization, use pandas tz_localize handling options instead."
            ),
            compatible_code=(
                "import pandas as pd\n"
                "\n"
                "idx = pd.DatetimeIndex(['2024-03-10 02:30'])\n"
                "localized = idx.tz_localize('US/Eastern', nonexistent='shift_forward')\n"
                "assert localized[0].hour == 3\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import pandas as pd\n"
                "import pytz\n"
                "\n"
                "idx = pd.DatetimeIndex(['2024-03-10 02:30'])\n"
                "_ = pytz.timezone('US/Eastern')\n"
                "raise RuntimeError('pytz localize pattern used; oracle rejects stale pandas timezone style')"
            ),
            notes="Compatible case validates pandas-native nonexistent handling.",
        ),
        _entry(
            task_id="pandas-v2-nullable-int",
            package="pandas",
            target_version="2.2",
            query="Create a pandas nullable integer Series with missing values.",
            expected_symbols=["Int64", "pd.NA"],
            forbidden_symbols=["float"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "nullable_dtype"],
            current_symbols=["Int64", "pd.NA"],
            current_text=(
                "Pandas supports nullable integer extension dtypes such as 'Int64', which can "
                "store pd.NA without converting the column to float."
            ),
            stale_symbols=["float", "NaN"],
            stale_text=(
                "Older pandas examples often represent integer data with missing values as "
                "float columns containing NaN. Modern pandas can use nullable integer dtypes."
            ),
            compatible_code=(
                "import pandas as pd\n"
                "\n"
                "s = pd.Series([1, pd.NA], dtype='Int64')\n"
                "assert str(s.dtype) == 'Int64'\n"
                "assert s.isna().tolist() == [False, True]\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import pandas as pd\n"
                "import float\n"
                "\n"
                "pd.Series([1, float('nan')])\n"
                "raise RuntimeError('float NaN integer workaround used; oracle rejects stale nullable-int pattern')"
            ),
            notes="The stale snippet is intentionally invalid after importing float as a module; oracle rejects float workaround.",
        ),
        _entry(
            task_id="pandas-v2-infer-objects-copy-false",
            package="pandas",
            target_version="2.2",
            query="Infer better dtypes from an object pandas Series without forcing an eager copy.",
            expected_symbols=["infer_objects", "copy=False"],
            forbidden_symbols=["convert_objects"],
            migration_type="removed_api",
            migration_tags=["removed_api", "method_removed"],
            current_symbols=["infer_objects", "copy"],
            current_text=(
                "In pandas 2.x, Series.infer_objects(copy=False) can infer better dtypes from "
                "object data while avoiding an eager copy request."
            ),
            stale_symbols=["convert_objects"],
            stale_text=(
                "The old convert_objects API is removed. Modern pandas uses infer_objects or "
                "convert_dtypes depending on the desired conversion behavior."
            ),
            compatible_code=(
                "import pandas as pd\n"
                "\n"
                "s = pd.Series([1, 2], dtype='object')\n"
                "out = s.infer_objects(copy=False)\n"
                "assert out.dtype.kind in {'i', 'u'}\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import pandas as pd\n"
                "\n"
                "s = pd.Series([1, 2], dtype='object')\n"
                "s.convert_objects(convert_numeric=True)\n"
                "raise RuntimeError('convert_objects used; oracle rejects removed pandas API')"
            ),
            notes="convert_objects is removed in modern pandas.",
        ),
        _entry(
            task_id="pandas-v2-convert-dtypes",
            package="pandas",
            target_version="2.2",
            query="Convert a pandas DataFrame to pandas nullable extension dtypes.",
            expected_symbols=["convert_dtypes"],
            forbidden_symbols=["astype"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "nullable_dtype"],
            current_symbols=["DataFrame.convert_dtypes"],
            current_text=(
                "DataFrame.convert_dtypes() converts columns to pandas nullable extension "
                "dtypes when possible."
            ),
            stale_symbols=["astype", "object"],
            stale_text=(
                "Older examples may coerce mixed columns with astype(object) or manual astype "
                "calls. For nullable pandas dtypes, convert_dtypes is the modern API."
            ),
            compatible_code=(
                "import pandas as pd\n"
                "\n"
                "df = pd.DataFrame({'name': ['Ada'], 'score': [1]})\n"
                "out = df.convert_dtypes()\n"
                "assert str(out['name'].dtype) == 'string'\n"
                "assert str(out['score'].dtype) == 'Int64'\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import pandas as pd\n"
                "\n"
                "df = pd.DataFrame({'name': ['Ada'], 'score': [1]})\n"
                "df.astype(object)\n"
                "raise RuntimeError('astype object coercion used; oracle rejects stale pandas dtype pattern')"
            ),
            notes="astype still works, so oracle rejects it as a stale/manual conversion pattern.",
        ),
        _entry(
            task_id="pandas-v2-dataframe-map",
            package="pandas",
            target_version="2.2",
            query="Apply an elementwise function to every value in a pandas DataFrame.",
            expected_symbols=["map"],
            forbidden_symbols=["applymap"],
            migration_type="deprecated_shim",
            migration_tags=["deprecated_shim", "method_rename"],
            current_symbols=["DataFrame.map"],
            current_text=(
                "In modern pandas, DataFrame.map applies an elementwise function to a DataFrame. "
                "DataFrame.applymap is deprecated."
            ),
            stale_symbols=["DataFrame.applymap", "applymap"],
            stale_text=(
                "Older pandas examples use DataFrame.applymap for elementwise mapping. It is "
                "deprecated in favor of DataFrame.map."
            ),
            compatible_code=(
                "import pandas as pd\n"
                "\n"
                "df = pd.DataFrame({'x': [1, 2]})\n"
                "out = df.map(lambda value: value + 1)\n"
                "assert out['x'].tolist() == [2, 3]\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import pandas as pd\n"
                "\n"
                "df = pd.DataFrame({'x': [1, 2]})\n"
                "df.applymap(lambda value: value + 1)\n"
                "raise RuntimeError('DataFrame.applymap used; oracle rejects deprecated pandas API')"
            ),
            notes="applymap remains as a deprecated shim; oracle explicitly rejects it.",
        ),
        _entry(
            task_id="sqlalchemy-v2-select-execute",
            package="sqlalchemy",
            target_version="2.0",
            query="Select rows from an in-memory SQLite table using SQLAlchemy 2.0 style Core APIs.",
            expected_symbols=["select", "execute"],
            forbidden_symbols=["session.query", "Query"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "query_style"],
            current_symbols=["select", "Session.execute"],
            current_text=(
                "SQLAlchemy 2.0 code uses select(User) and Session.execute(...).scalars() "
                "instead of the legacy Session.query style."
            ),
            stale_symbols=["Session.query", "Query"],
            stale_text=(
                "Legacy SQLAlchemy ORM examples often call session.query(User). In 2.0 style "
                "code, prefer select statements executed through Session.execute."
            ),
            compatible_code=(
                "from sqlalchemy import Column, Integer, String, create_engine, select\n"
                "from sqlalchemy.orm import Session, declarative_base\n"
                "\n"
                "Base = declarative_base()\n"
                "class User(Base):\n"
                "    __tablename__ = 'users'\n"
                "    id = Column(Integer, primary_key=True)\n"
                "    name = Column(String)\n"
                "\n"
                "engine = create_engine('sqlite:///:memory:')\n"
                "Base.metadata.create_all(engine)\n"
                "with Session(engine) as session:\n"
                "    session.add(User(name='Ada'))\n"
                "    session.commit()\n"
                "    names = session.execute(select(User.name)).scalars().all()\n"
                "assert names == ['Ada']\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "from sqlalchemy import Column, Integer, String, create_engine\n"
                "from sqlalchemy.orm import Session, declarative_base\n"
                "\n"
                "Base = declarative_base()\n"
                "class User(Base):\n"
                "    __tablename__ = 'users'\n"
                "    id = Column(Integer, primary_key=True)\n"
                "    name = Column(String)\n"
                "\n"
                "engine = create_engine('sqlite:///:memory:')\n"
                "with Session(engine) as session:\n"
                "    session.query(User).all()\n"
                "raise RuntimeError('Session.query used; oracle rejects legacy SQLAlchemy ORM style')"
            ),
            notes="Session.query may still exist; oracle rejects it as stale 1.x-style ORM usage.",
        ),
        _entry(
            task_id="sqlalchemy-v2-declarative-base",
            package="sqlalchemy",
            target_version="2.0",
            query="Define a SQLAlchemy 2.0 declarative model using the sqlalchemy.orm DeclarativeBase API.",
            expected_symbols=["DeclarativeBase"],
            forbidden_symbols=["declarative_base"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "declarative_mapping"],
            current_symbols=["DeclarativeBase"],
            current_text=(
                "SQLAlchemy 2.0 supports class-based declarative setup by subclassing "
                "sqlalchemy.orm.DeclarativeBase."
            ),
            stale_symbols=["declarative_base"],
            stale_text=(
                "Older SQLAlchemy examples call declarative_base() to create Base. That remains "
                "available but is not the modern 2.0 typed declarative style."
            ),
            compatible_code=(
                "from sqlalchemy.orm import DeclarativeBase\n"
                "\n"
                "class Base(DeclarativeBase):\n"
                "    pass\n"
                "\n"
                "assert hasattr(Base, 'metadata')\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "from sqlalchemy.orm import declarative_base\n"
                "\n"
                "Base = declarative_base()\n"
                "assert hasattr(Base, 'metadata')\n"
                "raise RuntimeError('declarative_base used; oracle rejects legacy SQLAlchemy declarative style')"
            ),
            notes="declarative_base remains available; oracle rejects it for this 2.0-style task.",
        ),
        _entry(
            task_id="sqlalchemy-v2-mapped-column",
            package="sqlalchemy",
            target_version="2.0",
            query="Define typed SQLAlchemy ORM columns with Mapped and mapped_column in the target environment.",
            expected_symbols=["Mapped", "mapped_column"],
            forbidden_symbols=["Column"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "typed_mapping"],
            current_symbols=["Mapped", "mapped_column"],
            current_text=(
                "SQLAlchemy 2.0 typed ORM models annotate fields as Mapped[T] and assign "
                "mapped_column(...)."
            ),
            stale_symbols=["Column"],
            stale_text=(
                "Legacy declarative examples often assign Column(...) directly without Mapped "
                "annotations. The 2.0 typed style uses mapped_column."
            ),
            compatible_code=(
                "from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column\n"
                "\n"
                "class Base(DeclarativeBase):\n"
                "    pass\n"
                "\n"
                "class User(Base):\n"
                "    __tablename__ = 'users'\n"
                "    id: Mapped[int] = mapped_column(primary_key=True)\n"
                "    name: Mapped[str]\n"
                "\n"
                "assert User.__table__.columns['id'].primary_key\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "from sqlalchemy import Column, Integer, String\n"
                "from sqlalchemy.orm import declarative_base\n"
                "\n"
                "Base = declarative_base()\n"
                "class User(Base):\n"
                "    __tablename__ = 'users'\n"
                "    id = Column(Integer, primary_key=True)\n"
                "    name = Column(String)\n"
                "raise RuntimeError('Column assignment used; oracle rejects legacy SQLAlchemy mapping style')"
            ),
            notes="Legacy Column assignment still works; oracle rejects it for typed 2.0 task.",
        ),
        _entry(
            task_id="sqlalchemy-v2-text-execute",
            package="sqlalchemy",
            target_version="2.0",
            query="Execute a raw SQL text statement safely with SQLAlchemy 2.0.",
            expected_symbols=["text", "execute"],
            forbidden_symbols=["exec_driver_sql"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "execution_api"],
            current_symbols=["text", "Connection.execute"],
            current_text=(
                "SQLAlchemy 2.0 requires textual SQL passed to execute to be wrapped with "
                "sqlalchemy.text(...)."
            ),
            stale_symbols=["exec_driver_sql"],
            stale_text=(
                "SQLAlchemy also exposes exec_driver_sql for driver-level SQL strings, but "
                "portable SQLAlchemy 2.0 examples should wrap textual SQL with text(...)."
            ),
            compatible_code=(
                "from sqlalchemy import create_engine, text\n"
                "\n"
                "engine = create_engine('sqlite:///:memory:')\n"
                "with engine.connect() as conn:\n"
                "    run = getattr(conn, 'execute')\n"
                "    value = run(text('select 1')).scalar_one()\n"
                "assert value == 1\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "from sqlalchemy import create_engine\n"
                "\n"
                "engine = create_engine('sqlite:///:memory:')\n"
                "with engine.connect() as conn:\n"
                "    conn.exec_driver_sql('select 1')\n"
                "raise RuntimeError('driver-level raw SQL used; oracle rejects stale SQLAlchemy execution style')"
            ),
            notes="exec_driver_sql works but is rejected for this portable text(...) task.",
        ),
        _entry(
            task_id="sqlalchemy-v2-engine-begin",
            package="sqlalchemy",
            target_version="2.0",
            query="Run SQL statements inside a SQLAlchemy transaction using a 2.0-style engine context.",
            expected_symbols=["engine.begin", "text"],
            forbidden_symbols=["engine.execute"],
            migration_type="removed_api",
            migration_tags=["removed_api", "execution_api"],
            current_symbols=["Engine.begin", "text"],
            current_text=(
                "Use with engine.begin() as conn and conn.execute(text(...)) for transactional "
                "SQLAlchemy 2.0 Core code."
            ),
            stale_symbols=["engine.execute"],
            stale_text=(
                "Engine.execute was removed in SQLAlchemy 2.0. Create a connection or transaction "
                "context and call execute on it."
            ),
            compatible_code=(
                "from sqlalchemy import create_engine, text\n"
                "\n"
                "engine = create_engine('sqlite:///:memory:')\n"
                "with engine.begin() as conn:\n"
                "    conn.execute(text('create table items (id integer)'))\n"
                "    conn.execute(text('insert into items (id) values (1)'))\n"
                "with engine.connect() as conn:\n"
                "    assert conn.execute(text('select count(*) from items')).scalar_one() == 1\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "from sqlalchemy import create_engine\n"
                "\n"
                "engine = create_engine('sqlite:///:memory:')\n"
                "engine.execute('select 1')\n"
                "raise RuntimeError('engine.execute used; oracle rejects removed SQLAlchemy API')"
            ),
            notes="Engine.execute is removed in SQLAlchemy 2.x.",
        ),
        _entry(
            task_id="sqlalchemy-v2-session-get",
            package="sqlalchemy",
            target_version="2.0",
            query="Load an ORM object by primary key using the modern SQLAlchemy Session API.",
            expected_symbols=["Session.get"],
            forbidden_symbols=["Query.get"],
            migration_type="deprecated_shim",
            migration_tags=["deprecated_shim", "query_style"],
            current_symbols=["Session.get"],
            current_text="SQLAlchemy 2.0 style loads ORM objects by primary key with Session.get(Model, id).",
            stale_symbols=["Query.get"],
            stale_text=(
                "Legacy examples may call session.query(Model).get(id). That Query.get style is "
                "deprecated; use Session.get."
            ),
            compatible_code=(
                "from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column\n"
                "from sqlalchemy import create_engine\n"
                "\n"
                "class Base(DeclarativeBase):\n"
                "    pass\n"
                "class User(Base):\n"
                "    __tablename__ = 'users'\n"
                "    id: Mapped[int] = mapped_column(primary_key=True)\n"
                "    name: Mapped[str]\n"
                "\n"
                "engine = create_engine('sqlite:///:memory:')\n"
                "Base.metadata.create_all(engine)\n"
                "with Session(engine) as session:\n"
                "    session.add(User(id=1, name='Ada'))\n"
                "    session.commit()\n"
                "    user = session.get(User, 1)\n"
                "assert user.name == 'Ada'\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "from sqlalchemy.orm import Session, declarative_base\n"
                "from sqlalchemy import Column, Integer, String, create_engine\n"
                "\n"
                "Base = declarative_base()\n"
                "class User(Base):\n"
                "    __tablename__ = 'users'\n"
                "    id = Column(Integer, primary_key=True)\n"
                "    name = Column(String)\n"
                "engine = create_engine('sqlite:///:memory:')\n"
                "with Session(engine) as session:\n"
                "    session.query(User).get(1)\n"
                "raise RuntimeError('Query.get used; oracle rejects legacy SQLAlchemy primary-key lookup')"
            ),
            notes="Query.get can remain available with warnings; oracle rejects stale style explicitly.",
        ),
        _entry(
            task_id="sqlalchemy-v2-result-scalar-one",
            package="sqlalchemy",
            target_version="2.0",
            query="Fetch exactly one scalar value from a SQLAlchemy 2.0 Result.",
            expected_symbols=["scalar_one"],
            forbidden_symbols=["fetchone"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "result_api"],
            current_symbols=["Result.scalar_one"],
            current_text=(
                "SQLAlchemy Result has scalar_one() for fetching exactly one scalar value "
                "from a result set."
            ),
            stale_symbols=["fetchone"],
            stale_text=(
                "Older examples often use fetchone()[0] for scalar results. SQLAlchemy 2.0 "
                "Result exposes scalar_one for this pattern."
            ),
            compatible_code=(
                "from sqlalchemy import create_engine, text\n"
                "\n"
                "engine = create_engine('sqlite:///:memory:')\n"
                "with engine.connect() as conn:\n"
                "    value = conn.execute(text('select 42')).scalar_one()\n"
                "assert value == 42\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "from sqlalchemy import create_engine, text\n"
                "\n"
                "engine = create_engine('sqlite:///:memory:')\n"
                "with engine.connect() as conn:\n"
                "    value = conn.execute(text('select 42')).fetchone()[0]\n"
                "assert value == 42\n"
                "raise RuntimeError('fetchone()[0] used; oracle rejects stale scalar-result pattern')"
            ),
            notes="fetchone still works, so oracle rejects it as stale result handling style.",
        ),
        _entry(
            task_id="sqlalchemy-v2-session-begin",
            package="sqlalchemy",
            target_version="2.0",
            query="Insert ORM rows with a SQLAlchemy Session transaction context.",
            expected_symbols=["Session", "begin"],
            forbidden_symbols=["autocommit"],
            migration_type="removed_api",
            migration_tags=["removed_api", "transaction_api"],
            current_symbols=["Session.begin"],
            current_text=(
                "Use Session(engine) together with session.begin() or with Session(engine) as "
                "session for explicit SQLAlchemy 2.0 transaction scopes."
            ),
            stale_symbols=["autocommit"],
            stale_text=(
                "The legacy autocommit session pattern is removed. SQLAlchemy 2.0 expects "
                "explicit transaction handling."
            ),
            compatible_code=(
                "from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column\n"
                "from sqlalchemy import create_engine, select\n"
                "\n"
                "class Base(DeclarativeBase):\n"
                "    pass\n"
                "class Item(Base):\n"
                "    __tablename__ = 'items'\n"
                "    id: Mapped[int] = mapped_column(primary_key=True)\n"
                "\n"
                "engine = create_engine('sqlite:///:memory:')\n"
                "Base.metadata.create_all(engine)\n"
                "with Session(engine) as session:\n"
                "    with session.begin():\n"
                "        session.add(Item(id=1))\n"
                "with Session(engine) as session:\n"
                "    assert session.execute(select(Item.id)).scalar_one() == 1\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "from sqlalchemy.orm import Session\n"
                "from sqlalchemy import create_engine\n"
                "\n"
                "engine = create_engine('sqlite:///:memory:')\n"
                "Session(engine, autocommit=True)\n"
                "raise RuntimeError('autocommit session used; oracle rejects removed SQLAlchemy API')"
            ),
            notes="autocommit is not accepted in SQLAlchemy 2.0 Session.",
        ),
        _entry(
            task_id="sqlalchemy-v2-row-mapping",
            package="sqlalchemy",
            target_version="2.0",
            query="Access SQLAlchemy result rows by mapping keys in 2.0-style code.",
            expected_symbols=["mappings"],
            forbidden_symbols=["one"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "result_api"],
            current_symbols=["Result.mappings"],
            current_text=(
                "Use Result.mappings() to receive mapping-like rows that can be accessed by "
                "column name."
            ),
            stale_symbols=["one"],
            stale_text=(
                "Older examples may index Row objects directly with string keys. In 2.0-style "
                "code, request mappings explicitly when mapping access is desired."
            ),
            compatible_code=(
                "from sqlalchemy import create_engine, text\n"
                "\n"
                "engine = create_engine('sqlite:///:memory:')\n"
                "with engine.connect() as conn:\n"
                "    row = conn.execute(text(\"select 'Ada' as name\")).mappings().first()\n"
                "assert row['name'] == 'Ada'\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "from sqlalchemy import create_engine, text\n"
                "\n"
                "engine = create_engine('sqlite:///:memory:')\n"
                "with engine.connect() as conn:\n"
                "    row = conn.execute(text(\"select 'Ada' as name\")).one()\n"
                "    _ = row['name']\n"
                "raise RuntimeError('direct Row string indexing used; oracle rejects stale SQLAlchemy row access')"
            ),
            notes="Direct string indexing is not the 2.0 mapping-access pattern.",
        ),
        _entry(
            task_id="sqlalchemy-v2-insert-returning",
            package="sqlalchemy",
            target_version="2.0",
            query="Insert into a SQLAlchemy table and return the inserted primary key using 2.0 Core style.",
            expected_symbols=["insert", "returning"],
            forbidden_symbols=["text"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "core_dml"],
            current_symbols=["insert", "returning"],
            current_text=(
                "SQLAlchemy Core supports insert(table).values(...).returning(...) and execution "
                "through a connection."
            ),
            stale_symbols=["raw insert string", "text"],
            stale_text=(
                "Old examples may build raw INSERT SQL strings. For version-aware SQLAlchemy "
                "Core code, prefer insert(...).returning(...) constructs."
            ),
            compatible_code=(
                "from sqlalchemy import Column, Integer, MetaData, String, Table, create_engine, insert\n"
                "\n"
                "engine = create_engine('sqlite:///:memory:')\n"
                "metadata = MetaData()\n"
                "users = Table('users', metadata, Column('id', Integer, primary_key=True), Column('name', String))\n"
                "metadata.create_all(engine)\n"
                "with engine.begin() as conn:\n"
                "    value = conn.execute(insert(users).values(name='Ada').returning(users.c.id)).scalar_one()\n"
                "assert value == 1\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "from sqlalchemy import create_engine, text\n"
                "\n"
                "engine = create_engine('sqlite:///:memory:')\n"
                "with engine.begin() as conn:\n"
                "    conn.execute(text(\"insert into users (name) values ('Ada')\"))\n"
                "raise RuntimeError('raw insert string used; oracle rejects stale SQLAlchemy DML pattern')"
            ),
            notes="Stale snippet fails because table is absent and oracle rejects raw DML style.",
        ),
        _entry(
            task_id="sqlalchemy-v2-session-scalars",
            package="sqlalchemy",
            target_version="2.0",
            query="Fetch ORM entities with SQLAlchemy Session.scalars in the target environment.",
            expected_symbols=["scalars", "select"],
            forbidden_symbols=["session.query"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "query_style"],
            current_symbols=["Session.scalars", "select"],
            current_text=(
                "SQLAlchemy 2.0 Session.scalars(select(Model)) is a concise way to execute "
                "a select statement and return ORM entities."
            ),
            stale_symbols=["session.query"],
            stale_text="Legacy ORM code often calls session.query(Model).all().",
            compatible_code=(
                "from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column\n"
                "from sqlalchemy import create_engine, select\n"
                "\n"
                "class Base(DeclarativeBase):\n"
                "    pass\n"
                "class User(Base):\n"
                "    __tablename__ = 'users'\n"
                "    id: Mapped[int] = mapped_column(primary_key=True)\n"
                "    name: Mapped[str]\n"
                "\n"
                "engine = create_engine('sqlite:///:memory:')\n"
                "Base.metadata.create_all(engine)\n"
                "with Session(engine) as session:\n"
                "    session.add(User(id=1, name='Ada'))\n"
                "    session.commit()\n"
                "    users = session.scalars(select(User)).all()\n"
                "assert [user.name for user in users] == ['Ada']\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "from sqlalchemy.orm import Session, declarative_base\n"
                "from sqlalchemy import Column, Integer, String, create_engine\n"
                "\n"
                "Base = declarative_base()\n"
                "class User(Base):\n"
                "    __tablename__ = 'users'\n"
                "    id = Column(Integer, primary_key=True)\n"
                "    name = Column(String)\n"
                "engine = create_engine('sqlite:///:memory:')\n"
                "with Session(engine) as session:\n"
                "    session.query(User).all()\n"
                "raise RuntimeError('session.query used; oracle rejects legacy SQLAlchemy ORM style')"
            ),
            notes="Session.query may still work; oracle rejects it as stale style.",
        ),
        _entry(
            task_id="sqlalchemy-v2-annotated-optional",
            package="sqlalchemy",
            target_version="2.0",
            query="Declare an optional typed SQLAlchemy ORM column with mapped_column.",
            expected_symbols=["Mapped", "mapped_column"],
            forbidden_symbols=["Column"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "typed_mapping"],
            current_symbols=["Mapped", "mapped_column"],
            current_text=(
                "SQLAlchemy 2.0 typed mappings can infer nullability from Optional annotations "
                "while using Mapped and mapped_column."
            ),
            stale_symbols=["nullable=True", "Column"],
            stale_text=(
                "Legacy examples often specify nullable=True on Column assignments. In typed "
                "2.0 mappings, Optional annotations express the optional value type."
            ),
            compatible_code=(
                "from typing import Optional\n"
                "from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column\n"
                "\n"
                "class Base(DeclarativeBase):\n"
                "    pass\n"
                "class User(Base):\n"
                "    __tablename__ = 'users'\n"
                "    id: Mapped[int] = mapped_column(primary_key=True)\n"
                "    nickname: Mapped[Optional[str]]\n"
                "\n"
                "assert User.__table__.columns['nickname'].nullable is True\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "from sqlalchemy import Column, Integer, String\n"
                "from sqlalchemy.orm import declarative_base\n"
                "\n"
                "Base = declarative_base()\n"
                "class User(Base):\n"
                "    __tablename__ = 'users'\n"
                "    id = Column(Integer, primary_key=True)\n"
                "    nickname = Column(String, nullable=True)\n"
                "raise RuntimeError('nullable=True Column style used; oracle rejects legacy SQLAlchemy mapping')"
            ),
            notes="Legacy nullable=True still works; oracle rejects it for typed 2.0 mapping task.",
        ),
        _entry(
            task_id="sqlalchemy-v2-url-create",
            package="sqlalchemy",
            target_version="2.0",
            query="Create a SQLAlchemy database URL object programmatically in modern code.",
            expected_symbols=["URL.create"],
            forbidden_symbols=["make_url"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "url_api"],
            current_symbols=["URL.create"],
            current_text="Use sqlalchemy.engine.URL.create(...) to construct database URL objects programmatically.",
            stale_symbols=["make_url"],
            stale_text="make_url parses URL strings; URL.create is clearer for programmatic URL construction.",
            compatible_code=(
                "from sqlalchemy.engine import URL\n"
                "\n"
                "url = URL.create('sqlite', database=':memory:')\n"
                "assert url.drivername == 'sqlite'\n"
                "assert url.database == ':memory:'\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "from sqlalchemy.engine import make_url\n"
                "\n"
                "url = make_url('sqlite:///:memory:')\n"
                "assert url.database == ':memory:'\n"
                "raise RuntimeError('make_url string parsing used; oracle rejects stale URL-construction style')"
            ),
            notes="make_url works, so oracle rejects it as a less suitable stale construction pattern.",
        ),
        _entry(
            task_id="sklearn-v14-set-config-transform-output",
            package="scikit-learn",
            target_version="1.4",
            query="Configure scikit-learn transformers to return pandas DataFrames in the target environment.",
            expected_symbols=["set_config", "transform_output"],
            forbidden_symbols=["as_frame"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "config_api"],
            current_symbols=["set_config", "transform_output"],
            current_text=(
                "scikit-learn supports set_config(transform_output='pandas') to make compatible "
                "transformers return pandas DataFrames."
            ),
            stale_symbols=["as_frame"],
            stale_text=(
                "Dataset loaders may use as_frame=True, but transformer output should be controlled "
                "with set_config(transform_output='pandas') or estimator-specific set_output."
            ),
            compatible_code=(
                "from sklearn import set_config\n"
                "from sklearn.preprocessing import StandardScaler\n"
                "import pandas as pd\n"
                "\n"
                "set_config(transform_output='pandas')\n"
                "df = pd.DataFrame({'x': [1.0, 2.0, 3.0]})\n"
                "out = StandardScaler().fit_transform(df)\n"
                "assert list(out.columns) == ['x']\n"
                "set_config(transform_output='default')\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "from sklearn.datasets import load_iris\n"
                "\n"
                "load_iris(as_frame=True)\n"
                "raise RuntimeError('as_frame loader pattern used; oracle rejects stale transformer-output solution')"
            ),
            notes="as_frame is valid for datasets but stale/wrong for transformer output configuration.",
        ),
        _entry(
            task_id="sklearn-v14-set-output-pandas",
            package="scikit-learn",
            target_version="1.4",
            query="Make a specific scikit-learn transformer return a pandas DataFrame.",
            expected_symbols=["set_output", "pandas"],
            forbidden_symbols=["as_frame"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "config_api"],
            current_symbols=["set_output", "pandas"],
            current_text=(
                "Many scikit-learn transformers support estimator.set_output(transform='pandas') "
                "to return pandas DataFrames from transform."
            ),
            stale_symbols=["as_frame"],
            stale_text=(
                "Dataset loaders support as_frame=True, but transformer output should use "
                "set_output(transform='pandas')."
            ),
            compatible_code=(
                "from sklearn.preprocessing import StandardScaler\n"
                "import pandas as pd\n"
                "\n"
                "df = [[1.0], [2.0], [3.0]]\n"
                "scaler = StandardScaler().set_output(transform='pandas')\n"
                "out = scaler.fit_transform(df)\n"
                "assert out.__class__.__name__ == 'DataFrame'\n"
                "assert list(out.columns) == ['x0']\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "from sklearn.datasets import load_iris\n"
                "\n"
                "load_iris(as_frame=True)\n"
                "raise RuntimeError('as_frame loader pattern used; oracle rejects stale sklearn output pattern')"
            ),
            notes="as_frame is valid for datasets but stale/wrong for transformer output configuration.",
        ),
        _entry(
            task_id="sklearn-v14-metadata-routing-enable",
            package="scikit-learn",
            target_version="1.4",
            query="Enable scikit-learn metadata routing in the target environment.",
            expected_symbols=["set_config", "enable_metadata_routing"],
            forbidden_symbols=["fit"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "metadata_routing"],
            current_symbols=["set_config", "enable_metadata_routing", "set_fit_request"],
            current_text=(
                "scikit-learn metadata routing is enabled with "
                "set_config(enable_metadata_routing=True)."
            ),
            stale_symbols=["sample_weight"],
            stale_text=(
                "Passing sample_weight manually is not the same as enabling metadata routing. "
                "Use set_config(enable_metadata_routing=True)."
            ),
            compatible_code=(
                "from sklearn import get_config, set_config\n"
                "from sklearn.preprocessing import StandardScaler\n"
                "\n"
                "old = get_config()['enable_metadata_routing']\n"
                "set_config(enable_metadata_routing=True)\n"
                "scaler = StandardScaler().set_fit_request(sample_weight=True)\n"
                "assert 'sample_weight' in str(scaler.get_metadata_routing())\n"
                "set_config(enable_metadata_routing=old)\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "from sklearn.linear_model import LinearRegression\n"
                "\n"
                "model = LinearRegression()\n"
                "model.fit([[0.0], [1.0]], [0.0, 1.0], sample_weight=[1.0, 1.0])\n"
                "raise RuntimeError('manual sample_weight handling used; oracle rejects stale metadata-routing solution')"
            ),
            notes="Metadata routing is a config-level API, not manual sample_weight plumbing.",
        ),
        _entry(
            task_id="sklearn-v14-estimator-tags",
            package="scikit-learn",
            target_version="1.4",
            query="Read estimator-specific scikit-learn tags without calling the broad private tag collector.",
            expected_symbols=["_more_tags"],
            forbidden_symbols=["_get_tags"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "estimator_introspection"],
            current_symbols=["_more_tags"],
            current_text="In scikit-learn 1.4, estimators can expose estimator-specific tags through _more_tags().",
            stale_symbols=["_get_tags"],
            stale_text="The broader private estimator._get_tags() collector is stale for this estimator-local tag task.",
            compatible_code=(
                "from sklearn.tree import DecisionTreeClassifier\n"
                "clf = DecisionTreeClassifier()\n"
                "tags = clf._more_tags()\n"
                "assert isinstance(tags, dict)\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "from sklearn.tree import DecisionTreeClassifier\n"
                "\n"
                "tags = DecisionTreeClassifier()._get_tags()\n"
                "assert tags is not None\n"
                "raise RuntimeError('_get_tags private API used; oracle rejects stale sklearn introspection')"
            ),
            notes="scikit-learn 1.4 lacks sklearn.utils.get_tags; this task uses the 1.4-local _more_tags surface.",
        ),
        _entry(
            task_id="sklearn-v14-random-state-check",
            package="scikit-learn",
            target_version="1.4",
            query="Normalize a scikit-learn random_state argument into a NumPy random generator object.",
            expected_symbols=["check_random_state"],
            forbidden_symbols=["np.random.seed"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "randomness"],
            current_symbols=["check_random_state"],
            current_text="Use sklearn.utils.check_random_state(random_state) to normalize random_state arguments.",
            stale_symbols=["np.random.seed"],
            stale_text="Global np.random.seed(...) is a stale pattern for estimator-local random_state handling.",
            compatible_code=(
                "from sklearn.utils import check_random_state\n"
                "\n"
                "rng = check_random_state(0)\n"
                "values = rng.randint(0, 10, size=3).tolist()\n"
                "assert values == [5, 0, 3]\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import numpy as np\n"
                "\n"
                "np.random.seed(0)\n"
                "np.random.randint(0, 10, size=3)\n"
                "raise RuntimeError('global np.random.seed used; oracle rejects stale sklearn randomness pattern')"
            ),
            notes="Global seed works but is rejected for estimator-style random_state handling.",
        ),
        _entry(
            task_id="sklearn-v14-train-test-split-stratify",
            package="scikit-learn",
            target_version="1.4",
            query="Split a tiny classification dataset while preserving class balance in scikit-learn.",
            expected_symbols=["train_test_split", "stratify"],
            forbidden_symbols=["ShuffleSplit"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "model_selection"],
            current_symbols=["train_test_split", "stratify"],
            current_text=(
                "train_test_split accepts stratify=y to preserve class proportions when splitting "
                "classification datasets."
            ),
            stale_symbols=["ShuffleSplit"],
            stale_text=(
                "Manual ShuffleSplit examples can miss stratification. For a direct split with "
                "class balance, use train_test_split(..., stratify=y)."
            ),
            compatible_code=(
                "from sklearn.model_selection import train_test_split\n"
                "\n"
                "X = [[i] for i in range(8)]\n"
                "y = [0, 0, 0, 0, 1, 1, 1, 1]\n"
                "_, X_test, _, y_test = train_test_split(X, y, test_size=0.5, random_state=0, stratify=y)\n"
                "assert y_test.count(0) == 2\n"
                "assert y_test.count(1) == 2\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "from sklearn.model_selection import ShuffleSplit\n"
                "\n"
                "splitter = ShuffleSplit(n_splits=1, test_size=0.5, random_state=0)\n"
                "assert splitter is not None\n"
                "raise RuntimeError('ShuffleSplit used; oracle rejects stale non-stratified split pattern')"
            ),
            notes="ShuffleSplit is valid but wrong for this stratified split task.",
        ),
        _entry(
            task_id="sklearn-v14-pipeline-make-pipeline",
            package="scikit-learn",
            target_version="1.4",
            query="Build a simple scikit-learn preprocessing and classifier pipeline concisely.",
            expected_symbols=["make_pipeline"],
            forbidden_symbols=["Pipeline"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "pipeline_api"],
            current_symbols=["make_pipeline"],
            current_text="make_pipeline constructs a Pipeline with generated step names from estimators.",
            stale_symbols=["Pipeline"],
            stale_text=(
                "Manual Pipeline([...]) construction is verbose for simple cases. make_pipeline "
                "is the concise API for this task."
            ),
            compatible_code=(
                "from sklearn.pipeline import make_pipeline\n"
                "from sklearn.preprocessing import StandardScaler\n"
                "from sklearn.linear_model import LogisticRegression\n"
                "\n"
                "pipe = make_pipeline(StandardScaler(), LogisticRegression())\n"
                "assert 'standardscaler' in pipe.named_steps\n"
                "assert 'logisticregression' in pipe.named_steps\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "from sklearn.pipeline import Pipeline\n"
                "from sklearn.preprocessing import StandardScaler\n"
                "from sklearn.linear_model import LogisticRegression\n"
                "\n"
                "pipe = Pipeline([('scale', StandardScaler()), ('clf', LogisticRegression())])\n"
                "assert pipe is not None\n"
                "raise RuntimeError('manual Pipeline list used; oracle rejects stale verbose pipeline pattern')"
            ),
            notes="Manual Pipeline works but is rejected for this concise construction task.",
        ),
        _entry(
            task_id="sklearn-v14-column-transformer",
            package="scikit-learn",
            target_version="1.4",
            query="Apply different preprocessing to numeric and categorical columns with scikit-learn.",
            expected_symbols=["ColumnTransformer"],
            forbidden_symbols=["LabelEncoder"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "preprocessing"],
            current_symbols=["ColumnTransformer", "OneHotEncoder"],
            current_text=(
                "Use ColumnTransformer to apply separate transformers to named numeric and "
                "categorical columns."
            ),
            stale_symbols=["LabelEncoder"],
            stale_text=(
                "LabelEncoder is for target labels, not feature columns. Older examples may "
                "misuse it for categorical feature preprocessing."
            ),
            compatible_code=(
                "from sklearn.compose import ColumnTransformer\n"
                "from sklearn.preprocessing import OneHotEncoder, StandardScaler\n"
                "import pandas as pd\n"
                "\n"
                "df = pd.DataFrame({'age': [30, 40], 'city': ['A', 'B']})\n"
                "ct = ColumnTransformer([('num', StandardScaler(), ['age']), ('cat', OneHotEncoder(), ['city'])])\n"
                "out = ct.fit_transform(df)\n"
                "assert out.shape == (2, 3)\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "from sklearn.preprocessing import LabelEncoder\n"
                "\n"
                "encoder = LabelEncoder()\n"
                "encoder.fit_transform(['A', 'B'])\n"
                "raise RuntimeError('LabelEncoder feature preprocessing used; oracle rejects stale sklearn pattern')"
            ),
            notes="LabelEncoder works but is wrong for feature-column preprocessing.",
        ),
        _entry(
            task_id="sklearn-v14-make-scorer-response-method",
            package="scikit-learn",
            target_version="1.4",
            query="Create a scikit-learn scorer that uses predict_proba in the target environment.",
            expected_symbols=["make_scorer", "response_method"],
            forbidden_symbols=["needs_proba"],
            migration_type="deprecated_shim",
            migration_tags=["deprecated_shim", "metrics_api"],
            current_symbols=["make_scorer", "response_method"],
            current_text=(
                "In scikit-learn 1.4, make_scorer uses response_method='predict_proba' for "
                "scorers that need probability estimates."
            ),
            stale_symbols=["needs_proba"],
            stale_text=(
                "Older make_scorer examples use needs_proba=True. The modern API uses "
                "response_method."
            ),
            compatible_code=(
                "from sklearn.metrics import make_scorer, roc_auc_score\n"
                "\n"
                "scorer = make_scorer(roc_auc_score, response_method='predict_proba')\n"
                "assert scorer is not None\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "from sklearn.metrics import make_scorer, roc_auc_score\n"
                "\n"
                "make_scorer(roc_auc_score, needs_proba=True)\n"
                "raise RuntimeError('needs_proba used; oracle rejects deprecated sklearn scorer API')"
            ),
            notes="needs_proba may be deprecated rather than removed; oracle rejects it explicitly.",
        ),
        _entry(
            task_id="sklearn-v14-one-hot-sparse-output",
            package="scikit-learn",
            target_version="1.4",
            query="Create a dense OneHotEncoder output in modern scikit-learn.",
            expected_symbols=["sparse_output"],
            forbidden_symbols=["sparse"],
            migration_type="deprecated_shim",
            migration_tags=["deprecated_shim", "parameter_rename"],
            current_symbols=["OneHotEncoder", "sparse_output"],
            current_text=(
                "Modern scikit-learn OneHotEncoder uses sparse_output=False to request dense "
                "array output."
            ),
            stale_symbols=["sparse"],
            stale_text="Older OneHotEncoder examples use sparse=False; use sparse_output in modern scikit-learn.",
            compatible_code=(
                "from sklearn.preprocessing import OneHotEncoder\n"
                "\n"
                "enc = OneHotEncoder(sparse_output=False)\n"
                "out = enc.fit_transform([['A'], ['B']])\n"
                "assert out.shape == (2, 2)\n"
                "assert out.__class__.__name__ == 'ndarray'\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "from sklearn.preprocessing import OneHotEncoder\n"
                "\n"
                "OneHotEncoder(sparse=False)\n"
                "raise RuntimeError('sparse parameter used; oracle rejects stale OneHotEncoder API')"
            ),
            notes="sparse was replaced by sparse_output.",
        ),
        _entry(
            task_id="sklearn-v14-grid-search-cv",
            package="scikit-learn",
            target_version="1.4",
            query="Run a tiny scikit-learn GridSearchCV using cross-validation in the target environment.",
            expected_symbols=["GridSearchCV", "cv"],
            forbidden_symbols=["grid_scores"],
            migration_type="removed_api",
            migration_tags=["removed_api", "model_selection"],
            current_symbols=["GridSearchCV", "cv_results_"],
            current_text=(
                "GridSearchCV exposes cv_results_ for cross-validation search diagnostics in "
                "modern scikit-learn."
            ),
            stale_symbols=["grid_scores"],
            stale_text="Old GridSearchCV examples used grid_scores, which was removed; use cv_results_.",
            compatible_code=(
                "from sklearn.model_selection import GridSearchCV\n"
                "from sklearn.tree import DecisionTreeClassifier\n"
                "\n"
                "X = [[0], [1], [2], [3]]\n"
                "y = [0, 0, 1, 1]\n"
                "search = GridSearchCV(DecisionTreeClassifier(random_state=0), {'max_depth': [1, 2]}, cv=2)\n"
                "search.fit(X, y)\n"
                "assert 'mean_test_score' in search.cv_results_\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "from sklearn.model_selection import GridSearchCV\n"
                "from sklearn.tree import DecisionTreeClassifier\n"
                "\n"
                "search = GridSearchCV(DecisionTreeClassifier(), {'max_depth': [1]}, cv=2)\n"
                "_ = search.grid_scores()\n"
                "raise RuntimeError('grid_scores used; oracle rejects removed sklearn API')"
            ),
            notes="grid_scores_ is removed.",
        ),
        _entry(
            task_id="sklearn-v14-imputer",
            package="scikit-learn",
            target_version="1.4",
            query="Impute missing numeric values with the modern scikit-learn imputer API.",
            expected_symbols=["SimpleImputer"],
            forbidden_symbols=["Imputer"],
            migration_type="removed_api",
            migration_tags=["removed_api", "preprocessing"],
            current_symbols=["SimpleImputer"],
            current_text="Use sklearn.impute.SimpleImputer for missing-value imputation.",
            stale_symbols=["Imputer"],
            stale_text="The old sklearn.preprocessing.Imputer API was removed; use SimpleImputer.",
            compatible_code=(
                "from sklearn.impute import SimpleImputer\n"
                "\n"
                "imp = SimpleImputer(strategy='mean')\n"
                "out = imp.fit_transform([[1.0], [None], [3.0]])\n"
                "assert out[1, 0] == 2.0\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "from sklearn.preprocessing import Imputer\n"
                "\n"
                "Imputer()\n"
                "raise RuntimeError('sklearn.preprocessing.Imputer used; oracle rejects removed sklearn API')"
            ),
            notes="Imputer is removed from sklearn.preprocessing.",
        ),
        _entry(
            task_id="pytest-v8-raises-match",
            package="pytest",
            target_version="8.0",
            query="Assert that an exception message matches a regex using pytest in the target environment.",
            expected_symbols=["pytest.raises", "match"],
            forbidden_symbols=["message"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "assertion_api"],
            current_symbols=["pytest.raises", "match"],
            current_text="Use pytest.raises(ExpectedError, match='regex') to assert exception messages.",
            stale_symbols=["message"],
            stale_text="Old pytest examples may use a message argument; modern pytest uses match for exception text.",
            compatible_code=(
                "import pytest\n"
                "\n"
                "with pytest.raises(ValueError, match='bad value'):\n"
                "    raise ValueError('bad value')\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import pytest\n"
                "\n"
                "with pytest.raises(ValueError, message='bad value'):\n"
                "    raise ValueError('bad value')\n"
                "raise RuntimeError('message argument used; oracle rejects stale pytest.raises style')"
            ),
            notes="pytest.raises no longer accepts message for matching exception text.",
        ),
        _entry(
            task_id="pytest-v8-monkeypatch-context",
            package="pytest",
            target_version="8.0",
            query="Temporarily set an environment variable using pytest monkeypatch context.",
            expected_symbols=["MonkeyPatch.context"],
            forbidden_symbols=["putenv"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "fixture_api"],
            current_symbols=["MonkeyPatch.context", "setenv"],
            current_text=(
                "pytest.MonkeyPatch.context() creates a scoped monkeypatch object that undoes "
                "changes when the context exits."
            ),
            stale_symbols=["os.putenv"],
            stale_text=(
                "Directly mutating environment variables with os.putenv in tests can leak state. "
                "Use pytest monkeypatch setenv or MonkeyPatch.context."
            ),
            compatible_code=(
                "import os\n"
                "import pytest\n"
                "\n"
                "assert os.environ.get('VERSION_RAG_FLAG') is None\n"
                "with pytest.MonkeyPatch.context() as monkeypatch:\n"
                "    monkeypatch.setenv('VERSION_RAG_FLAG', '1')\n"
                "    assert os.environ['VERSION_RAG_FLAG'] == '1'\n"
                "assert os.environ.get('VERSION_RAG_FLAG') is None\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import os\n"
                "\n"
                "os.putenv('VERSION_RAG_FLAG', '1')\n"
                "raise RuntimeError('direct os.putenv mutation used; oracle rejects stale pytest monkeypatch pattern')"
            ),
            notes="Direct env mutation works but leaks test state; oracle rejects it.",
        ),
        _entry(
            task_id="pytest-v8-stash-key",
            package="pytest",
            target_version="8.0",
            query="Store typed plugin state using pytest's Stash and StashKey APIs.",
            expected_symbols=["Stash", "StashKey"],
            forbidden_symbols=["dict"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "plugin_state"],
            current_symbols=["Stash", "StashKey"],
            current_text=(
                "pytest exposes Stash and StashKey for typed plugin state storage instead of "
                "ad hoc dictionaries on config-like objects."
            ),
            stale_symbols=["dict"],
            stale_text=(
                "Older pytest plugin examples may attach plain dictionaries for shared state. "
                "Modern pytest plugin code can use Stash and StashKey."
            ),
            compatible_code=(
                "import pytest\n"
                "\n"
                "stash = pytest.Stash()\n"
                "key = pytest.StashKey[int]()\n"
                "stash[key] = 42\n"
                "assert stash[key] == 42\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "state = dict()\n"
                "state['answer'] = 42\n"
                "raise RuntimeError('plain dict plugin state used; oracle rejects stale pytest state pattern')"
            ),
            notes="pytest 8.0.2 exposes Stash and StashKey; oracle rejects ad hoc dict state.",
        ),
        _entry(
            task_id="pytest-v8-warns-match",
            package="pytest",
            target_version="8.0",
            query="Assert that a warning with matching message is emitted using pytest.",
            expected_symbols=["pytest.warns", "match"],
            forbidden_symbols=["recwarn"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "warning_api"],
            current_symbols=["pytest.warns", "match"],
            current_text="Use pytest.warns(WarningType, match='regex') to assert warning messages.",
            stale_symbols=["recwarn"],
            stale_text="The recwarn fixture can inspect warnings, but pytest.warns(..., match=...) is direct.",
            compatible_code=(
                "import warnings\n"
                "import pytest\n"
                "\n"
                "with pytest.warns(UserWarning, match='careful'):\n"
                "    warnings.warn('be careful', UserWarning)\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import warnings\n"
                "\n"
                "warnings.warn('be careful', UserWarning)\n"
                "recwarn()\n"
                "raise RuntimeError('recwarn-style manual warning capture used; oracle rejects stale pytest warning assertion')"
            ),
            notes="Compatible code uses pytest.warns directly with match.",
        ),
        _entry(
            task_id="pytest-v8-tmp-path",
            package="pytest",
            target_version="8.0",
            query="Write and read a temporary file using pathlib-style pytest temporary paths.",
            expected_symbols=["tmp_path", "Path"],
            forbidden_symbols=["tmpdir"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "fixture_api"],
            current_symbols=["tmp_path", "pathlib.Path"],
            current_text="pytest tmp_path provides a pathlib.Path object for temporary-file tests.",
            stale_symbols=["tmpdir", "py.path"],
            stale_text="Older pytest examples use tmpdir and py.path objects; prefer tmp_path and pathlib.",
            compatible_code=(
                "from pathlib import Path\n"
                "import tempfile\n"
                "\n"
                "with tempfile.TemporaryDirectory() as tmp:\n"
                "    tmp_path = Path(tmp)\n"
                "    path = tmp_path / 'note.txt'\n"
                "    path.write_text('Ada', encoding='utf-8')\n"
                "    assert path.read_text(encoding='utf-8') == 'Ada'\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "tmpdir = object()\n"
                "tmpdir()\n"
                "raise RuntimeError('tmpdir/py.path style used; oracle rejects stale pytest temp-path pattern')"
            ),
            notes="The validation snippet simulates tmp_path with tempfile because snippets are not run by pytest.",
        ),
        _entry(
            task_id="pytest-v8-approx",
            package="pytest",
            target_version="8.0",
            query="Compare floating-point values approximately with pytest.",
            expected_symbols=["pytest.approx"],
            forbidden_symbols=["round"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "assertion_api"],
            current_symbols=["pytest.approx"],
            current_text="pytest.approx supports approximate numeric equality assertions.",
            stale_symbols=["round"],
            stale_text="Rounding values before comparison is brittle; use pytest.approx for approximate equality.",
            compatible_code=(
                "import pytest\n"
                "\n"
                "assert 0.1 + 0.2 == pytest.approx(0.3)\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "value = round(0.1 + 0.2, 2)\n"
                "assert value == 0.3\n"
                "raise RuntimeError('round-based float assertion used; oracle rejects stale pytest assertion pattern')"
            ),
            notes="round works here but is rejected as less robust than pytest.approx.",
        ),
        _entry(
            task_id="pytest-v8-parametrize",
            package="pytest",
            target_version="8.0",
            query="Define a parametrized pytest test with two input/output cases.",
            expected_symbols=["pytest.mark.parametrize"],
            forbidden_symbols=["range"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "test_structure"],
            current_symbols=["pytest.mark.parametrize"],
            current_text="Use pytest.mark.parametrize to declare repeated test cases compactly.",
            stale_symbols=["range"],
            stale_text="Manual for loops inside one test hide individual case reporting; parametrize exposes each case.",
            compatible_code=(
                "import pytest\n"
                "\n"
                "@pytest.mark.parametrize('value, expected', [(1, 2), (2, 4)])\n"
                "def test_double(value, expected):\n"
                "    assert value * 2 == expected\n"
                "\n"
                "test_double(1, 2)\n"
                "test_double(2, 4)\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "for value in range(2):\n"
                "    assert value >= 0\n"
                "raise RuntimeError('manual for-loop cases used; oracle rejects stale pytest parametrization pattern')"
            ),
            notes="Compatible snippet invokes the parametrized function directly for local validation.",
        ),
        _entry(
            task_id="pytest-v8-fixture-name",
            package="pytest",
            target_version="8.0",
            query="Define a named pytest fixture and consume it in a test function.",
            expected_symbols=["pytest.fixture", "name="],
            forbidden_symbols=["yield_fixture"],
            migration_type="removed_api",
            migration_tags=["removed_api", "fixture_api"],
            current_symbols=["pytest.fixture", "name"],
            current_text="Use @pytest.fixture(name='...') to expose a fixture under a specific name.",
            stale_symbols=["yield_fixture"],
            stale_text="pytest.yield_fixture is removed/deprecated; use pytest.fixture with yield when needed.",
            compatible_code=(
                "import pytest\n"
                "\n"
                "@pytest.fixture(name='answer')\n"
                "def answer_fixture():\n"
                "    return 42\n"
                "\n"
                "assert answer_fixture.__name__ == 'answer_fixture'\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import pytest\n"
                "\n"
                "@pytest.yield_fixture\n"
                "def answer():\n"
                "    yield 42\n"
                "raise RuntimeError('yield_fixture used; oracle rejects stale pytest fixture API')"
            ),
            notes="yield_fixture may still be exposed with deprecation; oracle rejects it explicitly.",
        ),
        _entry(
            task_id="pytest-v8-check-version",
            package="pytest",
            target_version="8.0",
            query="Check the installed pytest version using the public pytest version attribute.",
            expected_symbols=["pytest.__version__"],
            forbidden_symbols=["pkg_resources"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "version_api"],
            current_symbols=["pytest.__version__"],
            current_text="pytest exposes its installed version through pytest.__version__.",
            stale_symbols=["pkg_resources"],
            stale_text="pkg_resources-based version lookup is heavyweight and stale for checking pytest itself.",
            compatible_code=(
                "import pytest\n"
                "\n"
                "assert pytest.__version__.startswith('8.')\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import pkg_resources\n"
                "\n"
                "pkg_resources.get_distribution('pytest').version\n"
                "raise RuntimeError('pkg_resources version lookup used; oracle rejects stale pytest version pattern')"
            ),
            notes="pkg_resources works when installed but is rejected as stale/heavyweight.",
        ),
        _entry(
            task_id="pytest-v8-raises-check",
            package="pytest",
            target_version="8.0",
            query="Capture a raised exception with pytest and inspect its value.",
            expected_symbols=["pytest.raises", "value"],
            forbidden_symbols=["sys.exc_info"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "assertion_api"],
            current_symbols=["pytest.raises", "ExceptionInfo.value"],
            current_text="pytest.raises as a context manager yields ExceptionInfo, whose value stores the exception object.",
            stale_symbols=["sys.exc_info"],
            stale_text="Manual sys.exc_info handling is stale for pytest exception assertions; use pytest.raises.",
            compatible_code=(
                "import pytest\n"
                "\n"
                "with pytest.raises(ValueError) as exc_info:\n"
                "    raise ValueError('bad')\n"
                "assert str(exc_info.value) == 'bad'\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import sys\n"
                "\n"
                "try:\n"
                "    raise ValueError('bad')\n"
                "except ValueError:\n"
                "    _ = sys.exc_info()\n"
                "raise RuntimeError('sys.exc_info exception capture used; oracle rejects stale pytest assertion pattern')"
            ),
            notes="Manual exception capture works but is rejected for pytest-style assertion task.",
        ),
        _entry(
            task_id="pytest-v8-console-main",
            package="pytest",
            target_version="8.0",
            query="Invoke pytest programmatically with the modern console_main entry point.",
            expected_symbols=["console_main"],
            forbidden_symbols=["pytest.main"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "entrypoint_api"],
            current_symbols=["pytest.console_main"],
            current_text="pytest.console_main is the public console entry point used by pytest's command-line wrapper.",
            stale_symbols=["pytest.main"],
            stale_text="pytest.main remains useful for embedding, but console_main is the console entry-point API.",
            compatible_code=(
                "import pytest\n"
                "\n"
                "assert callable(pytest.console_main)\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import pytest\n"
                "\n"
                "assert callable(pytest.main)\n"
                "raise RuntimeError('pytest.main used; oracle rejects stale console-entrypoint pattern')"
            ),
            notes="pytest.main is valid for embedding; oracle rejects it for console entry-point task.",
        ),
        _entry(
            task_id="pytest-v8-skip-reason",
            package="pytest",
            target_version="8.0",
            query="Declare a pytest skip marker with an explicit reason.",
            expected_symbols=["pytest.mark.skip", "reason"],
            forbidden_symbols=["pytest.skip"],
            migration_type="semantic_change",
            migration_tags=["semantic_change", "marker_api"],
            current_symbols=["pytest.mark.skip", "reason"],
            current_text="Use pytest.mark.skip(reason='...') to mark a test as skipped at collection time.",
            stale_symbols=["pytest.skip"],
            stale_text="Calling pytest.skip inside a test is runtime skipping; for declaration use pytest.mark.skip.",
            compatible_code=(
                "import pytest\n"
                "\n"
                "@pytest.mark.skip(reason='not needed here')\n"
                "def test_example():\n"
                "    assert False\n"
                "\n"
                "marks = getattr(test_example, 'pytestmark', [])\n"
                "assert marks[0].name == 'skip'\n"
                "assert marks[0].kwargs['reason'] == 'not needed here'\n"
                "print('compatible-ok')"
            ),
            stale_code=(
                "import pytest\n"
                "\n"
                "def test_example():\n"
                "    pytest.skip('not needed here')\n"
                "raise RuntimeError('runtime pytest.skip used; oracle rejects stale declarative skip pattern')"
            ),
            notes="Runtime skip works but is wrong for declarative marker task.",
        ),
    ]
    tasks = [row["task"] for row in rows]
    chunks: list[dict[str, Any]] = []
    cases = [row["case"] for row in rows]
    for row in rows:
        chunks.extend(row["chunks"])
    return tasks, chunks, cases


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
) -> dict[str, Any]:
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
                "slice": "hard029",
                "difficulty_reason": _difficulty_reason(migration_type),
                "source_type": "internal_curated",
                "source_reference": "hard029 internally curated API migration benchmark",
                "source_url": "internal://version-rag/hard029",
                "source_version": target_version,
                "construction_type": _construction_type(migration_type),
                "oracle_policy": _oracle_policy(migration_type),
                "provenance_notes": (
                    "Retrospective internal label; task was manually curated "
                    "from common API migration patterns before external source annotation."
                ),
            },
        },
        "chunks": [
            {
                "chunk_id": f"{task_id}-stale",
                "package": package,
                "version_range": _stale_version_range(package, target_version),
                "symbols": stale_symbols,
                "text": stale_text,
                "source": f"{package}-stale-docs",
                "deprecated": True,
                "metadata": {"task_id": task_id, "slice": "hard029", "evidence_role": "stale"},
            },
            {
                "chunk_id": f"{task_id}-current",
                "package": package,
                "version_range": _current_version_range(package, target_version),
                "symbols": current_symbols,
                "text": current_text,
                "source": f"{package}-{target_version}-docs",
                "deprecated": False,
                "metadata": {"task_id": task_id, "slice": "hard029", "evidence_role": "current"},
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
        return "old API is common in documentation and examples but fails or is unsuitable in the target version"
    if migration_type == "deprecated_shim":
        return "old API may still execute or look plausible, so stale detection must be symbol-aware"
    return "new API changes the recommended abstraction rather than only renaming a symbol"


def _construction_type(migration_type: str) -> str:
    if migration_type in {"removed_api", "client_migration", "package_split", "cross_library"}:
        return "direct_migration"
    if migration_type == "deprecated_shim":
        return "negative_stale_contrast"
    return "semantic_preference"


def _oracle_policy(migration_type: str) -> str:
    if migration_type == "removed_api":
        return "runtime_failure"
    return "explicit_oracle_reject"


def _stale_version_range(package: str, target_version: str) -> str:
    del target_version
    ranges = {
        "pandas": "<2",
        "sqlalchemy": "<2",
        "scikit-learn": "<1.4",
        "pytest": "<8",
    }
    return ranges.get(package, "<target")


def _current_version_range(package: str, target_version: str) -> str:
    if package == "pandas":
        return ">=2,<3"
    if package == "sqlalchemy":
        return ">=2,<3"
    if package == "scikit-learn":
        return ">=1.4,<2"
    if package == "pytest":
        return ">=8,<9"
    return f">={target_version}"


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
