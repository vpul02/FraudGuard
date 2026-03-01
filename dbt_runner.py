# -*- coding: utf-8 -*-
"""
dbt_runner.py - Lightweight dbt-equivalent runner for Python 3.14 environments
where dbt-core's mashumaro dependency is incompatible.

Reads SQL from dbt_fraud/models/, resolves {{ ref() }} and {{ source() }}
Jinja tags, and executes them against data/fraud.duckdb in dependency order.

Also runs all schema tests defined in *.yml files.

Usage:
    python dbt_runner.py           # run all models + tests
    python dbt_runner.py --models  # run models only
    python dbt_runner.py --tests   # run tests only
    python dbt_runner.py --seed    # load seeds only
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from pathlib import Path

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parent
DBT_DIR = PROJECT_ROOT / "dbt_fraud"
DB_PATH = PROJECT_ROOT / "data" / "fraud.duckdb"

# ── Output setup ────────────────────────────────────────────────────────────────
import io
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

GREEN = ""
RED   = ""
RESET = ""
try:
    import colorama; colorama.init()
    GREEN = "\033[32m"; RED = "\033[31m"; RESET = "\033[0m"
except ImportError:
    pass

PASS = f"{GREEN}PASS{RESET}"
FAIL = f"{RED}FAIL{RESET}"


# ── Schema/table naming (mirrors dbt's generate_schema_name logic) ─────────────

SCHEMA_MAP = {
    "seeds":        "seeds",
    "staging":      "staging",
    "intermediate": "intermediate",
    "marts":        "marts",
}

# Node execution order (DAG)
MODEL_ORDER = [
    # seeds (loaded separately)
    # staging
    ("staging",      "stg_transactions"),
    # intermediate
    ("intermediate", "int_account_velocity"),
    ("intermediate", "int_geo_features"),
    ("intermediate", "int_device_features"),
    ("intermediate", "int_mcc_risk"),
    # mart
    ("marts",        "fct_transaction_features"),
]

MATERIALISATIONS = {
    "staging":      "view",
    "intermediate": "view",
    "marts":        "table",
}


# ── Jinja resolver ─────────────────────────────────────────────────────────────

def _resolve_ref(match: re.Match) -> str:
    """Replace {{ ref('model_name') }} with schema.model_name."""
    model = match.group(1).strip().strip("'\"")
    # Check seeds first
    for csv_path in (DBT_DIR / "seeds").glob("*.csv"):
        if csv_path.stem == model:
            return f"seeds.{model}"
    # Then check model layers
    for layer, schema in SCHEMA_MAP.items():
        sql_path = DBT_DIR / "models" / layer / f"{model}.sql"
        if sql_path.exists():
            return f"{schema}.{model}"
    return model


def _resolve_source(match: re.Match) -> str:
    """Replace {{ source('schema', 'table') }} with schema.table."""
    parts = [p.strip().strip("'\"") for p in match.group(1).split(",")]
    return f"{parts[0]}.{parts[1]}"


def _resolve_config(match: re.Match) -> str:
    """Strip {{ config(...) }} blocks — handled at runner level."""
    return ""


def render_sql(sql: str) -> str:
    """Resolve all dbt Jinja tags to plain SQL."""
    sql = re.sub(r"\{\{\s*config\([^)]*\)\s*\}\}", _resolve_config, sql, flags=re.DOTALL)
    sql = re.sub(r"\{\{\s*ref\(([^)]+)\)\s*\}\}", _resolve_ref, sql)
    sql = re.sub(r"\{\{\s*source\(([^)]+)\)\s*\}\}", _resolve_source, sql)
    return sql.strip()


# ── Seed loader ────────────────────────────────────────────────────────────────

def load_seeds(conn: duckdb.DuckDBPyConnection) -> list[dict]:
    results = []
    seeds_dir = DBT_DIR / "seeds"
    conn.execute("CREATE SCHEMA IF NOT EXISTS seeds")

    for csv_path in seeds_dir.glob("*.csv"):
        table_name = csv_path.stem
        t0 = time.monotonic()
        try:
            conn.execute(f"DROP TABLE IF EXISTS seeds.{table_name}")
            # Read CSV via DuckDB's read_csv
            conn.execute(
                f"CREATE TABLE seeds.{table_name} AS "
                f"SELECT * FROM read_csv_auto('{csv_path.as_posix()}', header=true)"
            )
            rows = conn.execute(f"SELECT COUNT(*) FROM seeds.{table_name}").fetchone()[0]
            elapsed = time.monotonic() - t0
            print(f"  {PASS}  seed  seeds.{table_name}  [{rows} rows, {elapsed:.2f}s]")
            results.append({"node": f"seed.{table_name}", "status": "pass"})
        except Exception as exc:
            elapsed = time.monotonic() - t0
            print(f"  {FAIL}  seed  seeds.{table_name}  [{elapsed:.2f}s]\n    {exc}")
            results.append({"node": f"seed.{table_name}", "status": "fail", "error": str(exc)})

    return results


# ── Model runner ───────────────────────────────────────────────────────────────

def run_models(conn: duckdb.DuckDBPyConnection) -> list[dict]:
    results = []

    for schema_dir, model_name in MODEL_ORDER:
        sql_path = DBT_DIR / "models" / schema_dir / f"{model_name}.sql"
        schema = SCHEMA_MAP[schema_dir]
        mat = MATERIALISATIONS[schema_dir]
        t0 = time.monotonic()

        try:
            raw_sql = sql_path.read_text(encoding="utf-8")
            sql = render_sql(raw_sql)

            conn.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")

            if mat == "view":
                conn.execute(f"DROP VIEW IF EXISTS {schema}.{model_name}")
                conn.execute(f"CREATE VIEW {schema}.{model_name} AS\n{sql}")
                # Materialise count to catch SQL errors early
                rows = conn.execute(f"SELECT COUNT(*) FROM {schema}.{model_name}").fetchone()[0]
            else:
                conn.execute(f"DROP TABLE IF EXISTS {schema}.{model_name}")
                conn.execute(f"CREATE TABLE {schema}.{model_name} AS\n{sql}")
                rows = conn.execute(f"SELECT COUNT(*) FROM {schema}.{model_name}").fetchone()[0]

            elapsed = time.monotonic() - t0
            print(f"  {PASS}  {mat:5s}  {schema}.{model_name}  [{rows:,} rows, {elapsed:.2f}s]")
            results.append({"node": f"model.{model_name}", "status": "pass", "rows": rows})

        except Exception as exc:
            elapsed = time.monotonic() - t0
            print(f"  {FAIL}  {mat:5s}  {schema}.{model_name}  [{elapsed:.2f}s]\n    {exc}")
            results.append({"node": f"model.{model_name}", "status": "fail", "error": str(exc)})

    return results


# ── Test runner ────────────────────────────────────────────────────────────────

def _not_null_test(conn: duckdb.DuckDBPyConnection, schema: str, model: str, col: str) -> int:
    """Returns count of NULL rows — should be 0."""
    return conn.execute(
        f"SELECT COUNT(*) FROM {schema}.{model} WHERE {col} IS NULL"
    ).fetchone()[0]


def _unique_test(conn: duckdb.DuckDBPyConnection, schema: str, model: str, col: str) -> int:
    """Returns count of duplicate values — should be 0."""
    return conn.execute(
        f"SELECT COUNT(*) FROM ("
        f"  SELECT {col} FROM {schema}.{model} GROUP BY {col} HAVING COUNT(*) > 1"
        f") t"
    ).fetchone()[0]


def _accepted_values_test(
    conn: duckdb.DuckDBPyConnection, schema: str, model: str, col: str, values: list
) -> int:
    """Returns count of rows with values NOT in the accepted set."""
    val_list = ", ".join(str(v) for v in values)
    return conn.execute(
        f"SELECT COUNT(*) FROM {schema}.{model} WHERE {col} NOT IN ({val_list})"
    ).fetchone()[0]


def run_tests(conn: duckdb.DuckDBPyConnection) -> list[dict]:
    """Parse *.yml files and run declared tests."""
    import yaml  # installed as a dbt dependency

    results = []
    yml_files = list(DBT_DIR.rglob("*.yml"))

    for yml_path in sorted(yml_files):
        try:
            doc = yaml.safe_load(yml_path.read_text(encoding="utf-8"))
        except Exception:
            continue

        if not doc or "models" not in doc:
            continue

        for model_def in doc["models"]:
            # Skip string entries (e.g. yaml anchors or malformed sections)
            if not isinstance(model_def, dict):
                continue
            model_name = model_def.get("name", "")

            # Find schema for this model
            schema = None
            for layer, schema_name in SCHEMA_MAP.items():
                sql_path = DBT_DIR / "models" / layer / f"{model_name}.sql"
                if sql_path.exists():
                    schema = schema_name
                    break
            if not schema:
                continue

            for col_def in model_def.get("columns", []):
                col_name = col_def.get("name", "")
                for test in col_def.get("tests", []):
                    t0 = time.monotonic()

                    if test == "not_null":
                        failures = _not_null_test(conn, schema, model_name, col_name)
                        label = f"not_null_{model_name}_{col_name}"
                    elif test == "unique":
                        failures = _unique_test(conn, schema, model_name, col_name)
                        label = f"unique_{model_name}_{col_name}"
                    elif isinstance(test, dict) and "accepted_values" in test:
                        vals = test["accepted_values"].get("values", [])
                        failures = _accepted_values_test(conn, schema, model_name, col_name, vals)
                        label = f"accepted_values_{model_name}_{col_name}"
                    else:
                        continue

                    elapsed = time.monotonic() - t0
                    status = "pass" if failures == 0 else "fail"
                    icon = PASS if failures == 0 else FAIL
                    print(f"  {icon}  test  {label}  [{failures} failures, {elapsed:.3f}s]")
                    results.append({"node": f"test.{label}", "status": status, "failures": failures})

    return results


# ── Summary ────────────────────────────────────────────────────────────────────

def _print_summary(all_results: list[dict]) -> None:
    passed = sum(1 for r in all_results if r["status"] == "pass")
    failed = sum(1 for r in all_results if r["status"] == "fail")
    print()
    print("-" * 60)
    print("  dbt build summary")
    print("-" * 60)
    print(f"  Passed: {passed}")
    print(f"  Failed: {failed}")
    print(f"  Total : {len(all_results)}")
    print("-" * 60)


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> int:
    p = argparse.ArgumentParser(description="Lightweight dbt runner for DuckDB (Python 3.14 safe)")
    p.add_argument("--models", action="store_true", help="Run models only")
    p.add_argument("--tests",  action="store_true", help="Run tests only")
    p.add_argument("--seed",   action="store_true", help="Load seeds only")
    p.add_argument("--db",     default=str(DB_PATH), help="DuckDB path")
    args = p.parse_args()

    run_all = not (args.models or args.tests or args.seed)

    conn = duckdb.connect(args.db)
    print(f"\nFraudGuard dbt runner | db={args.db}\n")

    all_results: list[dict] = []

    if run_all or args.seed:
        print("--- Seeds " + "-" * 50)
        all_results += load_seeds(conn)
        print()

    if run_all or args.models:
        print("--- Models " + "-" * 49)
        all_results += run_models(conn)
        print()

    if run_all or args.tests:
        print("--- Tests " + "-" * 50)
        all_results += run_tests(conn)

    _print_summary(all_results)
    conn.close()

    failed = sum(1 for r in all_results if r["status"] == "fail")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
