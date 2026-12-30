import os
import re

import polars as pl
import pytest

from triagecrew.crew.store import SCHEMA
from triagecrew.data.columns import GUIDE_COLUMNS


def _evidence(rows: list[dict]) -> pl.DataFrame:
    """Synthetic GUIDE rows: every column present, missing keys are null (all as strings)."""
    data = {c: [None if r.get(c) is None else str(r[c]) for r in rows] for c in GUIDE_COLUMNS}
    return pl.DataFrame(data, schema={c: pl.String for c in GUIDE_COLUMNS})


@pytest.fixture
def make_evidence():
    return _evidence


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    """evidence(live, history, uploaded): the rows that the worker compares incidents with; none at first."""
    import triagecrew.crew.cli as cli
    import triagecrew.ingest as ingest

    folder = tmp_path / "evidence"
    monkeypatch.setattr(cli, "PROCESSED", folder)
    monkeypatch.setattr(ingest, "UPLOADS", folder / "uploads")
    (folder / "uploads").mkdir(parents=True)

    def write(live=(), history=(), uploaded=()):
        for rows, file in ((live, "evidence_live"), (history, "evidence_history"), (uploaded, "uploads/a")):
            _evidence(list(rows)).write_parquet(folder / f"{file}.parquet")
    write()
    return write


TABLES = (*re.findall(r"CREATE TABLE IF NOT EXISTS (\w+)", SCHEMA),  # every store table, new ones included
          "checkpoints", "checkpoint_writes", "checkpoint_blobs", "checkpoint_migrations")


@pytest.fixture(autouse=True)
def _close_pg_pools(monkeypatch):
    """Each CaseStore and crew graph opens a Postgres pool that a real process keeps for its lifetime; hundreds of
    tests in one process would run CI's database out of connections ('too many clients'), so each test closes its own."""
    import triagecrew.crew.store as store

    opened, real = [], store.pg_pool
    monkeypatch.setattr(store, "pg_pool", lambda url: opened.append(real(url)) or opened[-1])
    yield
    for pool in opened:
        pool.close()


@pytest.fixture
def db(tmp_path):
    """(case store, checkpoints): Postgres when TEST_DATABASE_URL is set (CI), else SQLite files."""
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        return str(tmp_path / "cases.db"), tmp_path / "checkpoints.db"
    import psycopg

    with psycopg.connect(url, autocommit=True) as conn:
        for table in TABLES:
            conn.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
    return url, url


@pytest.fixture
def env(db):
    """make(script, store=None, guard_client=None) -> (crew graph, case store, fake LLM); each call is a
    fresh process on the same database, so calling it twice simulates a restart."""
    from tests.fakes import FakeGuardClient, FakeLLM, FakeStore
    from triagecrew.crew.graph import build_crew
    from triagecrew.crew.store import CaseStore
    from triagecrew.guardrails.input import PromptGuard

    def make(script, store=None, guard_client=None):
        llm = FakeLLM(script)
        cases = CaseStore(db[0])
        graph = build_crew(store or FakeStore(), cases, llm, PromptGuard(guard_client or FakeGuardClient()),
                           model_info=lambda key: {"p_TP": 0.4},  # no model grade: tests crew mechanics only
                           checkpoint_path=db[1])
        return graph, cases, llm
    return make
