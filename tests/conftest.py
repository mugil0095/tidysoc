import polars as pl
import pytest

from triagecrew.data.columns import GUIDE_COLUMNS


def _evidence(rows: list[dict]) -> pl.DataFrame:
    """Synthetic GUIDE rows: every column present, missing keys are null (all as strings)."""
    data = {c: [None if r.get(c) is None else str(r[c]) for r in rows] for c in GUIDE_COLUMNS}
    return pl.DataFrame(data, schema={c: pl.String for c in GUIDE_COLUMNS})


@pytest.fixture
def make_evidence():
    return _evidence
