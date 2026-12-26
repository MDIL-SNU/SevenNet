import pytest


@pytest.fixture
def small_lmdb(monkeypatch):
    """The 2 TiB map of a writable LMDBDatabase needs unlimited address space"""
    import lmdb

    _open = lmdb.open
    monkeypatch.setattr(
        lmdb, 'open', lambda *args, **kw: _open(*args, **{**kw, 'map_size': 2**24})
    )
