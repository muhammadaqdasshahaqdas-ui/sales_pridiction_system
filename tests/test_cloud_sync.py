import pytest

from cloud_sync import CloudSyncError, FirebaseSync
from database import Database


class FakeDoc:
    def __init__(self, data):
        self._d = data

    def to_dict(self):
        return dict(self._d)


class FakeCollection:
    def __init__(self, store, name):
        self.store, self.name = store, name

    def document(self, doc_id):
        assert doc_id and "/" not in doc_id
        return (self.name, doc_id)

    def stream(self):
        return [FakeDoc(v) for (c, _), v in self.store.items() if c == self.name]


class FakeBatch:
    def __init__(self, store):
        self.store, self.ops = store, []

    def set(self, ref, data):
        self.ops.append((ref, data))

    def commit(self):
        assert len(self.ops) <= 500
        for ref, data in self.ops:
            self.store[ref] = data


class FakeClient:
    def __init__(self):
        self.store = {}

    def collection(self, name):
        return FakeCollection(self.store, name)

    def batch(self):
        return FakeBatch(self.store)


def make_db(path, n_sales=1):
    db = Database(path)
    db.init()
    db.upsert_product("P1", "Tea", "Drinks")
    for i in range(n_sales):
        db.add_sale("P1", "2026-01-01", 1 + i % 5, 2.5)
    db.save_prediction({"product_id": "P1", "granularity": "Daily", "target": "quantity", "horizon": 1,
                        "forecast": [{"period": "2026-01-02", "predicted": 1.0}]})
    return db


def test_backup_then_restore_into_fresh_db(tmp_path):
    client = FakeClient()
    sync = FirebaseSync(client=client)
    src = make_db(tmp_path / "a.db", n_sales=1234)  # forces several batches
    done = sync.backup(src)
    assert done == {"products": 1, "sales": 1234, "predictions": 1}

    dst = Database(tmp_path / "b.db")
    dst.init()
    stats = sync.restore(dst)
    assert stats == {"products": 1, "sales": 1234, "predictions": 1, "skipped": 0}
    assert dst.export_all() == src.export_all()


def test_status_without_credentials(tmp_path, monkeypatch):
    monkeypatch.delenv("FIREBASE_CREDENTIALS", raising=False)
    sync = FirebaseSync(credentials_path=tmp_path / "missing.json")
    ready, msg = sync.status()
    assert not ready and "not configured" in msg
    with pytest.raises(CloudSyncError):
        sync.backup(make_db(tmp_path / "x.db"))


def test_invalid_key_file_gives_clear_error(tmp_path):
    key = tmp_path / "key.json"
    key.write_text("{not json")
    sync = FirebaseSync(credentials_path=key)
    assert sync.status()[0] is True
    with pytest.raises(CloudSyncError, match="Could not connect"):
        sync.backup(make_db(tmp_path / "y.db"))


def test_errors_from_client_are_wrapped(tmp_path):
    class Broken(FakeClient):
        def batch(self):
            raise RuntimeError("boom")

    with pytest.raises(CloudSyncError, match="Backup failed"):
        FirebaseSync(client=Broken()).backup(make_db(tmp_path / "z.db"))
