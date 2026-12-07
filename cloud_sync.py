"""Firebase (Cloud Firestore) backup / restore of the local database."""
from __future__ import annotations

import os
from pathlib import Path

import config
from database import Database

APP_NAME = "sales-prediction-system"
COLLECTIONS = ("products", "sales", "predictions")
ID_FIELDS = {"products": "product_id", "sales": "record_id", "predictions": "prediction_id"}
BATCH_SIZE = 400  # Firestore allows at most 500 writes per batch

SETUP_HELP = (
    "1) Create a Firebase project and a Firestore database (Native mode).  "
    "2) Project settings -> Service accounts -> Generate new private key.  "
    "3) Save the downloaded JSON as firebase_config/serviceAccountKey.json "
    "(or set the FIREBASE_CREDENTIALS environment variable to its path).  "
    "4) pip install firebase-admin, then restart the app."
)


class CloudSyncError(RuntimeError):
    """Raised for any Firebase problem (missing credentials, network, permissions...)."""


def find_credentials_path():
    env = os.environ.get("FIREBASE_CREDENTIALS")
    if env:
        return Path(env).expanduser()
    if config.DEFAULT_FIREBASE_KEY.exists():
        return config.DEFAULT_FIREBASE_KEY
    return None


def _chunks(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


class FirebaseSync:
    def __init__(self, credentials_path=None, client=None):
        """``client`` can be injected (used by the tests); otherwise Firestore is created lazily."""
        self._client = client
        self.credentials_path = Path(credentials_path) if credentials_path else find_credentials_path()

    def status(self):
        """Return (ready, message) without touching the network."""
        if self._client is not None:
            return True, "Firebase client ready."
        if self.credentials_path is None or not self.credentials_path.is_file():
            return False, "Firebase is not configured: service-account key file not found."
        try:
            import firebase_admin  # noqa: F401
        except ImportError:
            return False, "The 'firebase-admin' package is not installed (pip install firebase-admin)."
        return True, f"Firebase key found ({self.credentials_path.name}). Ready to sync."

    def _get_client(self):
        if self._client is not None:
            return self._client
        ready, message = self.status()
        if not ready:
            raise CloudSyncError(message)
        try:
            import firebase_admin
            from firebase_admin import credentials, firestore

            try:
                app = firebase_admin.get_app(APP_NAME)
            except ValueError:
                app = firebase_admin.initialize_app(
                    credentials.Certificate(str(self.credentials_path)), name=APP_NAME
                )
            self._client = firestore.client(app=app)
        except Exception as exc:  # invalid key file, bad JSON, ...
            raise CloudSyncError(f"Could not connect to Firebase: {exc}") from exc
        return self._client

    def backup(self, db: Database) -> dict:
        """Upload products, sales and predictions to Firestore (existing documents are overwritten)."""
        client = self._get_client()
        data = db.export_all()
        try:
            for name in COLLECTIONS:
                rows = data[name]
                for chunk in _chunks(rows, BATCH_SIZE):
                    batch = client.batch()
                    for row in chunk:
                        batch.set(client.collection(name).document(str(row[ID_FIELDS[name]])), row)
                    batch.commit()
        except Exception as exc:
            raise CloudSyncError(f"Backup failed: {exc}") from exc
        return {name: len(data[name]) for name in COLLECTIONS}

    def restore(self, db: Database) -> dict:
        """Download everything from Firestore and merge it into the local database."""
        client = self._get_client()
        try:
            data = {
                name: [doc.to_dict() for doc in client.collection(name).stream()]
                for name in COLLECTIONS
            }
        except Exception as exc:
            raise CloudSyncError(f"Restore failed: {exc}") from exc
        return db.import_all(data)
