"""Suite-wide defaults: no live NOAA space-weather fetches (tests that need
the fetch path switch it back on with monkeypatch and fake the feeds), and a
throwaway default database, so a test that starts the app without choosing its
own can never open the real one."""
import os
import tempfile

os.environ.setdefault("KESSLER_SPACEWEATHER", "0")
os.environ["KESSLER_DB_PATH"] = os.path.join(
    tempfile.mkdtemp(prefix="kessler-tests-"), "default.db")


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _no_satcat_download(monkeypatch):
    """A refresh under test never asks CelesTrak for the satellite catalog."""
    from backend.app.ingestion import satcat
    monkeypatch.setattr(satcat, "download", lambda client=None: [])
