import shutil
import tempfile
from pathlib import Path

import streamlit as st
from streamlit.testing.v1 import AppTest

from conftest import make_flows

REPO = Path(__file__).resolve().parents[1]


def test_train_then_demo_scan_survives_reruns(tmp_path):
    # Work in a copy so DATA/ and artifacts/ stay out of the repository
    shutil.copy(REPO / "app.py", tmp_path / "app.py")
    (tmp_path / "DATA" / "CUSTOM").mkdir(parents=True)
    make_flows().to_csv(tmp_path / "DATA" / "CUSTOM" / "flows.csv", index=False)

    at = AppTest.from_file(str(tmp_path / "app.py"), default_timeout=300).run()
    at.sidebar.radio[0].set_value("🔧 Train Model").run()
    at.selectbox[0].set_value("CUSTOM_CSV").run()
    at.text_input[1].input("normal").run()
    next(b for b in at.button if "Start Training" in b.label).click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Training complete" in s.value for s in at.success)

    at.sidebar.radio[0].set_value("🔍 Scan Network Traffic").run()
    next(b for b in at.button if "Demo" in b.label).click().run()
    at.slider[0].set_value(0.4).run()  # a rerun used to drop the demo results

    assert not at.exception, [e.value for e in at.exception]
    assert any("Attack types detected" in h.value for h in at.subheader)
    text = " ".join(m.value for m in at.markdown)
    assert "DoS" in text and "Legitimate network traffic" not in text


class FakeUpload:
    """Stands in for Streamlit's UploadedFile, which AppTest cannot create."""

    def __init__(self, name: str, data: bytes):
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


def test_uploaded_dataset_touches_disk_only_while_training(tmp_path, monkeypatch):
    shutil.copy(REPO / "app.py", tmp_path / "app.py")
    upload = FakeUpload("flows.csv", make_flows().to_csv(index=False).encode())
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: upload)
    temp_dir = tmp_path / "tmp"
    temp_dir.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp_dir))

    at = AppTest.from_file(str(tmp_path / "app.py"), default_timeout=300).run()
    at.sidebar.radio[0].set_value("🔧 Train Model").run()
    at.selectbox[0].set_value("CUSTOM_CSV").run()
    at.text_input[1].input("normal").run()
    for value in (0.4, 0.6, 0.5):  # every widget change reruns the whole script
        at.slider[0].set_value(value).run()
    assert list(temp_dir.glob("*.csv")) == []

    next(b for b in at.button if "Start Training" in b.label).click().run()

    assert not at.exception, [e.value for e in at.exception]
    assert any("Training complete" in s.value for s in at.success)
    assert list(temp_dir.glob("*.csv")) == []
