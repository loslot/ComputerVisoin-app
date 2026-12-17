import os
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from dummy_model import build_dummy_model  # noqa: E402


@pytest.fixture(scope="session")
def client(tmp_path_factory):
    folder = tmp_path_factory.mktemp("model")
    model_path = folder / "dummy.onnx"
    build_dummy_model(model_path)
    os.environ["MODEL_PATH"] = str(model_path)
    os.environ["LABELS_PATH"] = str(folder / "no-labels.txt")  # missing -> falls back to ONNX metadata

    from fastapi.testclient import TestClient

    import main

    with TestClient(main.app) as c:
        yield c
