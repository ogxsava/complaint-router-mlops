import argparse
import base64
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("pipeline", Path("automation/pipeline.py"))
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)


@pytest.mark.parametrize(
    "tags, model, expected",
    [
        ([], "3", "1.3.0"),
        (["v1.3.0", "v1.3.9", "v1.3.10"], "3", "1.3.11"),
        (["v1.2.4", "v2.3.5", "model-v3"], "3", "1.3.0"),
    ],
)
def test_next_api_version(tags, model, expected):
    assert pipeline.next_version(tags, "1", model) == expected


@pytest.mark.parametrize(
    "job, expected",
    [
        ({"status": "Completed", "tags": {"fingerprint": "abc"}}, True),
        ({"status": "Failed", "tags": {"fingerprint": "abc", "outcome": "rejected"}}, True),
        ({"status": "Failed", "tags": {"fingerprint": "abc"}}, False),
        ({"status": "Completed", "tags": {"fingerprint": "old"}}, False),
        ({"status": "Completed", "tags": None}, False),
    ],
)
def test_training_is_skipped_when_nothing_changed(job, expected):
    assert pipeline.already_trained([job], "abc") is expected


def test_fingerprint_changes_with_the_data_version_but_not_with_the_api(monkeypatch, tmp_path):
    for name in ("azure/pipeline.yml", "src/complaint_router/train.py", "src/complaint_router/api/main.py"):
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("azureml:complaints-raw:1")
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    before = pipeline.fingerprint()
    (tmp_path / "src/complaint_router/api/main.py").write_text("changed")
    assert pipeline.fingerprint() == before
    (tmp_path / "azure/pipeline.yml").write_text("azureml:complaints-raw:2")
    assert pipeline.fingerprint() != before
    assert pipeline.data_version() == "2"


def test_data_version_exists():
    from complaint_router.download import DATA_VERSIONS

    assert pipeline.data_version() in DATA_VERSIONS


@pytest.mark.parametrize("status, registered", [("Completed", True), ("Failed", False)])
def test_data_is_registered_only_after_a_complete_download(monkeypatch, status, registered):
    calls = []
    monkeypatch.setattr(pipeline, "submit", lambda *_: ("job", status))
    monkeypatch.setattr(pipeline, "az", lambda *command: calls.append(command[:2]))
    args = argparse.Namespace(version="3")
    if registered:
        pipeline.data(args)
    else:
        with pytest.raises(SystemExit):
            pipeline.data(args)
    assert (("data", "create") in calls) is registered


def test_registry_login_stays_in_its_own_folder(tmp_path):
    pipeline.write_docker_login(tmp_path, "user", "secret")
    config = json.loads((tmp_path / "config.json").read_text())
    login = base64.b64decode(config["auths"]["ghcr.io"]["auth"]).decode()
    assert login == "user:secret"
    # With a credential store, Docker would also read or save sign-ins elsewhere
    assert "credsStore" not in config
