"""Integration checks for the thin Colab driver notebook."""

from __future__ import annotations

import json

from conftest import REPO_ROOT

NOTEBOOK = REPO_ROOT / "colab_runner.ipynb"


def test_notebook_is_valid_json_and_format():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 9


def notebook_text(nb) -> str:
    chunks = []
    for cell in nb["cells"]:
        src = cell.get("source", [])
        if isinstance(src, list):
            chunks.extend(src)
        else:
            chunks.append(src)
    return "".join(chunks)


def test_notebook_is_thin_and_has_required_steps():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    text = notebook_text(nb)
    for required in [
        "drive.mount",                     # Drive mounting
        "wb-adapt env verify --profile colab",  # environment verification
        "wb-adapt status",                  # workload status
        "wb-adapt storage self-test",       # storage safety check
        "colab-requirements.txt",           # pinned dependency install
        "rev-parse",                        # commit recording
        "wb-adapt pilot",
        "wb-adapt tune",
        "wb-adapt core",
        "wb-adapt diagnostics",
        "wb-adapt sensitivity",
        "wb-adapt release",
        "wb-adapt test",
        "wb-adapt analysis",
    ]:
        assert required in text, f"notebook missing: {required}"
    # Stage execution is manual: no automatic full-workload launch.
    assert "for stage_command in" not in text
    assert "<stage-command>" in text  # documented in markdown, not auto-run
    assert "`core` (6)" in text


def test_notebook_contains_no_secrets():
    text = NOTEBOOK.read_text(encoding="utf-8").lower()
    for forbidden in ["api_key", "password =", "password=",
                      "hf_token =", "secret =", "access_token ="]:
        assert forbidden not in text, f"notebook must not contain {forbidden!r}"


def test_notebook_gives_explicit_gpu_approval_warning():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    text = notebook_text(nb)
    assert "explicit approval" in text
    assert "clean source tree" in text or "clean Git commit" in text
