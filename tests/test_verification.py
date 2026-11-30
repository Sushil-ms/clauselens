"""Exercise the real verification CLI without requiring CUAD."""

import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "explore_cuad.py"


@pytest.fixture
def synthetic_dataset():
    categories = ["Governing Law", *(f"Category {i}" for i in range(40))]
    return {
        "data": [
            {
                "title": f"Toy_Contract_{i}",
                "paragraphs": [
                    {
                        "context": "A clause.",
                        "qas": [
                            {
                                "id": f"Toy_Contract_{i}__{category}",
                                "question": f'Find "{category}"',
                                "answers": [{"text": "clause", "answer_start": 2}],
                            }
                            for category in categories
                        ],
                    }
                ],
            }
            for i in range(510)
        ]
    }


def run_verification(path):
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(path)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_successful_verification_exits_zero(tmp_path, synthetic_dataset):
    path = tmp_path / "synthetic.json"
    path.write_text(json.dumps(synthetic_dataset), encoding="utf-8")
    result = run_verification(path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "6/6 PASS" in result.stdout


def test_failed_check_exits_nonzero(tmp_path, synthetic_dataset):
    # Keep the shape valid while making every answer offset incorrect.
    for contract in synthetic_dataset["data"]:
        for qa in contract["paragraphs"][0]["qas"]:
            qa["answers"][0]["answer_start"] = 0
    path = tmp_path / "bad-spans.json"
    path.write_text(json.dumps(synthetic_dataset), encoding="utf-8")
    result = run_verification(path)
    assert result.returncode == 1
    assert "[FAIL] Drill 4" in result.stdout
    assert "5/6 PASS" in result.stdout


@pytest.mark.parametrize("contents", [None, "not json", '{"data": []}'])
def test_invalid_input_exits_nonzero(tmp_path, contents):
    path = tmp_path / "invalid.json"
    if contents is not None:
        path.write_text(contents, encoding="utf-8")
    result = run_verification(path)
    assert result.returncode == 1
    assert "[FAIL]" in result.stdout
    assert "6/6 PASS" not in result.stdout


def test_unfinished_check_cannot_report_success(monkeypatch, capsys):
    namespace = runpy.run_path(str(SCRIPT))

    def unfinished(_path):
        raise NotImplementedError

    monkeypatch.setitem(namespace["main"].__globals__, "load_contracts", unfinished)
    assert namespace["main"]("unused.json") == 1
    output = capsys.readouterr().out
    assert "1 TODO" in output
    assert "5 SKIP" in output
