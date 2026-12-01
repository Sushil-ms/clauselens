import json
import subprocess
import sys
from pathlib import Path

import pytest

from clauselens.chunking import Chunk
from clauselens.chunking_eval import (
    chunk_statistics,
    span_metrics,
    validation_partition,
)
from clauselens.data import split_by_contract


def contracts():
    return [{"title": f"doc-{i}", "text": "abcdef", "qas": []} for i in range(300)]


def test_validation_is_training_only_stable_and_complete():
    documents = contracts()
    train, test = split_by_contract(documents)
    fit, validation = validation_partition(documents)
    titles = lambda cs: {c["title"] for c in cs}  # noqa: E731
    assert titles(fit) | titles(validation) == titles(train)
    assert not titles(fit) & titles(validation)
    assert not titles(validation) & titles(test)
    assert fit and validation
    assert titles(validation_partition(list(reversed(documents)))[1]) == titles(
        validation
    )
    assert validation_partition(documents) == (fit, validation)
    assert validation_partition(test) == ([], [])


@pytest.mark.parametrize("percent", [0, 100, -1, 20.0, True])
def test_invalid_validation_percent(percent):
    with pytest.raises(ValueError):
        validation_partition([], percent)


def test_span_classification_and_boundaries():
    chunks = [Chunk("a", "doc", 0, 4, "abcd"), Chunk("b", "doc", 4, 8, "efgh")]
    result = span_metrics([(0, 4), (3, 5), (8, 9), (0, 10), (1, 2)], chunks)
    assert result["answer_spans"] == 5
    assert result["fully_contained"] == 2
    assert result["partial_only"] == 2
    assert result["uncovered"] == 1
    assert result["not_fully_contained"] == 3
    assert result["containment_rate"] == 0.4
    assert result["mean_best_overlap_fraction"] == pytest.approx(0.58)


def test_overlap_does_not_double_count_annotations():
    chunks = [Chunk("a", "doc", 0, 8, ""), Chunk("b", "doc", 2, 10, "")]
    assert span_metrics([(3, 5), (3, 5)], chunks)["fully_contained"] == 2
    assert span_metrics([(1, 9)], chunks)["partial_only"] == 1


def test_empty_spans_and_missing_chunks():
    assert span_metrics([], [])["containment_rate"] is None
    assert span_metrics([(0, 1)], [])["uncovered_rate"] == 1
    assert validation_partition([]) == ([], [])
    assert chunk_statistics([], [])["length_p95"] is None


@pytest.mark.parametrize("span", [(-1, 1), (1, 1), (2, 1), (0.0, 2), (False, 2)])
def test_invalid_spans(span):
    with pytest.raises(ValueError):
        span_metrics([span], [])


def test_chunk_statistics_nearest_rank_and_empty_documents():
    result = chunk_statistics([1, 3, 4, 4], [0, 1, 3])
    assert result == {
        "chunk_count": 4,
        "document_count": 3,
        "chunks_per_document_mean": 4 / 3,
        "chunks_per_document_max": 3,
        "total_chunk_characters": 12,
        "length_min": 1,
        "length_mean": 3,
        "length_p50": 3,
        "length_p95": 4,
        "length_max": 4,
    }


def test_benchmark_cli_reproducibility_and_no_raw_text(tmp_path):
    root = Path(__file__).resolve().parents[1]
    data = {
        "data": [
            {
                "title": c["title"],
                "paragraphs": [
                    {
                        "context": "secret-contract-text",
                        "qas": [{"answers": [{"answer_start": 0, "text": "secret"}]}],
                    }
                ],
            }
            for c in contracts()
        ]
    }
    # Poison all non-validation annotations: evaluating fit or held-out data
    # would fail. Their source text remains loadable by the existing loader.
    _, validation = validation_partition(contracts())
    validation_titles = {c["title"] for c in validation}
    for entry in data["data"]:
        if entry["title"] not in validation_titles:
            entry["paragraphs"][0]["qas"][0]["answers"][0]["answer_start"] = -1
    dataset = tmp_path / "dataset.json"
    dataset.write_text(json.dumps(data))
    output = tmp_path / "report.json"
    command = [
        sys.executable,
        str(root / "scripts/benchmark_chunking.py"),
        "--dataset",
        str(dataset),
        "--output",
        str(output),
        "--sizes",
        "4",
        "8",
        "--overlap-percent",
        "0",
        "20",
    ]
    subprocess.run(command, check=True, capture_output=True)
    first = json.loads(output.read_text())
    subprocess.run(command, check=True, capture_output=True)
    second = json.loads(output.read_text())
    assert len(first["results"]) == 4
    for a, b in zip(first["results"], second["results"]):
        assert a["execution_seconds"] >= 0
        a.pop("execution_seconds")
        b.pop("execution_seconds")
        assert a == b
    assert first["partition"] == second["partition"]
    assert len(first["dataset_sha256"]) == 64
    assert len(first["git_sha"]) == 40
    assert isinstance(first["working_tree_dirty"], bool)
    assert "secret" not in output.read_text()
    assert "doc-" not in output.read_text()
    # Reject invalid command-line configurations without creating reports.
    bad = subprocess.run(command + ["--sizes", "0"], capture_output=True)
    assert bad.returncode != 0


def test_fixed_partition_membership_and_reordered_input():
    documents = contracts()[:20]
    expected_fit = {
        f"doc-{i}" for i in [0, 4, 5, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19]
    }
    for ordered in (documents, list(reversed(documents))):
        fit, validation = validation_partition(ordered)
        assert {c["title"] for c in fit} == expected_fit
        assert {c["title"] for c in validation} == {"doc-2", "doc-13"}
        assert {c["title"] for c in split_by_contract(ordered)[1]} == {
            "doc-1",
            "doc-3",
            "doc-6",
        }


@pytest.fixture
def benchmark_case(tmp_path):
    def run(answer_lists, reverse=False):
        entries = [
            {
                "title": title,
                "paragraphs": [{"context": "abcdefgh", "qas": [{"answers": answers}]}],
            }
            for title, answers in zip(("doc-2", "doc-13"), answer_lists)
        ]
        dataset = tmp_path / "dataset.json"
        dataset.write_text(
            json.dumps({"data": list(reversed(entries)) if reverse else entries})
        )
        output = tmp_path / "output.json"
        output.unlink(missing_ok=True)
        result = subprocess.run(
            [
                sys.executable,
                str(
                    Path(__file__).resolve().parents[1]
                    / "scripts/benchmark_chunking.py"
                ),
                "--dataset",
                str(dataset),
                "--output",
                str(output),
                "--sizes",
                "4",
                "--overlap-percent",
                "0",
            ],
            capture_output=True,
            text=True,
        )
        return result, json.loads(output.read_text()) if output.exists() else None

    return run


def test_unequal_denominators_are_micro_averaged(benchmark_case):
    # One fully contained annotation vs three boundary-spanning annotations.
    answers = [
        [{"answer_start": 0, "text": "ab"}],
        [{"answer_start": 3, "text": "de"}] * 3,
    ]
    result, report = benchmark_case(answers)
    assert result.returncode == 0, result.stderr
    metrics = report["results"][0]["metrics"]
    assert metrics["answer_spans"] == 4
    assert metrics["fully_contained"] == 1
    assert metrics["partial_only"] == 3
    assert metrics["containment_rate"] == 0.25
    assert metrics["partial_only_rate"] == 0.75
    assert metrics["not_fully_contained_rate"] == 0.75
    assert metrics["uncovered_rate"] == 0
    assert metrics["mean_best_overlap_fraction"] == 0.625
    result, reordered = benchmark_case(answers, reverse=True)
    assert result.returncode == 0, result.stderr
    assert reordered["results"][0]["metrics"] == metrics
    assert reordered["results"][0]["statistics"] == report["results"][0]["statistics"]
    assert reordered["partition"] == report["partition"]


@pytest.mark.parametrize(
    "answers", [[[], []], [[{"answer_start": 0, "text": "ab"}], []]]
)
def test_zero_answer_denominators(benchmark_case, answers):
    result, report = benchmark_case(answers)
    assert result.returncode == 0, result.stderr
    metrics = report["results"][0]["metrics"]
    assert metrics["answer_spans"] == len(answers[0])
    for key in (
        "containment_rate",
        "partial_only_rate",
        "uncovered_rate",
        "not_fully_contained_rate",
        "mean_best_overlap_fraction",
    ):
        if not answers[0]:
            assert metrics[key] is None
        else:
            expected = (
                1 if key in ("containment_rate", "mean_best_overlap_fraction") else 0
            )
            assert metrics[key] == expected
    assert report["results"][0]["statistics"]["document_count"] == 2


@pytest.mark.parametrize(
    "answer",
    [
        {"answer_start": -1, "text": "ab"},
        {"answer_start": True, "text": "b"},
        {"answer_start": 0.0, "text": "ab"},
        {"answer_start": 0, "text": ""},
        {"answer_start": 0, "text": "wrong"},
        {"answer_start": 7, "text": "hi"},
        {"answer_start": 99, "text": "ab"},
    ],
)
def test_invalid_validation_annotations_rejected(benchmark_case, answer):
    result, report = benchmark_case([[answer], []])
    assert result.returncode != 0
    assert "invalid validation answer annotation" in result.stderr
    assert report is None
