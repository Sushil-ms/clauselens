import json
import runpy
import sys
from pathlib import Path

import pytest
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors

from clauselens.chunking import chunk_document
from clauselens.chunking_eval import chunk_overlap_lengths
from clauselens.token_chunking import chunk_document_tokens
from clauselens.tokenization import BGE_FILES, LocalTokenizer


@pytest.fixture
def tokenizer():
    words = [
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[PAD]",
        "hello",
        "world",
        "cafe",
        "e",
        "play",
        "##ing",
        "i",
        "##n",
        "##g",
        ".",
        "a",
        "b",
        "c",
        "d",
        # BGE's WordPiece subset for Hangul NFD/Jamo normalization fixtures.
        "ᄀ",
        "ᄒ",
        "ᄂ",
        "ᄃ",
        "##ᅡ",
        "##ᆨ",
        "##ᆫ",
        "##ᄀ",
        "##ᅳ",
        "##ᆯ",
    ]
    vocab = {word: i for i, word in enumerate(words)}
    backend = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    backend.add_special_tokens(["[UNK]", "[CLS]", "[SEP]", "[PAD]"])
    backend.normalizer = normalizers.BertNormalizer(lowercase=True)
    backend.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    backend.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
    )
    return LocalTokenizer(backend, max_input_tokens=512)


def test_special_token_count_and_original_unicode_offsets(tokenizer):
    assert tokenizer.special_tokens == 2
    text = "  CAFÉ e\u0301 👩‍💻\r\n"
    assert [text[a:b] for a, b in tokenizer.offsets(text)] == ["CAFÉ", "e", "👩‍💻"]
    assert tokenizer.count(text) == 5
    assert tokenizer.count("") == 2
    assert tokenizer.count("[CLS] hello [SEP]") == 5


@pytest.mark.parametrize(
    "text",
    [
        "",
        "  \r\n\t",
        "\x00\t",
        "  hello\r\nworld  ",
        "CAFÉ e\u0301 👩‍💻\t終",
        "[CLS] hello [SEP]",
        "x" * 200,
    ],
)
def test_source_coverage_and_actual_budgets(tokenizer, text):
    chunks = chunk_document_tokens(
        "doc", text, tokenizer=tokenizer, token_budget=4, overlap=1
    )
    assert chunks == chunk_document_tokens(
        "doc", text, tokenizer=tokenizer, token_budget=4, overlap=1
    )
    if not text:
        assert chunks == []
        return
    assert chunks[0].start == 0
    assert chunks[-1].end == len(text)
    covered = set()
    for chunk in chunks:
        assert chunk.text == text[chunk.start : chunk.end]
        assert tokenizer.count(chunk.text) <= 4
        covered.update(range(chunk.start, chunk.end))
    assert covered == set(range(len(text)))
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_overlap_and_half_open_boundaries(tokenizer):
    text = "a b c d"
    chunks = chunk_document_tokens(
        "doc", text, tokenizer=tokenizer, token_budget=4, overlap=1
    )
    assert [(c.start, c.end) for c in chunks] == [(0, 4), (2, 6), (4, 7)]
    assert [tokenizer.count(c.text) for c in chunks] == [4, 4, 4]


def test_ids_match_character_chunks_and_fixed_v1_format(tokenizer):
    chunks = chunk_document_tokens("doc", "abc", tokenizer=tokenizer, token_budget=5)
    assert chunks == chunk_document("doc", "abc", chunk_size=3)
    assert (
        chunks[0].chunk_id
        == "42e70b848757c50922eb7984983453482c0f00c1de4d9b782b33851bce2f701e"
    )


def test_wordpiece_continuation_retokenization(tokenizer):
    text = "playing playing playing"
    chunks = chunk_document_tokens(
        "doc", text, tokenizer=tokenizer, token_budget=6, overlap=1
    )
    assert chunks[-1].end == len(text)
    assert [(c.start, c.end) for c in chunks] == [(0, 16), (12, 20), (16, 23)]
    assert all(tokenizer.count(c.text) <= 6 for c in chunks)
    measured = chunk_overlap_lengths(text, chunks, tokenizer)
    assert measured == {
        "characters": [4, 4],
        "original_document_tokens": [1, 1],
        "retokenized_content_tokens": [3, 1],
    }
    # An isolated continuation can expand beyond even the smallest window.
    with pytest.raises(ValueError, match="cannot fit"):
        chunk_document_tokens("doc", text, tokenizer=tokenizer, token_budget=3)


@pytest.mark.parametrize(
    ("budget", "overlap"), [(2, 0), (0, 0), (513, 0), (4, -1), (4, 2)]
)
def test_invalid_configuration(tokenizer, budget, overlap):
    with pytest.raises(ValueError):
        chunk_document_tokens(
            "doc", "", tokenizer=tokenizer, token_budget=budget, overlap=overlap
        )


@pytest.mark.parametrize(
    ("budget", "overlap"), [(True, 0), (4, True), (4.0, 0), (4, 0.5)]
)
def test_noninteger_parameters(tokenizer, budget, overlap):
    with pytest.raises(TypeError):
        chunk_document_tokens(
            "doc", "", tokenizer=tokenizer, token_budget=budget, overlap=overlap
        )


def test_clone_disables_truncation_and_padding(tokenizer):
    tokenizer.backend.enable_truncation(max_length=3)
    tokenizer.backend.enable_padding(length=10)
    clone = LocalTokenizer(tokenizer.backend, max_input_tokens=512)
    assert clone.count("hello world hello world") == 6
    assert clone.count("") == 2


def test_artifacts_must_match_pinned_hashes(tmp_path):
    for name in BGE_FILES:
        (tmp_path / name).write_text("{}")
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        LocalTokenizer.bge(tmp_path)


def test_invalid_source_and_offsets(tokenizer, monkeypatch):
    with pytest.raises(ValueError):
        chunk_document_tokens("", "a", tokenizer=tokenizer, token_budget=4)
    with pytest.raises(TypeError):
        chunk_document_tokens("doc", None, tokenizer=tokenizer, token_budget=4)
    monkeypatch.setattr(tokenizer, "offsets", lambda text: [(1, 2), (0, 1)])
    with pytest.raises(ValueError, match="ordered"):
        chunk_document_tokens("doc", "ab", tokenizer=tokenizer, token_budget=4)


def test_token_benchmark_offline(tokenizer, tmp_path, monkeypatch):
    namespace = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "scripts/benchmark_chunking.py")
    )
    monkeypatch.setattr(
        LocalTokenizer, "bge", classmethod(lambda cls, directory: tokenizer)
    )
    dataset = tmp_path / "data.json"
    dataset.write_text(
        json.dumps(
            {
                "data": [
                    {
                        "title": "doc-2",
                        "paragraphs": [
                            {
                                "context": "hello world hello world",
                                "qas": [
                                    {"answers": [{"answer_start": 0, "text": "hello"}]}
                                ],
                            }
                        ],
                    }
                ]
            }
        )
    )
    output = tmp_path / "out.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "--mode",
            "tokens",
            "--tokenizer-directory",
            str(tmp_path),
            "--dataset",
            str(dataset),
            "--output",
            str(output),
        ],
    )
    namespace["main"]()
    report = json.loads(output.read_text())
    assert len(report["results"]) == 6
    assert all(r["token_budget_violations"] == 0 for r in report["results"])
    assert all(
        r["token_length_statistics"]["length_max"] == 6 for r in report["results"]
    )
    assert report["tokenizer"]["special_tokens"] == 2


@pytest.mark.parametrize("budget", [128, 256, 512])
@pytest.mark.parametrize("percent", [10, 20])
def test_benchmark_budgets_and_overlap(tokenizer, budget, percent):
    text = "hello " * 1100
    capacity = budget - 2
    overlap = capacity * percent // 100
    chunks = chunk_document_tokens(
        "doc", text, tokenizer=tokenizer, token_budget=budget, overlap=overlap
    )
    assert len(chunks) > 1
    assert all(tokenizer.count(c.text) <= budget for c in chunks)
    for left, right in zip(chunks, chunks[1:]):
        assert tokenizer.count(text[right.start : left.end]) - 2 == overlap
    assert chunks[-1].end == len(text)


def test_no_special_token_processor_supported():
    tokenizer = LocalTokenizer(
        Tokenizer(models.WordPiece({"[UNK]": 0})), max_input_tokens=4
    )
    assert tokenizer.special_tokens == 0
    assert tokenizer.count("abc") == 1
    chunks = chunk_document_tokens("doc", "abc", tokenizer=tokenizer, token_budget=1)
    assert chunks[0].text == "abc"


@pytest.mark.parametrize("limit", [0, -1, True, 512.0])
def test_invalid_adapter_limit(tokenizer, limit):
    with pytest.raises(ValueError):
        LocalTokenizer(tokenizer.backend, max_input_tokens=limit)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("가", [(0, 1), (0, 1)]),
        ("각", [(0, 1), (0, 1), (0, 1)]),
        ("한글", [(0, 1)] * 3 + [(1, 2)] * 3),
        ("가", [(0, 1), (1, 2)]),
        ("한", [(0, 1), (1, 2), (2, 3)]),
    ],
)
def test_offline_hangul_jamo_offsets(tokenizer, text, expected):
    # Matches offsets observed with the revision-pinned BGE tokenizer; no download.
    assert tokenizer.offsets(text) == expected
    chunks = chunk_document_tokens("doc", text, tokenizer=tokenizer, token_budget=8)
    assert chunks == chunk_document("doc", text, chunk_size=len(text))
    assert tokenizer.count(text) == len(expected) + 2


@pytest.mark.parametrize("overlap", [0, 1, 2])
def test_hangul_groups_keep_cost_and_cover_source(tokenizer, overlap):
    text = " \t각 한글\r\n가 "
    chunks = chunk_document_tokens(
        "doc", text, tokenizer=tokenizer, token_budget=5, overlap=overlap
    )
    assert chunks[0].start == 0
    assert chunks[-1].end == len(text)
    assert all(c.text == text[c.start : c.end] for c in chunks)
    assert all(tokenizer.count(c.text) <= 5 for c in chunks)
    # Three original tokens per syllable must not be treated as one token.
    assert len(chunks) == 4
    assert all(
        right.start > left.start and right.start <= left.end
        for left, right in zip(chunks, chunks[1:])
    )
    assert set().union(*(set(range(c.start, c.end)) for c in chunks)) == set(
        range(len(text))
    )


@pytest.mark.parametrize("text", ["각", "hello 각"])
def test_indivisible_hangul_group_cannot_fit(tokenizer, text):
    with pytest.raises(ValueError, match="indivisible source-offset group cannot fit"):
        chunk_document_tokens("doc", text, tokenizer=tokenizer, token_budget=4)


def test_transitively_overlapping_groups(tokenizer, monkeypatch):
    monkeypatch.setattr(
        tokenizer, "offsets", lambda text: [(0, 2), (1, 3), (2, 4), (5, 6)]
    )
    monkeypatch.setattr(tokenizer, "count", lambda text: 2 + len(text.replace(" ", "")))
    chunks = chunk_document_tokens("doc", "abcd e", tokenizer=tokenizer, token_budget=6)
    assert [(c.start, c.end) for c in chunks] == [(0, 5), (5, 6)]


def test_group_rounding_can_exceed_requested_original_overlap(tokenizer):
    chunks = chunk_document_tokens(
        "doc", "a 가 a a", tokenizer=tokenizer, token_budget=5, overlap=1
    )
    # Target index 2 is inside 가's [1, 3) original-token group: round to index 1.
    assert chunks[0].text == "a 가 "
    assert chunks[1].start == 2
    assert tokenizer.count("가 ") - 2 == 2  # requested overlap was only one token
    measured = chunk_overlap_lengths("a 가 a a", chunks, tokenizer)
    assert measured["original_document_tokens"][0] == 2


def test_measured_overlap_with_no_shared_tokens(tokenizer):
    chunks = chunk_document_tokens(
        "doc", "a b c d", tokenizer=tokenizer, token_budget=4
    )
    assert chunk_overlap_lengths("a b c d", chunks, tokenizer) == {
        "characters": [0],
        "original_document_tokens": [0],
        "retokenized_content_tokens": [0],
    }
    assert chunk_overlap_lengths("", [], tokenizer) == {
        "characters": [],
        "original_document_tokens": [],
        "retokenized_content_tokens": [],
    }


def test_benchmark_reports_requested_and_measured_overlap(
    tokenizer, tmp_path, monkeypatch
):
    namespace = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "scripts/benchmark_chunking.py")
    )
    monkeypatch.setattr(
        LocalTokenizer, "bge", classmethod(lambda cls, directory: tokenizer)
    )
    dataset = tmp_path / "data.json"
    dataset.write_text(
        json.dumps(
            {
                "data": [
                    {
                        "title": "doc-2",
                        "paragraphs": [
                            {"context": "playing playing playing", "qas": []}
                        ],
                    }
                ]
            }
        )
    )
    output = tmp_path / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "--mode",
            "tokens",
            "--tokenizer-directory",
            str(tmp_path),
            "--dataset",
            str(dataset),
            "--output",
            str(output),
            "--sizes",
            "6",
            "--overlap-percent",
            "25",
        ],
    )
    namespace["main"]()
    report = json.loads(output.read_text())
    assert report["schema_version"] == 3
    result = report["results"][0]
    assert result["requested_overlap_original_tokens"] == 1
    measured = result["measured_overlap_statistics"]
    assert measured["adjacent_pairs"] == 2
    assert measured["original_document_tokens"]["mean"] == 1
    assert measured["retokenized_content_tokens"]["min"] == 1
    assert measured["retokenized_content_tokens"]["max"] == 3
    assert measured["retokenized_content_tokens"]["mean"] == 2
    assert measured["retokenized_tokens_above_requested"] == 1
    assert measured["original_tokens_above_requested"] == 0
    assert measured["original_tokens_below_requested"] == 0
