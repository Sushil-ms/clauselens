from dataclasses import FrozenInstanceError

import pytest

from clauselens.chunking import chunk_document


@pytest.mark.parametrize(
    ("text", "size", "overlap", "spans"),
    [
        ("", 4, 1, []),
        ("abc", 4, 1, [(0, 3)]),
        ("abcd", 4, 2, [(0, 4)]),
        ("abcdefgh", 4, 0, [(0, 4), (4, 8)]),
        ("abcdefghi", 4, 0, [(0, 4), (4, 8), (8, 9)]),
        ("abcdefgh", 4, 2, [(0, 4), (2, 6), (4, 8)]),
        ("abcdefghi", 4, 2, [(0, 4), (2, 6), (4, 8), (6, 9)]),
        ("abcde", 4, 3, [(0, 4), (1, 5)]),
        ("abc", 1, 0, [(0, 1), (1, 2), (2, 3)]),
        ("   \t\n", 3, 1, [(0, 3), (2, 5)]),
    ],
)
def test_expected_boundaries(text, size, overlap, spans):
    chunks = chunk_document("doc", text, chunk_size=size, overlap=overlap)
    assert [(c.start, c.end) for c in chunks] == spans
    assert all(c.text == text[c.start : c.end] for c in chunks)
    assert all(c.document_id == "doc" for c in chunks)


def test_unicode_and_whitespace_remain_exact():
    text = " \r\n§ café e\u0301 👩‍💻\t終\n "
    chunks = chunk_document("契約", text, chunk_size=7, overlap=3)
    reconstructed = chunks[0].text + "".join(c.text[3:] for c in chunks[1:])
    assert reconstructed == text
    assert all(c.text == text[c.start : c.end] for c in chunks)


def test_boundary_invariants_across_sizes():
    for length in range(30):
        text = "abcdefghijklmnopqrstuvwxyz0123"[:length]
        for size in range(1, 10):
            for overlap in range(size):
                chunks = chunk_document("doc", text, chunk_size=size, overlap=overlap)
                assert len({c.chunk_id for c in chunks}) == len(chunks)
                if not text:
                    assert chunks == []
                    continue
                assert chunks[0].start == 0
                assert chunks[-1].end == length
                assert all(0 < c.end - c.start <= size for c in chunks)
                assert all(len(c.text) == size for c in chunks[:-1])
                for left, right in zip(chunks, chunks[1:]):
                    assert right.start == left.start + size - overlap
                    assert left.end - right.start == overlap
                assert all(c.text == text[c.start : c.end] for c in chunks)


def test_ids_are_stable_and_source_specific():
    chunks = chunk_document("doc", "aaaaaaaa", chunk_size=4)
    assert chunks == chunk_document("doc", "aaaaaaaa", chunk_size=4)
    assert chunks[0].chunk_id != chunks[1].chunk_id
    assert (
        chunks[0].chunk_id
        != chunk_document("other", "aaaaaaaa", chunk_size=4)[0].chunk_id
    )
    # Even unchanged slices receive new IDs when the source document changes.
    assert (
        chunks[0].chunk_id
        != chunk_document("doc", "aaaabbbb", chunk_size=4)[0].chunk_id
    )
    assert (
        chunks[0].chunk_id
        != chunk_document("doc", "aaaaaaaa", chunk_size=5)[0].chunk_id
    )


def test_same_span_ids_across_overlap_configurations():
    text = "abcdefghijkl"
    without_overlap = chunk_document("doc", text, chunk_size=4, overlap=0)
    with_overlap = chunk_document("doc", text, chunk_size=4, overlap=2)
    ids_by_span = {(c.start, c.end): c.chunk_id for c in with_overlap}
    assert len(with_overlap) > len(without_overlap)
    for chunk in without_overlap:
        assert chunk.chunk_id == ids_by_span[(chunk.start, chunk.end)]


def test_versioned_identifier_format():
    # Fixed vector for v1's compact JSON tuple, UTF-8 source digest, and offsets.
    chunk = chunk_document("doc", "abc", chunk_size=3)[0]
    assert (
        chunk.chunk_id
        == "42e70b848757c50922eb7984983453482c0f00c1de4d9b782b33851bce2f701e"
    )


def test_chunk_is_immutable():
    chunk = chunk_document("doc", "abc", chunk_size=3)[0]
    with pytest.raises(FrozenInstanceError):
        chunk.start = 1


@pytest.mark.parametrize(
    ("size", "overlap"), [(0, 0), (-1, 0), (4, -1), (4, 4), (4, 5)]
)
def test_invalid_ranges(size, overlap):
    with pytest.raises(ValueError):
        chunk_document("doc", "", chunk_size=size, overlap=overlap)


@pytest.mark.parametrize("value", [True, False, 1.5, "4", None])
@pytest.mark.parametrize("parameter", ["chunk_size", "overlap"])
def test_non_integer_parameters(value, parameter):
    parameters = {"chunk_size": 4, "overlap": 0, parameter: value}
    with pytest.raises(TypeError, match=parameter):
        chunk_document("doc", "abc", **parameters)


@pytest.mark.parametrize(
    ("document_id", "text"), [(None, "abc"), ("doc", None), (1, "abc")]
)
def test_invalid_source_types(document_id, text):
    with pytest.raises(TypeError):
        chunk_document(document_id, text, chunk_size=4)


def test_document_id_is_required():
    with pytest.raises(ValueError, match="document_id"):
        chunk_document("", "abc", chunk_size=4)
