import json
import math
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from clauselens.chunking import Chunk
from clauselens.embeddings import QUERY_INSTRUCTION, BGEEmbedder, unit_vector
from clauselens.retrieval import InMemoryIndex, SearchHit
from clauselens.retrieval_eval import RetrievalCase, retrieval_metrics
from clauselens.tokenization import LocalTokenizer


@pytest.fixture
def tokenizer():
    backend = Tokenizer(
        models.WordLevel(
            {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "hello": 3, "world": 4, "query": 5},
            unk_token="[UNK]",
        )
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
    )
    return LocalTokenizer(backend, max_input_tokens=64)


def chunk(identifier, document="doc", start=0, end=5):
    return Chunk(identifier, document, start, end, "x" * (end - start))


@pytest.mark.parametrize(
    "vector",
    [
        [],
        [0, 0],
        [0.0, -0.0],
        [math.inf, 1],
        [-math.inf, 1],
        [math.nan, 1],
        [True, 1],
        ["1", 2],
    ],
)
def test_invalid_vectors(vector):
    with pytest.raises(ValueError):
        unit_vector(vector)


@pytest.mark.parametrize("scale", [math.ulp(0.0), 1e-300, 1.0, 1e300, 8e307])
def test_normalization_is_scale_invariant(scale):
    normalized = unit_vector([scale, 2 * scale, -2 * scale])
    assert normalized == pytest.approx([1 / 3, 2 / 3, -2 / 3])
    assert math.hypot(*normalized) == pytest.approx(1)


def test_smallest_subnormal_vector_has_unit_norm():
    tiny = math.ulp(0.0)
    normalized = unit_vector([tiny, 0, -tiny])
    assert normalized == pytest.approx([1 / math.sqrt(2), 0, -1 / math.sqrt(2)])
    assert math.hypot(*normalized) == pytest.approx(1)


@pytest.mark.parametrize(
    ("document_scale", "query_scale"),
    [(1.0, math.ulp(0.0)), (math.ulp(0.0), 1.0), (math.ulp(0.0), math.ulp(0.0))],
)
def test_cosine_ranking_is_stable_for_subnormal_vectors(document_scale, query_scale):
    # The axis ID sorts first, so a spurious clamped tie would reverse relevance.
    chunks = [chunk("a-axis"), chunk("z-diagonal")]
    index = InMemoryIndex(
        chunks, [[document_scale, 0], [document_scale, document_scale]]
    )
    hits = index.search([query_scale, query_scale], document_id="doc", k=2)
    assert [h.chunk.chunk_id for h in hits] == ["z-diagonal", "a-axis"]
    assert [h.score for h in hits] == pytest.approx([1, 1 / math.sqrt(2)])


def test_cosine_and_metadata_preservation():
    chunks = [
        chunk("positive"),
        chunk("negative"),
        chunk("orthogonal"),
        chunk("foreign", "other"),
    ]
    index = InMemoryIndex(chunks, [[3, 0], [-2, 0], [0, 4], [1, 0]])
    hits = index.search([99, 0], document_id="doc", k=20)
    assert [h.chunk.chunk_id for h in hits] == ["positive", "orthogonal", "negative"]
    assert [h.score for h in hits] == [1, 0, -1]
    assert hits[0].chunk is chunks[0]
    assert index.search([1, 0], document_id="absent", k=1) == []
    assert InMemoryIndex([], []).search([1], document_id="doc", k=1) == []


def test_exact_ties_are_order_independent():
    chunks = [chunk("b"), chunk("a")]
    for ordered in [chunks, list(reversed(chunks))]:
        hits = InMemoryIndex(ordered, [[1, 2], [1, 2]]).search(
            [2, 4], document_id="doc", k=1
        )
        assert hits[0].chunk.chunk_id == "a"


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_invalid_top_k(k):
    with pytest.raises(ValueError):
        InMemoryIndex([], []).search([1], document_id="doc", k=k)


def test_index_rejects_shape_and_identity_errors():
    with pytest.raises(ValueError):
        InMemoryIndex([chunk("a")], [])
    with pytest.raises(ValueError):
        InMemoryIndex([chunk("a"), chunk("a")], [[1], [1]])
    with pytest.raises(ValueError):
        InMemoryIndex([chunk("a"), chunk("b")], [[1], [1, 2]])
    index = InMemoryIndex([chunk("a")], [[1]])
    with pytest.raises(ValueError):
        index.search([1, 2], document_id="doc", k=1)
    with pytest.raises(ValueError):
        index.search([1], document_id="", k=1)


def test_batched_embeddings_instructions_normalization_and_empty(tokenizer):
    seen = []

    def infer(batch):
        seen.append([e.ids for e in batch])
        return [[3.0, 4.0] for _ in batch]

    embedder = BGEEmbedder(tokenizer, infer, batch_size=2, query_instruction="query ")
    assert embedder.embed_documents(["hello"] * 5) == [[0.6, 0.8]] * 5
    assert [len(batch) for batch in seen] == [2, 2, 1]
    assert seen[0][0] == tokenizer.backend.encode("hello").ids
    assert embedder.last_run["items"] == 5
    assert embedder.last_run["tokens"] == 15
    assert len(embedder.last_run["batch_seconds"]) == 3
    assert embedder.last_run["items_per_second"] > 0
    embedder.embed_queries(["hello"])
    assert seen[-1][0] == tokenizer.backend.encode("query hello").ids
    assert (
        QUERY_INSTRUCTION == "Represent this sentence for searching relevant passages: "
    )
    assert embedder.embed_documents([]) == []
    assert embedder.last_run["items"] == 0


def test_limit_includes_query_prefix_and_rejects_before_any_inference(tokenizer):
    seen = []
    embedder = BGEEmbedder(
        tokenizer, lambda batch: seen.append(batch), query_instruction="query "
    )
    assert tokenizer.count("hello " * 62) == 64
    with pytest.raises(ValueError, match="truncation"):
        embedder.embed_documents(["hello", "hello " * 63])
    assert seen == []
    with pytest.raises(ValueError, match="truncation"):
        embedder.embed_queries(["hello " * 62])
    assert seen == []


def test_embedding_disables_active_truncation_and_padding(tokenizer):
    tokenizer.backend.enable_truncation(max_length=3)
    tokenizer.backend.enable_padding(length=100)
    seen = []

    def infer(batch):
        seen.extend(len(e.ids) for e in batch)
        return [[1, 2] for _ in batch]

    embedder = BGEEmbedder(tokenizer, infer)
    embedder.embed_documents(["hello world"])
    assert seen == [4]
    assert embedder.last_run["max_input_tokens"] == 4
    assert embedder.last_run["token_limit_violations"] == 0
    with pytest.raises(ValueError, match="truncation"):
        embedder.embed_documents(["hello " * 100])


@pytest.mark.parametrize("texts", ["hello", [None], [""], [" \t"]])
def test_invalid_embedding_texts(tokenizer, texts):
    with pytest.raises((TypeError, ValueError)):
        BGEEmbedder(tokenizer, lambda batch: []).embed_documents(texts)


@pytest.mark.parametrize("size", [0, -1, True, 1.5])
def test_invalid_batch_size(tokenizer, size):
    with pytest.raises(ValueError):
        BGEEmbedder(tokenizer, lambda batch: [], batch_size=size)


def test_bad_inference_outputs(tokenizer):
    with pytest.raises(ValueError, match="row count"):
        BGEEmbedder(tokenizer, lambda batch: []).embed_documents(["hello"])
    with pytest.raises(ValueError, match="dimensions"):
        BGEEmbedder(tokenizer, lambda batch: [[1], [1, 2]]).embed_documents(
            ["hello", "world"]
        )
    with pytest.raises(ValueError):
        BGEEmbedder(tokenizer, lambda batch: [[0, 0]]).embed_documents(["hello"])


def test_metrics_denominators_macro_and_micro():
    a, b, c = (
        chunk("a", start=0, end=2),
        chunk("b", start=2, end=4),
        chunk("c", start=4, end=6),
    )
    cases = [
        RetrievalCase("doc", ((2, 4),), (SearchHit(a, 1), SearchHit(b, 0.5))),
        RetrievalCase(
            "doc",
            ((0, 2), (2, 4), (4, 6)),
            (SearchHit(a, 1), SearchHit(b, 0.5), SearchHit(c, 0)),
        ),
        RetrievalCase("doc", ((10, 12),), (SearchHit(a, 1),)),
        RetrievalCase("doc", (), (SearchHit(a, 1),)),
    ]
    result = retrieval_metrics(cases, [1, 2, 10])
    assert result["questions"] == 4
    assert result["answerable_questions"] == 3
    assert result["unanswerable_questions"] == 1
    assert result["answer_annotations"] == 5
    assert result["answerable_without_relevant_chunk_in_ranking"] == 1
    assert result["mrr"] == 0.5
    assert result["at_k"]["1"]["recall"] == pytest.approx(1 / 9)
    assert result["at_k"]["1"]["micro_annotation_recall"] == 0.2
    assert result["at_k"]["1"]["hit"] == pytest.approx(1 / 3)
    assert result["at_k"]["1"]["mrr"] == pytest.approx(1 / 3)
    assert result["at_k"]["2"]["recall"] == pytest.approx(5 / 9)
    assert result["at_k"]["2"]["hit"] == pytest.approx(2 / 3)
    assert result["at_k"]["2"]["mrr"] == 0.5


def test_partial_union_is_not_full_containment_and_duplicates_count():
    ranking = tuple(
        SearchHit(c, 0) for c in [chunk("a", end=2), chunk("b", start=2, end=4)]
    )
    result = retrieval_metrics(
        [RetrievalCase("doc", ((0, 4), (0, 2), (0, 2)), ranking)], [1]
    )
    assert result["at_k"]["1"]["recall"] == pytest.approx(2 / 3)


def test_zero_answer_denominators():
    for cases in [[], [RetrievalCase("doc", (), ())]]:
        result = retrieval_metrics(cases, [1])
        assert result["mrr"] is None
        assert all(value is None for value in result["at_k"]["1"].values())


@pytest.mark.parametrize("ks", [[], [0], [True], [-1]])
def test_invalid_metric_k(ks):
    with pytest.raises(ValueError):
        retrieval_metrics([], ks)


def test_metric_rejects_cross_contract_duplicate_and_invalid_spans():
    for case in [
        RetrievalCase("doc", (), (SearchHit(chunk("a", "other"), 1),)),
        RetrievalCase("doc", (), (SearchHit(chunk("a"), 1), SearchHit(chunk("a"), 1))),
        RetrievalCase("doc", ((0, 0),), ()),
    ]:
        with pytest.raises(ValueError):
            retrieval_metrics([case], [1])


def test_benchmark_offline_excludes_fit_and_held_out(tokenizer, monkeypatch, tmp_path):
    namespace = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "scripts/benchmark_retrieval.py")
    )

    class FakeBackend:
        def __init__(self, directory, device):
            self.tokenizer = tokenizer
            self.tokenizer.max_input_tokens = 512
            self.device = "cpu"
            self.artifact_sha256 = {"fixture": "0" * 64}
            self.torch = SimpleNamespace(get_num_threads=lambda: 1)

        def __call__(self, batch):
            return [[1, 2, 3] for _ in batch]

    globals_ = namespace["main"].__globals__
    monkeypatch.setitem(globals_, "TorchBGEBackend", FakeBackend)
    monkeypatch.setitem(globals_, "version", lambda name: "offline-fixture")
    dataset = tmp_path / "dataset.json"
    entries = []
    for title in ["doc-2", "doc-13", "doc-0", "doc-1"]:
        # Only doc-2/doc-13 are validation; other annotations/questions are poisoned.
        qas = (
            [
                {
                    "question": "question",
                    "answers": [{"answer_start": 0, "text": "secret"}],
                },
                {"question": "question", "answers": []},
            ]
            if title in ["doc-2", "doc-13"]
            else [
                {"question": None, "answers": [{"answer_start": -1, "text": "invalid"}]}
            ]
        )
        entries.append(
            {"title": title, "paragraphs": [{"context": "secret words", "qas": qas}]}
        )
    dataset.write_text(json.dumps({"data": entries}))
    output = tmp_path / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "--dataset",
            str(dataset),
            "--model-directory",
            str(tmp_path),
            "--output",
            str(output),
        ],
    )
    namespace["main"]()
    report = json.loads(output.read_text())
    assert report["partition"]["validation_contracts"] == 2
    assert report["metrics"]["answerable_questions"] == 2
    assert report["metrics"]["unanswerable_questions"] == 2
    assert report["metrics"]["at_k"]["1"]["recall"] == 1
    assert report["timing"]["documents"]["items"] == 2
    assert report["timing"]["queries"]["items"] == 4
    assert "secret" not in output.read_text()
    assert "doc-2" not in output.read_text()


@pytest.fixture
def offline_runtime(tokenizer, tmp_path, monkeypatch):
    import hashlib

    import clauselens.bge_runtime as runtime

    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"offline fixture")
    monkeypatch.setattr(
        runtime, "BGE_WEIGHTS_SHA256", hashlib.sha256(weights.read_bytes()).hexdigest()
    )
    monkeypatch.setattr(LocalTokenizer, "bge", classmethod(lambda cls, path: tokenizer))
    calls = {"synchronizations": 0, "mps_available": False}

    class Hidden:
        def __init__(self, rows):
            self.rows = rows

        def __getitem__(self, key):
            assert key == (slice(None), 0, slice(None))
            calls["cls_selected"] = True
            return self

        def cpu(self):
            return self

        def tolist(self):
            return [[3, 4] + [0] * 382 for _ in range(self.rows)]

    class Model:
        config = SimpleNamespace(max_position_embeddings=512, hidden_size=384)

        def to(self, **kwargs):
            calls["to"] = kwargs
            return self

        def eval(self):
            calls["eval"] = True
            return self

        def __call__(self, **inputs):
            calls["inputs"] = inputs
            return SimpleNamespace(last_hidden_state=Hidden(len(inputs["input_ids"])))

    class Context:
        def __enter__(self):
            pass

        def __exit__(self, *args):
            pass

    def synchronize():
        calls["synchronizations"] += 1

    fake_torch = SimpleNamespace(
        backends=SimpleNamespace(
            mps=SimpleNamespace(is_available=lambda: calls["mps_available"])
        ),
        mps=SimpleNamespace(synchronize=synchronize),
        float32="float32",
        long="long",
        tensor=lambda values, **kwargs: values,
        inference_mode=Context,
    )

    def load(path, **kwargs):
        calls["load"] = kwargs
        return Model()

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoModel=SimpleNamespace(from_pretrained=load)),
    )
    return runtime, tmp_path, calls


def test_offline_runtime_cls_padding_and_local_only(offline_runtime, tokenizer):
    runtime, directory, calls = offline_runtime
    backend = runtime.TorchBGEBackend(directory, device="cpu")
    output = BGEEmbedder(tokenizer, backend).embed_documents(["hello", "hello world"])
    assert calls["load"]["local_files_only"] is True
    assert calls["load"]["trust_remote_code"] is False
    assert calls["load"]["use_safetensors"] is True
    assert calls["inputs"]["attention_mask"] == [[1, 1, 1, 0], [1, 1, 1, 1]]
    assert calls["inputs"]["input_ids"][0] == [1, 3, 2, 0]
    assert calls["cls_selected"] and calls["eval"]
    assert len(output[0]) == 384
    assert output[0][:2] == [0.6, 0.8]
    assert calls["to"] == {"device": "cpu", "dtype": "float32"}


def test_offline_device_selection_and_synchronization(offline_runtime, tokenizer):
    runtime, directory, calls = offline_runtime
    assert runtime.TorchBGEBackend(directory).device == "cpu"
    with pytest.raises(ValueError, match="unavailable"):
        runtime.TorchBGEBackend(directory, device="mps")
    calls["mps_available"] = True
    backend = runtime.TorchBGEBackend(directory)
    assert backend.device == "mps"
    backend([tokenizer.backend.encode("hello")])
    assert calls["synchronizations"] == 2
    with pytest.raises(ValueError):
        runtime.TorchBGEBackend(directory, device="cuda")


def test_offline_runtime_weight_hash_and_input_limit(offline_runtime):
    runtime, directory, calls = offline_runtime
    backend = runtime.TorchBGEBackend(directory)
    with pytest.raises(ValueError, match="512"):
        backend([SimpleNamespace(ids=[1] * 513)])
    (directory / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="fingerprint"):
        runtime.TorchBGEBackend(directory)
