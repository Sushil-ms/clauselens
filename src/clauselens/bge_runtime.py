"""Optional local PyTorch runtime; no network access during inference."""

import hashlib
from pathlib import Path

from clauselens.tokenization import BGE_FILES, LocalTokenizer

# SHA-256 of model.safetensors from the same revision as BGE_FILES.
BGE_WEIGHTS_SHA256 = "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad"


class TorchBGEBackend:
    """Float32 CLS pooling on CPU or MPS; unavailable devices fail explicitly."""

    def __init__(self, directory: Path, *, device: str = "auto"):
        import torch
        from transformers import AutoModel

        self.tokenizer = LocalTokenizer.bge(directory)
        weight_path = directory / "model.safetensors"
        with weight_path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != BGE_WEIGHTS_SHA256:
                raise ValueError("BGE model weights fingerprint mismatch")
        if device not in ("auto", "cpu", "mps"):
            raise ValueError("device must be auto, cpu, or mps")
        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        if device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS is unavailable; select --device cpu")
        self.torch, self.device = torch, device
        self.model = (
            AutoModel.from_pretrained(
                directory,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                attn_implementation="eager",
            )
            .to(device=device, dtype=torch.float32)
            .eval()
        )
        if (
            self.model.config.max_position_embeddings != 512
            or self.model.config.hidden_size != 384
        ):
            raise ValueError("unexpected BGE model architecture")
        # The same verified tokenizer drives both chunking and inference.
        self.artifact_sha256 = {**BGE_FILES, "model.safetensors": BGE_WEIGHTS_SHA256}

    def synchronize(self):
        if self.device == "mps":
            self.torch.mps.synchronize()

    def __call__(self, encodings):
        torch = self.torch
        length = max(len(e.ids) for e in encodings)
        if length > 512:
            raise ValueError("model input exceeds 512 tokens")
        rows = {
            "input_ids": [e.ids + [0] * (length - len(e.ids)) for e in encodings],
            "attention_mask": [
                e.attention_mask + [0] * (length - len(e.ids)) for e in encodings
            ],
            "token_type_ids": [
                e.type_ids + [0] * (length - len(e.ids)) for e in encodings
            ],
        }
        inputs = {
            key: torch.tensor(value, device=self.device, dtype=torch.long)
            for key, value in rows.items()
        }
        self.synchronize()
        with torch.inference_mode():
            vectors = self.model(**inputs).last_hidden_state[:, 0, :].cpu().tolist()
        self.synchronize()
        return vectors
