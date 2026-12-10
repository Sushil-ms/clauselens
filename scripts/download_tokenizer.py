"""Explicitly download and verify only the pinned BGE tokenizer/config files."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

from clauselens.bge_runtime import BGE_WEIGHTS_SHA256
from clauselens.tokenization import BGE_FILES, BGE_MODEL, BGE_REVISION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, default=Path("data/tokenizers/bge-small-en-v1.5")
    )
    parser.add_argument(
        "--with-weights",
        action="store_true",
        help="also download pinned safetensors for local embedding inference",
    )
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    files = {
        **BGE_FILES,
        **({"model.safetensors": BGE_WEIGHTS_SHA256} if args.with_weights else {}),
    }
    for filename, digest in files.items():
        with urlopen(
            f"https://huggingface.co/{BGE_MODEL}/resolve/{BGE_REVISION}/{filename}",
            timeout=60,
        ) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"artifact fingerprint mismatch: {filename}")
        (args.directory / filename).write_bytes(data)


if __name__ == "__main__":
    main()
