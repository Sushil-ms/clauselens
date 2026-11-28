"""CUAD data loading, clause categories, and the contract-level train/test split."""

from __future__ import annotations

import hashlib
import json
from typing import TypedDict


class QA(TypedDict):
    id: str
    question: str
    answers: list[dict]


class Contract(TypedDict):
    title: str
    text: str
    qas: list[QA]


# ---------------------------------------------------------------------------
# Drill 1 — Load the file into a flat, typed shape
# ---------------------------------------------------------------------------
def load_contracts(path: str) -> list[Contract]:

        with open(path,encoding="utf-8") as f:
            raw=json.load(f)

        contracts:list[Contract]=[]

        for entry in raw["data"]:
            paragraphs=entry["paragraphs"]
            text="\n".join(p["context"] for p in paragraphs)
            qas=[qa for p in paragraphs for qa in p["qas"]]
            contracts.append({"title":entry["title"],"text":text,"qas":qas})
           
        return contracts
        



    # contracts: list[Contract] = []
    # for entry in raw["data"]:
    #     title = entry["title"]
    #     paragraphs = entry["paragraphs"]
    #     text = "\n".join(p["context"] for p in paragraphs)
    #     qas = [qa for p in paragraphs for qa in p["qas"]]
    #     contracts.append({"title": title, "text": text, "qas": qas})

    # return contracts



# ---------------------------------------------------------------------------
# Drill 2 — Which clause category is a question about?
# ---------------------------------------------------------------------------
def category_of(qa: QA) -> str:
    """Return the clause category, e.g. "Governing Law".

    Two sources of truth: the id ends with "__<Category>", and the question
    contains the category in double quotes. Use the id first, the question as a
    fallback (regex). Strip whitespace.
    """

    qa_id=qa["id"]
    if "__" in qa_id:
        return qa_id.split("__")[-1]

    return qa["question"].split('"')[1]






    return qa["id"].split("__")[-1].strip()






    



# ---------------------------------------------------------------------------
# Drill 6 — A leak-free, reproducible train/test split
# ---------------------------------------------------------------------------
def split_by_contract(
    contracts: list[Contract], test_fraction: float = 0.2
) -> tuple[list[Contract], list[Contract]]:
    """Split by CONTRACT (never by question), deterministically.

    Put a contract in test if int(sha256(title).hexdigest(), 16) % 100 < test_fraction * 100.
    Why by contract? If clauses from the same contract land in train and test,
    your fine-tuned model "remembers" the contract and your eval numbers lie.
    Why a hash, not random.shuffle? Same split on every machine, every run, forever.
    """

    train = []
    test = []
    for c in contracts:
        h = hashlib.sha256(c["title"].encode()).hexdigest()
        bucket = int(h, 16) % 100
        if bucket < test_fraction * 100:
            test.append(c)
        else:
            train.append(c)
    return train, test
