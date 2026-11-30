from clauselens.data import Contract, category_of, split_by_contract


def _contract(title: str) -> Contract:
    return {"title": title, "text": "", "qas": []}


TOY_CONTRACTS = [_contract(f"Toy_Contract_{i}") for i in range(50)]


def test_category_of_uses_id_suffix():
    qa = {
        "id": "AcmeCorp_Supply_Agreement__Governing Law",
        "question": "irrelevant",
        "answers": [],
    }
    assert category_of(qa) == "Governing Law"


def test_category_of_falls_back_to_quoted_question():
    qa = {
        "id": "weird_title_without_suffix",
        "question": 'Highlight the parts (if any) of this contract related to "Non-Compete" that ...',
        "answers": [],
    }
    assert category_of(qa) == "Non-Compete"


def test_split_is_deterministic():
    train1, test1 = split_by_contract(TOY_CONTRACTS)
    train2, test2 = split_by_contract(TOY_CONTRACTS)
    assert [c["title"] for c in train1] == [c["title"] for c in train2]
    assert [c["title"] for c in test1] == [c["title"] for c in test2]


def test_category_of_strips_whitespace():
    from_id = {"id": "X__ Governing Law ", "question": "", "answers": []}
    from_question = {
        "id": "no_suffix",
        "question": 'related to " Non-Compete " here',
        "answers": [],
    }

    assert category_of(from_id) == "Governing Law"
    assert category_of(from_question) == "Non-Compete"


def test_split_has_no_overlap_and_covers_every_contract():
    train, test = split_by_contract(TOY_CONTRACTS)
    train_titles = {c["title"] for c in train}
    test_titles = {c["title"] for c in test}

    assert train and test
    assert not train_titles & test_titles
    assert train_titles | test_titles == {c["title"] for c in TOY_CONTRACTS}
    assert len(train) + len(test) == len(TOY_CONTRACTS)
