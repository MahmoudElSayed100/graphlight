from graphlight.ingest.extract import Mention
from graphlight.resolve import compatible_people, resolve

from .conftest import FakeLLM


def mentions(*items):
    return [Mention(name, kind, "c", doc) for name, kind, doc in items]


def names(entities):
    return sorted(e.name for e in entities)


def test_merges_variants_of_one_person(embedder):
    entities, mapping, log = resolve(mentions(
        ("Alan Turing", "PERSON", "d1"), ("Turing", "PERSON", "d1"),
        ("A. M. Turing", "PERSON", "d2"), ("Alan M. Turing", "PERSON", "d2"),
        ("Sir Alan Turing", "PERSON", "d3"),
    ), embedder, llm=FakeLLM(lambda **_: {"same": True}))
    assert len(entities) == 1
    assert len({mapping[k] for k in mapping}) == 1
    assert {r.reason for r in log} >= {"initials", "surname_in_document"}


def test_never_joins_different_people(embedder):
    llm = FakeLLM(lambda **_: {"same": True})  # even a model that always says yes
    people = ("John Backus", "John Bardeen", "Ada Lovelace", "Charles Babbage",
              "Henry Babbage", "Kathleen Booth", "Andrew Booth")
    entities, _, _ = resolve(mentions(*[(p, "PERSON", "d") for p in people]), embedder, llm)
    assert names(entities) == sorted(people)


def test_ambiguous_surname_stays_separate(embedder):
    entities, mapping, _ = resolve(mentions(
        ("Charles Babbage", "PERSON", "d1"), ("Henry Babbage", "PERSON", "d2"),
        ("Babbage", "PERSON", "d3"),
    ), embedder)
    assert len(entities) == 3


def test_surname_follows_the_document(embedder):
    _, mapping, _ = resolve(mentions(
        ("Andrew Booth", "PERSON", "d1"), ("Booth", "PERSON", "d1"),
        ("Kathleen Booth", "PERSON", "d2"), ("Booth", "PERSON", "d2"),
    ), embedder)
    assert mapping[("d1", "Booth")] in {mapping[("d1", "Andrew Booth")],
                                        mapping[("d2", "Kathleen Booth")]}


def test_person_and_award_stay_apart(embedder):
    entities, _, _ = resolve(mentions(
        ("Alan Turing", "PERSON", "d"), ("Turing Award", "AWARD", "d"), ("Turing", "PERSON", "d"),
    ), embedder)
    assert names(entities) == ["Alan Turing", "Turing Award"]


def test_initials():
    assert compatible_people("a m turing", "alan turing")
    assert not compatible_people("j turing", "alan turing")
