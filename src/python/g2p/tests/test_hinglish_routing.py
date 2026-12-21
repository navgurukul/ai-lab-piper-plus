"""Issue #5 / #6: Hinglish word routing (grown lexicon + neighbour vote)
and the word gap at English -> Hindi switches.

testset_v1.tsv is vendored from the training repo (eval/testset_v1.tsv);
{braces} mark English words, the rest are Hindi.  The strict parity test
mirrors eval/g2p_lid_test.py: names/num/hi_deva/deva_en are skipped.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

from piper_plus_g2p.hindi import classify_latin_word, split_latin_hinglish_runs
from piper_plus_g2p.multilingual import MultilingualPhonemizer
from tests.conftest import requires_en

TESTSET = Path(__file__).resolve().parent / "data" / "testset_v1.tsv"
SKIP_CATEGORIES = frozenset({"names", "num", "hi_deva", "deva_en"})

LANGS = ["ja", "en", "zh", "es", "fr", "pt", "hinglish"]


def _gold_tags(gold: str) -> list[tuple[str, str]]:
    out, lang = [], "hi"
    for tok in re.findall(r"\{|\}|[^\s{}]+", gold):
        if tok == "{":
            lang = "en"
        elif tok == "}":
            lang = "hi"
        else:
            out.append((tok.lower().replace("'", ""), lang))
    return out


def _phonemizer() -> MultilingualPhonemizer:
    return MultilingualPhonemizer(list(LANGS), default_latin_language="en")


class TestThreeWayClassify:
    def test_ambiguous_words(self):
        for w in (
            "the",
            "to",
            "main",
            "is",
            "do",
            "so",
            "me",
            "in",
            "on",
            "an",
            "us",
            "hi",
            "bat",
            "mat",
            "rate",
            "ride",
            "door",
            "dam",
            "arzoo",
        ):
            assert classify_latin_word(w) == "amb", w

    def test_hindi_words_beat_cmu(self):
        # All of these sit in the English CMU dictionary; the lexicon must
        # win (frontend_fix1 seed fold + corpus growth).
        for w in (
            "ko",
            "kal",
            "ek",
            "jab",
            "lo",
            "lena",
            "pooch",
            "wala",
            "kahan",
            "jaakar",
            "seekhenge",
            "karni",
        ):
            assert classify_latin_word(w) == "hi", w

    @requires_en
    def test_english_words_stay_english(self):
        for w in (
            "asynchronous",
            "function",
            "order",
            "dispatch",
            "notebook",
            "school",
            "delicious",
            "spelling",
        ):
            assert classify_latin_word(w) == "en", w


class TestNeighbourVote:
    def test_garden_jaakar_runs(self):
        assert split_latin_hinglish_runs("garden jaakar") == [
            ("en", "garden "),
            ("hi", "jaakar"),
        ]

    def test_the_follows_its_neighbours(self):
        assert split_latin_hinglish_runs("tum the kahan") == [("hi", "tum the kahan")]
        assert split_latin_hinglish_runs("the garden") == [("en", "the garden")]

    @requires_en
    def test_english_sentence_wins_every_vote(self):
        # the / is / on / mat / door are all ambiguous; the English
        # neighbours must win every vote (testset en03).
        runs = split_latin_hinglish_runs(
            "The cat is sitting on the mat near the door."
        )
        assert all(lang == "en" for lang, _ in runs), runs

    @requires_en
    def test_hindi_sentence_wins_every_vote(self):
        # "is" is ambiguous but sits between Hindi words (testset mx03/mx10).
        runs = split_latin_hinglish_runs(
            "Chalo, ab is sentence ko English mein bolo."
        )
        assert runs[0] == ("hi", "Chalo, ab is "), runs
        runs = split_latin_hinglish_runs("Is game mein tumhe sahi spelling choose karni hai.")
        assert runs[0] == ("hi", "Is "), runs


@requires_en
def test_testset_v1_routing_matches_gold():
    """Every scored word of the vendored testset routes to its gold language."""
    phon = _phonemizer()
    rows = list(csv.DictReader(TESTSET.open(encoding="utf-8"), delimiter="\t"))
    assert len(rows) == 61, "vendored testset must stay in sync with eval/testset_v1.tsv"
    misses = []
    total = 0
    for r in rows:
        if r["category"] in SKIP_CATEGORIES:
            continue
        got_seq = []
        for seg in phon.segment_text(r["text"]):
            lang = "en" if seg["language"] == "en" else "hi"
            got_seq += [
                (w.lower().replace("'", ""), lang)
                for w in re.findall(r"[A-Za-z']+", seg["text"])
            ]
        want_seq = [
            (w, l) for w, l in _gold_tags(r["gold"]) if re.fullmatch(r"[a-z']+", w)
        ]
        if [w for w, _ in got_seq] != [w for w, _ in want_seq]:
            gi = iter(got_seq)
            got_seq = [
                next((g for g in gi if g[0] == w), (w, "?")) for w, _ in want_seq
            ]
        for (word, want), (_, got) in zip(want_seq, got_seq):
            total += 1
            if got != want:
                misses.append((r["id"], word, want, got))
    assert total == 291
    assert not misses, "routing misses: %s" % misses
