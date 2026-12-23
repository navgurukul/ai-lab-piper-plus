#!/usr/bin/env python3
"""build_fork_override_lists.py — apply the training-text word-table
overrides to the fork's routing lexicons (Issue #5 follow-up, PR #52).

Reads the fork-overrides table
(``word<TAB>deva<TAB>should_be<TAB>fork_says<TAB>uses``) published by
arzoo-tts-training PR #52 as ``data/fork_routing_overrides.tsv`` — the
252 words the fork classed differently from a word table of the whole
14,327-line training text (4,221 of 94,912 word uses, 2,737 corpus
lines) — and folds the verdicts in:

  * ``should_be=hi``  -> ``hi_hinglish_words.json`` "words" (the router's
    Hindi lexicon)
  * ``should_be=en``  -> a NEW ``en_override_words.json`` that
    ``classify_latin_word`` looks up BEFORE the Hindi lexicon, the
    ambiguous vote and the CMU/default fallback
  * ``should_be=amb`` -> the ambiguous set (neighbour vote at runtime);
    any table word that was ambiguous but is now hi or en moves out of it

Word matching in the fork is exact lowercase on [A-Za-z]+ tokens, so
table forms are normalized the same way (the two quoted rows
'movie'/'music' lose their quotes).

Idempotent: a re-run against the same table verifies the files already
match and exits without writing.  (Re-running ``grow_hinglish_lexicon.py``
afterwards REWRITES both lexicons and drops the override state — re-grow
first, then apply this table again.)

Usage:
  python build_fork_override_lists.py /path/to/fork_routing_overrides.tsv
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent  # .../g2p/tools
PKG_DATA = HERE.parent / "piper_plus_g2p" / "data"
LEXICON = PKG_DATA / "hi_hinglish_words.json"
EN_OVERRIDES = PKG_DATA / "en_override_words.json"


def norm(word: str) -> str:
    w = word.strip("'\"‘’“”").lower()
    if not re.fullmatch(r"[a-z]+", w):
        raise SystemExit(f"table word {word!r} normalizes to {w!r}")
    return w


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("table", help="path to data/fork_routing_overrides.tsv "
                                  "(arzoo-tts-training PR #52)")
    args = ap.parse_args()

    rows = list(csv.DictReader(
        Path(args.table).read_text(encoding="utf-8").splitlines(),
        delimiter="\t"))
    assert len(rows) == 252, len(rows)
    hi_set = {norm(r["word"]) for r in rows if r["should_be"] == "hi"}
    en_set = {norm(r["word"]) for r in rows if r["should_be"] == "en"}
    amb_set = {norm(r["word"]) for r in rows if r["should_be"] == "amb"}
    assert len(hi_set) == 128 and len(en_set) == 106 and len(amb_set) == 18, \
        (len(hi_set), len(en_set), len(amb_set))
    assert len(hi_set | en_set | amb_set) == 252, "normalization collision"

    lex = json.loads(LEXICON.read_text(encoding="utf-8"))
    words = {w.lower().strip() for w in lex["words"]}
    ambiguous = {w.lower().strip() for w in lex["ambiguous"]}

    new_ambiguous = (ambiguous - hi_set - en_set) | amb_set
    en_lex = {
        "schema_version": 1,
        "description": (
            "English-override lexicon for word-level LID. Exact lowercase "
            "match wins BEFORE the Hindi lexicon, the ambiguous vote and "
            "the CMU/default fallback: these are words the training-text "
            "word table marks English that the fork used to read as "
            "Hindi or ambiguous (data/fork_routing_overrides.tsv, PR #52)."
        ),
        "provenance": {
            "source": "data/fork_routing_overrides.tsv (PR #52)",
            "date": "2026-12-22",
            "count": len(en_set),
        },
        "words": sorted(en_set),
    }

    already = "routing_overrides" in lex.get("provenance", {}) \
        and EN_OVERRIDES.exists()
    if already:
        on_disk_en = json.loads(EN_OVERRIDES.read_text(encoding="utf-8"))
        ok = (hi_set <= words
              and set(on_disk_en.get("words", [])) == en_set
              and ambiguous == new_ambiguous
              and not (hi_set & en_set))
        if ok:
            print("already applied: hi 128/en 106/amb 18 verified, "
                  "no writes")
            return 0
        raise SystemExit("override state on disk does not match the table "
                         "(re-grow the lexicon, then re-apply)")

    assert not (hi_set & words), f"hi words already in words: {hi_set & words}"
    to_words = hi_set - words
    to_amb = amb_set - ambiguous
    from_amb_to_words = hi_set & ambiguous
    from_amb_to_en = en_set & ambiguous

    lex["words"] = lex["words"] + sorted(to_words)
    lex["ambiguous"] = sorted(new_ambiguous)
    lex["description"] = (
        lex["description"].rstrip()
        + " 2026-12-22: +128 words, +18 ambiguous from the word-table "
        "overrides (data/fork_routing_overrides.tsv, PR #52)."
    )
    lex["provenance"]["routing_overrides"] = (
        "data/fork_routing_overrides.tsv (PR #52), applied 2026-12-22"
    )
    LEXICON.write_text(json.dumps(lex, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
    EN_OVERRIDES.write_text(
        json.dumps(en_lex, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")

    print(f"hi -> words:        {len(to_words)} added "
          f"({len(from_amb_to_words)} moved out of ambiguous: "
          f"{sorted(from_amb_to_words)})")
    print(f"en -> en-overrides: {len(en_set)} "
          f"({len(from_amb_to_en)} moved out of ambiguous: "
          f"{sorted(from_amb_to_en)})")
    print(f"amb -> ambiguous:   {len(to_amb)} added: {sorted(to_amb)}")
    print(f"words: {len(lex['words'])} (was {len(words)})")
    print(f"ambiguous: {len(lex['ambiguous'])} (was {len(ambiguous)})")
    print(f"wrote {LEXICON.name} and {EN_OVERRIDES.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
