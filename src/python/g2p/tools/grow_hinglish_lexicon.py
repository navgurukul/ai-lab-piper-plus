#!/usr/bin/env python3
"""grow_hinglish_lexicon.py — data-driven growth of the Hinglish LID lexicon.

Issue #5 (arzoo-tts-training): the Hindi word list must grow from the
training corpus, not by hand.  This tool:

1. reads the corpus metadata (``id|text`` rows, no header),
2. counts every Roman word,
3. classifies each word the way the router will:

   * in the lexicon ....................... ``hi``
   * in the ambiguous set ................. ``amb``  (neighbour vote at runtime)
   * in the English CMU dictionary ........ ``en``
   * anything else ........................ ``hi``  (Hinglish default; words
     with count >= --min-count are added to the lexicon)

4. writes ``data/hi_hinglish_words.json`` (``words`` + ``ambiguous`` keys)
   and ``data/hi_words_review.csv`` — every Roman corpus word sorted by
   count, for review by a Hindi speaker.  The review decides which ``en``
   rows are really Hindi (add to ``words`` or ``ambiguous``) and which
   low-count tokens are corpus junk.

Seeds: the one-time fold of the frontend_fix1 experiment
(``data/seed_frontend_fix1/``) is merged in when ``--seed-dir`` points at it
(the default).  Seed words win over CMU; seed ambiguous words are voted on
by their neighbours at runtime.

Overrides: ``data/ambiguous_corpus_overrides.txt`` (one word per line)
holds corpus words the Hindi-speaker review has decided are valid in BOTH
languages (e.g. ``arzoo`` — the voice's name, read English in English
sentences).  They move from ``words`` to ``ambiguous`` so a re-run of this
tool converges to the same lexicon.

Usage:
  python grow_hinglish_lexicon.py /path/to/metadata.csv \
      [--min-count 2] [--out-json ...] [--out-review ...] [--seed-dir ...] \
      [--ambiguous-overrides ...]
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent  # .../g2p/tools
PKG_DATA = HERE.parent / "piper_plus_g2p" / "data"
SRC_PYTHON = HERE.parent.parent  # .../src/python

_RE_ROMAN_TOKEN = re.compile(r"[a-z']+")


def _load_word_list(path: Path) -> set[str]:
    """Load a whitespace-separated word list; ``#`` lines are comments."""
    out: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("#"):
            out.update(w.lower() for w in line.split())
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "metadata_csv", help="corpus metadata: one 'id|text' row per line, no header"
    )
    parser.add_argument(
        "--out-json", type=Path, default=PKG_DATA / "hi_hinglish_words.json"
    )
    parser.add_argument(
        "--out-review", type=Path, default=PKG_DATA / "hi_words_review.csv"
    )
    parser.add_argument(
        "--seed-dir",
        type=Path,
        default=PKG_DATA / "seed_frontend_fix1",
        help="one-time frontend_fix1 fold (hinglish_words_extra.txt + ambiguous.txt)",
    )
    parser.add_argument(
        "--min-count",
        type=int,
        default=2,
        help="corpus words with at least this count join the lexicon (non-CMU only)",
    )
    parser.add_argument(
        "--ambiguous-overrides",
        type=Path,
        default=PKG_DATA / "ambiguous_corpus_overrides.txt",
        help="corpus words reviewed as ambiguous (one per line)",
    )
    args = parser.parse_args(argv)

    sys.path.insert(0, str(SRC_PYTHON))
    from piper_plus_g2p.english import _get_g2p  # noqa: PLC0415

    counts: Counter[str] = Counter()
    rows = 0
    with open(args.metadata_csv, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("|", 1)
            if len(parts) != 2:
                continue
            rows += 1
            for tok in _RE_ROMAN_TOKEN.findall(parts[1].lower()):
                if "'" in tok:
                    continue  # contractions are unambiguous English
                counts[tok] += 1

    g2p = _get_g2p()
    if g2p is None:
        print(
            "ERROR: g2p_en is required (English CMU membership check).",
            file=sys.stderr,
        )
        return 2
    cmu = frozenset(g2p.cmu)

    if args.out_json.exists():
        current = json.loads(args.out_json.read_text(encoding="utf-8"))
        base_words = {str(w).lower() for w in current.get("words", [])}
        current_amb = {str(w).lower() for w in current.get("ambiguous", [])}
    else:
        current, base_words, current_amb = {}, set(), set()

    seed_words: set[str] = set()
    seed_amb: set[str] = set()
    if args.seed_dir is not None and args.seed_dir.is_dir():
        extra = args.seed_dir / "hinglish_words_extra.txt"
        amb = args.seed_dir / "ambiguous.txt"
        if extra.exists():
            seed_words |= _load_word_list(extra)
        if amb.exists():
            seed_amb |= _load_word_list(amb)

    overrides: set[str] = set()
    if args.ambiguous_overrides is not None and args.ambiguous_overrides.exists():
        overrides |= _load_word_list(args.ambiguous_overrides)

    ambiguous = current_amb | seed_amb | overrides
    words = (base_words | seed_words) - ambiguous

    added = {
        w
        for w, c in counts.items()
        if c >= args.min_count
        and w not in cmu
        and w not in ambiguous
        and w not in words
    }
    words |= added

    def verdict(w: str) -> str:
        if w in words:
            return "hi"
        if w in ambiguous:
            return "amb"
        if w in cmu:
            return "en"
        return "hi-fallback"

    data = {
        "schema_version": 1,
        "description": (
            "Latin-script Hindi / Hinglish lexicon for word-level LID. Exact "
            "lowercase match wins over CMU English. Words in the ambiguous list "
            "are decided by their nearest unambiguous neighbours. Grown from the "
            "training corpus by tools/grow_hinglish_lexicon.py; see "
            "hi_words_review.csv for the review by a Hindi speaker."
        ),
        "provenance": {
            "generator": "tools/grow_hinglish_lexicon.py",
            "corpus": Path(args.metadata_csv).name,
            "corpus_rows": rows,
            "distinct_roman_words": len(counts),
            "seed_dir": (
                str(args.seed_dir.relative_to(PKG_DATA)) if args.seed_dir else None
            ),
            "ambiguous_overrides": (
                str(args.ambiguous_overrides.relative_to(PKG_DATA))
                if args.ambiguous_overrides
                else None
            ),
            "min_count": args.min_count,
            "generated": datetime.date.today().isoformat(),
        },
        "words": sorted(words),
        "ambiguous": sorted(ambiguous),
    }
    args.out_json.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    with open(args.out_review, "w", encoding="utf-8", newline="") as f:
        w_csv = csv.writer(f)
        w_csv.writerow(["word", "count", "in_cmu", "verdict"])
        for w, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            w_csv.writerow([w, c, "yes" if w in cmu else "no", verdict(w)])

    print("rows read ......... %d" % rows)
    print("distinct words .... %d" % len(counts))
    print(
        "lexicon before .... %d words, %d ambiguous" % (len(base_words), len(current_amb))
    )
    print("seed fold ......... +%d words, +%d ambiguous" % (len(seed_words), len(seed_amb)))
    print(
        "added from corpus . %d (non-CMU, count >= %d)" % (len(added), args.min_count)
    )
    print("lexicon now ....... %d words, %d ambiguous" % (len(words), len(ambiguous)))
    print("wrote %s" % args.out_json)
    print("wrote %s" % args.out_review)
    print(
        "\ntop 10 corpus words: %s"
        % ", ".join("%s=%s" % (w, verdict(w)) for w, _ in counts.most_common(10))
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
