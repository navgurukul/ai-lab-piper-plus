# NavGurukul arzoo branch

The round 12 v2 front-end fixes as one branch on the NavGurukul fork
(arzoo-tts-training issues #10, #5, #6). Built on `hinglish` @ `9645bcb`
— the exact commit the round 12 v2 kit was trained and render-tested
against — so nothing upstream moves.

## Commits

| Commit | What |
|---|---|
| `0125917a` | the round 12 v2 overlays as committed code (tag **r12v2**) — the five files that were applied over this fork at render time |
| `840bface` | issue #5 word routing: three-way classifier (lexicon → ambiguous set → CMU → Hindi), neighbour vote for ambiguous words, lexicon grown from the corpus |
| `a9729f76` | issue #6 word gap: a segment that ends in whitespace keeps its trailing gap token |

## What changed, precisely

- **Routing (#5):** a Roman word now routes lexicon-first; words valid in
  both languages (`the`, `to`, `main`, ...) are *ambiguous* and take the
  vote of their unambiguous neighbours in the line, so an English
  sentence wins every vote and a Hindi sentence wins every vote.
- **Lexicon:** `data/hi_hinglish_words.json` grew from the 14,327-line
  main corpus + the trial fix's seed: 891 Hindi words, 19 ambiguous
  (provenance block inside the JSON; per-word review CSV at
  `data/hi_words_review.csv`; reproducible via
  `tools/grow_hinglish_lexicon.py`; `data/ambiguous_corpus_overrides.txt`
  pins the reviewed both-language words).
- **Gap (#6):** when text ends in whitespace, `english.py` emits a
  trailing gap token; `_segment_text_multilingual` absorbs trailing
  whitespace into the preceding segment. "garden jaakar" now reaches the
  model as two words (`ɡˈɑːɹdən dʒɑkər`).

## Results

- Routing gate (`eval/g2p_lid_test.py` in arzoo-tts-training, testset
  v1): **291/291 = 100.0%** (bar 98%; the vendored pre-branch fork scores
  88.7%).
- On a 100-line corpus-vs-model comparison from the team's internal
  evaluation, the round 12 v2 kit misroutes 18 words; this branch fixes
  **all 18, 0 regressions**.
- Phoneme ids are unchanged for every line that already routed
  correctly: tag `r12v2` is byte-identical to the shipped kit on a
  20-row corpus sample; the only diffs from the kit are the intended
  routing and gap fixes.
- Fork G2P test suite: 1419 passed, 104 skipped, 2 xfailed.

## Verify

```bash
cd src/python/g2p
python -m pytest -o addopts="" -q          # 1419 passed
```

Training-repo gate (from a clone of arzoo-tts-training, with this branch
checked out next to it):

```bash
git clone https://github.com/navgurukul/ai-lab-piper-plus.git ../piper-plus
git -C ../piper-plus checkout arzoo
.venv/Scripts/python eval/g2p_lid_test.py   # expects 291/291, bar 98%
```

The training repo's vendored copy (`tools/piper_plus_g2p/`,
@9645bcb + overlays) remains the fallback and still reproduces the
pre-branch numbers; `eval/arzoo_eval/g2p_stage.py` picks this branch up
automatically when it sits next to the repo.
