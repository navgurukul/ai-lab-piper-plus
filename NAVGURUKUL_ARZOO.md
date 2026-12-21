# NavGurukul arzoo branch

The round 12 v2 front-end fixes as one branch on the NavGurukul fork
(arzoo-tts-training issues #10, #5, #6), now the round 14 front end.
Built on `hinglish` @ `9645bcb` — the exact commit the round 12 v2 kit
was trained and render-tested against — so nothing upstream moves.

## Commits

| Commit | What |
|---|---|
| `0125917a` | the round 12 v2 overlays as committed code (tag **r12v2**) — the ten files the kit applied over this fork |
| `840bface` | issue #5 word routing: three-way classifier (lexicon → ambiguous set → CMU → Hindi), neighbour vote for ambiguous words, lexicon grown from the corpus |
| `a9729f76` | issue #6 first step: `english.py` keeps the trailing space token of a segment (necessary, but not sufficient on its own — see below) |
| `2ffaf667` | issue #6 mechanism: `PiperEncoder(gap_token=...)` + `piper_train.preprocess --gap-token` turn the word-gap space into a real map symbol (id 7, `#`) |
| `72a85c58` | issue #5 v2: function-word lean + Hindi-question rule, six more corpus-verified ambiguous words |

## What changed, precisely

- **Routing (#5):** a Roman word now routes lexicon-first; words valid in
  both languages (`the`, `to`, `main`, ...) are *ambiguous* and are
  decided per line: Hindi function words (`ne`, `is`, `main`, `ko`,
  `se`, `to`) lean Hindi when the word on the left gives no
  English-content evidence ("sorry, main late ho gaya"); a line-start
  `is` in a Hindi question is `इस` ("Is sentence mein verb kahan hai?");
  everything else takes the vote of the nearest unambiguous neighbours
  (steps 1–3, ≥2 votes to break a tie).
- **Lexicon:** `data/hi_hinglish_words.json` grew from the 14,327-line
  main corpus + the trial fix's seed: 891 Hindi words, 25 ambiguous
  (provenance block inside the JSON; per-word review CSV at
  `data/hi_words_review.csv`; reproducible via
  `tools/grow_hinglish_lexicon.py`; `data/ambiguous_corpus_overrides.txt`
  pins the reviewed both-language words, including the six issue-#5
  additions `der`, `baar`, `hone`, `man`, `sun`, `ne`).
- **Gap (#6):** the phonemizer emits a space token between words, but
  the 202-symbol table has no word-boundary row, so the encoder dropped
  every one — in training too, which is why no round ever fed the model
  a word boundary (the `a9729f76` english.py fix alone changes nothing:
  the space still landed in the dropped pile). With `gap_token` set,
  each word-gap space becomes the map symbol `#` (id 7, the espeak
  word-boundary row — one of the 140 rows that never occur in the
  14,327 training lines, exactly as id 8 `[` did for pauses in round
  11). The table stays 202 symbols, so a fine-tune resumes from round
  12 v2; inference is opt-in, and the round 12 v2 model must never be
  given the gap id.

## Results

- Routing probe (`eval/g2p_lid_test.py --testset eval/routing_probe_v1.tsv`
  in arzoo-tts-training): **270/274 = 98.5%** (bar 98%; the old front end
  scores 262/274 = 95.6%). The four remaining misses are `use` ×2,
  `bus`, `pass` — words whose corpus lines are the English usages
  ("mobile data use ho raha hai", "bus stop", "boarding pass"), so
  flipping them would misread the training corpus.
- Routing gate (testset v1): **291/291 = 100.0%** (bar 98%; the vendored
  pre-branch fork scores 88.7%).
- Corpus gate (100-line sample): **293/293 = 100.0%** — no regression
  against the round 12 v2 reading.
- On the 14,327 training lines the round 14 front end gives different
  ids on **14,305 lines**: 11,056 differ only by the gap symbol
  (byte-identical once each gap id 7 and its pad 0 are removed) and
  3,249 also change routing (the #5 correction working on the corpus);
  22 lines are byte-identical. Gap coverage: 14,304 lines, 57,999
  id-7 symbols.
- Fork G2P test suite: 1419 passed, 104 skipped, 2 xfailed.

## Verify

```bash
cd src/python/g2p
python -m pytest -o addopts="" -q          # 1419 passed
```

Training-repo gates (from a clone of arzoo-tts-training, with this
branch checked out next to it):

```bash
git clone https://github.com/navgurukul/ai-lab-piper-plus.git ../piper-plus
git -C ../piper-plus checkout arzoo
.venv/Scripts/python eval/g2p_lid_test.py --testset eval/routing_probe_v1.tsv  # 270/274
.venv/Scripts/python eval/g2p_lid_test.py                                      # 291/291
.venv/Scripts/python eval/g2p_lid_test.py --testset eval/corpus_sample_v1_s100.tsv  # 293/293
```

The training repo's vendored copy (`tools/piper_plus_g2p/`,
@9645bcb + overlays) remains the fallback and still reproduces the
pre-branch numbers; `eval/arzoo_eval/g2p_stage.py` picks this branch up
automatically when it sits next to the repo.
