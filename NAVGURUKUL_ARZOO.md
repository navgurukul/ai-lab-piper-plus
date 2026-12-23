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
- **Routing overrides (the 252-word table):** the training repo's
  `data/fork_routing_overrides.tsv` (PR #52) lists the 252 words the
  fork at `ca19f93c` still classed differently from a word table of the
  whole training text — 4,221 of 94,912 word uses (4.4%), touching
  2,737 corpus lines. The table wins: 128 table-Hindi words (2,305
  uses) join the Hindi lexicon; 106 table-English words (1,495 uses)
  join a NEW `data/en_override_words.json` that is looked up BEFORE the
  Hindi lexicon, the ambiguous vote and the CMU/default fallback (so
  `otp`, `pincode`, `wifi`, `google` can never fall to Hindi again, and
  `nau`, `dalo`, `das`, `hu`, `le` can never fall to English); 18
  context words (421 uses, e.g. `band`, `sir`, `bus`) join the
  ambiguous set. Six words move out of ambiguous into Hindi (`arzoo`,
  `baar`, `der`, `hone`, `man`, `ne`), four into English (`an`, `on`,
  `rate`, `ride`). Reproducible via `tools/build_fork_override_lists.py`
  (table path as argument; idempotent).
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

- Routing probe v1 (`eval/g2p_lid_test.py --testset eval/routing_probe_v1.tsv`
  in arzoo-tts-training): **273/274 = 99.6%** (bar 98%; 270/274 before
  the overrides; the old front end scores 262/274 = 95.6%). The one
  remaining miss is `tab` — the table marks it English over its 12
  corpus uses, so the gate's hand tag (which reads it as तब) predates
  the table.
- Routing probe v2: **273/287 = 95.1%** (269/287 before the overrides).
  Every remaining miss is either a hand tag that predates the table
  (`bat`, `door`, `log`, `pal`, `to` are Hindi words the table leaves
  alone; `tab` is table-English), an ambiguous vote (`bus`, `sir`), or a
  word the table does not touch (`dal`, `do`, `is`).
- Routing gate (testset v1): **290/291 = 99.7%** (bar 98%; 291/291
  before the overrides; the vendored pre-branch fork scores 88.7%). The
  one miss is `arzoo` — now table-Hindi (आरज़ू, 87 corpus uses, the
  name as the corpus says it); the gate's hand tag predates the table.
- Corpus gate (300-line sample, the round 14 held-out): **908/930 =
  97.6%** (100-line sample 283/293; both 100.0% before the overrides).
  Every flagged word is now table-correct: `otp`, `wifi`, `google`,
  `gps`, `bluetooth`, `upload`, `twitter`, `podcast` read English; `hu`,
  `le`, `ja`, `der`, `beech`, `bacha`, `alexa`, `mod` read Hindi; `band`
  and `is` are ambiguous votes. The gate's hand tags predate the table.
- On the 14,327 training lines the round 14 front end gives different
  ids on **14,305 lines**: 10,019 differ only by the gap symbol
  (byte-identical once each gap id 7 and its pad 0 are removed) and
  4,286 also change routing (3,249 before the overrides — they move
  1,037 more lines onto the table's reading on top of the #5
  correction); 22 lines are byte-identical. Gap coverage: 14,304 lines,
  57,999 id-7 symbols (unchanged — the overrides never touch word
  boundaries).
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
python src/python/g2p/tools/build_fork_override_lists.py ../arzoo-tts-training/data/fork_routing_overrides.tsv  # "already applied"
.venv/Scripts/python eval/g2p_lid_test.py --testset eval/routing_probe_v1.tsv  # 273/274
.venv/Scripts/python eval/g2p_lid_test.py --testset eval/routing_probe_v2.tsv  # 273/287
.venv/Scripts/python eval/g2p_lid_test.py                                      # 290/291
.venv/Scripts/python eval/g2p_lid_test.py --testset eval/corpus_sample_v1.tsv  # 908/930
.venv/Scripts/python eval/g2p_lid_test.py --testset eval/corpus_sample_v1_s100.tsv  # 283/293
```

The training repo's vendored copy (`tools/piper_plus_g2p/`,
@9645bcb + overlays) remains the fallback and still reproduces the
pre-branch numbers; `eval/arzoo_eval/g2p_stage.py` picks this branch up
automatically when it sits next to the repo.
