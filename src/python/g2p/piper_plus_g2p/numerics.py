"""Numerics/time/currency expansion for the round-11 inference path.

The fork's Hinglish G2P drops every non-alphabetic span (hindi.py
``split_latin_hinglish_runs`` only phonemizes ``isalpha()`` parts), so
digits, ``Rs``, and ``₹`` produce NO phones — a trained-in silence
(585/14,327 corpus rows contain digits whose audio spoke the number
while the label dropped it).  This module expands numerics to words
BEFORE the G2P sees the text.

Everything here is corpus-consistent (counts from texts_arzoo_14327.jsonl):

  * "subah saat baje" spelled-out pattern exists in the corpus (87 "baje",
    114 "minute" rows); "bajkar" NEVER appears -> times expand as
    "<prefix> X baje [Y minute]", never "bajkar".
  * rupaye (58) / rupees (64) / percent (39) / OTP (104) are well covered.
  * lakh/crore (0), dopahar (1), paise (4) are the correct words but have
    thin acoustic coverage -> r12 dataset must add them (see
    Round12_Numerics_Addendum.md in this folder).
  * Bare "AM"/"PM" tokens appear in 106/47 corpus rows and are phonemized
    as-is by the English G2P -> English sentences keep "AM"/"PM" untouched.
  * Hindi 0-99 spellings match the 2026-11-20 shipped fix (ear-approved).

Language routing: sentences with unambiguous Hindi function words
("hai", "ka", "ko", "subah", "baje", ...) expand numbers in Romanized
Hindi; otherwise in English.  Matches the r11 corpus's two styles.

Fixes over the 2026-11-20 inline version:
  * "3rd" no longer becomes "teenrd" (ordinal suffix stripped).
  * "Rs 2,450" / "14,580" (Indian comma grouping) expand as one number.
  * lakh/crore scales added to hi_num().
  * Times (12h/24h), currency (Rs/₹/$), OTP/PIN digit-by-digit, and
    6+ digit account/phone numbers handled.
  * Decimal fractions expand digit-by-digit so leading zeros survive
    ("3.05" -> "teen point shunya paanch").

Zero dependencies.  ``normalize_numbers`` is kept as an alias so the
existing generate_v11.py / render_test12.py call sites work unchanged.
"""

import re

# ---------------------------------------------------------------------------
# 0-99 tables (2026-11-20 shipped spellings — ear-approved, do not edit
# without re-checking against the corpus and ears)
# ---------------------------------------------------------------------------

_HI_0_99 = (
    "shunya ek do teen chaar paanch chhe saat aath nau das "
    "gyaarah baarah terah chaudah pandrah solah satrah atharah unnees "
    "bees ikkis baais teis chaubis pachees chhabbis sattais atthais untees "
    "tees iktees battis taintees chauntees paintis chhattis saintees adtees untaalees "
    "chaalis iktaalees bayaalees taintaalees chauvaalees paintalees "
    "chhiyaalees saintaalees adtaalees unchas "
    "pachaas ikyaavan baavan tirpan chauvan pachpan chhappan "
    "sattaavan atthaavan unsath "
    "saath iksaath baasaath tirsaath chausaath painsath chhiyaasaath "
    "sadsath adsaath unhattar "
    "sattar ikhattar bahattar tihattar chauhattar pachhattar "
    "chhihattar sathattar athhattar unaasi "
    "assi ikkyaasi bayaasi tiraasi chauraasi pachaasi chhiyaasi "
    "sataasi athaasi navaasi "
    "nabbe ikyaanve baanve tiraanve chauraanve pachaanve chhiyaanve "
    "sataanve athaanve ninyaanve"
).split()

_EN_0_19 = (
    "zero one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen"
).split()

_EN_TENS = {
    20: "twenty", 30: "thirty", 40: "forty", 50: "fifty",
    60: "sixty", 70: "seventy", 80: "eighty", 90: "ninety",
}


def hi_num(n: int) -> str:
    """Integer to Romanized Hindi words (Indian scale: sau/hazaar/lakh/crore)."""
    if n < 0:
        return "minus " + hi_num(-n)
    if n < 100:
        return _HI_0_99[n]
    if n < 1000:
        h, r = divmod(n, 100)
        s = _HI_0_99[h] + " sau"
        return s if r == 0 else s + " " + hi_num(r)
    if n < 100_000:
        th, r = divmod(n, 1000)
        s = hi_num(th) + " hazaar"
        return s if r == 0 else s + " " + hi_num(r)
    if n < 10_000_000:
        l, r = divmod(n, 100_000)
        s = hi_num(l) + " lakh"
        return s if r == 0 else s + " " + hi_num(r)
    c, r = divmod(n, 10_000_000)
    s = hi_num(c) + " crore"
    return s if r == 0 else s + " " + hi_num(r)


def en_num(n: int) -> str:
    """Integer to English words (Western scale)."""
    if n < 0:
        return "minus " + en_num(-n)
    if n < 20:
        return _EN_0_19[n]
    if n < 100:
        t, r = divmod(n, 10)
        s = _EN_TENS[t * 10]
        return s if r == 0 else s + " " + _EN_0_19[r]
    if n < 1000:
        h, r = divmod(n, 100)
        s = _EN_0_19[h] + " hundred"
        return s if r == 0 else s + " " + en_num(r)
    for unit, name in ((10**9, "billion"), (10**6, "million"),
                       (1000, "thousand")):
        if n >= unit:
            u, r = divmod(n, unit)
            s = en_num(u) + " " + name
            return s if r == 0 else s + " " + en_num(r)
    return en_num(n)


def _digits_hi(digits: str) -> str:
    return " ".join(_HI_0_99[int(d)] for d in digits)


def _digits_en(digits: str) -> str:
    return " ".join(_EN_0_19[int(d)] for d in digits)


# ---------------------------------------------------------------------------
# Language routing
# ---------------------------------------------------------------------------

# Unambiguous Hindi function words.  Deliberately excludes words that are
# also common English ("do", "so", "to", "me", "he") — a wrong hi-routing
# on a pure-English sentence is worse than a missed one.
_HINDI_MARKERS = frozenset((
    "hai", "hain", "ka", "ki", "ke", "ko", "kya", "nahi", "nahin",
    "mein", "se", "par", "aur", "yeh", "woh", "hum", "aap", "aapka",
    "aapki", "aapke", "aapko", "tum", "mujhe", "tujhe", "karo", "karna",
    "karein", "chahiye", "hoga", "hogi", "hoon", "subah", "shaam",
    "raat", "dopahar", "baje", "rupaye", "abhi", "kal", "aaj", "zara",
    "kripya", "theek", "achha", "bahut", "mera", "meri", "hamara",
    "ismein", "usmein", "lagao", "bolo", "suno", "chalo", "ruko",
    "milega", "milegi",
))


def _lang(text: str) -> str:
    words = set(re.findall(r"[a-z]+", text.lower()))
    return "hi" if words & _HINDI_MARKERS else "en"


# ---------------------------------------------------------------------------
# Time
# ---------------------------------------------------------------------------

# (hour, period) -> Hindi day-part prefix.  12h clock; AM/PM from the text.
def _hi_daypart(hour12: int, period: str) -> str:
    if period == "AM":
        return "raat" if hour12 == 12 or hour12 < 4 else "subah"
    return ("dopahar" if hour12 == 12 or hour12 < 4
            else "shaam" if hour12 < 8 else "raat")


def _time_hi(hour12: int, minute: int, period: str) -> str:
    s = f"{_hi_daypart(hour12, period)} {hi_num(hour12)} baje"
    return s if minute == 0 else s + f" {hi_num(minute)} minute"


def _time_en(hour12: int, minute: int, period: str) -> str:
    if minute == 0:
        return f"{en_num(hour12)} {period}"
    if minute < 10:
        return f"{en_num(hour12)} oh {en_num(minute)} {period}"
    return f"{en_num(hour12)} {en_num(minute)} {period}"


def _expand_time(match: re.Match, lang: str) -> str:
    hour, minute = int(match.group("h")), int(match.group("m"))
    period = match.group("p")
    written = match.group("d")  # daypart word already in the text
    if period is None:  # bare H:MM — guess 24h
        if hour > 12:
            period, hour = "PM", hour - 12
        else:
            period, hour = "AM", hour
    else:
        period = period.upper().replace(".", "").rstrip("M") + "M"
        if hour > 12:  # "18:30 PM" — treat as 24h
            hour -= 12
    hour = hour if hour != 0 else 12
    if lang == "hi":
        prefix = written if written else _hi_daypart(hour, period)
        s = f"{prefix} {hi_num(hour)} baje"
        return s if minute == 0 else s + f" {hi_num(minute)} minute"
    return _time_en(hour, minute, period)


# Bare "7 AM" / "5 pm" / "4 p.m." (no colon).
def _expand_bare_time(match: re.Match, lang: str) -> str:
    hour = int(match.group("h"))
    period = match.group("p").upper().replace(".", "").rstrip("M") + "M"
    hour = hour if hour != 0 else 12
    if lang == "hi":
        prefix = match.group("d") or _hi_daypart(hour, period)
        return f"{prefix} {hi_num(hour)} baje"
    # English: the model knows the bare "AM"/"PM" token from the corpus
    # ("Your alarm is set for 7 AM.") — keep it as-is.
    return f"{en_num(hour)} {period}"


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------

_RE_DAYPART = r"(?P<d>subah|shaam|raat|dopahar)\s+"
# The \s* lives INSIDE the am/pm group so a trailing space is only
# consumed when a period word follows (never for bare "18:30").
# (Wrap the daypart in its own group before adding "?" — appending "?"
# to a string ending in "\s+" would only make the whitespace lazy.)
_RE_TIME_COLON = re.compile(
    r"\b(?:" + _RE_DAYPART + r")?(?P<h>\d{1,2}):(?P<m>\d{2})"
    r"(?:\s*(?P<p>a\.?m\.?|p\.?m\.?))?\b",
    re.IGNORECASE)
_RE_TIME_BARE = re.compile(
    r"\b(?:" + _RE_DAYPART + r")?(?P<h>\d{1,2})\s+(?P<p>a\.?m\.?|p\.?m\.?)\b",
    re.IGNORECASE)
# Only SYMBOLS are consumed (₹/$/Rs./Rs); a spelled currency word
# ("500 rupees") stays in the text and the amount expands around it.
_RE_CURRENCY = re.compile(
    r"(?<![a-zA-Z])(?P<sym>₹|\$|rs\.?)\s*"
    r"(?P<amt>\d{1,3}(?:,\d{2,3})+|\d+)(?:\.(?P<paise>\d{2}))?\b",
    re.IGNORECASE)
_RE_NEG_NUM = re.compile(r"(?<![\w])-(\d+(?:\.\d+)?)")
_RE_PERCENT = re.compile(r"\b(\d+(?:\.\d+)?)\s*%")
_RE_ORDINAL = re.compile(r"\b(\d+)(?:st|nd|rd|th)\b", re.IGNORECASE)
_RE_PHONE_GROUPS = re.compile(
    r"\b\d{4,5}(?:\s+\d{4,5})+\b")
# "verification code is 6342" -> keyword + up to two filler words
# ("code", "is", "number", "no.").  "pincode" listed before "pin" so
# it matches as one word.  The filler span is re-emitted verbatim.
_RE_CODE_NUM = re.compile(
    r"\b(?P<kw>pincode|otp|pin|cvv|password|verification)"
    r"(?P<fill>(?:\s*(?:is|number|no\.?|code))*)"
    r"\s*:?\s*(?P<digits>\d{3,8})\b",
    re.IGNORECASE)
_RE_LONG_NUM = re.compile(r"\b(\d{6,})\b")
_RE_COMMA_NUM = re.compile(r"\b(\d{1,3}(?:,\d{2,3})+)\b")
_RE_DECIMAL = re.compile(r"\b(\d+)\.(\d+)\b")
_RE_PLAIN_NUM = re.compile(r"\b(\d+)\b")


def normalize_text(text: str) -> str:
    """Expand numerics, times, and currency in ``text`` to spoken words.

    Applies the sentence language (Hindi markers -> Romanized Hindi,
    otherwise English) per replacement, so a mixed text can contain both
    styles in different clauses.
    """
    lang = _lang(text)

    text = _RE_TIME_COLON.sub(lambda m: _expand_time(m, lang), text)
    text = _RE_TIME_BARE.sub(lambda m: _expand_bare_time(m, lang), text)

    def _cur(m):
        amt = int(m.group("amt").replace(",", ""))
        words = hi_num(amt) if lang == "hi" else en_num(amt)
        cur = ("dollars" if m.group("sym") == "$"
               else "rupaye" if lang == "hi" else "rupees")
        out = f"{words} {cur}"
        if m.group("paise"):
            # currency fraction is always 2 digits -> read as a number
            frac = int(m.group("paise"))
            out += " " + (hi_num(frac) if lang == "hi"
                          else en_num(frac)) + " paise"
        return out

    text = _RE_CURRENCY.sub(_cur, text)

    def _neg(m):
        num = m.group(1)
        if "." in num:
            whole, frac = num.split(".")
            words = (hi_num(int(whole)) if lang == "hi" else en_num(int(whole)))
            words += " point " + (_digits_hi(frac) if lang == "hi"
                                  else _digits_en(frac))
        else:
            words = hi_num(int(num)) if lang == "hi" else en_num(int(num))
        return "minus " + words

    text = _RE_NEG_NUM.sub(_neg, text)

    def _pct(m):
        num = m.group(1)
        words = (hi_num(int(num)) if "." not in num
                 else hi_num(int(num.split(".")[0])) + " point "
                 + _digits_hi(num.split(".")[1])) if lang == "hi" \
            else (en_num(int(num)) if "." not in num
                  else en_num(int(num.split(".")[0])) + " point "
                  + _digits_en(num.split(".")[1]))
        return words + " percent"

    text = _RE_PERCENT.sub(_pct, text)

    text = _RE_ORDINAL.sub(lambda m: m.group(1), text)
    text = _RE_PHONE_GROUPS.sub(
        lambda m: " ".join(_digits_hi(g) if lang == "hi" else _digits_en(g)
                           for g in m.group(0).split()), text)
    text = _RE_CODE_NUM.sub(
        lambda m: m.group("kw") + m.group("fill") + " "
        + (_digits_hi(m.group("digits")) if lang == "hi"
           else _digits_en(m.group("digits"))),
        text)
    text = _RE_LONG_NUM.sub(
        lambda m: _digits_hi(m.group(1)) if lang == "hi"
        else _digits_en(m.group(1)), text)
    text = _RE_COMMA_NUM.sub(
        lambda m: hi_num(int(m.group(1).replace(",", "")))
        if lang == "hi" else en_num(int(m.group(1).replace(",", ""))), text)

    def _dec(m):
        whole = m.group(1)
        frac = m.group(2)
        w = hi_num(int(whole)) if lang == "hi" else en_num(int(whole))
        d = _digits_hi(frac) if lang == "hi" else _digits_en(frac)
        return f"{w} point {d}"

    text = _RE_DECIMAL.sub(_dec, text)
    text = _RE_PLAIN_NUM.sub(
        lambda m: hi_num(int(m.group(1))) if lang == "hi"
        else en_num(int(m.group(1))), text)
    return text


# Back-compat alias (generate_v11.py / render_test12.py call this name).
normalize_numbers = normalize_text
