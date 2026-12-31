"""Clean language (D-093, off by default): strong swear words are masked in the captions and
the hook title, and silenced in the sound. English and Hebrew.

The lists hold strong profanity and slurs only. Ordinary insults ("idiot") and words that
usually mean something harmless are left alone: "כוס" is a glass unless "אמק" follows, "זין"
is in "כלי זין" (weapons), "Dick" is a name.
"""
from __future__ import annotations

import re
import unicodedata

EN = frozenset("""
fuck fucks fucked fucker fuckers fuckin fucking fuckup fuckups fuckface fuckhead motherfucker motherfuckers
motherfucking motherfuckin clusterfuck shit shits shitty shittier shittiest shitting shithead shitheads shithole
shitshow bullshit bullshitting horseshit dipshit dipshits asshole assholes bitch bitches bitching bitchy cunt cunts
dickhead dickheads cocksucker cocksuckers pussy pussies slut sluts slutty whore whores
nigger niggers nigga niggas faggot faggots
""".split())
HE = frozenset("""
שרמוטה שרמוטות זונה זונות חרא כוסאמק כוסעמק כוסאמו כוסאמא זיון זיונים לזיין מזיין מזיינת מזיינים זיין זיינתי
להזדיין תזדיין תזדייני תזדיינו מזדיין מזדיינת מזדיינים הזדיינו
""".split())
HE_PAIRS = {"כוס": frozenset("אמק אמכ אומק עמק".split())}  # harmless alone, a curse before these
HE_PREFIX = "והבלכשמ"  # and, the, in, to, as, that, from: written as part of the word

PAD_EXACT = 0.04      # around a word with a real timestamp (refine pass, D-049)
PAD_ESTIMATED = 0.25  # the main transcription only estimates word times (D-002)

_MASKED = re.compile(r"[a-z]\*{2,}[a-z]*")  # the recognizer already wrote "f***"


def _norm(word: str) -> str:
    text = unicodedata.normalize("NFD", word.lower().replace("’", "'"))
    text = "".join(c for c in text if not unicodedata.combining(c))  # Hebrew vowel points
    return re.sub(r"'s\b", "", text)


def _bad(token: str) -> bool:
    if token in EN or token in HE:
        return True
    return any(token[:n].strip(HE_PREFIX) == "" and token[n:] in HE for n in (1, 2) if len(token) > n + 2)


def is_profane(word: str) -> bool:
    text = _norm(word)
    if _MASKED.search(text):
        return True
    return any(_bad(t.replace("'", "")) for t in re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)*", text))


def flags(words: list[str]) -> list[bool]:
    """Which of these consecutive words are profane, two-word curses included."""
    out = [is_profane(w) for w in words]
    plain = [re.sub(r"[^\w]+", "", _norm(w)) for w in words]
    for i, (a, b) in enumerate(zip(plain, plain[1:])):
        stem = a if a in HE_PAIRS else a.lstrip(HE_PREFIX)
        if b in HE_PAIRS.get(stem, ()):
            out[i] = out[i + 1] = True
    return out


def mask(word: str) -> str:
    """"Fucking," -> "F******,": the first letter stays, and so does the punctuation around."""
    seen = 0

    def star(m: re.Match) -> str:
        nonlocal seen
        seen += 1
        return m.group(0) if seen == 1 else "*"

    return re.sub(r"[^\W\d_][\u0591-\u05c7]*", star, word)


def clean_text(text: str) -> str:
    words = text.split()
    return " ".join(mask(w) if bad else w for w, bad in zip(words, flags(words)))


def clean_words(words: list[dict]) -> list[dict]:
    """Caption words with the profane ones masked; times stay."""
    return [{**w, "word": mask(w["word"])} if bad else w
            for w, bad in zip(words, flags([w["word"] for w in words]))]


def mute_spans(words: list[dict], start: float, end: float) -> list[list[float]]:
    """Source-time spans to silence inside [start, end], merged where they touch."""
    spans: list[list[float]] = []
    for w, bad in zip(words, flags([w["word"] for w in words])):
        if not bad or w["end"] <= start or w["start"] >= end:
            continue
        pad = PAD_EXACT if w.get("exact") else PAD_ESTIMATED
        a, b = round(float(max(start, w["start"] - pad)), 3), round(float(min(end, w["end"] + pad)), 3)
        if spans and a <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], b)
        else:
            spans.append([a, b])
    return spans


def mute_filter(spans: list[list[float]], start: float) -> str | None:
    """ffmpeg audio filter that silences source-time `spans`; the clip begins at `start`."""
    if not spans:
        return None
    when = "+".join(f"between(t,{a - start:.3f},{b - start:.3f})" for a, b in spans)
    return f"volume=volume=0:enable='{when}'"
