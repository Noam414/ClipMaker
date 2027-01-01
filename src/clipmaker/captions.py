"""Burned-in captions: group words into short lines and write an ASS file for libass.

Styles (see STYLES): "basic" is static text; the others are animated word by word
(karaoke): the whole line stays on screen and the word being spoken is coloured
and/or enlarged. Each word slot is its own Dialogue event with inline override
tags, which keeps Hebrew right-to-left layout correct (libass + fribidi reorder
the runs; ASS \\k karaoke would sweep left-to-right).

Keyword emphasis (on by default): one word per line (see keywords.py) stays in the
style's `keyword_colour`. With `emoji=True` a matching symbol pops in above the line
when the keyword is spoken. D-009.

Overlays (when the caller passes them): a hook title card at the top for the first
seconds, and a progress bar along the bottom edge that fills over the clip. D-010.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

from clipmaker.keywords import pick_keyword, symbol_for
from clipmaker.segment import SENTENCE_END

FONT = "DejaVu Sans"  # has Latin + Hebrew glyphs; libass falls back if missing
FONT_SIZE = 84
MARGIN_V = 420
EMOJI_IMAGE_SCALE = 1.5  # colour emoji image size, as a multiple of the caption font size
SPLIT_MARGIN_V = 860  # split screen: caption bottom at y=1060, just under the panel seam (960)


@dataclass
class Caption:
    start: float
    end: float
    text: str
    words: list[tuple[float, float, str]] = field(default_factory=list)  # relative times


@dataclass(frozen=True)
class Style:
    """ASS colours are &HAABBGGRR. `active_*` apply to the word being spoken."""
    font_size: int = FONT_SIZE
    bold: bool = True
    primary: str = "&H00FFFFFF"
    outline: str = "&H00000000"
    back: str = "&H80000000"
    border_style: int = 1  # 1 = outline + shadow, 3 = opaque box
    outline_w: float = 6
    shadow: float = 2
    margin_v: int = MARGIN_V
    karaoke: bool = True
    active_colour: str | None = None
    active_scale: int = 100
    uppercase: bool = False
    keyword_colour: str = "&H0000E5FF"  # yellow
    font: str = FONT  # family name; a brand kit may set its own (M6, D-036)


STYLES: dict[str, Style] = {
    "basic": Style(karaoke=False),
    # white with a thick outline, spoken word in yellow and slightly bigger
    "bold": Style(active_colour="&H0000E5FF", active_scale=112, keyword_colour="&H0050E050"),
    # white on a dark translucent box, spoken word in green
    "box": Style(font_size=72, border_style=4, outline_w=14, shadow=0, back="&H60000000",
                 outline="&H60000000", active_colour="&H0060E070", keyword_colour="&H0000E5FF"),
    # uppercase, spoken word pops (bigger) in pink, no colour box
    "pop": Style(font_size=80, outline_w=5, shadow=0, uppercase=True, active_colour="&H00B469FF",
                 active_scale=125),
}
DEFAULT_STYLE = "bold"


def clip_words(words: list[dict], start: float, end: float, tol: float = 0.05) -> list[dict]:
    return [w for w in words if w["start"] >= start - tol and w["end"] <= end + tol]


def group_words(words: list[dict], offset: float, max_words: int = 4, max_chars: int = 22,
                hold_gap: float = 0.5) -> list[Caption]:
    """Short caption lines; break at sentence ends. Times are relative to offset."""
    groups: list[list[dict]] = []
    cur: list[dict] = []
    for w in words:
        text_len = sum(len(x["word"]) + 1 for x in cur) + len(w["word"])
        if cur and (len(cur) >= max_words or text_len > max_chars):
            groups.append(cur)
            cur = []
        cur.append(w)
        if w["word"].rstrip("\"'”’)").endswith(SENTENCE_END):
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)

    caps = [Caption(max(g[0]["start"] - offset, 0.0), max(g[-1]["end"] - offset, 0.0),
                    " ".join(x["word"] for x in g),
                    [(max(x["start"] - offset, 0.0), max(x["end"] - offset, 0.0), x["word"]) for x in g])
            for g in groups]
    # close small gaps so captions don't flicker between lines
    for a, b in zip(caps, caps[1:]):
        if 0 <= b.start - a.end < hold_gap:
            a.end = b.start
    return caps


def _ts(t: float) -> str:
    cs = int(round(max(t, 0.0) * 100))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}").replace("\n", " ")


def _style_line(style: Style) -> str:
    # Encoding -1 makes libass pick the paragraph direction from the text. With the
    # default (1) the base direction is LTR, and once override tags split a Hebrew line
    # into several runs, the runs come out in left-to-right order.
    return (f"Style: Default,{style.font},{style.font_size},{style.primary},{style.primary},{style.outline},"
            f"{style.back},{-1 if style.bold else 0},0,0,0,100,100,0,0,{style.border_style},"
            f"{style.outline_w:g},{style.shadow:g},2,80,80,{style.margin_v},-1")


def _words(c: Caption) -> list[tuple[float, float, str]]:
    return c.words or [(c.start, c.end, w) for w in c.text.split()]


def _render_words(shown: list[str], kw: int | None, style: Style, active: int | None = None,
                  on: str = "") -> str:
    parts = []
    for j, w in enumerate(shown):
        if j == active:
            parts.append("{" + on + "}" + _escape(w) + "{\\r}")
        elif j == kw:
            parts.append("{\\c" + style.keyword_colour + "}" + _escape(w) + "{\\r}")
        else:
            parts.append(_escape(w))
    return " ".join(parts)


def _title_style_line(style: Style) -> str:
    # opaque box (BorderStyle 3): the box takes OutlineColour, overridden per event
    return (f"Style: Title,{style.font},{int(style.font_size * 0.8)},&H00FFFFFF,&H00FFFFFF,&H00202020,"
            f"&H00000000,-1,0,0,0,100,100,0,0,3,18,0,8,80,80,0,-1")


def _karaoke_events(c: Caption, style: Style, kw: int | None = None) -> list[tuple[float, float, str]]:
    """One (start, end, text) per spoken word; the active word carries override tags."""
    words = _words(c)
    shown = [w.upper() if style.uppercase else w for _, _, w in words]
    on = ""
    if style.active_colour:
        on += f"\\c{style.active_colour}"
    if style.active_scale != 100:
        on += f"\\fscx{style.active_scale}\\fscy{style.active_scale}"
    events = []
    for i, (ws, _, _) in enumerate(words):
        a = c.start if i == 0 else max(ws, events[-1][0])
        b = c.end if i == len(words) - 1 else max(words[i + 1][0], a)
        if events:
            events[-1] = (events[-1][0], a, events[-1][2])
        events.append((a, b, _render_words(shown, kw, style, i, on)))
    return [e for e in events if e[1] > e[0]]


def caption_keywords(captions: list[Caption]) -> list[str]:
    """The emphasised word of each caption line, in order (for clips.json)."""
    out = []
    for c in captions:
        ws = [w for _, _, w in _words(c)]
        i = pick_keyword(ws)
        if i is not None:
            out.append(ws[i])
    return out


TITLE_Y = 250  # top of the title card; clear of the platform UI at the very top
PROGRESS_H = 14


FULL_H = 1920  # the styles are designed for a 1080x1920 frame


def fit_style(st: Style, height: int) -> Style:
    """Shorter frames (1:1, 16:9; M6): the bottom margin shrinks with the frame height so
    captions stay in the lower part, and the text shrinks less (to 75 % at 1080 tall),
    so it stays readable on a phone."""
    if height >= FULL_H:
        return st
    k = height / FULL_H
    fk = max(k, 0.75)
    return replace(st, font_size=int(round(st.font_size * fk)), outline_w=round(st.outline_w * fk, 1),
                   shadow=round(st.shadow * fk, 1), margin_v=int(round(st.margin_v * k)))


def fit_margin_v(style: Style, height: int, band: int) -> int | None:
    """Bottom margin that puts captions just under the picture in the "fit" layout (D-091),
    in the `band` px below it, with room for two lines; None = keep the style's margin
    (captions already clear the picture, or the band is too thin to hold them)."""
    st = fit_style(style, height)
    margin = band - int(2.3 * st.font_size)
    if margin >= st.margin_v or margin < 2 * PROGRESS_H:
        return None
    # `fit_style` scales margins down on shorter frames, so undo that here
    return int(round(margin * max(1.0, FULL_H / height)))


GAMING_TITLE_Y = 750  # gaming layout: just under the seam (720), so it never covers the face


def _title_y(height: int) -> int:
    return TITLE_Y if height >= FULL_H else int(round(TITLE_Y * height / FULL_H))


def _overlay_events(st: Style, width: int, height: int, title: str | None, title_seconds: float,
                    progress_duration: float | None, title_y: int | None = None) -> list[str]:
    out = []
    accent = st.active_colour or st.keyword_colour
    if title:
        end = min(title_seconds, progress_duration) if progress_duration else title_seconds
        size = int(st.font_size * 0.8)
        tags = (f"\\an8\\pos({width // 2},{title_y or _title_y(height)})\\fs{size}\\b1\\q0\\c&H101010&\\3c{accent}\\4c&H000000&"
                f"\\bord18\\shad0\\fad(120,250)")
        text = _escape(title.upper() if st.uppercase else title)
        # BorderStyle 3 (opaque box) from the second style, so the card has a solid background
        out.append(f"Dialogue: 2,{_ts(0)},{_ts(end)},Title,,0,0,0,,{{{tags}}}{text}")
    if progress_duration and progress_duration > 0:
        ms = int(round(progress_duration * 1000))
        tags = (f"\\an7\\pos(0,{height - PROGRESS_H})\\p1\\c{accent}\\bord0\\shad0"
                f"\\fscx0\\t(0,{ms},\\fscx100)")
        out.append(f"Dialogue: 2,{_ts(0)},{_ts(progress_duration)},Default,,0,0,0,,"
                   f"{{{tags}}}m 0 0 l {width} 0 l {width} {PROGRESS_H} l 0 {PROGRESS_H}{{\\p0}}")
    return out


def _css(ass_colour: str) -> str:
    """&HAABBGGRR (AA = transparency) as a CSS colour."""
    v = int(ass_colour.strip("&H"), 16)
    a, b, g, r = v >> 24 & 255, v >> 16 & 255, v >> 8 & 255, v & 255
    return f"rgba({r},{g},{b},{round(1 - a / 255, 2):g})"


def preview_captions(captions: list[Caption], style: Style, width: int, height: int,
                     margin_v: int | None = None, title_y: int | None = None) -> dict:
    """The caption lines and look for the in-page preview (M10, D-069): `lines` are
    [start, end, number of words] over the clip's caption words in order; sizes in `look`
    are percentages of the frame's width (`bottom` and `title_top`: of its height)."""
    st = fit_style(style if margin_v is None else replace(style, margin_v=margin_v), height)
    box = st.border_style != 1
    return {
        "lines": [[round(c.start, 3), round(c.end, 3), len(_words(c))] for c in captions],
        "look": {"size": round(100 * st.font_size / width, 2),
                 "bottom": round(100 * st.margin_v / height, 2),
                 "title_top": round(100 * (title_y or _title_y(height)) / height, 2),
                 "outline": 0 if box else round(100 * st.outline_w / width, 2),
                 "colour": _css(st.primary), "outline_colour": _css(st.outline),
                 "box": _css(st.back) if box else None,
                 "active": _css(st.active_colour or st.primary) if st.karaoke else None,
                 "active_scale": st.active_scale / 100 if st.karaoke else 1,
                 "accent": _css(st.active_colour or st.keyword_colour), "upper": st.uppercase},
    }


def write_ass(captions: list[Caption], path: Path, width: int = 1080, height: int = 1920,
              style: str | Style = "basic", keywords: bool = True, emoji: bool = False,
              title: str | None = None, title_seconds: float = 3.0,
              progress_duration: float | None = None, margin_v: int | None = None,
              emoji_events: list[dict] | None = None, title_y: int | None = None) -> Path:
    """`margin_v` overrides the style's bottom margin (split screen puts captions on the seam),
    `title_y` the top of the title card.
    With an `emoji_events` list, emoji are not drawn as glyphs; instead one dict per emoji
    (symbol, start, end, x = centre, bottom, size in output pixels) is appended to it, for
    full-colour image overlays (D-033)."""
    st = STYLES[style] if isinstance(style, str) else style
    if margin_v is not None:
        st = replace(st, margin_v=margin_v)
    st = fit_style(st, height)
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
{_style_line(st)}
{_title_style_line(st)}

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = []
    emoji_y = height - st.margin_v - int(st.font_size * 1.35)
    for c in captions:
        words = _words(c)
        kw = pick_keyword([w for _, _, w in words]) if (keywords or emoji) else None
        if st.karaoke:
            events = _karaoke_events(c, st, kw if keywords else None)
        else:
            shown = [w.upper() if st.uppercase else w for _, _, w in words]
            events = [(c.start, c.end, _render_words(shown, kw if keywords else None, st))]
        lines += [f"Dialogue: 0,{_ts(a)},{_ts(b)},Default,,0,0,0,,{t}" for a, b, t in events]
        sym = symbol_for(words[kw][2]) if emoji and kw is not None else None
        if sym and c.end > max(words[kw][0], c.start) and emoji_events is not None:
            emoji_events.append({"symbol": sym[0], "start": round(max(words[kw][0], c.start), 3),
                                 "end": round(c.end, 3), "x": width // 2, "bottom": emoji_y,
                                 "size": int(st.font_size * EMOJI_IMAGE_SCALE)})
        elif sym and c.end > max(words[kw][0], c.start):
            glyph, colour = sym
            size = int(st.font_size * 1.9)
            tags = (f"\\an2\\pos({width // 2},{emoji_y})\\fs{size}\\c{colour}\\3c&H000000&\\bord5\\shad0"
                    f"\\fscx40\\fscy40\\t(0,160,\\fscx115\\fscy115)\\t(160,260,\\fscx100\\fscy100)")
            lines.append(f"Dialogue: 1,{_ts(max(words[kw][0], c.start))},{_ts(c.end)},Default,,0,0,0,,"
                         "{" + tags + "}" + glyph)
    lines += _overlay_events(st, width, height, title, title_seconds, progress_duration, title_y)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")
    return path
