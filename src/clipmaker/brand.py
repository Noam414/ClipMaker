"""Brand kit (M6, D-036): the caption font, the accent and text colours, and a logo
watermark, applied to every clip of a job.

A brand kit is a plain JSON-friendly dict so it can travel in job options and be kept for
re-rendering an edited clip:

    {"font_file": "brand/MyFont.ttf",   # .ttf/.otf; its family name is read from the file
     "font": "My Font",                 # or a font family installed on the system
     "colour": "#FF5A1F",               # accent: spoken word, title card edge, progress bar
     "text_colour": "#FFFFFF",          # caption text
     "logo": "brand/logo.png",          # PNG (transparency kept) or JPEG
     "logo_position": "top-right",      # top-left | top-right | bottom-left | bottom-right
     "logo_size": 0.18,                 # logo width as a share of the frame width
     "logo_opacity": 0.85}

Relative paths in a brand file resolve against the file's own folder. Every key is optional.
"""
from __future__ import annotations

import json
import re
import shutil
import struct
from dataclasses import replace
from pathlib import Path

LOGO_POSITIONS = ("top-left", "top-right", "bottom-left", "bottom-right")
FONT_SUFFIXES = (".ttf", ".otf")
LOGO_SUFFIXES = (".png", ".jpg", ".jpeg")
DEFAULT_LOGO_SIZE = 0.18
DEFAULT_LOGO_OPACITY = 0.85
LOGO_MARGIN = 48  # px from the frame edges on a 1080-wide frame
LOGO_TOP = 90  # clear of the platform UI at the very top (the title card starts at 250)
LOGO_BOTTOM = 60  # above the progress bar
_HEX = re.compile(r"^#?([0-9a-fA-F]{6})$")


class BrandError(ValueError):
    pass


def hex_to_ass(colour: str) -> str:
    """'#RRGGBB' -> ASS '&H00BBGGRR' (opaque)."""
    m = _HEX.match(colour.strip())
    if not m:
        raise BrandError(f"colour must look like #RRGGBB, got {colour!r}")
    rr, gg, bb = m.group(1)[0:2], m.group(1)[2:4], m.group(1)[4:6]
    return f"&H00{bb}{gg}{rr}".upper()


def font_family(path: Path) -> str:
    """Family name from a TrueType/OpenType file's `name` table (typographic family, ID 16,
    else family, ID 1), preferring the Windows Unicode English record. Raises BrandError."""
    data = Path(path).read_bytes()
    try:
        num_tables = struct.unpack_from(">H", data, 4)[0]
        name_off = None
        for i in range(num_tables):
            tag, _, off, _ = struct.unpack_from(">4sIII", data, 12 + 16 * i)
            if tag == b"name":
                name_off = off
                break
        if name_off is None:
            raise BrandError(f"{Path(path).name}: no name table, not a font file?")
        _, count, str_off = struct.unpack_from(">HHH", data, name_off)
        found: dict[tuple[int, int], str] = {}
        for i in range(count):
            pid, eid, lang, nid, length, off = struct.unpack_from(">HHHHHH", data, name_off + 6 + 12 * i)
            if nid not in (1, 16):
                continue
            raw = data[name_off + str_off + off: name_off + str_off + off + length]
            if pid == 3 or pid == 0:
                text = raw.decode("utf-16-be", "replace")
                rank = 0 if (pid == 3 and lang == 0x409) else 1
            elif pid == 1 and lang == 0:
                text, rank = raw.decode("latin-1"), 2
            else:
                continue
            found.setdefault((nid, rank), text.strip())
        for nid in (16, 1):
            for rank in (0, 1, 2):
                if found.get((nid, rank)):
                    return found[(nid, rank)]
    except struct.error as e:
        raise BrandError(f"{Path(path).name}: not a valid font file") from e
    raise BrandError(f"{Path(path).name}: the font has no family name")


def load_brand(path: str | Path) -> dict:
    """Read a brand JSON file; relative file paths resolve against its folder."""
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise BrandError(f"can't read brand file {path}: {e}") from e
    if not isinstance(raw, dict):
        raise BrandError("a brand file holds a JSON object")
    for key in ("font_file", "logo"):
        if raw.get(key) and not Path(raw[key]).is_absolute():
            raw[key] = str((path.parent / raw[key]).resolve())
    return normalize_brand(raw)


def normalize_brand(raw: dict | None) -> dict:
    """Validate a brand dict and fill in defaults; returns {} for an empty kit."""
    if not raw:
        return {}
    known = {"font", "font_file", "colour", "color", "text_colour", "text_color", "logo",
             "logo_position", "logo_size", "logo_opacity"}
    unknown = set(raw) - known
    if unknown:
        raise BrandError(f"unknown brand keys: {', '.join(sorted(unknown))}")
    out: dict = {}
    for key, alias in (("colour", "color"), ("text_colour", "text_color")):
        value = raw.get(key) or raw.get(alias)
        if value:
            hex_to_ass(value)  # validates
            out[key] = "#" + _HEX.match(value.strip()).group(1).upper()
    if raw.get("font_file"):
        f = Path(raw["font_file"])
        if f.suffix.lower() not in FONT_SUFFIXES or not f.is_file():
            raise BrandError(f"font_file must be an existing .ttf or .otf file: {f}")
        out["font_file"] = str(f)
        out["font"] = raw.get("font") or font_family(f)
    elif raw.get("font"):
        out["font"] = str(raw["font"]).strip()[:80]
    if raw.get("logo"):
        logo = Path(raw["logo"])
        if logo.suffix.lower() not in LOGO_SUFFIXES or not logo.is_file():
            raise BrandError(f"logo must be an existing .png or .jpg file: {logo}")
        if logo_dimensions(logo) is None:
            raise BrandError(f"can't read the logo image: {logo.name}")
        out["logo"] = str(logo)
        pos = raw.get("logo_position") or "top-right"
        if pos not in LOGO_POSITIONS:
            raise BrandError(f"logo_position must be one of {', '.join(LOGO_POSITIONS)}")
        out["logo_position"] = pos
        try:
            size = float(raw.get("logo_size") or DEFAULT_LOGO_SIZE)
            opacity = float(raw.get("logo_opacity") if raw.get("logo_opacity") is not None
                            else DEFAULT_LOGO_OPACITY)
        except (TypeError, ValueError) as e:
            raise BrandError("logo_size and logo_opacity are numbers") from e
        out["logo_size"] = min(max(size, 0.05), 0.5)
        out["logo_opacity"] = min(max(opacity, 0.1), 1.0)
    return out


def apply_brand(style, brand: dict | None):
    """A caption Style with the brand's font and colours. The accent replaces the spoken-word
    colour (karaoke styles) or the key-word colour (static styles); the title card and the
    progress bar follow it."""
    if not brand:
        return style
    changes: dict = {}
    if brand.get("font"):
        changes["font"] = brand["font"]
    if brand.get("text_colour"):
        changes["primary"] = hex_to_ass(brand["text_colour"])
    if brand.get("colour"):
        accent = hex_to_ass(brand["colour"])
        if style.karaoke and style.active_colour:
            changes["active_colour"] = accent
        else:
            changes["keyword_colour"] = accent
    return replace(style, **changes)


def fonts_dir_for(brand: dict | None, out_dir: Path) -> Path | None:
    """Copy the brand font next to the clips (so libass finds it by family name)."""
    if not brand or not brand.get("font_file"):
        return None
    src = Path(brand["font_file"])
    d = Path(out_dir) / "fonts"
    d.mkdir(parents=True, exist_ok=True)
    dst = d / src.name
    if not dst.exists() or dst.stat().st_size != src.stat().st_size:
        shutil.copyfile(src, dst)
    return d


def logo_dimensions(path: Path) -> tuple[int, int] | None:
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    return int(img.shape[1]), int(img.shape[0])


def logo_box(brand: dict, width: int, height: int) -> tuple[int, int, int, int] | None:
    """(x, y, w, h) of the logo on a width x height frame, or None without a logo."""
    if not brand or not brand.get("logo"):
        return None
    dims = logo_dimensions(Path(brand["logo"]))
    if not dims:
        return None
    k = min(width, height) / 1080  # 1.0 for 9:16, 1:1 and 16:9 at full size
    w = max(16, int(round(min(width, height) * brand.get("logo_size", DEFAULT_LOGO_SIZE))))
    h = max(2, int(round(w * dims[1] / dims[0])))
    if h > height // 6:  # very tall logos
        h = height // 6
        w = max(2, int(round(h * dims[0] / dims[1])))
    w, h = w - w % 2, h - h % 2
    margin = int(round(LOGO_MARGIN * k))
    pos = brand.get("logo_position", "top-right")
    x = margin if pos.endswith("left") else width - margin - w
    y = int(round(LOGO_TOP * k)) if pos.startswith("top") else height - int(round(LOGO_BOTTOM * k)) - h
    return x, y, w, h


# --- web app: one brand kit per visitor (files under <data_dir>/brands/<visitor>/) ---

MAX_LOGO_BYTES = 2 * 1024 * 1024
MAX_FONT_BYTES = 8 * 1024 * 1024


def visitor_brand_dir(data_dir: Path, visitor: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_-]", "", visitor or "")[:64] or "anonymous"
    return Path(data_dir) / "brands" / safe


def read_visitor_brand(data_dir: Path, visitor: str) -> dict:
    """The visitor's saved kit with absolute file paths, or {} (also when files went missing)."""
    d = visitor_brand_dir(data_dir, visitor)
    try:
        raw = json.loads((d / "brand.json").read_text(encoding="utf-8"))
        for key in ("font_file", "logo"):
            if raw.get(key):
                raw[key] = str(d / Path(raw[key]).name)
        return normalize_brand(raw)
    except (OSError, ValueError):
        return {}


def write_visitor_brand(data_dir: Path, visitor: str, brand: dict) -> dict:
    """Validate and store a kit whose files are already inside the visitor's folder."""
    d = visitor_brand_dir(data_dir, visitor)
    brand = normalize_brand(brand)
    stored = {k: (Path(v).name if k in ("font_file", "logo") else v) for k, v in brand.items()}
    d.mkdir(parents=True, exist_ok=True)
    (d / "brand.json").write_text(json.dumps(stored, indent=2), encoding="utf-8")
    keep = {stored.get("font_file"), stored.get("logo"), "brand.json"}
    for f in d.iterdir():  # replaced files
        if f.name not in keep and not f.name.startswith("upload-"):
            f.unlink(missing_ok=True)
    return brand


def snapshot_brand(brand: dict, dest: Path) -> dict:
    """Copy the kit's files into a project folder, so later changes to the visitor's kit (or
    its deletion) don't change how the project's clips are re-rendered."""
    if not brand:
        return {}
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    out = dict(brand)
    for key in ("font_file", "logo"):
        if out.get(key):
            target = dest / Path(out[key]).name
            shutil.copyfile(out[key], target)
            out[key] = str(target)
    return out
