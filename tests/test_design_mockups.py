"""M6.5 design mockups: every design is complete, self-contained and offline (no CDNs)."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DESIGN = ROOT / "docs" / "design"
sys.path.insert(0, str(ROOT / "scripts"))

import design_mockups  # noqa: E402


def test_each_design_has_both_pages_and_its_own_style():
    dirs = design_mockups.design_dirs()
    assert len(dirs) >= 2
    for d in dirs:
        for page in ("index.html", "project.html", "style.css"):
            assert (d / page).exists(), f"{d.name} is missing {page}"
        css = (d / "style.css").read_text()
        assert "@media" in css, f"{d.name} has no phone layout"


def test_no_external_requests_and_all_local_references_exist():
    for f in list(DESIGN.rglob("*.html")) + list(DESIGN.rglob("*.css")):
        text = f.read_text()
        # Only plain links to licence/source pages may be absolute; nothing the browser loads.
        loads = re.findall(r'(?:src=|href=|url\()\s*["\']?([^"\')\s>]+)', text)
        for ref in loads:
            if ref.startswith(("#", "data:", "mailto:")):
                continue
            assert not ref.startswith(("http://", "https://", "//")), f"{f.name} loads {ref}"
            if f.suffix == ".html" and ref.endswith(".html"):
                continue
            target = (f.parent / ref.split("#")[0].split("?")[0]).resolve()
            assert target.exists(), f"{f.relative_to(ROOT)} references missing {ref}"


def test_no_competitor_branding():
    for f in DESIGN.rglob("*"):
        if f.suffix in (".html", ".css", ".js", ".md"):
            assert "opus" not in f.read_text().lower(), f.name


def test_collect_clips_picks_best_and_one_per_fixture_first(tmp_path):
    def fixture(name, scores):
        d = tmp_path / name
        d.mkdir()
        clips = []
        for i, s in enumerate(scores):
            (d / f"c{i}.mp4").write_bytes(b"x")
            clips.append(dict(id=f"clip_{i:02d}", file=f"c{i}.mp4", score=s, start=65.0, end=90.0,
                              text="hello world", title="Hi", score_parts={"hook": 0.5}))
        (d / "clips.json").write_text(json.dumps(dict(clips=clips)))

    fixture("a", [0.9, 0.8, 0.7])
    fixture("b", [0.5])
    fixture("a_1x1", [0.99])  # other aspect ratios are skipped
    got = design_mockups.collect_clips(tmp_path)
    assert [c["score"] for c in got] == [90, 80, 70, 50]
    assert got[0]["at"] == "1:05" and got[0]["parts"] == {"hook": 50}
    assert {c["fixture"] for c in got} == {"a", "b"}
