"""Design 2 "Confetti" in the web app (M6.5, D-039): self-hosted assets, no external loads, all controls present."""
import re
from pathlib import Path

from fastapi.testclient import TestClient

from clipmaker.config import Settings
from clipmaker.web.app import create_app

WEB = Path(__file__).parents[1] / "src" / "clipmaker" / "web"


def _client(tmp_path):
    settings = Settings(database_url=f"sqlite:///{(tmp_path / 'db' / 't.db').as_posix()}",
                        data_dir=tmp_path, cache_dir=tmp_path / "cache", host="127.0.0.1", port=0)
    return TestClient(create_app(settings))


def test_stylesheet_and_fonts_are_served(tmp_path):
    client = _client(tmp_path)
    home = client.get("/").text
    assert 'href="/static/confetti.css"' in home
    css = client.get("/static/confetti.css")
    assert css.status_code == 200 and "text/css" in css.headers["content-type"]
    fonts_css = client.get("/static/fonts/rubik.css").text
    files = re.findall(r"url\(([^)]+)\)", fonts_css)
    assert len(files) == 6 and any("hebrew" in f for f in files)  # Hebrew glyphs for RTL titles
    for f in files:
        assert client.get(f"/static/fonts/{f}").status_code == 200


def test_no_external_loads():
    """Nothing phones home: no stylesheet, script, font or image from another host."""
    for path in [*(WEB / "templates").glob("*.html"), *(WEB / "static").rglob("*.css")]:
        text = path.read_text(encoding="utf-8")
        # Links the user clicks (credits, TikTok's required consent page) are not loads.
        for link in ('href="https://github.com/jdecked/twemoji"',
                     'href="https://www.tiktok.com/legal/page/global/music-usage-confirmation/en"'):
            text = text.replace(link, "")
        assert not re.search(r'(src|href)="(https?:)?//', text), path
        assert not re.search(r"url\(\s*['\"]?(https?:)?//", text), path
        assert "@import url(\"fonts/" in text or "@import" not in text, path


def test_home_controls_and_choices(tmp_path):
    home = _client(tmp_path).get("/").text
    for el in ("file", "go", "url", "go-link", "rights", "emoji", "use_brand", "brand", "status", "error"):
        assert f'id="{el}"' in home, el
    for name, values in {"aspect": ["9:16", "1:1", "16:9"], "layout": ["single", "split", "fit", "gaming"],
                         "caption_style": ["bold", "box", "pop", "basic"]}.items():
        for v in values:
            assert f'name="{name}" value="{v}"' in home, (name, v)
        assert len(re.findall(f'name="{name}" value="[^"]+" checked', home)) == 1  # one default per group
