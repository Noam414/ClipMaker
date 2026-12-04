# ClipMaker website: 5 designs to choose from (M6.5)

> **Chosen: Design 2 "Confetti"** (owner, 2026-12-03, H-008). Built into the real web app on 2026-12-04 (D-039).
> Screenshots of the live app with real clips:
>
> ![](screenshots/web-confetti-home.png) ![](screenshots/web-confetti-project.png)
>
> ![](screenshots/web-confetti-phone.png)

Five clearly different looks for the two main pages (home with upload/link/options, and the project page
with the clip gallery) plus the phone view. Every mockup is plain static HTML: open
`docs/design/<n>-<name>/index.html` (or `project.html`) in a browser and resize the window to see the
phone layout. The clips, posters, scores and titles on the project pages are **real output from the
eval** (synthetic test videos), filled in from `assets/data.js`.

All fonts are free (SIL Open Font License), self-hosted in `fonts/` — no font CDN, nothing phones home.
Every design supports Hebrew text (right-to-left titles; the 6th clip is the Hebrew fixture).

**To choose:** write in `docs/NEEDS_HUMAN.md` under H-008 which design (1–5), or mix parts of several
("colours from 2, gallery from 5"). The agent then builds the chosen design into the real web app.

| # | Name | Mood | Palette | Fonts | Distinctive layout |
|---|---|---|---|---|---|
| 1 | **Night Studio** | Dark, precise editing suite | Near-black, one electric lime | Space Grotesk, Heebo, JetBrains Mono | Upload on the left, an "Output" settings panel on the right with visual ratio and caption-style previews; job stages as chips; clip cards with a score ring and score-part bars |
| 2 | **Confetti** | Bright, friendly, playful | Cream paper, tomato, sky blue, sun yellow, mint | Rubik | A 1-2-3 flow (bring video → pick the look → get clips) in outlined cards with hard shadows and stickers; tilted clip cards with a round score badge |
| 3 | **Broadsheet** | Calm, minimal, editorial | Paper white, black ink, one red | Frank Ruhl Libre (serif), Heebo | A newspaper masthead; options as plain text lists; the best clip featured large with its quote, the rest as a numbered contents list |
| 4 | **Loud** | Bold creator energy | Black, signal yellow, hot magenta | Secular One, Heebo | Huge headline, a scrolling ticker, big square toggle buttons; a feed of clips with giant rank numbers |
| 5 | **Aurora** | Soft, modern, app-like | Deep night with violet/cyan/rose glow, frosted glass | Varela Round, Rubik | An icon rail like an app, one glass "composer" card with option pills; the project page is a player + playlist |

## 1 · Night Studio
| Home | Project | Phone |
|---|---|---|
| ![](screenshots/1-night-studio-index-desktop.png) | ![](screenshots/1-night-studio-project-desktop.png) | ![](screenshots/1-night-studio-index-phone.png) ![](screenshots/1-night-studio-project-phone.png) |

## 2 · Confetti
| Home | Project | Phone |
|---|---|---|
| ![](screenshots/2-confetti-index-desktop.png) | ![](screenshots/2-confetti-project-desktop.png) | ![](screenshots/2-confetti-index-phone.png) ![](screenshots/2-confetti-project-phone.png) |

## 3 · Broadsheet
| Home | Project | Phone |
|---|---|---|
| ![](screenshots/3-broadsheet-index-desktop.png) | ![](screenshots/3-broadsheet-project-desktop.png) | ![](screenshots/3-broadsheet-index-phone.png) ![](screenshots/3-broadsheet-project-phone.png) |

## 4 · Loud
| Home | Project | Phone |
|---|---|---|
| ![](screenshots/4-loud-index-desktop.png) | ![](screenshots/4-loud-project-desktop.png) | ![](screenshots/4-loud-index-phone.png) ![](screenshots/4-loud-project-phone.png) |

## 5 · Aurora
| Home | Project | Phone |
|---|---|---|
| ![](screenshots/5-aurora-index-desktop.png) | ![](screenshots/5-aurora-project-desktop.png) | ![](screenshots/5-aurora-index-phone.png) ![](screenshots/5-aurora-project-phone.png) |

## Notes
- Mockups show every existing feature: upload, link + rights checkbox, aspect ratio, layout, caption style,
  emoji, brand kit, job progress with queue position, recent videos with status and deletion time,
  clip gallery with score, score parts, transcript/title, download (single and zip), edit captions/trim.
- Rebuild data and screenshots: `python3 scripts/eval.py` then `python3 scripts/design_mockups.py data`
  and `python3 scripts/design_mockups.py shots` (Playwright). Screenshots are cut at ~1500 px (desktop)
  and ~1700 px (phone) height to keep the repository small.
- Font licences: `fonts/LICENSES.md`.
