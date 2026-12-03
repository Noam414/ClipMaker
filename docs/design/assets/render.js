// Fills a mockup page from assets/data.js (real clips from the eval, written by
// scripts/design_mockups.py). Each design supplies its own markup in <template id="card">:
//   [data-f="key"]      -> textContent = clip[key]   (title, text, dur, at, key, score, n, ...)
//   [data-poster]       -> background-image = the clip's poster
//   [data-score]        -> CSS var --s = score (0-100)
//   [data-parts]        -> one copy of its first child per score part, with [data-f=name] / [data-f=value] and --v
//   [data-p="key"]      -> textContent = PROJECT[key]   (anywhere on the page)
(function () {
  const D = window.CLIPMAKER_MOCK;
  if (!D) return;
  document.querySelectorAll("[data-p]").forEach((el) => { el.textContent = D.project[el.dataset.p]; });
  document.querySelectorAll("[data-p-value]").forEach((el) => { el.value = D.clips[0][el.dataset.pValue]; });
  // The best clip, for designs that feature it: [data-c1="key"], [data-c1-poster]
  document.querySelectorAll("[data-c1]").forEach((el) => { el.textContent = D.clips[0][el.dataset.c1]; });
  document.querySelectorAll("[data-c1-poster]").forEach((el) => { el.style.backgroundImage = `url(${D.base}${D.clips[0].poster})`; });
  const tpl = document.getElementById("card"), out = document.getElementById("cards");
  if (!tpl || !out) return;
  const from = Number(out.dataset.from || 0);  // e.g. 1 when the best clip is featured separately
  D.clips.slice(from).forEach((c, j) => {
    const i = j + from;
    const node = tpl.content.cloneNode(true);
    node.querySelectorAll("[data-f]").forEach((el) => { if (c[el.dataset.f] !== undefined) el.textContent = c[el.dataset.f]; });
    node.querySelectorAll("[data-poster]").forEach((el) => { el.style.backgroundImage = `url(${D.base}${c.poster})`; });
    node.querySelectorAll("[data-score]").forEach((el) => { el.style.setProperty("--s", c.score); });
    node.querySelectorAll("[data-parts]").forEach((box) => {
      const row = box.firstElementChild; box.innerHTML = "";
      Object.entries(c.parts).forEach(([name, v]) => {
        const r = row.cloneNode(true);
        r.querySelectorAll("[data-f=name]").forEach((e) => (e.textContent = name));
        r.querySelectorAll("[data-f=value]").forEach((e) => (e.textContent = v));
        r.style.setProperty("--v", v); r.querySelectorAll("*").forEach((e) => e.style.setProperty("--v", v));
        box.appendChild(r);
      });
    });
    const root = node.firstElementChild; if (root) root.dataset.rank = i + 1;
    out.appendChild(node);
  });
})();
