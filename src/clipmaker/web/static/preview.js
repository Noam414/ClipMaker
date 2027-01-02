// Plays a clip straight from the source video before its MP4 exists (M10, D-069): the camera
// crop is a CSS transform, removed pauses are skipped, and captions are drawn in the page.
// The data comes from pipeline.preview_entry; its times are source seconds, except the
// words and lines, which are on the clip's own timeline.
(() => {
  // the crop window [x, y, w, h] at source time t; linear between the track's rows
  function cropAt(track, t) {
    let i = 0;
    while (i + 1 < track.length && track[i + 1][0] <= t) i++;
    const a = track[i], b = track[i + 1];
    if (!b || t <= a[0]) return a.slice(1);
    const k = (t - a[0]) / (b[0] - a[0]);
    return a.slice(1).map((v, j) => v + (b[j + 1] - v) * k);
  }

  function setup(box) {
    const d = JSON.parse(box.querySelector("script").textContent);
    const video = box.querySelector("video"), line = box.querySelector(".pv-line");
    const title = box.querySelector(".pv-title"), bar = box.querySelector(".pv-bar");
    const button = box.querySelector(".pv-play");
    const [srcW, srcH] = d.source_size, ranges = d.kept_ranges, caps = d.captions;
    const total = ranges.reduce((s, [a, b]) => s + b - a, 0);
    const now = () => video.currentTime + d.offset;
    const seek = (t) => { video.currentTime = Math.max(0, t - d.offset + 0.001); };

    const lines = [];
    if (caps) {
      const look = caps.look;
      let n = 0;
      for (const [start, end, count] of caps.lines) {
        lines.push({start, end, words: d.words.slice(n, n + count)});
        n += count;
      }
      line.style.cssText = `bottom:${look.bottom}%;font-size:${look.size}cqw;color:${look.colour};` +
        (look.outline ? `-webkit-text-stroke:${look.outline * 2}cqw ${look.outline_colour};paint-order:stroke fill;` : "");
      title.style.cssText = `top:${look.title_top}%;font-size:${look.size * 0.8}cqw;background:${look.accent};`;
      bar.style.background = look.accent;
      if (look.upper) line.style.textTransform = title.style.textTransform = "uppercase";
    }

    // layout "fit": the whole picture sits still over a blurred copy, drawn on a tiny canvas
    const canvas = d.fit && box.querySelector("canvas"), back = canvas && canvas.getContext("2d");
    if (d.fit) {
      const [x, y, w, h] = d.fit, [W, H] = d.size;
      video.style.cssText += `;left:${100 * x / W}%;top:${100 * y / H}%;width:${100 * w / W}%;height:${100 * h / H}%`;
      canvas.height = Math.round(canvas.width * H / W);
    }
    function drawBack() {
      if (!back || video.readyState < 2) return;
      const k = Math.max(canvas.width / srcW, canvas.height / srcH), w = srcW * k, h = srcH * k;
      back.drawImage(video, (canvas.width - w) / 2, (canvas.height - h) / 2, w, h);
    }

    // stacked panels (split screen, gaming): each is drawn on a canvas that covers the video
    const stage = d.panels && box.querySelector("canvas"), paint = stage && stage.getContext("2d");
    function drawPanels(t) {
      if (video.readyState < 2) return;
      const k = stage.width / d.size[0];
      let top = 0;
      for (const p of d.panels) {
        const [x, y, w, h] = cropAt(p.track, t);
        paint.drawImage(video, x, y, w, h, 0, top * k, stage.width, p.height * k);
        top += p.height;
      }
    }

    let shown = null;
    function drawCaption(t) {
      const cur = lines.find(l => t >= l.start && t < l.end) || null;
      if (cur !== shown) {
        shown = cur;
        line.textContent = "";
        if (cur) {
          const wrap = document.createElement("span");
          if (caps.look.box) wrap.style.cssText = `background:${caps.look.box};padding:.1em .3em;box-decoration-break:clone;-webkit-box-decoration-break:clone`;
          cur.words.forEach(([w], i) => {
            const el = document.createElement("span");
            el.textContent = w;
            wrap.append(i ? " " : "", el);
          });
          line.append(wrap);
        }
      }
      if (!cur || !caps.look.active) return;
      let active = 0;
      cur.words.forEach(([, start], i) => { if (start <= t) active = i; });
      line.querySelectorAll("span > span").forEach((el, i) => {
        el.style.color = i === active ? caps.look.active : "";
        el.style.transform = i === active ? `scale(${caps.look.active_scale})` : "";
      });
    }

    function draw(t) {
      if (d.fit) drawBack();
      else if (d.panels) drawPanels(t);
      else {
        const [x, y, w, h] = cropAt(d.crop_track, t);
        video.style.width = `${100 * srcW / w}%`;
        video.style.height = `${100 * srcH / h}%`;
        video.style.transform = `translate(${-100 * x / srcW}%, ${-100 * y / srcH}%)`;
      }
      let out = 0;
      for (const [a, b] of ranges) out += Math.min(Math.max(t - a, 0), b - a);
      drawCaption(out);
      title.hidden = !caps || !title.textContent || out >= 3;
      bar.style.width = `${100 * out / total}%`;
    }

    function step() {
      if (video.seeking) return;
      const t = now();
      if (!video.paused) {
        const next = ranges.find(([, b]) => t < b - 0.01);
        if (!next) { video.pause(); seek(ranges[0][0]); return; }
        if (t < next[0] - 0.05) { seek(next[0]); return; }  // a removed pause
      }
      video.muted = (d.muted || []).some(([a, b]) => t >= a && t < b);  // clean language
      draw(t);
    }
    // timeupdate alone is ~4 times a second; frames give smooth motion while playing
    function loop() { step(); if (!video.paused) requestAnimationFrame(loop); }

    video.addEventListener("loadedmetadata", () => seek(ranges[0][0]));
    video.addEventListener("seeked", () => draw(now()));
    video.addEventListener("timeupdate", step);
    video.addEventListener("play", () => { box.classList.add("playing"); button.setAttribute("aria-label", "Pause preview"); loop(); });
    video.addEventListener("pause", () => { box.classList.remove("playing"); button.setAttribute("aria-label", "Play preview"); });
    video.addEventListener("ended", () => seek(ranges[0][0]));
    video.addEventListener("error", () => box.classList.add("broken"));
    button.addEventListener("click", () => {
      if (!video.paused) return video.pause();
      document.querySelectorAll("video").forEach(v => { if (v !== video) v.pause(); });
      video.play().catch(() => {});
    });
    draw(ranges[0][0]);
    if (video.error) box.classList.add("broken");
    else if (video.readyState >= 1) seek(ranges[0][0]);
  }
  document.querySelectorAll(".preview").forEach(setup);
})();
