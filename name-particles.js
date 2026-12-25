/* ============================================================================
   NAME PARTICLES — the hero name is a field of particles: SOLID at rest (Press
   Start 2P, white "VAISHANTH" / amber "SRINIVASAN"), shattering into a red/cyan
   chromatic spray around the cursor and easing home.

   PERFORMANCE: the name shares the GPU/main thread with the black-hole field, so
   it must touch as few pixels as possible. The solid name is painted ONCE. Each
   active frame only a DIRTY RECTANGLE (the union of last frame's and this frame's
   cursor region) is cleared and repainted from the particle data — never the whole
   canvas, no full-canvas blit. Untouched areas keep their solid pixels. When
   nothing moves the loop idles (zero pixel work), so the field renders unhindered
   except right around the cursor. Seamless: every particle in the dirty rect is
   drawn the same way (solid core, chromatic/trail fading in from zero), and the
   rect edge matches the solid cores exactly. Respects reduced-motion.
   ============================================================================ */
(function () {
"use strict";

function init() {
  const h1 = document.querySelector("h1.name");
  if (!h1) return;
  const givenEl = h1.querySelector(".given");
  const familyEl = h1.querySelector(".family");
  if (!givenEl || !familyEl) return;

  h1.setAttribute("aria-label", (givenEl.textContent + " " + familyEl.textContent).trim());

  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduce) return;

  const COL_GIVEN  = getComputedStyle(givenEl).color || "rgb(233,241,255)";
  const COL_FAMILY = getComputedStyle(familyEl).color || "rgb(255,210,74)";
  const LINES = [
    { text: givenEl.textContent.toUpperCase(),  color: COL_GIVEN },
    { text: familyEl.textContent.toUpperCase(), color: COL_FAMILY },
  ];

  const canvas = document.createElement("canvas");
  canvas.setAttribute("aria-hidden", "true");
  canvas.style.cssText =
    "position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);pointer-events:none;";
  h1.style.position = "relative";
  h1.appendChild(canvas);
  const ctx = canvas.getContext("2d");
  givenEl.style.visibility = "hidden";
  familyEl.style.visibility = "hidden";

  const mouse = { x: -9999, y: -9999 };
  const parts = [];
  let raf = 0, running = false, settled = true, prevDirty = null;
  let W = 0, H = 0, cx = 0, dpr = 1;
  let fontSize = 48, font = "", gap = 2, DOT = 3, r = 1.5, HOME = 0.16;
  let R_MOUSE = 60, R2 = 3600, PUSH = 14, CHROM = 3.5, PAD = 90, lineH = 72;
  let baselines = [];

  function readStyle() {
    const cs = getComputedStyle(h1);
    fontSize = parseFloat(cs.fontSize) || 48;
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    gap = Math.max(2, Math.round(fontSize / 24));
    DOT = gap + 1;
    r = DOT / 2;
    HOME = 0.16;
    R_MOUSE = fontSize * 0.94;
    R2 = R_MOUSE * R_MOUSE;
    PUSH = fontSize * 0.3;
    CHROM = fontSize * 0.09;
    PAD = Math.round(fontSize * 2.0 + 24);
    lineH = fontSize * 1.5;
    font = `400 ${fontSize}px "Press Start 2P", ui-monospace, monospace`;
  }

  function setFont(c) { c.font = font; c.textAlign = "center"; c.textBaseline = "alphabetic"; try { c.letterSpacing = "2px"; } catch (e) {} }

  function build() {
    readStyle();
    setFont(ctx);
    let maxW = 0, asc = fontSize * 0.72, desc = fontSize * 0.14;
    for (const ln of LINES) {
      const m = ctx.measureText(ln.text);
      maxW = Math.max(maxW, m.width);
      asc = Math.max(asc, m.actualBoundingBoxAscent || asc);
      desc = Math.max(desc, m.actualBoundingBoxDescent || desc);
    }
    W = Math.ceil(maxW) + PAD * 2;
    H = Math.ceil(lineH * (LINES.length - 1) + asc + desc) + PAD * 2;
    cx = W / 2;
    baselines = LINES.map((_, i) => PAD + asc + i * lineH);

    canvas.style.width = W + "px"; canvas.style.height = H + "px";
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const off = document.createElement("canvas");
    off.width = canvas.width; off.height = canvas.height;
    const octx = off.getContext("2d", { willReadFrequently: true });
    if (!octx) return;
    octx.setTransform(dpr, 0, 0, dpr, 0, 0);
    setFont(octx);
    LINES.forEach((ln, i) => { octx.fillStyle = ln.color; octx.fillText(ln.text, cx, baselines[i]); });
    const data = octx.getImageData(0, 0, off.width, off.height).data;

    parts.length = 0;
    for (let y = 0; y < H; y += gap) {
      for (let x = 0; x < W; x += gap) {
        const sx = Math.min(off.width - 1, Math.round(x * dpr));
        const sy = Math.min(off.height - 1, Math.round(y * dpr));
        const i = (sy * off.width + sx) * 4;
        if ((data[i + 3] || 0) > 128) {
          parts.push({ x, y, hx: x, hy: y, px: x, py: y, css: `rgb(${data[i]},${data[i + 1]},${data[i + 2]})` });
        }
      }
    }

    // paint the solid name ONCE
    ctx.clearRect(0, 0, W, H);
    for (const p of parts) { ctx.fillStyle = p.css; ctx.fillRect(p.hx - r, p.hy - r, DOT, DOT); }
    settled = true; prevDirty = null;
  }

  function frame() {
    if (!running) return;
    if (settled) { raf = requestAnimationFrame(frame); return; }   // idle -> zero pixel work; field runs free

    const mx = mouse.x, my = mouse.y, hovering = mx > -1000;

    // physics + bbox of everything displaced this frame
    let n = 0, minx = 1e9, miny = 1e9, maxx = -1e9, maxy = -1e9;
    for (const p of parts) {
      if (hovering && Math.abs(p.x - mx) < R_MOUSE && Math.abs(p.y - my) < R_MOUSE) {
        const dx = p.x - mx, dy = p.y - my, d2 = dx * dx + dy * dy;
        if (d2 < R2) { const d = Math.sqrt(d2) || 0.001; const f = ((R_MOUSE - d) / R_MOUSE) * PUSH; p.x += (dx / d) * f; p.y += (dy / d) * f; }
      }
      p.x += (p.hx - p.x) * HOME;
      p.y += (p.hy - p.y) * HOME;
      const ex = p.x - p.hx, ey = p.y - p.hy;
      if (ex * ex + ey * ey > 0.6) {
        n++;
        if (p.hx < minx) minx = p.hx; if (p.hx > maxx) maxx = p.hx;
        if (p.hy < miny) miny = p.hy; if (p.hy > maxy) maxy = p.hy;
        if (p.x < minx) minx = p.x; if (p.x > maxx) maxx = p.x;
        if (p.y < miny) miny = p.y; if (p.y > maxy) maxy = p.y;
      } else { p.px = p.x; p.py = p.y; }
    }

    // current dirty rect (clamped), then the region to refresh = union with last frame's
    let cur = null;
    if (n > 0) {
      const pad = DOT * 2 + CHROM + 2;
      const x = Math.max(0, minx - pad), y = Math.max(0, miny - pad);
      const x2 = Math.min(W, maxx + pad), y2 = Math.min(H, maxy + pad);
      cur = { x, y, w: x2 - x, h: y2 - y };
    }
    let rf = cur;
    if (prevDirty) rf = cur ? {
      x: Math.min(cur.x, prevDirty.x), y: Math.min(cur.y, prevDirty.y),
      w: Math.max(cur.x + cur.w, prevDirty.x + prevDirty.w) - Math.min(cur.x, prevDirty.x),
      h: Math.max(cur.y + cur.h, prevDirty.y + prevDirty.h) - Math.min(cur.y, prevDirty.y),
    } : prevDirty;

    if (rf && rf.w > 0 && rf.h > 0) {
      ctx.clearRect(rf.x, rf.y, rf.w, rf.h);
      const lx = rf.x - DOT, rx = rf.x + rf.w + DOT, ty = rf.y - DOT, byy = rf.y + rf.h + DOT;
      ctx.lineCap = "round";
      for (const p of parts) {                       // repaint only the home dots inside the dirty rect
        if (p.hx < lx || p.hx > rx || p.hy < ty || p.hy > byy) continue;
        const ex = p.x - p.hx, ey = p.y - p.hy, disp2 = ex * ex + ey * ey;
        if (disp2 < 0.6) { ctx.globalAlpha = 1; ctx.fillStyle = p.css; ctx.fillRect(p.x - r, p.y - r, DOT, DOT); }
        else {
          const dd = Math.sqrt(disp2), offx = Math.min(CHROM, dd * 0.14), fade = Math.min(1, dd / 6);
          ctx.globalAlpha = Math.min(0.22, dd * 0.03); ctx.strokeStyle = p.css; ctx.lineWidth = DOT * 0.85;
          ctx.beginPath(); ctx.moveTo(p.px, p.py); ctx.lineTo(p.x, p.y); ctx.stroke();
          ctx.globalAlpha = 0.55 * fade;
          ctx.fillStyle = "rgb(255,40,70)"; ctx.fillRect(p.x - offx - r, p.y - r, DOT, DOT);
          ctx.fillStyle = "rgb(0,175,255)"; ctx.fillRect(p.x + offx - r, p.y - r, DOT, DOT);
          ctx.globalAlpha = 1; ctx.fillStyle = p.css; ctx.fillRect(p.x - r, p.y - r, DOT, DOT);
          p.px = p.x; p.py = p.y;
        }
      }
      ctx.globalAlpha = 1;
    }

    prevDirty = cur;
    settled = (n === 0);
    raf = requestAnimationFrame(frame);
  }

  window.addEventListener("mousemove", (e) => {
    const b = canvas.getBoundingClientRect();
    const x = e.clientX - b.left, y = e.clientY - b.top;
    if (x < -R_MOUSE || y < -R_MOUSE || x > W + R_MOUSE || y > H + R_MOUSE) { mouse.x = mouse.y = -9999; }
    else { mouse.x = x; mouse.y = y; settled = false; }
  }, { passive: true });

  let rz = 0;
  window.addEventListener("resize", () => { clearTimeout(rz); rz = setTimeout(build, 150); });

  function go() { build(); running = true; raf = requestAnimationFrame(frame); }
  if (document.fonts && document.fonts.load) {
    document.fonts.load(`400 48px "Press Start 2P"`, "VAISHANTH").then(go).catch(go);
  } else { go(); }

  window.nameParticles = { rebuild: build };
}

if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
else init();
})();
