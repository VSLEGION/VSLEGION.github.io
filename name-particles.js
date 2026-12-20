/* ============================================================================
   NAME PARTICLES — the hero name shatters into chromatic particles around the
   cursor and reassembles when it leaves. Ported from the ShockLab ParticleLogo
   (React) to vanilla Canvas-2D, and adapted to keep THIS name's look at rest:
   Press Start 2P, white "VAISHANTH" / amber "SRINIVASAN", hard pixel drop-shadow
   + orange glow. On hover a bubble around the cursor flings the glyph pixels out
   with a red/cyan chromatic split and a wispy trail; they ease back home.

   The <h1 class="name"> keeps its text (via aria-label) for screen readers; the
   visible glyphs are hidden and drawn on an overlaid canvas so the shatter can
   punch a hole in the text where the particles fly. Respects reduced-motion.
   ============================================================================ */
(function () {
"use strict";

function init() {
  const h1 = document.querySelector("h1.name");
  if (!h1) return;
  const givenEl = h1.querySelector(".given");
  const familyEl = h1.querySelector(".family");
  if (!givenEl || !familyEl) return;

  // Keep the accessible name on the heading, then hide the visible glyphs
  // (visibility:hidden keeps the box, so layout + centering are unchanged).
  h1.setAttribute("aria-label", (givenEl.textContent + " " + familyEl.textContent).trim());

  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduce) return;   // leave the plain pixel name exactly as-is

  const COL_GIVEN  = getComputedStyle(givenEl).color || "rgb(233,241,255)";
  const COL_FAMILY = getComputedStyle(familyEl).color || "rgb(255,210,74)";
  const GLOW = "rgba(249,125,21,0.6)";      // --glow
  const GLOW_BLUR = 22;                      // --glow-name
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
  let parts = [], raf = 0, running = false;
  let W = 0, H = 0, cx = 0, dpr = 1;
  let fontSize = 48, font = "", gap = 2, DOT = 2.2, HOME = 0.16;
  let R_MOUSE = 60, PUSH = 14, CHROM = 3.5, PAD = 90, lineH = 72;
  let baselines = [];

  function readStyle() {
    const cs = getComputedStyle(h1);
    fontSize = parseFloat(cs.fontSize) || 48;
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    gap = Math.max(2, Math.round(fontSize / 16));
    DOT = Math.max(2, fontSize * 0.06);
    HOME = 0.16;
    R_MOUSE = fontSize * 1.25;     // cursor bubble
    PUSH = fontSize * 0.3;         // shatter strength
    CHROM = fontSize * 0.09;       // max chromatic split
    PAD = Math.round(fontSize * 2.0 + 24);   // room for fling + glow
    lineH = fontSize * 1.5;        // matches .name line-height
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
    const blockW = Math.ceil(maxW);
    const blockH = Math.ceil(lineH * (LINES.length - 1) + asc + desc);
    W = blockW + PAD * 2; H = blockH + PAD * 2; cx = W / 2;
    baselines = LINES.map((_, i) => PAD + asc + i * lineH);

    canvas.style.width = W + "px"; canvas.style.height = H + "px";
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Offscreen copy to sample glyph pixels (and their per-line colour).
    const off = document.createElement("canvas");
    off.width = canvas.width; off.height = canvas.height;
    const octx = off.getContext("2d", { willReadFrequently: true });
    if (!octx) return;
    octx.setTransform(dpr, 0, 0, dpr, 0, 0);
    setFont(octx);
    LINES.forEach((ln, i) => { octx.fillStyle = ln.color; octx.fillText(ln.text, cx, baselines[i]); });
    const data = octx.getImageData(0, 0, off.width, off.height).data;

    parts = [];
    for (let y = 0; y < H; y += gap) {
      for (let x = 0; x < W; x += gap) {
        const sx = Math.min(off.width - 1, Math.round(x * dpr));
        const sy = Math.min(off.height - 1, Math.round(y * dpr));
        const i = (sy * off.width + sx) * 4;
        if ((data[i + 3] || 0) > 128) {
          parts.push({ x, y, hx: x, hy: y, px: x, py: y, r: data[i], g: data[i + 1], b: data[i + 2] });
        }
      }
    }
  }

  function drawName() {
    ctx.clearRect(0, 0, W, H);
    setFont(ctx);
    // hard pixel drop-shadow (4px, black)
    ctx.shadowColor = "transparent"; ctx.shadowBlur = 0;
    ctx.fillStyle = "#000";
    LINES.forEach((ln, i) => ctx.fillText(ln.text, cx + 4, baselines[i] + 4));
    // glow + coloured glyphs
    ctx.shadowColor = GLOW; ctx.shadowBlur = GLOW_BLUR;
    LINES.forEach((ln, i) => { ctx.fillStyle = ln.color; ctx.fillText(ln.text, cx, baselines[i]); });
    ctx.shadowColor = "transparent"; ctx.shadowBlur = 0;
  }

  function frame() {
    if (!running) return;
    const mx = mouse.x, my = mouse.y, hovering = mx > -1000;

    let anyDisplaced = false;
    for (const p of parts) {
      if (hovering) {
        const dx = p.x - mx, dy = p.y - my, d2 = dx * dx + dy * dy;
        if (d2 < R_MOUSE * R_MOUSE) {
          const d = Math.sqrt(d2) || 0.001;
          const f = ((R_MOUSE - d) / R_MOUSE) * PUSH;
          p.x += (dx / d) * f; p.y += (dy / d) * f;
        }
      }
      p.x += (p.hx - p.x) * HOME;
      p.y += (p.hy - p.y) * HOME;
      if (!anyDisplaced) { const ex = p.x - p.hx, ey = p.y - p.hy; if (ex * ex + ey * ey > 4) anyDisplaced = true; }
    }

    drawName();

    if (hovering || anyDisplaced) {
      if (hovering) {   // punch a soft hole in the text where the pixels have flown
        const rg = ctx.createRadialGradient(mx, my, 0, mx, my, R_MOUSE);
        rg.addColorStop(0, "rgba(0,0,0,1)");
        rg.addColorStop(0.72, "rgba(0,0,0,1)");
        rg.addColorStop(1, "rgba(0,0,0,0)");
        ctx.globalCompositeOperation = "destination-out";
        ctx.fillStyle = rg;
        ctx.fillRect(mx - R_MOUSE, my - R_MOUSE, R_MOUSE * 2, R_MOUSE * 2);
        ctx.globalCompositeOperation = "source-over";
      }
      const TAU = Math.PI * 2, r = DOT / 2;
      ctx.lineCap = "round";
      for (const p of parts) {
        const ex = p.x - p.hx, ey = p.y - p.hy, disp2 = ex * ex + ey * ey;
        if (disp2 <= 4) { p.px = p.x; p.py = p.y; continue; }   // settled -> covered by the text
        const col = `${p.r},${p.g},${p.b}`;
        const off = Math.min(CHROM, Math.sqrt(disp2) * 0.14);
        // wispy trail
        ctx.globalAlpha = 0.2; ctx.strokeStyle = `rgb(${col})`; ctx.lineWidth = DOT * 0.85;
        ctx.beginPath(); ctx.moveTo(p.px, p.py); ctx.lineTo(p.x, p.y); ctx.stroke();
        // chromatic aberration: red / cyan fringes
        ctx.globalAlpha = 0.55;
        ctx.fillStyle = "rgb(255,40,70)";  ctx.beginPath(); ctx.arc(p.x - off, p.y, r, 0, TAU); ctx.fill();
        ctx.fillStyle = "rgb(0,175,255)";  ctx.beginPath(); ctx.arc(p.x + off, p.y, r, 0, TAU); ctx.fill();
        // true-colour core
        ctx.globalAlpha = 1; ctx.fillStyle = `rgb(${col})`;
        ctx.beginPath(); ctx.arc(p.x, p.y, r, 0, TAU); ctx.fill();
        p.px = p.x; p.py = p.y;
      }
      ctx.globalAlpha = 1;
    }
    raf = requestAnimationFrame(frame);
  }

  window.addEventListener("mousemove", (e) => {
    const b = canvas.getBoundingClientRect();
    const x = e.clientX - b.left, y = e.clientY - b.top;
    if (x < -R_MOUSE || y < -R_MOUSE || x > W + R_MOUSE || y > H + R_MOUSE) { mouse.x = mouse.y = -9999; }
    else { mouse.x = x; mouse.y = y; }
  }, { passive: true });

  let rz = 0;
  window.addEventListener("resize", () => { clearTimeout(rz); rz = setTimeout(() => { build(); }, 150); });

  function go() {
    build();
    running = true;
    raf = requestAnimationFrame(frame);
  }
  if (document.fonts && document.fonts.load) {
    document.fonts.load(`400 48px "Press Start 2P"`, "VAISHANTH").then(go).catch(go);
  } else { go(); }

  window.nameParticles = { rebuild: build };   // handy for live tuning
}

if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
else init();
})();
