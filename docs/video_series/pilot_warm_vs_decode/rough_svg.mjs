/**
 * Deterministic hand-inked SVG path helpers in the style of Interface Studies
 * ("We and Our Browser Tabs") — subtle architectural fine-liner imperfection
 * on matte obsidian, never messy or noisy.
 */

export function mulberry32(seed) {
  let a = (seed >>> 0) || 1;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function fmt(n) {
  return Number(n).toFixed(2);
}

/**
 * Single subtly hand-inked line segment with gentle midpoint bow.
 */
export function roughLinePath(x1, y1, x2, y2, seed = 1, rough = 1.0) {
  const rng = mulberry32(seed);
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy) || 1;
  const nx = -dy / len;
  const ny = dx / len;
  const bow = (rng() - 0.5) * 2.0 * rough * Math.min(1.5, Math.max(0.4, len / 180));
  const jx1 = (rng() - 0.5) * rough * 0.45;
  const jy1 = (rng() - 0.5) * rough * 0.45;
  const jx2 = (rng() - 0.5) * rough * 0.45;
  const jy2 = (rng() - 0.5) * rough * 0.45;
  const t = 0.42 + rng() * 0.16;
  const cx = x1 + dx * t + nx * bow;
  const cy = y1 + dy * t + ny * bow;
  return `M ${fmt(x1 + jx1)} ${fmt(y1 + jy1)} Q ${fmt(cx)} ${fmt(cy)} ${fmt(x2 + jx2)} ${fmt(y2 + jy2)}`;
}

/**
 * Clean architectural hand-inked rounded rectangle path.
 * Supports smooth trimEnd draw-on as a single continuous closed path.
 */
export function roughRectPath(x, y, w, h, r = 8, seed = 1, rough = 0.9) {
  const rng = mulberry32(seed);
  const cr = Math.max(0, Math.min(r, w * 0.45, h * 0.45));
  const bow = (len) =>
    (rng() - 0.5) * 2.0 * rough * Math.min(1.35, Math.max(0.3, len / 220));
  const jit = () => (rng() - 0.5) * rough * 0.55;

  const x0 = x + jit();
  const y0 = y + jit();
  const x1 = x + w + jit();
  const y1 = y + h + jit();

  if (cr <= 0.5) {
    const tMidX = (x0 + x1) * 0.5;
    const tMidY = y0 + bow(w);
    const rMidX = x1 + bow(h);
    const rMidY = (y0 + y1) * 0.5;
    const bMidX = (x0 + x1) * 0.5;
    const bMidY = y1 + bow(w);
    const lMidX = x0 + bow(h);
    const lMidY = (y0 + y1) * 0.5;
    return [
      `M ${fmt(x0)} ${fmt(y0)}`,
      `Q ${fmt(tMidX)} ${fmt(tMidY)} ${fmt(x1)} ${fmt(y0)}`,
      `Q ${fmt(rMidX)} ${fmt(rMidY)} ${fmt(x1)} ${fmt(y1)}`,
      `Q ${fmt(bMidX)} ${fmt(bMidY)} ${fmt(x0)} ${fmt(y1)}`,
      `Q ${fmt(lMidX)} ${fmt(lMidY)} ${fmt(x0)} ${fmt(y0)}`,
      "Z",
    ].join(" ");
  }

  return [
    `M ${fmt(x0 + cr)} ${fmt(y0)}`,
    `Q ${fmt((x0 + x1) * 0.5)} ${fmt(y0 + bow(w))} ${fmt(x1 - cr)} ${fmt(y0)}`,
    `Q ${fmt(x1)} ${fmt(y0)} ${fmt(x1)} ${fmt(y0 + cr)}`,
    `Q ${fmt(x1 + bow(h))} ${fmt((y0 + y1) * 0.5)} ${fmt(x1)} ${fmt(y1 - cr)}`,
    `Q ${fmt(x1)} ${fmt(y1)} ${fmt(x1 - cr)} ${fmt(y1)}`,
    `Q ${fmt((x0 + x1) * 0.5)} ${fmt(y1 + bow(w))} ${fmt(x0 + cr)} ${fmt(y1)}`,
    `Q ${fmt(x0)} ${fmt(y1)} ${fmt(x0)} ${fmt(y1 - cr)}`,
    `Q ${fmt(x0 + bow(h))} ${fmt((y0 + y1) * 0.5)} ${fmt(x0)} ${fmt(y0 + cr)}`,
    `Q ${fmt(x0)} ${fmt(y0)} ${fmt(x0 + cr)} ${fmt(y0)}`,
    "Z",
  ].join(" ");
}

/**
 * Hand-inked organic circle/ellipse loop (12-segment cubic approximation with gentle wobble).
 */
export function roughCirclePath(cx, cy, rx, ry = rx, seed = 1, rough = 0.85) {
  const rng = mulberry32(seed);
  const segs = 12;
  const pts = [];
  for (let i = 0; i < segs; i++) {
    const ang = (i / segs) * Math.PI * 2;
    const dr = 1 + ((rng() - 0.5) * 2 * rough) / Math.max(12, (rx + ry) * 0.5);
    pts.push([cx + Math.cos(ang) * rx * dr, cy + Math.sin(ang) * ry * dr]);
  }
  const mid = (a, b) => [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
  const start = mid(pts[segs - 1], pts[0]);
  const cmds = [`M ${fmt(start[0])} ${fmt(start[1])}`];
  for (let i = 0; i < segs; i++) {
    const p = pts[i];
    const next = pts[(i + 1) % segs];
    const m = mid(p, next);
    cmds.push(`Q ${fmt(p[0])} ${fmt(p[1])} ${fmt(m[0])} ${fmt(m[1])}`);
  }
  cmds.push("Z");
  return cmds.join(" ");
}

/**
 * Hand-inked browser tab trapezoid (open bottom or full silhouette).
 */
export function roughTabPath(x, y, w, h, seed = 1, rough = 0.6) {
  const rng = mulberry32(seed);
  const slant = Math.min(8, w * 0.16);
  const bow = () => (rng() - 0.5) * rough;
  return [
    `M ${fmt(x)} ${fmt(y + h)}`,
    `L ${fmt(x + slant)} ${fmt(y + bow())}`,
    `Q ${fmt(x + w * 0.5)} ${fmt(y + bow())} ${fmt(x + w - slant)} ${fmt(y + bow())}`,
    `L ${fmt(x + w)} ${fmt(y + h)}`,
    "Z",
  ].join(" ");
}

/**
 * Hand-inked bold X mark (two separate strokes returned as [d1, d2]).
 */
export function roughXPaths(cx, cy, r, seed = 1, rough = 1.2) {
  return [
    roughLinePath(cx - r, cy - r, cx + r, cy + r, seed, rough),
    roughLinePath(cx + r, cy - r, cx - r, cy + r, seed + 17, rough),
  ];
}

/**
 * Hand-inked curved arrow path (single smooth quadratic Bezier for use with arrowEnd={true}).
 */
export function roughCurvedArrowPath(x1, y1, cx, cy, x2, y2, seed = 1, rough = 0.9) {
  const rng = mulberry32(seed);
  const jx = (rng() - 0.5) * rough;
  const jy = (rng() - 0.5) * rough;
  return `M ${fmt(x1)} ${fmt(y1)} Q ${fmt(cx + jx)} ${fmt(cy + jy)} ${fmt(x2)} ${fmt(y2)}`;
}
