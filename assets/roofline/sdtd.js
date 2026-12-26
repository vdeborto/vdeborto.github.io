/* Exercise 11, Question 2 of the Rooflines book: Corollary 1's throughput gains of TD (canvas of b tokens, S denoising
   passes, omega = S + 1) and SD (block of b_SD tokens, acceptance length n_SD, drafter cost r, omega_SD =
   (1 + r) b_SD / n_SD) over AR against the batch, at a 1k context on an H200 in BF16, counting the weight bytes only
   (the question's hint). The defaults are DiffusionGemma (b = 256, S = 14) and DFlash2 (b_SD = 8, n_SD = 4.8, r = 0.3).
   One source for both drawings: bin/roofline_practice.py runs sdtdDraw(defaults) under node for the static page, and
   figures.js calls it again when a slider moves. roofline_practice.sdtd_model checks the numbers in Python. */
(function (root) {
  'use strict';
  const C = { td: 'var(--bdr-td)', sd: 'var(--bdr-s3)', ink: 'var(--ink)', mut: 'var(--bdr-muted)', rule: 'var(--rule)', ink2: 'var(--bdr-ink-2)' };
  const CW = 0.61;  // IBM Plex Mono advance width, in em

  // p = {S, b, bsd, nsd}: the sliders; m: the fixed constants (model, chip, r, Bmax)
  function sdtdModel(p, m) {
    const W = (N) => m.Wne + m.LWe * m.E * (1 - Math.pow(1 - m.k / m.E, N));
    const Iar = (B) => m.Nact * B / W(B), Ix = (B, b) => b * m.Nact * B / W(b * B);
    const gain = (B, b, om) => Math.min(Ix(B, b), m.Istar) / (om * Math.min(Iar(B), m.Istar));
    const om = p.S + 1, omSd = (1 + m.r) * p.bsd / p.nsd, Bmax = m.Bmax;
    const td = (B) => gain(B, p.b, om), sd = (B) => gain(B, p.bsd, omSd);
    const root1 = (fn, lo, hi) => { for (let i = 0; i < 60; i++) { const mid = (lo + hi) / 2; if (fn(mid) > 0) lo = mid; else hi = mid; } return (lo + hi) / 2; };
    const Bs = Array.from({ length: 801 }, (_, i) => 1 + (Bmax - 1) * (i / 800) ** 2);
    const ridge = (b) => (Ix(1, b) >= m.Istar ? 1 : Ix(Bmax, b) > m.Istar ? root1((B) => m.Istar - Ix(B, b), 1, Bmax) : null);
    const rTd = ridge(p.b), rSd = ridge(p.bsd);
    const cross = [];  // SD overtakes TD: TD - SD changes sign from + to -
    for (let i = 0; i + 1 < Bs.length; i++) {
      if (td(Bs[i]) - sd(Bs[i]) > 0 && td(Bs[i + 1]) - sd(Bs[i + 1]) <= 0) cross.push(root1((B) => td(B) - sd(B), Bs[i], Bs[i + 1]));
    }
    const par = (fn, lo) => (fn(lo) > 1 && fn(Bmax) <= 1 ? root1((B) => fn(B) - 1, lo, Bmax) : null);
    return { td, sd, Bs, om, omSd, rTd, rSd, cross, parTd: par(td, rTd || 1), parSd: par(sd, rSd || 1) };
  }

  const g1 = (x) => (x < 10 ? x.toFixed(1) : x.toFixed(0));
  const r10 = (x) => (x < 100 ? Math.round(x) : Math.round(x / 10) * 10).toFixed(0);
  const f = (v) => v.toFixed(1);
  const sub = (a, b) => `${a}<tspan baseline-shift="sub" style="font-size:0.75em">${b}</tspan>`;
  const nfmt = (x) => (Number.isInteger(x) ? String(x) : x.toFixed(1));

  function sdtdDraw(p, m) {
    const M = sdtdModel(p, m), { td, sd, Bs } = M, Bmax = m.Bmax;
    const sdMax = Math.max(...Bs.map(sd));
    const ymax = Math.max(8, Math.ceil(sdMax * 1.12)), step = ymax <= 10 ? 1 : ymax <= 20 ? 2 : 5;
    const Wd = 640, H = 404, ml = 50, mr = 34, top = 58, ph = 270, pw = Wd - ml - mr, yb = top + ph;
    const X = (B) => ml + pw * B / Bmax, Y = (g) => yb - ph * g / ymax;
    const s = [];
    const text = (x, y, t, col, anc = 'start', w = 400, fs = 12) =>
      `<text x="${f(x)}" y="${f(y)}" text-anchor="${anc}" style="fill:${col};font-size:${fs}px;font-weight:${w}">${t}</text>`;
    // the two curves, named above the plot
    const names = [[C.td, `TD: canvas b = ${p.b}, S = ${p.S} passes, ω = ${M.om}`],
      [C.sd, `SD: ${sub('b', 'SD')} = ${p.bsd}, ${sub('n', 'SD')} = ${nfmt(p.nsd)}, ${sub('r', 'SD')} = ${m.r}, ${sub('ω', 'SD')} = (1 + ${sub('r', 'SD')})${sub('b', 'SD')}/${sub('n', 'SD')} = ${M.omSd.toFixed(2)}`]];
    names.forEach(([col, t], i) => {
      const y = 16 + 20 * i;
      s.push(`<line x1="${ml}" y1="${y - 4}" x2="${ml + 26}" y2="${y - 4}" stroke="${col}" stroke-width="2.4"/>` + text(ml + 34, y, t, col, 'start', 600));
    });
    for (let g = 0; g <= ymax; g += step) {
      s.push(`<line x1="${ml}" y1="${f(Y(g))}" x2="${ml + pw}" y2="${f(Y(g))}" stroke="${C.rule}" stroke-width=".6"/>` + text(ml - 7, Y(g) + 4, g, C.mut, 'end', 400, 12));
    }
    s.push(`<line x1="${ml}" y1="${f(Y(1))}" x2="${ml + pw}" y2="${f(Y(1))}" stroke="${C.mut}" stroke-width="1" stroke-dasharray="5 4"/>`);
    for (let B = 0; B <= Bmax; B += 100) {
      s.push(`<line x1="${f(X(B))}" y1="${yb}" x2="${f(X(B))}" y2="${yb + 4}" stroke="${C.mut}"/>` + text(X(B), yb + 17, B, C.mut, 'middle', 400, 12));
    }
    s.push(text(ml + pw / 2, yb + 38, 'batch B (sequences)', C.ink2, 'middle', 400, 12));
    s.push(`<text transform="translate(15 ${top + ph / 2}) rotate(-90)" text-anchor="middle" style="fill:${C.ink2};font-size:12px">throughput gain over AR, Γ (dashed: parity)</text>`);
    const px = [td, sd].map((fn) => Bs.map((B) => [X(B), Y(fn(B))]));
    // a curve above the axis is cut where it crosses the top edge
    const cut = (pts) => {
      let d = '', pen = false;
      for (let i = 0; i < pts.length; i++) {
        const [x, y] = pts[i], inside = y >= top;
        if (i > 0 && inside !== (pts[i - 1][1] >= top)) {
          const [x0, y0] = pts[i - 1], xe = x0 + (x - x0) * (top - y0) / (y - y0);
          d += `${pen ? 'L' : 'M'}${f(xe)},${f(top)}`; pen = inside;
        }
        if (inside) { d += `${pen ? 'L' : 'M'}${f(x)},${f(y)}`; pen = true; }
      }
      return d;
    };
    [[px[0], C.td], [px[1], C.sd]].forEach(([pts, col]) => {
      s.push(`<path d="${cut(pts)}" fill="none" stroke="${col}" stroke-width="2.2" stroke-linejoin="round"/>`);
    });
    // each curve's name again at its right end
    let yT = Y(td(Bmax)) + 4, yS = Y(sd(Bmax)) + 4;
    if (Math.abs(yT - yS) < 12) { const mid = (yT + yS) / 2, d = yT >= yS ? 6 : -6; yT = mid + d; yS = mid - d; }
    s.push(text(ml + pw + 5, Math.max(yT, top + 8), 'TD', C.td, 'start', 600) + text(ml + pw + 5, Math.max(yS, top + 8), 'SD', C.sd, 'start', 600));

    // dots, then labels placed where they cross no curve, no other label and no dot; a label that fits nowhere is
    // left out (its dot still gives the number on hover)
    const boxes = [];
    function hits(b) {
      if (b.x0 < ml + 2 || b.x1 > ml + pw - 2 || b.y0 < top + 2 || b.y1 > yb - 2) return true;
      for (const o of boxes) if (b.x0 < o.x1 && b.x1 > o.x0 && b.y0 < o.y1 && b.y1 > o.y0) return true;
      if (Y(1) > b.y0 - 2 && Y(1) < b.y1 + 2) return true;
      for (const pts of px) {
        for (let i = 0; i + 1 < pts.length; i++) {
          const [x1, y1] = pts[i], [x2, y2] = pts[i + 1];
          if (Math.max(x1, x2) < b.x0 || Math.min(x1, x2) > b.x1 || Math.max(y1, y2) < b.y0 || Math.min(y1, y2) > b.y1) continue;
          const n = Math.ceil(Math.hypot(x2 - x1, y2 - y1) / 2) + 1;
          for (let j = 0; j <= n; j++) {
            const x = x1 + (x2 - x1) * j / n, y = y1 + (y2 - y1) * j / n;
            if (x > b.x0 && x < b.x1 && y > b.y0 && y < b.y1) return true;
          }
        }
      }
      return false;
    }
    const dots = [];
    const dot = (B, g, col, tip) => {
      if (Y(g) < top || Y(g) > yb) return;
      dots.push(`<circle cx="${f(X(B))}" cy="${f(Y(g))}" r="3.8" style="fill:${col}"><title>${tip}</title></circle>`);
      boxes.push({ x0: X(B) - 5, x1: X(B) + 5, y0: Y(g) - 5, y1: Y(g) + 5 });
    };
    const labels = [];
    function label(ax, ay, lines, col, dmax = 120) {
      const fs = 12, lh = 15, w = Math.max(...lines.map((l) => l.length)) * CW * fs, h = lines.length * lh;
      for (const d of [7, 16, 28, 44, 64, 90, 120].filter((d) => d <= dmax)) {
        const cands = [[ax + d, ay - h / 2], [ax + d * 0.6, ay - d - h], [ax + d * 0.6, ay + d], [ax - w / 2, ay - d - h],
          [ax - w / 2, ay + d], [ax - d - w, ay - h / 2], [ax - d * 0.6 - w, ay - d - h], [ax - d * 0.6 - w, ay + d]];
        for (const [x0, y0] of cands) {
          const b = { x0: x0 - 2, x1: x0 + w + 2, y0: y0 - 1, y1: y0 + h + 1 };
          if (hits(b)) continue;
          boxes.push(b);
          if (d > 7) {  // a leader from the point to the nearest point of the label
            const lx = Math.min(Math.max(ax, b.x0), b.x1), ly = Math.min(Math.max(ay, b.y0), b.y1);
            labels.push(`<line x1="${f(ax)}" y1="${f(ay)}" x2="${f(lx)}" y2="${f(ly)}" stroke="${C.mut}" stroke-width=".8"/>`);
          }
          lines.forEach((l, i) => labels.push(text(x0, y0 + 11 + i * lh, l, col)));
          return true;
        }
      }
      return false;
    }
    const Bc = M.cross.length ? M.cross[M.cross.length - 1] : null;
    if (M.rTd) dot(M.rTd, td(M.rTd), C.td, `TD compute-bound from B = ${M.rTd.toFixed(1)}: Γ = ${td(M.rTd).toFixed(2)}`);
    if (M.rSd) dot(M.rSd, sd(M.rSd), C.sd, `SD compute-bound from B = ${M.rSd.toFixed(1)}: Γ = ${sd(M.rSd).toFixed(2)}`);
    if (Bc) dot(Bc, td(Bc), C.ink, `SD overtakes TD at B = ${Bc.toFixed(1)}: Γ = ${td(Bc).toFixed(2)}`);
    if (M.parTd) dot(M.parTd, 1, C.td, `TD at parity: B = ${M.parTd.toFixed(0)}`);
    if (M.parSd) dot(M.parSd, 1, C.sd, `SD at parity: B = ${M.parSd.toFixed(0)}`);
    dot(1, td(1), C.td, `TD at B = 1: Γ = ${td(1).toFixed(2)}`);
    dot(1, sd(1), C.sd, `SD at B = 1: Γ = ${sd(1).toFixed(2)}`);
    // labels, most important first
    if (Bc) label(X(Bc), Y(td(Bc)), ['SD overtakes TD', `at B ≈ ${g1(Bc)}, Γ ≈ ${g1(td(Bc))}`], C.ink);
    const peak = (r, fn, name, col) => {
      if (!r) return;
      const g = fn(r);
      if (g <= ymax) label(X(r), Y(g), [`${name} compute-bound from B ≈ ${r10(r)}, Γ ≈ ${g1(g)}`], col);
      else {
        const txt = `${name} peaks at Γ ≈ ${g1(g)} at B ≈ ${r10(r)}, above the axis`;
        if (!label(X(r), top + 2, [txt], col, 120)) {
          const w = txt.length * CW * 12;
          const x0 = Math.min(Math.max(X(r) + 10, ml + 8), ml + pw - w - 6), y0 = top + 6;
          boxes.push({ x0: x0 - 2, x1: x0 + w + 2, y0: y0 - 1, y1: y0 + 16 });
          labels.push(`<rect x="${f(x0 - 3)}" y="${f(y0 - 1)}" width="${f(w + 6)}" height="16" rx="2" fill="var(--bdr-bg)" fill-opacity="0.88"/>`);
          labels.push(text(x0, y0 + 11, txt, col));
        }
      }
    };
    peak(M.rTd, td, 'TD', C.td);
    if (M.parTd) label(X(M.parTd), Y(1), [`TD at parity: B ≈ ${r10(M.parTd)}`], C.td);
    if (M.parSd) label(X(M.parSd), Y(1), [`SD at parity: B ≈ ${r10(M.parSd)}`], C.sd);
    peak(M.rSd, sd, 'SD', C.sd);
    if (td(1) <= ymax) label(X(1), Y(td(1)), [`B = 1: ${g1(td(1))}`], C.td, 64);
    if (sd(1) <= ymax) label(X(1), Y(sd(1)), [`B = 1: ${g1(sd(1))}`], C.sd, 64);
    s.push(...labels, ...dots);

    const stats = { td1: td(1), sd1: sd(1), rTd: M.rTd, rSd: M.rSd, cross: M.cross, parTd: M.parTd, parSd: M.parSd };
    return { body: s.join(''), width: Wd, height: H, stats };
  }

  if (typeof module !== 'undefined' && module.exports) module.exports = { sdtdDraw, sdtdModel };
  else root.sdtdDraw = sdtdDraw;
})(typeof window !== 'undefined' ? window : globalThis);
