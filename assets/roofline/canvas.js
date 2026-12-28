/* Exercise 12 of the Rooflines book: the ridge canvas b⋆ (the canvas at which a TD denoising pass of DiffusionGemma
   reaches the H200's ridge point in BF16, every FLOP and byte of the pass counted, as in Figure 38) over batch and
   context, and the roofline gain Gamma* at that canvas when the passes per canvas scale as
   omega(b) = 15 (b/256)^delta, at least 1.
   One source for both drawings: bin/roofline_practice.py runs canvasGrid under node with the book's cost model
   (BDModel of note.js) and embeds the grid in the page; canvasRidgeDraw and canvasGainDraw draw the static page at
   build time, and figures.js calls canvasGainDraw again when the delta slider moves. */
(function (root) {
  'use strict';
  const NX = 44, NY = 40, CX0 = 9, CX1 = 20, BY1 = 10;  // the grid of Figure 38: C from 2^9 to 2^20, B from 1 to 2^10
  const W = 676, H = 470, MG = { l: 54, r: 186, t: 34, b: 46 };
  const PW = W - MG.l - MG.r, PH = H - MG.t - MG.b, DX = PW / NX, DY = PH / NY;
  const C = { ink: 'var(--ink)', mut: 'var(--bdr-muted)', rule: 'var(--rule)', td: 'var(--bdr-td)', pos: 'var(--bdr-div-pos)', neg: 'var(--bdr-div-neg)', mid: 'var(--bdr-div-mid)', bg: 'var(--bdr-bg)' };
  const X = (lc) => MG.l + ((lc - CX0) / (CX1 - CX0)) * PW;   // lc = log2 C
  const Y = (lb) => MG.t + PH - (lb / BY1) * PH;              // lb = log2 B
  // the points whose values the dots give (and Exercise 12 quotes), computed exactly rather than read off a cell
  const POINTS = [[1, 1024], [16, 1024], [64, 1024], [1, 524288], [8, 524288], [16, 131072]];  // long context: inside HBM
  const mix = (col, p) => `color-mix(in srgb, ${col} ${Math.round(p)}%, ${C.mid})`;
  const comma = (x) => Math.round(x).toLocaleString('en-US');

  // ---------------------------------------------------------------- the grid (build time, under node)
  // For each cell: B, C, the ridge canvas b, and the times of the canvas passes relative to an AR step at canvas b
  // (first denoising pass r0, later denoising passes r1, commit rc), so that Gamma(omega) = b / (r0 + (omega - 2) r1 + rc)
  // with S = omega - 1 denoising passes; fit: TD's weights, cache and one pass's logits fit in HBM at canvas b.
  function canvasGrid(M) {
    const m = M.gemma4_26b();
    const hw = { peak: 989e12, peakFp8: 1978e12, bw: 4.8e12, mem: 141e9, fp8: false };
    const o = { bw: 2, bwOther: 2, bkv: 2, ba: 0, bl: 2, kvOnce: false, rkv: 1, honourWindow: true };
    const w0 = { B: 1, P: 1024, G: 8192, b: 256, S: 14, r: 1, lambdaAR: 2, lambdaTD: 5 };
    const t = (w, C, j) => M.passTime(M.pass(m, M.passes.tdDenoise(w, C, j), o), hw);
    const weights = M.footprint(m, { ...w0, B: 0, P: 0, G: 0 }, o, 'td').weights;
    const at = (B, C) => {
      const ratio = (b) => t({ ...w0, B, b }, C, 1).ratio;   // > 1: the denoising pass is compute-bound
      let lo = 0, hi = 12;                                     // log2 b in [0, 12]
      if (ratio(1) >= 1) hi = 0;
      else for (let k = 0; k < 40; k++) { const mid = (lo + hi) / 2; if (ratio(2 ** mid) < 1) lo = mid; else hi = mid; }
      const b = 2 ** hi, w = { ...w0, B, b };
      const ar = M.passTime(M.pass(m, M.passes.arDecode(w, C), o), hw).t;
      const r = (x) => +(x / ar).toPrecision(5);
      const fit = weights + B * (M.kvBytesPerSeq(m, C, o) + b * m.V * o.bl) <= hw.mem;
      return [+b.toPrecision(5), r(t(w, C, 0).t), r(t(w, C, 1).t), r(M.passTime(M.pass(m, M.passes.tdCommit(w, C), o), hw).t), fit ? 1 : 0];
    };
    const cells = [];
    for (let j = 0; j < NX; j++) {
      const C = Math.round(2 ** (CX0 + ((CX1 - CX0) * (j + 0.5)) / NX));
      for (let i = 0; i < NY; i++) cells.push(at(2 ** ((BY1 * (i + 0.5)) / NY), C));
    }
    const pts = POINTS.map(([B, C]) => [B, C, ...at(B, C)]);
    return { nx: NX, ny: NY, cells, pts };   // cells[j * NY + i] = [b, r0, r1, rc, fit]; pts: [B, C, b, r0, r1, rc, fit] at POINTS
  }

  const cellBC = (j, i) => ({ C: 2 ** (CX0 + ((CX1 - CX0) * (j + 0.5)) / NX), B: 2 ** ((BY1 * (i + 0.5)) / NY) });
  const omegaAt = (b, delta) => Math.max(1, 15 * Math.pow(b / 256, delta));
  const gainOf = (c, delta) => { const om = omegaAt(c[0], delta); return c[0] / (om < 2 ? (om - 1) * c[1] + c[3] : c[1] + (om - 2) * c[2] + c[3]); };  // b t_AR / (t_0 + (S - 1) t_1 + t_commit), S = omega - 1
  // the cell nearest to (B, C)
  const nearest = (g, B, C) => {
    const j = Math.max(0, Math.min(NX - 1, Math.round(((Math.log2(C) - CX0) / (CX1 - CX0)) * NX - 0.5)));
    const i = Math.max(0, Math.min(NY - 1, Math.round((Math.log2(B) / BY1) * NY - 0.5)));
    return { j, i, c: g.cells[j * NY + i] };
  };

  // ---------------------------------------------------------------- drawing helpers
  // cells with the same level are merged along each row; level(c) -> integer or null, fill(level) -> colour
  function runs(g, level, fill) {
    let s = '';
    for (let i = 0; i < NY; i++) {
      let j0 = 0;
      for (let j = 1; j <= NX; j++) {
        const a = level(g.cells[j0 * NY + i]), b = j < NX ? level(g.cells[j * NY + i]) : NaN;
        if (j === NX || a !== b) {
          const x0 = MG.l + j0 * DX, y0 = MG.t + PH - (i + 1) * DY;
          s += `<rect x="${x0.toFixed(1)}" y="${y0.toFixed(1)}" width="${((j - j0) * DX + 0.4).toFixed(1)}" height="${(DY + 0.4).toFixed(1)}" style="fill:${fill(a)}"/>`;
          j0 = j;
        }
      }
    }
    return s;
  }
  // the edges between cells on either side of a threshold
  function boundary(g, side) {
    let s = '';
    for (let j = 0; j < NX; j++) for (let i = 0; i < NY; i++) {
      const a = side(g.cells[j * NY + i]);
      const x0 = MG.l + j * DX, y0 = MG.t + PH - (i + 1) * DY;
      if (j + 1 < NX && side(g.cells[(j + 1) * NY + i]) !== a) s += `M${(x0 + DX).toFixed(1)} ${y0.toFixed(1)}v${DY.toFixed(1)}`;
      if (i + 1 < NY && side(g.cells[j * NY + i + 1]) !== a) s += `M${x0.toFixed(1)} ${y0.toFixed(1)}h${DX.toFixed(1)}`;
    }
    return s;
  }
  const HATCH = (id) => `<defs><pattern id="${id}" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="6" stroke="${C.ink}" stroke-opacity="0.4" stroke-width="1.6"/></pattern></defs>`;
  function hatch(g, id) {
    let s = '';
    for (let i = 0; i < NY; i++) {
      let j0 = null;
      for (let j = 0; j <= NX; j++) {
        const out = j < NX && !g.cells[j * NY + i][4];
        if (out && j0 === null) j0 = j;
        if (!out && j0 !== null) {
          s += `<rect x="${(MG.l + j0 * DX).toFixed(1)}" y="${(MG.t + PH - (i + 1) * DY).toFixed(1)}" width="${((j - j0) * DX + 0.4).toFixed(1)}" height="${(DY + 0.4).toFixed(1)}" fill="url(#${id})"/>`;
          j0 = null;
        }
      }
    }
    return s;
  }
  function axes() {
    let s = `<rect x="${MG.l}" y="${MG.t}" width="${PW}" height="${PH}" fill="none" stroke="${C.rule}"/>`;
    for (const [e, t] of [[10, '1k'], [12, '4k'], [14, '16k'], [16, '64k'], [18, '256k'], [20, '1M']]) {
      s += `<line x1="${X(e).toFixed(1)}" y1="${MG.t + PH}" x2="${X(e).toFixed(1)}" y2="${MG.t + PH + 4}" stroke="${C.mut}"/><text x="${X(e).toFixed(1)}" y="${MG.t + PH + 17}" text-anchor="middle" font-size="12" fill="${C.mut}">${t}</text>`;
    }
    for (const e of [0, 2, 4, 6, 8, 10]) {
      s += `<line x1="${MG.l - 4}" y1="${Y(e).toFixed(1)}" x2="${MG.l}" y2="${Y(e).toFixed(1)}" stroke="${C.mut}"/><text x="${MG.l - 7}" y="${(Y(e) + 4).toFixed(1)}" text-anchor="end" font-size="12" fill="${C.mut}">${comma(2 ** e)}</text>`;
    }
    s += `<text x="${MG.l + PW / 2}" y="${H - 8}" text-anchor="middle" font-size="12.5" fill="${C.ink}">context C (tokens, log scale)</text>`;
    s += `<text x="${MG.l - 46}" y="${MG.t - 14}" font-size="12.5" fill="${C.ink}">batch B (log scale)</text>`;
    return s;
  }
  function dots(g, label) {
    let s = '';
    for (const p of g.pts) {
      const c = p.slice(2), x = X(Math.log2(p[1])), y = Math.min(Y(Math.log2(p[0])), MG.t + PH - 5);
      const right = x < MG.l + PW - 60;
      s += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3.2" fill="${C.ink}" stroke="${C.bg}" stroke-width="1.2"/>`
        + `<text x="${(x + (right ? 7 : -7)).toFixed(1)}" y="${(y - 3).toFixed(1)}" text-anchor="${right ? 'start' : 'end'}" font-size="12.5" font-weight="600" fill="${C.ink}" stroke="${C.bg}" stroke-width="3" paint-order="stroke">${label(c)}</text>`;
    }
    return s;
  }
  const memKey = (y, id) => `<rect x="${MG.l + PW + 16}" y="${y}" width="16" height="16" style="fill:${mix(C.td, 45)}"/><rect x="${MG.l + PW + 16}" y="${y}" width="16" height="16" fill="url(#${id})"/>`
    + `<text x="${MG.l + PW + 38}" y="${y + 12}" font-size="12" fill="${C.ink}">TD does not fit</text><text x="${MG.l + PW + 38}" y="${y + 27}" font-size="12" fill="${C.ink}">in 141 GB at b<tspan dy="3" font-size="1.6em">⋆</tspan></text>`;

  // ---------------------------------------------------------------- the ridge canvas
  const BANDS = [16, 32, 64, 128, 256, 512, 1024];   // band k: b in [BANDS[k-1], BANDS[k])
  const bandOf = (b) => { let k = 0; while (k < BANDS.length && b >= BANDS[k]) k++; return k; };
  const bandFill = (k) => mix(C.td, 10 + (k * 90) / BANDS.length);
  function canvasRidgeDraw(g) {
    let s = HATCH('cvHatchR') + runs(g, (c) => bandOf(c[0]), bandFill) + hatch(g, 'cvHatchR');
    s += `<path d="${boundary(g, (c) => c[0] >= 256)}" fill="none" stroke="${C.ink}" stroke-width="2.4" stroke-linecap="square"/>`;
    s += axes() + dots(g, (c) => comma(c[0] >= 1000 ? Math.round(c[0] / 10) * 10 : c[0]));
    const lx = MG.l + PW + 16;
    s += `<text x="${lx}" y="${MG.t + 10}" font-size="12.5" font-weight="600" fill="${C.ink}">ridge canvas b<tspan dy="3" font-size="1.6em">⋆</tspan></text>`;
    const names = ['under 16', '16 to 32', '32 to 64', '64 to 128', '128 to 256', '256 to 512', '512 to 1,024', '1,024 or more'];
    for (let k = BANDS.length; k >= 0; k--) {
      const y = MG.t + 22 + (BANDS.length - k) * 22;
      s += `<rect x="${lx}" y="${y}" width="16" height="16" style="fill:${bandFill(k)}"/><text x="${lx + 22}" y="${y + 12}" font-size="12" fill="${C.ink}">${names[k]}</text>`;
    }
    const y = MG.t + 22 + (BANDS.length + 1) * 22 + 8;
    s += `<line x1="${lx}" y1="${y + 8}" x2="${lx + 16}" y2="${y + 8}" stroke="${C.ink}" stroke-width="2.4"/><text x="${lx + 22}" y="${y + 6}" font-size="12" fill="${C.ink}">b<tspan dy="3" font-size="1.6em">⋆</tspan><tspan dy="-3"> = 256</tspan>, the canvas</text><text x="${lx + 22}" y="${y + 21}" font-size="12" fill="${C.ink}">of DiffusionGemma</text>`;
    s += memKey(y + 38, 'cvHatchR');
    return { body: s, width: W, height: H };
  }

  // ---------------------------------------------------------------- the best gain
  // colour linear in log2 Gamma, from parity (neutral) to 16 (full TD colour) and down to 1/4 (full AR colour),
  // in steps of a quarter of a doubling; contour lines at Gamma = 2, 4 and 8, and a thick one at parity
  const STEP = 0.25;
  const gainLevel = (gm) => Math.max(-8, Math.min(16, Math.round(Math.log2(gm) / STEP)));
  const gainFill = (lv) => { const t = lv * STEP; return t < 0 ? mix(C.neg, 50 * -t) : mix(C.pos, 25 * t); };
  function canvasGainDraw(g, delta) {
    let s = HATCH('cvHatchG') + runs(g, (c) => gainLevel(gainOf(c, delta)), gainFill) + hatch(g, 'cvHatchG');
    for (const v of [2, 4, 8]) {
      const e = boundary(g, (c) => gainOf(c, delta) >= v);
      if (e) s += `<path d="${e}" fill="none" stroke="${C.ink}" stroke-opacity="0.55" stroke-width="1" stroke-linecap="square"/>`;
    }
    const one = boundary(g, (c) => gainOf(c, delta) >= 1);
    if (one) s += `<path d="${one}" fill="none" stroke="${C.ink}" stroke-width="2.4" stroke-linecap="square"/>`;
    s += axes() + dots(g, (c) => gainOf(c, delta).toFixed(1));
    const lx = MG.l + PW + 16;
    s += `<text x="${lx}" y="${MG.t + 10}" font-size="12.5" font-weight="600" fill="${C.ink}">best gain Γ⋆</text>`;
    const ticks = [16, 8, 4, 2, 1, 0.5, 0.25];
    ticks.forEach((v, k) => {
      const y = MG.t + 22 + k * 22;
      s += `<rect x="${lx}" y="${y}" width="16" height="16" style="fill:${gainFill(gainLevel(v))}"/><text x="${lx + 22}" y="${y + 12}" font-size="12" fill="${C.ink}">${v >= 1 ? v : '1/' + 1 / v}${v === 1 ? ', parity' : ''}</text>`;
    });
    const y = MG.t + 22 + ticks.length * 22 + 8;
    s += `<line x1="${lx}" y1="${y + 8}" x2="${lx + 16}" y2="${y + 8}" stroke="${C.ink}" stroke-width="2.4"/><text x="${lx + 22}" y="${y + 12}" font-size="12" fill="${C.ink}">Γ⋆ = 1</text>`;
    s += `<line x1="${lx}" y1="${y + 30}" x2="${lx + 16}" y2="${y + 30}" stroke="${C.ink}" stroke-opacity="0.55" stroke-width="1"/><text x="${lx + 22}" y="${y + 34}" font-size="12" fill="${C.ink}">Γ⋆ = 2, 4, 8</text>`;
    s += memKey(y + 52, 'cvHatchG');
    let lo = Infinity, hi = 0;
    for (const c of g.cells) { const v = gainOf(c, delta); lo = Math.min(lo, v); hi = Math.max(hi, v); }
    return { body: s, width: W, height: H, stats: { lo, hi } };
  }

  const api = { canvasGrid, canvasRidgeDraw, canvasGainDraw, gainOf, nearest, cellBC };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.canvasDraw = api;
})(typeof window !== 'undefined' ? window : globalThis);
