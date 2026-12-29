// Interactive charts of the measurements of Parts 4-7 (DiffusionGemma against Gemma 4 26B-A4B on
// one H200, vLLM, FP8). Every value comes from the JSON that bin/build-roofline.py writes into the
// page (#bdr-practice), itself exported from the campaign data by roofscope's pages/book/export.py.
// Nothing is computed here beyond ratios of those values.
//
// Mounts on [data-mfig]: prop1, routing, lorenz, ladder (data-series="a,b,c,d"), eff, comp (data-src="eta2" or
// "eta3"), breakdown, etagrid, terms and gaingrid (Part 6: a step term by term, the gain ladder), recover, vs2, chip (Part 7: the H200 and the two kernels).
(function () {
  'use strict';
  const node = document.getElementById('bdr-practice');
  if (!node) return;
  let D;
  try { D = JSON.parse(node.textContent); } catch (e) { return; }
  const Bs = D.Bs, Cs = D.Cs;

  // ---------------------------------------------------------------- helpers
  const css = (v) => getComputedStyle(document.querySelector('.bdr') || document.documentElement).getPropertyValue(v).trim();
  const colors = () => ({
    ar: css('--bdr-ar'), td: css('--bdr-td'), meas: css('--bdr-meas'), ink: css('--ink'), muted: css('--bdr-muted'), rule: css('--rule'),
    bg: css('--bdr-bg'), surface: css('--bdr-surface'), hi: css('--bdr-hi'), ink2: css('--bdr-ink-2'),
  });
  const el = (html) => { const t = document.createElement('template'); t.innerHTML = html.trim(); return t.content.firstElementChild; };
  const kc = (C) => `${C / 1024}k`;
  const f2 = (x) => (x == null ? '–' : x.toFixed(2));
  const pc = (x) => `${Math.round(100 * x)}%`;
  const key = (B, C) => `${B},${C}`;
  const widthOf = (box) => Math.max(320, Math.min(760, Math.round(box.clientWidth || 640)));
  const redraws = [];
  function watch(box, draw) {
    let last = box.clientWidth;
    new ResizeObserver(() => { const w = box.clientWidth; if (Math.abs(w - last) > 4) { last = w; draw(); } }).observe(box);
    redraws.push(draw);
  }
  // A captioned button group: role=group named by its caption (a <label> would forward clicks to its first button).
  let groupId = 0;
  function seg(label, options, current, onPick) {
    const id = `bdr-mgrp-${++groupId}`;
    const lab = el(`<div class="ctl wide" role="group" aria-labelledby="${id}"><span id="${id}">${label}</span><span class="segbox"><span class="seg"></span></span></div>`);
    const box = lab.querySelector('.seg');
    for (const [value, text] of options) {
      const b = el(`<button type="button" aria-pressed="${value === current}">${text}</button>`);
      b.addEventListener('click', () => { box.querySelectorAll('button').forEach((x) => x.setAttribute('aria-pressed', String(x === b))); onPick(value); });
      box.appendChild(b);
    }
    return lab;
  }
  // Spread label y positions so that no two are closer than `gap` (times the number of lines of the
  // upper label, `lines[i]`), keeping their order.
  function spread(ys, gap, lo, hi, lines = []) {
    const idx = ys.map((y, i) => [y, i]).sort((a, b) => a[0] - b[0]);
    const out = idx.map(([y]) => y), h = (k) => gap * (lines[idx[k][1]] || 1);
    for (let k = 1; k < out.length; k++) out[k] = Math.max(out[k], out[k - 1] + h(k - 1));
    const last = out.length - 1;
    if (out.length && out[last] + gap * ((lines[idx[last][1]] || 1) - 1) > hi) { out[last] = hi - gap * ((lines[idx[last][1]] || 1) - 1); for (let k = last - 1; k >= 0; k--) out[k] = Math.min(out[k], out[k + 1] - h(k)); }
    if (out.length && out[0] < lo) { const s = lo - out[0]; for (let k = 0; k < out.length; k++) out[k] += s; }
    const res = []; idx.forEach(([, i], k) => { res[i] = out[k]; });
    return res;
  }

  // Line chart against the measured batch sizes, which are powers of two and drawn equally spaced.
  // series: [{ label, color, width, dash, dots, ys: [v|null per batch], tag }]
  // opt: { W, H, y0, y1, ticks, yFmt, yTitle, ref: { y, label }, bands: [{ ys0, ys1, color }], hover(i) -> html, out }
  function lineChart(pic, series, opt) {
    const c = colors(), W = opt.W, H = opt.H || 300;
    // narrow screens: the series names go in a legend under the chart instead of the right margin
    const narrow = W < 520;
    const labW = narrow ? 0 : Math.min(204, Math.max(92, ...series.map((s) => 7.4 * Math.max(...s.label.split('\n').map((t) => t.length)) + 14)));
    const m = { l: 46, r: narrow ? 12 : labW + 8, t: 30, b: 42 };
    const n = Bs.length, X = (i) => m.l + (i / (n - 1)) * (W - m.l - m.r);
    const Y = (v) => m.t + (1 - (v - opt.y0) / (opt.y1 - opt.y0)) * (H - m.t - m.b);
    let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${opt.aria || ''}">`;
    for (const t of opt.ticks) s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(t)}" y2="${Y(t)}" stroke="${c.rule}"/><text x="${m.l - 7}" y="${Y(t) + 4}" text-anchor="end">${opt.yFmt(t)}</text>`;
    Bs.forEach((B, i) => { s += `<text x="${X(i)}" y="${H - m.b + 16}" text-anchor="middle">${B}</text>`; });
    s += `<text x="${(m.l + W - m.r) / 2}" y="${H - 6}" text-anchor="middle" class="ink">batch B (log scale)</text>`;
    s += `<text x="4" y="14" class="ink">${opt.yTitle}</text>`;
    for (const bd of opt.bands || []) {
      // fill between two series, split where they cross, coloured by which one is above
      for (let i = 0; i < n - 1; i++) {
        const a0 = bd.ys0[i], a1 = bd.ys0[i + 1], b0 = bd.ys1[i], b1 = bd.ys1[i + 1];
        if ([a0, a1, b0, b1].some((v) => v == null)) continue;
        const d0 = a0 - b0, d1 = a1 - b1;
        const poly = (pts, col) => { s += `<polygon points="${pts.map(([x, y]) => `${x},${y}`).join(' ')}" fill="${col}" fill-opacity="0.16"/>`; };
        if (d0 * d1 >= 0) poly([[X(i), Y(a0)], [X(i + 1), Y(a1)], [X(i + 1), Y(b1)], [X(i), Y(b0)]], (d0 + d1) >= 0 ? bd.up : bd.down);
        else {
          const t = d0 / (d0 - d1), xm = X(i) + t * (X(i + 1) - X(i)), ym = Y(a0 + t * (a1 - a0));
          poly([[X(i), Y(a0)], [xm, ym], [X(i), Y(b0)]], d0 > 0 ? bd.up : bd.down);
          poly([[xm, ym], [X(i + 1), Y(a1)], [X(i + 1), Y(b1)]], d1 > 0 ? bd.up : bd.down);
        }
      }
    }
    for (const ar of opt.areas || []) {
      // a shaded band between lo and hi, broken where either is missing
      let seg = [];
      const flushA = () => { if (seg.length > 1) s += `<polygon points="${[...seg.map(([i, l]) => `${X(i)},${Y(l)}`), ...seg.slice().reverse().map(([i, , h]) => `${X(i)},${Y(h)}`)].join(' ')}" fill="${ar.color}" fill-opacity="0.15"/>`; seg = []; };
      ar.lo.forEach((l, i) => { const h = ar.hi[i]; if (l == null || h == null) flushA(); else seg.push([i, l, h]); });
      flushA();
    }
    if (opt.ref) s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(opt.ref.y)}" y2="${Y(opt.ref.y)}" stroke="${c.ink2}" stroke-width="1.3" stroke-dasharray="${opt.ref.dash || ''}"/>`;
    const ends = [];
    for (const sr of series) {
      const pts = sr.ys.map((v, i) => (v == null ? null : [X(i), Y(v)]));
      let run = [];
      const flush = () => { if (run.length > 1) s += `<polyline fill="none" stroke="${sr.color}" stroke-width="${sr.width || 2}" stroke-linejoin="round" stroke-linecap="round" ${sr.dash ? `stroke-dasharray="${sr.dash}"` : ''} stroke-opacity="${sr.op ?? 1}" points="${run.join(' ')}"/>`; run = []; };
      pts.forEach((p) => { if (p) run.push(`${p[0]},${p[1]}`); else flush(); });
      flush();
      if (sr.dots) pts.forEach((p) => { if (p) s += `<circle cx="${p[0]}" cy="${p[1]}" r="${sr.width > 2 ? 3.6 : 3}" fill="${sr.color}" stroke="${c.bg}" stroke-width="1.5"/>`; });
      sr.pts = pts;
      const last = [...pts].reverse().find((p) => p);
      if (last && sr.label) ends.push({ x: last[0], y: last[1], sr });
    }
    // the reference line's label goes last, over the curves, at the right end
    if (opt.ref) s += opt.ref.at === 'right' ? `<text x="${W - m.r - 4}" y="${Y(opt.ref.y) - 6}" text-anchor="end" class="halo">${opt.ref.label}</text>` : `<text x="${m.l + 6}" y="${Y(opt.ref.y) - 6}" class="halo">${opt.ref.label}</text>`;
    // the selected batch: an enlarged point on every highlighted series
    s += '<g class="sel" pointer-events="none">';
    series.forEach((sr) => { if (sr.group) return; sr.pts.forEach((p, i) => { if (p) s += `<circle data-i="${i}" cx="${p[0]}" cy="${p[1]}" r="5.5" fill="${sr.color}" stroke="${c.bg}" stroke-width="2" visibility="hidden"/>`; }); });
    s += '</g>';
    const lab = ends.filter((e) => !e.sr.group), nl = lab.map((e) => e.sr.label.split('\n').length);
    const ly = spread(lab.map((e) => e.y + 4), 15, m.t + 6, H - m.b, nl);
    if (!narrow) lab.forEach((e, k) => {
      s += `<line x1="${e.x + 4}" x2="${W - m.r + 4}" y1="${e.y}" y2="${ly[k] - 4}" stroke="${e.sr.color}" stroke-opacity="0.35" stroke-dasharray="1.5 3"/>`;
      const tl = e.sr.label.split('\n').map((t, j) => `<tspan x="${W - m.r + 8}" dy="${j ? 15 : 0}">${t}</tspan>`).join('');
      s += `<text x="${W - m.r + 8}" y="${ly[k]}" style="fill:${e.sr.labelColor || e.sr.color};font-weight:${e.sr.bold ? 600 : 400}">${tl}</text>`;
    });
    // hover columns
    s += '<g class="hov">';
    Bs.forEach((B, i) => {
      const x0 = i === 0 ? m.l - 10 : (X(i - 1) + X(i)) / 2, x1 = i === n - 1 ? W - m.r + 4 : (X(i) + X(i + 1)) / 2;
      s += `<rect data-i="${i}" x="${x0}" y="${m.t}" width="${x1 - x0}" height="${H - m.b - m.t}" fill="transparent"/>`;
    });
    s += `</g><line class="cross" pointer-events="none" x1="0" x2="0" y1="${m.t}" y2="${H - m.b}" stroke="${c.ink2}" stroke-width="1" visibility="hidden"/>`;
    const leg = []; const seen = new Set();
    for (const e of [...ends].reverse()) {
      if (e.sr.group) { if (seen.has(e.sr.group)) continue; seen.add(e.sr.group); leg.push({ sr: { ...e.sr, label: e.sr.group } }); } else leg.push(e);
    }
    const legItems = narrow ? leg : leg.filter((e) => series.some((sr) => sr.group === e.sr.label));
    const legend = legItems.length ? `<div class="mlegend">${legItems.map((e) => `<span><svg width="22" height="10" aria-hidden="true"><line x1="1" x2="21" y1="5" y2="5" stroke="${e.sr.color}" stroke-width="${Math.min(3, e.sr.width || 2)}" ${e.sr.dash ? `stroke-dasharray="${e.sr.dash}"` : ''}/></svg>${e.sr.label.replace('\n', ' ')}</span>`).join('')}</div>` : '';
    pic.innerHTML = `${s}</svg>${legend}`;
    const svg = pic.querySelector('svg'), cross = svg.querySelector('.cross');
    const show = (i) => {
      pic.dataset.sel = i;
      cross.setAttribute('x1', X(i)); cross.setAttribute('x2', X(i)); cross.setAttribute('visibility', 'visible');
      svg.querySelectorAll('.sel circle').forEach((c0) => c0.setAttribute('visibility', +c0.dataset.i === i ? 'visible' : 'hidden'));
      if (opt.out && opt.hover) opt.out.innerHTML = opt.hover(i);
    };
    svg.querySelectorAll('.hov rect').forEach((r) => {
      r.addEventListener('pointerenter', () => show(+r.dataset.i));
      r.addEventListener('pointerdown', () => show(+r.dataset.i));
    });
    // keyboard: focus the chart, then the arrow keys step through the batches
    let ki = pic.dataset.sel != null ? +pic.dataset.sel : 0;
    svg.setAttribute('tabindex', '0');
    svg.addEventListener('keydown', (ev) => {
      const d = { ArrowRight: 1, ArrowLeft: -1, Home: -n, End: n }[ev.key];
      if (!d) return;
      ev.preventDefault();
      ki = Math.max(0, Math.min(n - 1, +(pic.dataset.sel || 0) + d));
      show(ki);
    });
    // the selection persists: it starts at the first batch and stays where the reader leaves it
    const first = series.find((sr) => !sr.group) ? Math.max(0, series.find((sr) => !sr.group).pts.findIndex((p) => p)) : 0;
    // a kept selection that falls on a batch not measured here moves to the nearest measured one
    const main = series.filter((sr) => !sr.group);
    const has = (i) => main.some((sr) => sr.pts[i]);
    let want = pic.dataset.sel != null && pic.dataset.sel !== '' ? Math.min(n - 1, +pic.dataset.sel) : first;
    if (!has(want)) { for (let d = 1; d < n; d++) { if (want - d >= 0 && has(want - d)) { want -= d; break; } if (want + d < n && has(want + d)) { want += d; break; } } }
    show(want);
  }
  // a readout: a heading and a short list of label, value pairs
  const ro = (head, items) => `<div class="ro-h">${head}</div><div class="ro-g">${items.map(([l, v, cls]) => `<span class="ro-l${cls ? ` ${cls}` : ''}">${l}</span><span class="ro-v${cls ? ` ${cls}` : ''}">${v}</span>`).join('')}</div>`;
  const frame = (root) => {
    const ctl = el('<div class="fig-controls mctl"></div>'), pic = el('<div class="mchart"></div>'), out = el('<div class="readout" aria-live="polite"></div>');
    root.append(ctl, pic, out);
    return { ctl, pic, out };
  };
  const contextSeg = (st, draw) => seg('context C', Cs.map((C) => [C, kc(C)]), st.C, (v) => { st.C = v; draw(); });

  // ---------------------------------------------------------------- the gain, from the exact roofline gain to the measurement
  const LADDER = {
    a: { k: 'roof_ind_ds', label: '(a) datasheet rates,\nindependent routing', long: '(a) datasheet rates, independent routing', dash: '2 4', w: 1.8, col: 'muted' },
    b: { k: 'h', label: '(b) complete gain Γ̄', long: '(b) complete gain Γ̄ (Definition 6), vLLM\'s kernels', dash: '', w: 2.2, col: 'ink' },
    c: { k: 'measured2', label: '(c) measured,\nvLLM\'s kernels', long: '(c) measured with vLLM\'s kernels', dash: '6 4', w: 2.4, col: 'meas', dots: true },
    d: { k: 'measured', label: '(d) measured,\nnew kernels', long: '(d) measured with the new kernels of Part 7', dash: '', w: 2.8, col: 'meas', dots: true },
    m: { k: 'measured2', label: 'measured,\nvLLM kernels', long: 'measured with vLLM kernels', dash: '', w: 2.8, col: 'meas', dots: true },
    x: { k: 'pred', label: 'complete gain Γ̄,\nnew kernels', long: 'complete gain Γ̄ (Definition 6), new kernels', dash: '7 4', w: 2.2, col: 'ink', dots: true },
  };
  const MEASURED = new Set(['c', 'd', 'm']);
  function mLadder(root) {
    const keys = (root.dataset.series || 'a,b,c,d').split(',');
    const st = { C: Cs[0] };
    const { ctl, pic, out } = frame(root);
    ctl.append(contextSeg(st, () => draw()));
    const all = Object.values(D.gains).flatMap((r) => keys.map((k) => r[LADDER[k].k])).filter((v) => v != null);
    const y1 = Math.ceil(Math.max(...all) + 0.4);
    function draw() {
      const c = colors();
      const series = keys.map((k) => {
        const L = LADDER[k];
        return { label: L.label, color: c[L.col], labelColor: L.col === 'muted' ? c.ink2 : undefined, width: L.w, dash: L.dash,
          dots: L.dots || k === 'b', bold: MEASURED.has(k) || k === 'b' || k === 'x',
          ys: Bs.map((B) => (D.gains[key(B, st.C)] || {})[L.k] ?? null) };
      });
      lineChart(pic, series, {
        W: widthOf(pic), H: 310, y0: 0, y1, ticks: Array.from({ length: y1 + 1 }, (_, i) => i), yFmt: (v) => `${v}×`, yTitle: keys.some((k) => MEASURED.has(k)) ? 'TD over AR: roofline or measured gain' : 'roofline gain, TD over AR',
        ref: { y: 1, label: innerWidth < 480 ? 'parity' : 'parity: below it AR is faster' }, out, aria: `Gain against batch at context ${kc(st.C)}`,
        hover: (i) => {
          const r = D.gains[key(Bs[i], st.C)], head = `B = ${Bs[i]}, C = ${kc(st.C)}`;
          if (!r) return ro(head, [['not measured', Bs[i] === 64 && st.C === 65536 ? 'the batch did not fit in memory' : 'with the new kernels, the batch did not fit in memory']]);
          return ro(head, keys.map((k) => [LADDER[k].long, `${f2(r[LADDER[k].k])}×`, MEASURED.has(k) ? 'meas' : '']));
        },
      });
    }
    draw(); watch(pic, draw);
  }

  // ---------------------------------------------------------------- Efficiency identity of Part 6: the two efficiencies
  // under the empirical roofline of Part 5 (the empirical roofline gain) or the complete roofline (Definition 6, new kernels' launch counts)
  function mEff(root) {
    const st = { C: Cs[0], roof: 'emp' };
    const { ctl, pic, out } = frame(root);
    ctl.append(seg('roofline', [['emp', 'empirical (Part 5)'], ['comp', 'complete (Definition 6)']], st.roof, (v) => { st.roof = v; draw(); }));
    ctl.append(contextSeg(st, () => draw()));
    const EC = D.eta3c || { td: {}, ar: {} };
    function eff(dec, B) {
      const k = key(B, st.C), g = D.gains[k];
      if (!g) return null;
      if (st.roof === 'emp') return (dec === 'td' ? g.eta_td : g.eta_ar) ?? null;
      return (EC[dec][k] || {}).step ?? null;
    }
    function draw() {
      const c = colors(), comp = st.roof === 'comp', bar = comp ? '&#772;' : '';
      const td = Bs.map((B) => eff('td', B)), ar = Bs.map((B) => eff('ar', B));
      lineChart(pic, [
        { label: 'TD', color: c.td, width: 2.6, dots: true, bold: true, ys: td },
        { label: 'AR', color: c.ar, width: 2.6, dots: true, bold: true, ys: ar },
      ], {
        W: widthOf(pic), H: 300, y0: 0, y1: 1, ticks: [0, 0.2, 0.4, 0.6, 0.8, 1], yFmt: (v) => v.toFixed(1),
        yTitle: comp ? 'complete efficiency η̄ = complete roofline / measured time' : 'efficiency η = roofline / measured time',
        bands: [{ ys0: td, ys1: ar, up: c.td, down: c.ar }], out, aria: `Step efficiencies of TD and AR against batch at context ${kc(st.C)}, ${comp ? 'complete' : 'empirical'} roofline`,
        hover: (i) => {
          const B = Bs[i], r = D.gains[key(B, st.C)], head = `B = ${B}, C = ${kc(st.C)}`;
          if (!r) return ro(head, [['not measured', '']]);
          const et = eff('td', B), ea = eff('ar', B), q = et / ea, ref = comp ? r.pred : r.roof, name = comp ? 'complete gain' : 'empirical roofline gain';
          return ro(head, [[`TD step efficiency η${bar}<sup>TD</sup>`, f2(et), 'td'], [`AR step efficiency η${bar}<sup>AR</sup>`, f2(ea), 'ar'],
            [`measured gain / ${name} = η${bar}<sup>TD</sup>/η${bar}<sup>AR</sup>`, `${f2(q)} (${f2(r.measured)} against ${f2(ref)})`]]);
        },
      });
    }
    draw(); watch(pic, draw);
  }

  // ---------------------------------------------------------------- efficiency of each component
  const COMPS = [['experts', 'experts'], ['attnG', 'global attention'], ['dense', 'dense GEMMs and router'], ['attnW', 'window attention'], ['head', 'head, sampler, self-cond.']];
  // target efficiency of each component, Definition 7
  const TARGET = (dec, comp) => (comp === 'experts' ? (dec === 'td' ? 0.90 : 0.58) : comp === 'attnG' && dec === 'td' ? 0.72 : 0.8);
  function mComp(root) {
    const src0 = root.dataset.src || 'eta3';
    const st = { C: Cs[0], focus: 'experts', mode: src0 === 'eta2' ? 'td2' : 'td3' };
    const MODES = { td3: ['eta3', 'td', 'TD, new kernels'], td2: ['eta2', 'td', 'TD, vLLM kernels'], ar: ['eta3', 'ar', 'AR'] };
    const { ctl, pic, out } = frame(root);
    if (src0 !== 'eta2') ctl.append(seg('decoder', Object.entries(MODES).map(([k, v]) => [k, v[2]]), st.mode, (v) => { st.mode = v; draw(); }));
    ctl.append(seg('highlight', COMPS.map(([k, n]) => [k, n.replace(', sampler, self-cond.', ' and sampler')]), st.focus, (v) => { st.focus = v; draw(); }));
    ctl.append(contextSeg(st, () => draw()));
    function draw() {
      const c = colors(), [src, m, name] = MODES[st.mode];
      const val = (B, comp) => { const r = (D[src][m] || {})[key(B, st.C)]; return r ? r[comp] ?? null : null; };
      const series = COMPS.filter(([k]) => k !== st.focus).map(([k, n]) => ({ label: n, color: c.rule, labelColor: c.muted, width: 1.6, ys: Bs.map((B) => val(B, k)) }));
      series.push({ label: 'whole step', color: c.ink2, width: 1.8, dash: '6 4', ys: Bs.map((B) => val(B, 'step')) });
      const fn = COMPS.find(([k]) => k === st.focus)[1], tgt = TARGET(m, st.focus);
      series.push({ label: fn, color: m === 'td' ? c.td : c.ar, width: 3, dots: true, bold: true, ys: Bs.map((B) => val(B, st.focus)) });
      lineChart(pic, series, {
        W: widthOf(pic), H: 310, y0: 0, y1: 1, ticks: [0, 0.2, 0.4, 0.6, 0.8, 1], yFmt: (v) => v.toFixed(1), yTitle: 'efficiency η = roofline / measured time',
        ref: { y: tgt, label: `target η<tspan baseline-shift="super" font-size="0.75em">⋆</tspan> = ${tgt.toFixed(2)} (Definition 7)`, dash: '3 3', at: 'right' }, out, aria: `${name}: efficiency of each component against batch`,
        hover: (i) => {
          const r = (D[src][m] || {})[key(Bs[i], st.C)], head = `${name}, B = ${Bs[i]}, C = ${kc(st.C)}`;
          if (!r) return ro(head, [['not measured', '']]);
          const parts = COMPS.map(([k, n]) => [n, r[k], k === st.focus]).filter(([, v]) => v != null).sort((a, b) => a[1] - b[1]);
          return ro(head, [['whole step', f2(r.step)], ...parts.map(([n, v, on]) => [n.replace('head, sampler, self-cond.', 'vocabulary head, sampler and self-conditioning'), f2(v), on ? 'hi' : '']), [`target of ${fn} (Definition 7)`, tgt.toFixed(2)]]);
        },
      });
    }
    draw(); watch(pic, draw);
  }

  // ---------------------------------------------------------------- where the remaining time goes
  const RCOMPS = [['experts', 'experts'], ['outside', 'other kernels'], ['head', 'head, sampler, self-cond.'], ['dense', 'dense GEMMs and router'], ['attnG', 'global attention'], ['attnW', 'window attention'], ['idle', 'idle']];
  function mRecover(root) {
    const st = { C: Cs[0], B: 8 };
    const { ctl, pic, out } = frame(root);
    const bseg = () => seg('batch B', Bs.filter((B) => D.share.td[key(B, st.C)]).map((B) => [B, String(B)]), st.B, (v) => { st.B = v; draw(); });
    let bl = bseg();
    ctl.append(contextSeg(st, () => { if (!D.share.td[key(st.B, st.C)]) st.B = Bs.filter((B) => D.share.td[key(B, st.C)]).pop(); const nb = bseg(); ctl.replaceChild(nb, bl); bl = nb; draw(); }), bl);
    function draw() {
      const c = colors(), W = widthOf(pic), sh = D.share.td[key(st.B, st.C)], rc = D.recoverable.td[key(st.B, st.C)];
      const rows = RCOMPS.map(([k, n]) => ({ k, n, s: sh[k] || 0, r: rc[k] || 0 })).sort((a, b) => b.r - a.r || b.s - a.s);
      const narrow = W < 520, lw = narrow ? 128 : 200, m = { l: lw, r: 44, t: narrow ? 38 : 24, b: 30 }, rh = 30, H = m.t + rows.length * rh + m.b;
      if (narrow) rows.forEach((x) => { x.n = x.n.replace('head, sampler, self-cond.', 'head, sampler…').replace('dense GEMMs and router', 'dense, router').replace('window attention', 'window attn.').replace('global attention', 'global attn.'); });
      const xmax = Math.max(0.2, Math.ceil(Math.max(...rows.map((x) => x.s)) * 10) / 10), X = (v) => m.l + (v / xmax) * (W - m.l - m.r);
      let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Share of TD's step by component, recoverable part highlighted">`;
      for (let t = 0; t <= xmax + 1e-9; t += narrow && xmax > 0.25 ? 0.2 : 0.1) s += `<line x1="${X(t)}" x2="${X(t)}" y1="${m.t - 4}" y2="${H - m.b}" stroke="${c.rule}"/><text x="${X(t)}" y="${H - m.b + 15}" text-anchor="middle">${pc(t)}</text>`;
      s += `<text x="4" y="13" class="ink">share of TD's step, B = ${st.B}, C = ${kc(st.C)}</text>`;
      const ly = narrow ? 29 : 13, lx1 = narrow ? 4 : W - m.r - 196, lx2 = lx1 + 98;
      s += `<rect x="${lx1}" y="${ly - 9}" width="11" height="9" rx="1.5" fill="${c.muted}" fill-opacity="0.35"/><text x="${lx1 + 15}" y="${ly}">at target</text>`;
      s += `<rect x="${lx2}" y="${ly - 9}" width="11" height="9" rx="1.5" fill="${c.td}"/><text x="${lx2 + 15}" y="${ly}" class="td">recoverable</text>`;
      rows.forEach((x, i) => {
        const y = m.t + i * rh + 5, h = rh - 10, keep = Math.max(0, x.s - x.r);
        s += `<text x="${m.l - 8}" y="${y + h / 2 + 4}" text-anchor="end" class="ink">${x.n}</text>`;
        s += `<rect x="${X(0)}" y="${y}" width="${X(keep) - X(0)}" height="${h}" fill="${c.muted}" fill-opacity="0.35"><title>${x.n}: at target ${pc(keep)}</title></rect>`;
        s += `<rect x="${X(keep)}" y="${y}" width="${X(x.s) - X(keep)}" height="${h}" fill="${c.td}"><title>${x.n}: recoverable ${pc(x.r)}</title></rect>`;
        s += `<text x="${X(x.s) + 6}" y="${y + h / 2 + 4}" class="${x.r >= 0.05 ? 'strong' : ''}">${pc(x.r)}</text>`;
      });
      pic.innerHTML = `${s}</svg>`;
      const top = rows[0], tot = rows.reduce((a, x) => a + x.r, 0);
      out.innerHTML = ro(`B = ${st.B}, C = ${kc(st.C)}`, [['largest recoverable share', `${top.n}, ${pc(top.r)} of the step`, 'td'], ['all components together', `${pc(tot)} of the step`]]);
    }
    draw(); watch(pic, draw);
  }

  // ---------------------------------------------------------------- what the two kernels change
  function mVs2(root) {
    const { pic, out } = frame(root);
    function draw() {
      const c = colors(), op = [0.35, 0.55, 0.78, 1];
      const series = Cs.map((C, j) => ({ label: `context ${kc(C)}`, color: c.td, width: 1.5 + 0.5 * j, dots: true, bold: j === Cs.length - 1,
        ys: Bs.map((B) => (D.vs2.td[key(B, C)] || {}).ratio ?? null), op: op[j] }));
      lineChart(pic, series, {
        W: widthOf(pic), H: 290, y0: 1, y1: 1.3, ticks: [1, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3], yFmt: (v) => `${v.toFixed(2)}×`, yTitle: 'throughput, new kernels / vLLM\'s',
        out, aria: 'TD speed-up from the two kernels against batch, one line per context',
        hover: (i) => ro(`B = ${Bs[i]}: new kernels over vLLM's`, Cs.map((C) => { const r = D.vs2.td[key(Bs[i], C)]; return [`context ${kc(C)}`, r ? `${f2(r.ratio)}×` : 'not measured']; })),
      });
    }
    draw(); watch(pic, draw);
  }

  // ---------------------------------------------------------------- Proposition 1 against the measurement
  function mProp1(root) {
    const st = { C: Cs[0] };
    const { ctl, pic, out } = frame(root);
    ctl.append(contextSeg(st, () => draw()));
    function draw() {
      const c = colors(), p = (B) => D.prop1[key(B, st.C)] || {}, g = (B) => D.gains[key(B, st.C)] || {};
      lineChart(pic, [
        { label: 'Prop. 1,\nindependent routing', color: c.muted, labelColor: c.ink2, width: 1.8, dash: '6 4', ys: Bs.map((B) => p(B).gain_ind ?? null) },
        { label: 'Prop. 1,\nmeasured routing', color: c.ink2, width: 2, dash: '2 3', bold: true, ys: Bs.map((B) => p(B).gain_meas ?? null) },
        { label: 'measured', color: c.meas, width: 2.8, dots: true, bold: true, ys: Bs.map((B) => (D.gains[key(B, st.C)] ? g(B).measured : null)) },
      ], {
        W: widthOf(pic), H: 300, y0: 0, y1: 8, ticks: [0, 1, 2, 3, 4, 5, 6, 7, 8], yFmt: (v) => `${v}×`, yTitle: 'TD over AR: roofline or measured gain',
        ref: { y: 1, label: 'parity: below it AR is faster' }, out, aria: `Proposition 1 and the measured gain against batch at context ${kc(st.C)}`,
        hover: (i) => {
          const q = D.prop1[key(Bs[i], st.C)], r = D.gains[key(Bs[i], st.C)], head = `B = ${Bs[i]}, C = ${kc(st.C)}`;
          if (!q || !r) return ro(head, [['not measured', '']]);
          return ro(head, [['Proposition 1, independent routing (A3)', `${f2(q.gain_ind)}× (Π<sub>lin</sub> = ${f2(q.Pi_ind)})`], ['Proposition 1, measured routing', `${f2(q.gain_meas)}× (Π<sub>lin</sub> = ${f2(q.Pi_meas)})`], ['measured', `${f2(r.measured)}×`, 'meas']]);
        },
      });
    }
    draw(); watch(pic, draw);
  }

  // ---------------------------------------------------------------- the experts a pass touches
  function mRouting(root) {
    const st = { C: Cs[0], m: 'td' };
    const { ctl, pic, out } = frame(root);
    ctl.append(seg('decoder', [['td', 'TD: 256 positions per sequence'], ['ar', 'AR: one token per sequence']], st.m, (v) => { st.m = v; draw(); }), contextSeg(st, () => draw()));
    function draw() {
      const c = colors(), R = D.routing[st.m], v = (B, k) => (R[key(B, st.C)] || {})[k] ?? null, col = st.m === 'td' ? c.td : c.ar;
      lineChart(pic, [
        { label: 'independent, uniform', color: c.muted, labelColor: c.ink2, width: 1.8, dash: '2 4', ys: Bs.map((B) => v(B, 'uni')) },
        { label: 'independent,\nmeasured popularity', color: c.muted, labelColor: c.ink2, width: 1.8, dash: '7 4', ys: Bs.map((B) => v(B, 'pop')) },
        { label: 'exponential law', color: c.ink, width: 1.8, dash: '1 3', ys: Bs.map((B) => v(B, 'exp')) },
        { label: `${st.m.toUpperCase()}, measured`, color: col, width: 2.8, dots: true, bold: true, ys: Bs.map((B) => v(B, 'meas')) },
      ], {
        W: widthOf(pic), H: 300, y0: 0, y1: 128, ticks: [0, 32, 64, 96, 128], yFmt: (x) => String(x), yTitle: widthOf(pic) < 480 ? 'distinct experts per layer, U (of 128)' : 'distinct experts per layer and pass, U (of 128)',
        areas: [{ lo: Bs.map((B) => v(B, 'meas_lo')), hi: Bs.map((B) => v(B, 'meas_hi')), color: col }], out,
        aria: `Distinct experts per layer against batch, ${st.m.toUpperCase()}, context ${kc(st.C)}`,
        hover: (i) => {
          const r = R[key(Bs[i], st.C)], head = `${st.m.toUpperCase()}, B = ${Bs[i]}, C = ${kc(st.C)}`;
          if (!r) return ro(head, [['not measured', '']]);
          return ro(`${head}: ${Math.round(r.N)} tokens per pass`, [['measured U', `${r.meas.toFixed(1)} (repeats ${r.meas_lo.toFixed(0)}–${r.meas_hi.toFixed(0)})`, st.m],
            ['exponential law', r.exp.toFixed(1)], ['independent, measured popularity', r.pop.toFixed(1)], ['independent, uniform', r.uni.toFixed(1)]]);
        },
      });
    }
    draw(); watch(pic, draw);
  }

  // ---------------------------------------------------------------- the chip, and what the two kernels of Part 7 change
  // Written for readers who do not write kernels. Every number is stated in Appendix C (or, for the chip,
  // elsewhere in the text): the bytes each expert kernel writes per MoE layer at TD batch 32 (Figure 64),
  // shared memory per thread block (Figure 67), the busy share of FlashAttention 4's tensor cores, and
  // the per-tile timings of the pair kernel's exchange. Totals only add the sizes of Figure 64.
  // rows: [kernel, how many kernels, MB written to HBM (null: no size given; 'L2': summed on the chip), what it does]
  const CHIP = {
    experts: {
      old: { name: "vLLM's kernels", short: 'vLLM', rows: [
        ['quantise x', 2, null, 'Convert the layer input <i>x</i> to 8-bit numbers (FP8), the format the matrix multiplications read. vLLM does this in two kernels; Figure 63 gives no size for their output.'],
        ['sort rows by expert', 1, null, 'Each token goes to 8 of the 128 experts. This kernel sorts the (token, expert) pairs by expert, so that the rows of one expert sit together.'],
        ['GEMM 1 (gate, up)', 1, 185, 'First matrix multiplication (GEMM): each row times its expert\'s gate and up matrices. The result leaves the chip: 185 MB written to HBM.'],
        ['act_and_mul', 1, 92, 'A separate kernel reads that result back from HBM, applies the activation gelu(gate) · up, and writes it to HBM again: 92 MB.'],
        ['quantise a', 2, 46, 'Two more kernels read the activation back, convert it to FP8 and write it again: 46 MB.'],
        ['GEMM 2, a row per pair', 1, 369, 'Second matrix multiplication, with the down matrix. It writes one output row per (token, expert) pair, so 8 rows per token: 369 MB, the largest tensor of the layer.'],
        ['moe_sum', 1, 46, 'A last kernel reads the 369 MB back from HBM only to add up each token\'s 8 rows, weighted by the router, into the output: 46 MB.'],
      ] },
      new: { name: 'the rewrite (moe_ws)', short: 'moe_ws', rows: [
        ['quantise x, per token', 1, 23, 'Convert <i>x</i> to FP8 with one scale per token, in a single kernel: 23 MB.'],
        ['sort rows by expert', 1, null, 'As before, sort the (token, expert) pairs by expert.'],
        ['GEMM 1 + activation', 1, 101, 'First matrix multiplication with the activation built in. The weights are stored once so that a tile holds gate and up columns side by side, so gelu(gate) · up is applied in the SM\'s registers before anything leaves it. Only the activation is written: 101 MB.'],
        ['quantise a, per row', 1, 50, 'Convert the activation to FP8 with one scale per row. The scale needs the largest value of the whole row, which no single tile of the GEMM sees, so this stays a separate pass: 50 MB.'],
        ['zero y', 1, null, 'Set the output <i>y</i> to zero, since the next kernel adds into it.'],
        ['GEMM 2 + add into y', 1, 46, 'Second matrix multiplication. Each output row is multiplied by its routing weight and added straight into its token\'s output, with atomic additions (additions that stay correct when several SMs add to the same place). It writes only the output, 46 MB, and no kernel reads 369 MB of rows back.'],
      ] },
    },
  };
  const mbOf = (rows, upto = rows.length - 1) => rows.slice(0, upto + 1).reduce((n, r) => n + (typeof r[2] === 'number' ? r[2] : 0), 0);
  const CHIP_ATTN = {
    old: { name: 'FlashAttention 4', sms: 1, segs: [['Q', 64, 'ink2'], ['K', 64, 'k'], ['V', 64, 'v'], ['P', 8, 'muted']],
      rowLabel: () => 'one thread block, all 512 columns', fits: 'Fits one stage: loads and work take turns',
      key: ['Q, K, V: tiles of 64 queries, keys and', 'values, each at all 512 columns', 'P: the 64 × 64 attention weights'] },
    new: { name: 'the pair kernel (attn512)', sms: 2, segs: [['Q', 64, 'ink2'], ['K1', 32, 'k'], ['K2', 32, 'k'], ['V1', 32, 'v'], ['V2', 32, 'v'], ['Z', 32, 'muted']],
      rowLabel: (k) => `thread block ${k}, columns ${256 * k}–${256 * k + 255}`, fits: 'Frees room: a second stage, as drawn',
      key: ['Q: 128 query rows at 256 columns', 'K1, V1 and K2, V2: two buffers (stages)', 'of keys and values', 'Z: two buffers for the exchanged scores'] },
  };
  const P = (head, ...paras) => `<div class="ro-h">${head}</div>${paras.map((t) => `<p class="ro-p">${t}</p>`).join('')}`;
  const CHIP_TIPS = {
    sm: ['132 SMs (streaming multiprocessors)', 'The chip\'s processors. Each has its own tensor cores (the units that multiply matrices), 256 KB of registers and about 227 KB of shared memory, a small scratchpad next to the tensor cores. A kernel is one program, spread over all the SMs.'],
    l2: ['L2 cache', 'A memory on the chip, shared by all 132 SMs: much smaller than HBM, and faster to reach.'],
    hbm: ['HBM, the main memory', '141 GB at 4.8 TB/s on the datasheet (4.26 TB/s measured). It sits next to the chip, not on it, so it is the slowest level to reach. What one kernel writes here, the next kernel has to read back.'],
    x: ['The exchange', 'The attention scores need all 512 columns, but each SM holds only 256. After every tile of keys, each SM writes its partial scores into its partner\'s shared memory and waits for the partner\'s.'],
    'tl-load': ['Loading keys and values', 'Copying the next tile of keys and values from HBM into shared memory.'],
    'tl-comp': ['Tensor cores', 'The time the tensor cores spend multiplying: the useful work.'],
    'tl-idle': ['Tensor cores idle', 'The tensor cores wait: for a load to finish (FlashAttention 4) or for the exchange (the pair kernel).'],
    'tl-x': ['The exchange', 'About 0.67 µs to send the partial scores and 0.5 µs to wait for the partner, against 1.5 µs of tensor work per tile of keys (64-key tiles, two stages).'],
    'tl-sync': ['Waiting for the partner', 'About 0.5 µs of synchronisation per tile of keys before the two blocks add their partial scores.'],
  };
  function mChip(root) {
    const st = { tab: 'experts', ver: 'old', hover: null, step: null };
    const { ctl, pic, out } = frame(root);
    let timer = null;
    const steps = el('<div class="ctl wide" role="group" aria-label="Go through the kernels one at a time"><span>kernels</span><span class="segbox chip-steps"></span></div>');
    const box = steps.querySelector('.chip-steps');
    const btn = (t, aria) => { const b = el(`<button type="button" class="fig-btn"${aria ? ` aria-label="${aria}"` : ''}>${t}</button>`); box.appendChild(b); return b; };
    const allB = btn('all at once'), prevB = btn('◀', 'previous kernel'), nextB = btn('▶', 'next kernel'), playB = btn('play');
    const rowsNow = () => CHIP.experts[st.ver].rows;
    const stop = () => { if (timer) { clearInterval(timer); timer = null; } playB.textContent = 'play'; };
    const go = (d) => { const n = rowsNow().length; st.step = st.step == null ? (d > 0 ? 0 : n - 1) : Math.max(0, Math.min(n - 1, st.step + d)); st.hover = null; draw(); };
    allB.addEventListener('click', () => { stop(); st.step = null; draw(); });
    prevB.addEventListener('click', () => { stop(); go(-1); });
    nextB.addEventListener('click', () => { stop(); go(1); });
    playB.addEventListener('click', () => {
      if (timer) { stop(); return; }
      st.step = null; go(1); playB.textContent = 'pause';
      timer = setInterval(() => { if (st.step >= rowsNow().length - 1) stop(); else go(1); }, 2800);
    });
    ctl.append(seg('kernel', [['experts', 'experts (MoE)'], ['attn', 'global attention']], st.tab, (v) => { stop(); st.tab = v; st.hover = null; st.step = null; draw(); }),
      seg('version', [['old', "vLLM's kernels"], ['new', 'the rewrite']], st.ver, (v) => { stop(); st.ver = v; st.hover = null; st.step = null; draw(); }), steps);
    const T = (x, y, t, o = {}) => `<text x="${x}" y="${y}"${o.a ? ` text-anchor="${o.a}"` : ''} style="fill:${o.c || 'currentColor'};font-size:${o.s || 12}px${o.w ? ';font-weight:600' : ''}">${t}</text>`;
    const arrowDown = (x, y1, y2, w, col, op = 0.85) => `<line x1="${x}" y1="${y1}" x2="${x}" y2="${y2 - 5}" stroke="${col}" stroke-width="${w}" stroke-opacity="${op}"/><path d="M${x - 3 - w / 2},${y2 - 7} L${x},${y2} L${x + 3 + w / 2},${y2 - 7} z" fill="${col}" fill-opacity="${op}"/>`;
    function draw() {
      const c = colors(), crit = css('--bdr-critical') || '#b3261e', green = css('--bdr-s3') || c.ink2, amber = css('--bdr-s4') || c.ink2;
      const fillOf = { ink2: c.ink2, k: green, v: amber, muted: c.muted };
      const narrow = (pic.clientWidth || 640) < 560;
      const W = narrow ? 340 : 680, chipW = narrow ? 324 : 330;
      const px = narrow ? 8 : 356, py = narrow ? 384 : 26;  // the right (or lower) panel
      const bw = W - px - 8;
      steps.hidden = st.tab !== 'experts';
      [prevB.disabled, nextB.disabled] = [st.step === 0, st.step != null && st.step >= rowsNow().length - 1];
      allB.classList.toggle('primary', st.step == null);
      let g = '', H = 0;
      // the chip
      const exNew = st.tab === 'experts' && st.ver === 'new', stepRow = st.tab === 'experts' && st.step != null ? rowsNow()[st.step] : null;
      g += `<rect x="4" y="4" width="${chipW}" height="262" rx="10" fill="${c.surface}" stroke="${c.ink}" stroke-width="1.3"/>` + T(16, 22, 'the H200 chip', { c: c.ink, w: 1 });
      const cols = 12, cw = (chipW - 28) / cols, ch = 12.5, gx = 3, gy = 3.2, x0 = 16, y0 = 32;
      const hiSM = st.tab === 'attn' ? (CHIP_ATTN[st.ver].sms === 2 ? [40, 41] : [40]) : [];
      g += `<g data-k="sm" style="cursor:help">`;
      for (let i = 0; i < 132; i++) {
        const cx = x0 + (i % cols) * cw, cy = y0 + Math.floor(i / cols) * (ch + gy), hit = hiSM.includes(i);
        const op = hit ? 0.9 : st.hover === 'sm' || stepRow ? 0.5 : 0.3;
        g += `<rect x="${cx}" y="${cy}" width="${cw - gx}" height="${ch}" rx="2" fill="${hit ? c.hi : c.muted}" fill-opacity="${op}"/>`;
      }
      if (hiSM.length === 2) g += `<rect x="${x0 + 4 * cw - 2}" y="${y0 + 3 * (ch + gy) - 2}" width="${2 * cw + 1}" height="${ch + 4}" rx="3" fill="none" stroke="${c.ink}" stroke-dasharray="3 2"/>`;
      const gridBottom = y0 + 11 * (ch + gy);
      g += T(x0, gridBottom + 11, '132 SMs: the processors', { c: c.ink }) + T(x0, gridBottom + 25, 'with tensor cores, registers, shared memory') + `</g>`;
      const ly = gridBottom + 34;
      const l2text = exNew && (stepRow == null || stepRow[2] === 'L2') ? 'L2: each token\'s 8 rows are added here' : 'L2 cache: on the chip, shared by all SMs';
      g += `<g data-k="l2" style="cursor:help"><rect x="${x0}" y="${ly}" width="${chipW - 28}" height="24" rx="4" fill="${c.muted}" fill-opacity="${st.hover === 'l2' || (stepRow && stepRow[2] === 'L2') ? 0.4 : 0.2}" stroke="${c.muted}"/>` + T(x0 + (chipW - 28) / 2, ly + 16, l2text, { a: 'middle', c: c.ink2 }) + `</g>`;
      // HBM, under the chip
      const hy = 312;
      g += `<g data-k="hbm" style="cursor:help"><rect x="4" y="${hy}" width="${chipW}" height="40" rx="6" fill="${c.surface}" stroke="${c.ink2}" stroke-opacity="${st.hover === 'hbm' ? 1 : 0.7}"/>`
        + T(4 + chipW / 2, hy + 16, 'HBM: the main memory, off the chip', { a: 'middle', c: c.ink }) + T(4 + chipW / 2, hy + 32, '141 GB at 4.26 TB/s: the slowest level', { a: 'middle', c: c.ink2 }) + `</g>`;
      H = hy + 46;
      if (st.tab === 'experts') {
        const v = CHIP.experts[st.ver], rows = v.rows;
        // traffic to HBM: in the overview one arrow per kernel that writes there; step by step, the current one
        const a1 = ly + 24, a2 = hy - 1;
        if (stepRow == null) {
          const writes = rows.map((r, i) => [r, i]).filter(([r]) => typeof r[2] === 'number');
          writes.forEach(([r, i], k) => {
            const ax = x0 + 24 + (k + 0.5) * ((chipW - 76) / Math.max(1, writes.length)), on = st.hover === `r${i}`;
            g += arrowDown(ax, a1, a2, Math.max(1.4, Math.sqrt(r[2]) / 2.2), on ? crit : c.ink2, on || st.hover == null ? 0.85 : 0.35);
          });
        } else if (typeof stepRow[2] === 'number') {
          const ax = 4 + chipW / 2;
          g += arrowDown(ax, a1, a2, Math.max(1.6, Math.sqrt(stepRow[2]) / 2.2), crit) + T(ax + 14, (a1 + a2) / 2 + 4, `${stepRow[2]} MB written`, { c: crit, w: 1 });
        } else if (stepRow[2] === 'L2') {
          g += T(4 + chipW / 2, (a1 + a2) / 2 + 4, '8 rows summed in L2', { a: 'middle', c: c.ink2 });
        }
        // the kernels, in order, with what each writes to HBM
        const rh = 30, maxMB = 369, barX = px + bw - 108;
        g += T(px, py - 8, `${v.short}: ${rows.reduce((n, r) => n + r[1], 0)} kernels`, { c: c.ink, w: 1 }) + T(barX, py - 8, 'written to HBM');
        rows.forEach((r, i) => {
          const y = py + i * rh, on = st.hover === `r${i}` || st.step === i, dim = st.step != null && st.step !== i;
          g += `<g data-k="r${i}" style="cursor:pointer" opacity="${dim ? 0.45 : 1}"><rect x="${px}" y="${y}" width="${bw}" height="${rh - 4}" rx="4" fill="${on ? c.hi : 'transparent'}" fill-opacity="0.14" stroke="${st.step === i ? c.ink : c.muted}" stroke-opacity="${st.step === i ? 1 : 0.6}"/>`;
          g += T(px + 8, y + 17, `${i + 1}. ${r[0]}${r[1] > 1 ? ` (${r[1]} kernels)` : ''}`, { c: c.ink });
          if (typeof r[2] === 'number') g += `<rect x="${barX}" y="${y + 8}" width="${Math.max(2, 54 * r[2] / maxMB)}" height="10" rx="2" fill="${st.step === i ? crit : c.ink2}" fill-opacity="0.8"/>` + T(barX + 58, y + 17, `${r[2]} MB`, { c: c.ink2 });
          else if (r[2] === 'L2') g += T(barX, y + 17, 'stays in L2', { c: c.ink2 });
          else g += T(barX, y + 17, '–', { c: c.muted });
          g += `</g>`;
        });
        // running totals: bytes written to HBM by one MoE layer, both versions
        let ty = py + rows.length * rh + 14;
        const tw = bw - 158;
        const full = { old: mbOf(CHIP.experts.old.rows), new: mbOf(CHIP.experts.new.rows) }, top = Math.max(full.old, full.new);
        g += T(px, ty + 4, 'written to HBM by one MoE layer (TD batch 32)', { c: c.ink });
        ty += 12;
        for (const k of ['old', 'new']) {
          const cur = k === st.ver, sofar = cur && st.step != null ? mbOf(CHIP.experts[k].rows, st.step) : full[k];
          g += T(px, ty + 13, k === 'old' ? "vLLM's" : 'rewrite', { c: cur ? c.ink : c.muted });
          g += `<rect x="${px + 60}" y="${ty + 4}" width="${tw * full[k] / top}" height="11" rx="2" fill="${c.muted}" fill-opacity="0.18"/>`;
          g += `<rect x="${px + 60}" y="${ty + 4}" width="${Math.max(0.5, tw * sofar / top)}" height="11" rx="2" fill="${cur ? crit : c.muted}" fill-opacity="${cur ? 0.8 : 0.5}"/>`;
          g += T(px + 66 + tw * full[k] / top, ty + 13, cur && st.step != null ? `${sofar} / ${full[k]} MB` : `${full[k]} MB`, { c: cur ? c.ink : c.muted });
          ty += 20;
        }
        H = Math.max(H, ty + 8);
      } else {
        const v = CHIP_ATTN[st.ver];
        // what one SM's shared memory holds (two SMs for the pair, joined by the exchange)
        const sc = (bw - 56) / 227, lim = px + 227 * sc, gapY = 78, y0b = py + 34;
        g += T(px, py - 8, 'shared memory of one SM', { c: c.ink, w: 1 });
        g += T(lim, py + 12, 'limit: 227 KB per SM', { a: 'end', c: crit });
        for (let k = 0; k < v.sms; k++) {
          const y = y0b + k * gapY;
          let x = px;
          g += T(px, y - 5, v.rowLabel(k));
          for (const [nm, kb, col] of v.segs) {
            const w = kb * sc;
            g += `<rect x="${x}" y="${y}" width="${w - 1.5}" height="24" rx="3" fill="${fillOf[col]}" fill-opacity="0.8"/>`;
            g += T(x + w / 2, y + 16, nm, { a: 'middle', c: c.bg });
            x += w;
          }
          g += `<line x1="${lim}" y1="${y - 2}" x2="${lim}" y2="${y + 26}" stroke="${crit}" stroke-dasharray="4 3"/>`;
          g += T(lim + 5, y + 16, `${v.segs.reduce((n, sg) => n + sg[1], 0)} KB`, { c: c.ink });
        }
        if (v.sms === 2) {  // the exchange, in the gap between the two SMs' bars
          const ya = y0b + 28, yb = y0b + gapY - 18, on = st.hover === 'x', sw = on ? 2.6 : 1.6;
          g += `<g data-k="x" style="cursor:help"><rect x="${px}" y="${ya - 2}" width="${bw - 56}" height="${yb - ya + 4}" fill="transparent"/>`
            + `<line x1="${px + 14}" y1="${ya}" x2="${px + 14}" y2="${yb}" stroke="${c.ink}" stroke-width="${sw}"/><path d="M${px + 10},${yb - 6} L${px + 14},${yb} L${px + 18},${yb - 6}" fill="none" stroke="${c.ink}" stroke-width="${sw}"/>`
            + `<line x1="${px + 30}" y1="${yb}" x2="${px + 30}" y2="${ya}" stroke="${c.ink}" stroke-width="${sw}"/><path d="M${px + 26},${ya + 6} L${px + 30},${ya} L${px + 34},${ya + 6}" fill="none" stroke="${c.ink}" stroke-width="${sw}"/>`
            + T(px + 42, (ya + yb) / 2 + 4, 'exchange of partial scores', { c: c.ink2 }) + `</g>`;
        }
        let yk = y0b + (v.sms - 1) * gapY + 46;
        g += T(px, yk, v.fits, { c: c.ink, w: 1 });
        v.key.forEach((part, k) => { g += T(px, yk + 17 + 15 * k, part); });
        yk += 17 + 15 * v.key.length;
        // the timeline: what the tensor cores do, tile after tile
        const tx0 = narrow ? 8 : 4, tw = W - tx0 - 8, labW = narrow ? 0 : 192;
        let ty = Math.max(H, yk) + 22;
        if (narrow) {
          g += T(tx0, ty, 'Over time, for three tiles of keys', { c: c.ink, w: 1, s: 12 });
          ty += 16; g += T(tx0, ty, st.ver === 'old' ? 'loading and computing take turns' : '64-key tiles, two stages', { c: c.ink2 });
        } else g += T(tx0, ty, st.ver === 'old' ? 'Over time, for three tiles of keys: loading and computing take turns' : 'Over time, for three tiles of keys (64-key tiles, two stages)', { c: c.ink, w: 1, s: 12 });
        ty += 12;
        const lanes = st.ver === 'old' ? ['load keys and values', 'tensor cores'] : ['load keys and values', 'tensor cores', 'exchange with the partner'];
        const laneH = 18, lx = tx0 + labW, lw = tw - labW, laneY = [];
        lanes.forEach((nm, k) => {
          if (narrow) { ty += 14; g += T(tx0, ty, nm); ty += 4; } else g += T(tx0, ty + 13, nm);
          laneY.push(ty); ty += laneH + (narrow ? 4 : 8);
        });
        const seg2 = (k, a, b, kind) => {
          const y = laneY[k], x = lx + a * lw, w = Math.max(1, (b - a) * lw - 1.5), on = st.hover === `tl-${kind}`;
          if (kind === 'idle' || kind === 'sync') return `<rect data-k="tl-${kind}" x="${x}" y="${y}" width="${w}" height="${laneH}" rx="2" fill="url(#chip-hatch)" stroke="${c.muted}" stroke-opacity="${on ? 0.9 : 0.5}" style="cursor:help"/>`;
          const fill = kind === 'comp' ? c.ink2 : kind === 'load' ? green : c.hi;
          return `<rect data-k="tl-${kind}" x="${x}" y="${y}" width="${w}" height="${laneH}" rx="2" fill="${fill}" fill-opacity="${on ? 1 : 0.75}" style="cursor:help"/>`;
        };
        g += `<defs><pattern id="chip-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="6" stroke="${c.muted}" stroke-width="1.2"/></pattern></defs>`;
        if (st.ver === 'old') {
          for (let k = 0; k < 3; k++) {
            const a = k / 3, m = a + 0.64 / 3, b = (k + 1) / 3;
            g += seg2(0, a, m, 'load') + seg2(1, a, m, 'idle') + seg2(1, m, b, 'comp');
          }
          g += T(lx, ty + 8, narrow ? 'tensor cores busy 36% of the time' : 'the tensor cores are busy 36% of the time (Nsight Compute)', { c: c.ink2 });
        } else {
          const per = 1.5 + 0.67 + 0.5, u = 1 / (3 * per);
          for (let k = 0; k < 3; k++) {
            const t0 = k * per * u, tc = t0 + 1.5 * u, tx = tc + 0.67 * u, te = tx + 0.5 * u;
            g += seg2(0, t0 + 0.08 * u, tc - 0.12 * u, 'load') + seg2(1, t0, tc, 'comp') + seg2(1, tc, te, 'idle') + seg2(2, tc, tx, 'x') + seg2(2, tx, te, 'sync');
            if (k === 0 && !narrow) g += T(lx + (t0 + tc) / 2 * lw, ty + 9, '1.5 µs', { a: 'middle' }) + T(lx + (tc + tx) / 2 * lw, ty + 9, '0.67', { a: 'middle' }) + T(lx + (tx + te) / 2 * lw, ty + 9, '0.5', { a: 'middle' });
          }
          g += T(lx, ty + (narrow ? 8 : 24), narrow ? 'per tile: 1.5 µs work, 0.67 send, 0.5 wait' : 'loads overlap the work; each tile then waits for the exchange', { c: c.ink2 });
          if (!narrow) ty += 16;
        }
        H = ty + 18;
      }
      const aria = st.tab === 'experts' ? `The H200: 132 SMs, an L2 cache shared by all of them and HBM; ${CHIP.experts[st.ver].name} write ${mbOf(CHIP.experts[st.ver].rows)} MB to HBM per MoE layer` : `The H200 and the shared memory of one SM under ${CHIP_ATTN[st.ver].name}, with a timeline of loading and computing`;
      pic.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="group" aria-label="${aria}">${g}</svg>`;
      pic.querySelectorAll('[data-k]').forEach((n) => {
        const k = n.getAttribute('data-k');
        n.addEventListener('mouseenter', () => { st.hover = k; draw(); });
        n.addEventListener('click', () => {
          if (k[0] === 'r') { stop(); st.step = +k.slice(1); st.hover = null; } else st.hover = k;
          draw();
        });
      });
      pic.querySelector('svg').addEventListener('mouseleave', () => { if (st.hover) { st.hover = null; draw(); } });
      out.innerHTML = readout();
    }
    function readout() {
      const h = st.hover;
      if (h && CHIP_TIPS[h]) return P(CHIP_TIPS[h][0], CHIP_TIPS[h][1]);
      if (st.tab === 'experts') {
        const rows = CHIP.experts[st.ver].rows;
        if (h && h[0] === 'r') { const r = rows[+h.slice(1)]; return P(`${+h.slice(1) + 1}. ${r[0]}`, r[3]); }
        if (st.step != null) { const r = rows[st.step]; return P(`Kernel ${st.step + 1} of ${rows.length}: ${r[0]}`, r[3]); }
        return st.ver === 'old'
          ? P("vLLM's expert path: 9 kernels", 'Between two kernels, an intermediate tensor goes through HBM: one kernel writes it, and the next reads it back. vLLM\'s path splits one MoE layer into 9 kernels, so its intermediate tensors make round trips through the slowest memory: 738 MB written per layer at TD batch 32 (the sum of the sizes in Figure 63). Half of it is the 369 MB of rows that the second GEMM writes and moe_sum reads back only to add them up.', 'Press ▶ to go through the kernels one at a time.')
          : P('The rewrite (moe_ws): 6 kernels', 'The two matrix multiplications are as fast as vLLM\'s; the rewrite removes the traffic between them. The activation is applied in registers inside the first GEMM, and the second GEMM adds its rows straight into the output, so no kernel reads them back. One MoE layer writes 220 MB instead of 738. The expert path takes 19–28% less time per pass, and the TD step 4–8% less.', 'Press ▶ to go through the kernels one at a time.');
      }
      return st.ver === 'old'
        ? P('FlashAttention 4 at head dimension 512', 'An SM works on a tile of 64 queries against a tile of 64 keys and values. At head dimension 512, these tiles fill 200 KB of the 227 KB of shared memory, so there is no room for a second buffer: the SM cannot load the next keys while it uses the current ones. Loading and computing take turns, and the tensor cores are busy 36% of the time. At batch 8–32, it runs at 313–344 TFLOP/s sustained (Figure 25), about half of the attention ceiling.')
        : P('The pair kernel (attn512): one head split across two SMs', 'Each of two SMs takes 256 of the 512 columns, so each tile takes half the room. The freed space holds either a second buffer, so that the next keys load during the work (two stages of 64 keys, as drawn), or larger tiles of 80 keys in one stage, the fastest configuration with the 80-token KV pages that TD uses.', 'The cost is the exchange: the scores need all 512 columns, so after each tile of keys the two SMs swap their partial scores. In the engine, global attention then runs at 0.67–0.70 of the sustained attention ceiling, 1.36–1.37 times faster than FlashAttention 4 (Table 5).');
    }
    draw(); watch(pic, draw);
  }

  // ---------------------------------------------------------------- concentration of expert selections (Lorenz curve)
  function mLorenz(root) {
    if (!D.lorenz) return;
    const E = 128, R = 64, K = 8;
    const st = { B: 16, C: 'all' };
    const { ctl, pic, out } = frame(root);
    out.remove();
    ctl.append(
      seg('batch B', Bs.map((B) => [B, String(B)]), st.B, (v) => { st.B = v; draw(); }),
      seg('context C', [['all', 'all (1k–64k)'], ...Cs.map((C) => [C, kc(C)])], st.C, (v) => { st.C = v; draw(); }),
    );
    function draw() {
      const c = colors(), W = widthOf(pic), H = 310, narrow = W < 520;
      const labW = narrow ? 0 : 124;
      const m = { l: 46, r: narrow ? 12 : labW + 8, t: 30, b: 42 };
      const X = (r) => m.l + (r / R) * (W - m.l - m.r);
      const Y = (v) => m.t + (1 - v) * (H - m.t - m.b);
      const op = [0.38, 0.60, 0.80, 1];
      const allMode = st.C === 'all';
      const ctxs = allMode ? Cs : [st.C];

      const curves = [];
      const tdMeasured = ctxs.filter((C) => D.lorenz.td[key(st.B, C)]);
      const tdTopC = tdMeasured.length ? tdMeasured[tdMeasured.length - 1] : null;
      ctxs.forEach((C) => {
        const j = Cs.indexOf(C), v = D.lorenz.ar[key(st.B, C)];
        if (v) curves.push({ mode: 'ar', C, v, col: c.ar, w: allMode ? 1.6 : 2.6, op: allMode ? op[j] : 1, bold: !allMode, band: !allMode });
      });
      ctxs.forEach((C) => {
        const j = Cs.indexOf(C), v = D.lorenz.td[key(st.B, C)];
        if (v) curves.push({ mode: 'td', C, v, col: c.td, w: allMode ? 1.6 + 0.4 * j : 2.6, op: allMode ? op[j] : 1, bold: !allMode || C === tdTopC, band: !allMode });
      });

      let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Share of a layer's expert selections Φ(j) against j at batch ${st.B}${allMode ? ', contexts 1k to 64k' : `, context ${kc(st.C)}`}">`;
      for (const t of [0, 0.2, 0.4, 0.6, 0.8, 1]) {
        s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(t)}" y2="${Y(t)}" stroke="${c.rule}"/><text x="${m.l - 7}" y="${Y(t) + 4}" text-anchor="end">${t.toFixed(1)}</text>`;
      }
      for (let r = 0; r <= R; r += 8) s += `<text x="${X(r)}" y="${H - m.b + 16}" text-anchor="middle">${r}</text>`;
      s += `<text x="${(m.l + W - m.r) / 2}" y="${H - 6}" text-anchor="middle" class="ink">most selected experts j (of E = 128)</text>`;
      s += `<text x="4" y="14" class="ink">cumulative share of routed tokens Φ(j)</text>`;

      // uniform routing Φ(j) = j / E and guide at j = k = 8
      s += `<line x1="${X(0)}" y1="${Y(0)}" x2="${X(R)}" y2="${Y(R / E)}" stroke="${c.muted}" stroke-width="1.4" stroke-dasharray="6 4"/>`;
      const ang = -Math.atan2(Y(0) - Y(R / E), X(R) - X(0)) * 180 / Math.PI;
      s += `<text transform="translate(${X(44).toFixed(1)},${(Y(44 / E) + 15).toFixed(1)}) rotate(${ang.toFixed(1)})" text-anchor="middle" fill="${c.muted}">uniform Φ(j) = j/E</text>`;
      s += `<line x1="${X(K)}" y1="${Y(0)}" x2="${X(K)}" y2="${m.t}" stroke="${c.muted}" stroke-width="1" stroke-dasharray="2 3"/>`;
      s += `<text x="${X(K) + 5}" y="${m.t + 12}" fill="${c.muted}">j = k = 8</text>`;

      // ±1 SD bands in single-context mode
      for (const cv of curves) {
        if (!cv.band) continue;
        const mn = cv.v.mean, sd = cv.v.sd;
        const pts = [];
        for (let r = 0; r <= R; r++) pts.push(`${X(r).toFixed(1)},${Y(Math.min(1, mn[r] + sd[r])).toFixed(1)}`);
        for (let r = R; r >= 0; r--) pts.push(`${X(r).toFixed(1)},${Y(Math.max(0, mn[r] - sd[r])).toFixed(1)}`);
        s += `<polygon points="${pts.join(' ')}" fill="${cv.col}" fill-opacity="0.15"/>`;
      }

      // curves
      for (const cv of curves) {
        const mn = cv.v.mean;
        const pts = [];
        for (let r = 0; r <= R; r++) pts.push(`${X(r).toFixed(1)},${Y(mn[r]).toFixed(1)}`);
        s += `<polyline fill="none" stroke="${cv.col}" stroke-width="${cv.w}" stroke-opacity="${cv.op}" stroke-linejoin="round" stroke-linecap="round" points="${pts.join(' ')}"/>`;
      }

      // right-margin labels on desktop
      const labels = [];
      if (allMode) {
        const arCurves = curves.filter((cv) => cv.mode === 'ar');
        if (arCurves.length) {
          const arCs = arCurves.map((cv) => kc(cv.C));
          const arLab = arCs.length > 1 ? `AR (${arCs[0]}–${arCs[arCs.length - 1]})` : `AR (${arCs[0]})`;
          const yEnd = arCurves.reduce((a, cv) => a + Y(cv.v.mean[R]), 0) / arCurves.length;
          const sortV = arCurves.reduce((a, cv) => a + cv.v.mean[16], 0) / arCurves.length;
          labels.push({ label: arLab, col: c.ar, op: 1, bold: false, yEnd, sortV });
        }
        curves.filter((cv) => cv.mode === 'td').forEach((cv) => {
          labels.push({ label: `TD, ${kc(cv.C)}`, col: c.td, op: cv.op, bold: cv.bold, yEnd: Y(cv.v.mean[R]), sortV: cv.v.mean[16] });
        });
      } else {
        curves.forEach((cv) => {
          labels.push({ label: `${cv.mode.toUpperCase()} (±1 SD)`, col: cv.col, op: 1, bold: true, yEnd: Y(cv.v.mean[R]), sortV: cv.v.mean[16] });
        });
      }
      // order top-to-bottom by height at r = 16 so right-margin labels match visual curve order
      labels.sort((a, b) => b.sortV - a.sortV);
      if (!narrow && labels.length) {
        const y0 = Math.max(m.t + 10, Math.min(...labels.map((l) => l.yEnd)) + 4);
        labels.forEach((l, k) => {
          const ly = y0 + k * 16;
          s += `<line x1="${X(R) + 4}" x2="${W - m.r + 4}" y1="${l.yEnd.toFixed(1)}" y2="${(ly - 4).toFixed(1)}" stroke="${l.col}" stroke-opacity="${(0.45 * l.op).toFixed(2)}" stroke-dasharray="1.5 3"/>`;
          s += `<line x1="${W - m.r + 6}" x2="${W - m.r + 18}" y1="${(ly - 4).toFixed(1)}" y2="${(ly - 4).toFixed(1)}" stroke="${l.col}" stroke-opacity="${l.op}" stroke-width="${l.bold ? 2.6 : 1.8}"/>`;
          s += `<text x="${W - m.r + 22}" y="${ly.toFixed(1)}" style="fill:${l.col};font-weight:${l.bold ? 600 : 400}">${l.label}</text>`;
        });
      }

      const legItems = narrow ? labels : [];
      const legend = legItems.length ? `<div class="mlegend">${legItems.map((l) => `<span><svg width="22" height="10" aria-hidden="true"><line x1="1" x2="21" y1="5" y2="5" stroke="${l.col}" stroke-opacity="${l.op}" stroke-width="${l.bold ? 2.6 : 2}"/></svg>${l.label}</span>`).join('')}</div>` : '';
      pic.innerHTML = `${s}</svg>${legend}`;
    }
    draw(); watch(pic, draw);
  }

  // ---------------------------------------------------------------- stock breakdown: TD vs AR ms/token by context
  const TPF_TD = 256 / 15;
  const STACK_COMPS = [
    ['attnG', 'global attention', () => css('--bdr-ar') || '#3c6480', 0.92],
    ['experts', 'experts', () => css('--bdr-td') || '#b8582e', 0.92],
    ['head', 'head, sampler, self-cond.', () => css('--bdr-s4') || '#b98410', 0.88],
    ['dense', 'dense GEMMs & router', () => css('--bdr-int-comp') || '#5a4fa0', 0.88],
    ['attnW', 'window attention', () => css('--bdr-int-mem') || '#2f7d63', 0.88],
    ['outside', 'other kernels', () => css('--bdr-muted') || '#6e6f77', 0.55],
    ['idle', 'idle', () => css('--bdr-muted') || '#6e6f77', 0.22],
  ];
  function niceTicks(ymax) {
    const raw = Math.max(ymax * 1.14, 0.05);
    const steps = [0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10];
    let step = steps[steps.length - 1];
    for (const s of steps) { if (raw / s <= 5.5) { step = s; break; } }
    const top = Math.ceil(raw / step) * step;
    const ticks = [];
    for (let v = 0; v <= top + 1e-9; v += step) ticks.push(+v.toFixed(6));
    const dec = step < 0.1 ? 2 : step < 1 ? 1 : 0;
    return { top, ticks, fmt: (v) => v.toFixed(dec) };
  }
  function mBreakdown(root) {
    if (!D.time2) return;
    const st = { B: 16, sel: ['td', 16384], view: 'time' };
    const { ctl, pic, out } = frame(root);
    // view 'rec': the recoverable time of Definition 7 (share of the step from bin/roofline_complete.py times the step time)
    const R = D.recoverable2 || { td: {}, ar: {} };
    const val = (m, C, row, k) => (st.view === 'rec' ? ((R[m][key(st.B, C)] || {})[k] || 0) * row.t : row[k] || 0);
    ctl.append(seg('show', [['time', 'time'], ['rec', 'recoverable time']], st.view, (v) => { st.view = v; draw(); }));
    ctl.append(seg('batch B', Bs.map((B) => [B, String(B)]), st.B, (v) => {
      st.B = v;
      if (!D.time2[st.sel[0]][key(st.B, st.sel[1])]) st.sel = [st.sel[0], 16384];
      draw();
    }));
    const tokScale = (m, B) => (m === 'td' ? B * TPF_TD : B);
    const fmtMs = (v) => (v >= 10 ? v.toFixed(1) : v.toFixed(2));
    function renderReadout() {
      const [m, C] = st.sel, row = D.time2[m][key(st.B, C)], name = m === 'td' ? 'TD (DiffusionGemma)' : 'AR (Gemma 4)';
      if (!row) { out.innerHTML = ro(`${name}, B = ${st.B}, C = ${kc(C)}`, [['not measured', 'out of memory']]); return; }
      const sc = tokScale(m, st.B), tot = STACK_COMPS.reduce((a, [k]) => a + val(m, C, row, k), 0), totStep = (st.view === 'rec' ? tot : row.t) * 1e3, totTok = totStep / sc;
      const items = STACK_COMPS.map(([k, lab, fn, op]) => {
        const v = val(m, C, row, k), ms = v * 1e3, tok = ms / sc, sh = row.t > 0 ? v / row.t : 0;
        const sw = `<span style="display:inline-block;width:8px;height:8px;border-radius:1.5px;background:${fn()};opacity:${op};margin-right:6px;vertical-align:baseline"></span>`;
        return [`${sw}${lab}`, `${fmtMs(tok)} ms/tok · ${pc(sh)} (${ms.toFixed(1)} ms/step)`, ''];
      });
      const what = st.view === 'rec' ? `recoverable ${fmtMs(totTok)} ms/tok, ${pc(tot / row.t)} of the step` : `${fmtMs(totTok)} ms/tok`;
      out.innerHTML = ro(`${name}, B = ${st.B}, C = ${kc(C)} — ${what} (${totStep.toFixed(1)} ms/step)`, items);
    }
    function draw() {
      const c = colors(), W = widthOf(pic), narrow = W < 500;
      const pal = STACK_COMPS.map(([k, lab, fn, op]) => ({ k, lab, col: fn(), op }));
      let ymax = 0;
      for (const m of ['td', 'ar']) {
        const sc = tokScale(m, st.B);
        for (const C of Cs) {
          const r = D.time2[m][key(st.B, C)];
          if (r) ymax = Math.max(ymax, (STACK_COMPS.reduce((a, [k]) => a + val(m, C, r, k), 0) * 1e3) / sc);
        }
      }
      const { top, ticks, fmt } = niceTicks(ymax);
      const panels = [['td', 'TD (DiffusionGemma)', c.ink], ['ar', 'AR (Gemma 4)', c.ink]];
      const ml = 46, mr = 10, gapX = 28, mt = 46, mb = 34;
      const H = narrow ? 500 : 304;
      const ph = narrow ? 176 : H - mt - mb;
      const pw = narrow ? W - ml - mr : (W - ml - mr - gapX) / 2;
      let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Time per generated token by component for TD and AR at batch ${st.B} across contexts">`;
      s += `<text x="4" y="14" class="ink">${st.view === 'rec' ? `recoverable ms per ${narrow ? '' : 'generated '}token (Definition 7)` : 'ms per generated token (1 / throughput)'}</text>`;
      panels.forEach(([m, title, tcol], pi) => {
        const px = narrow ? ml : ml + pi * (pw + gapX);
        const py0 = narrow ? mt + pi * (ph + 62) : mt;
        const py1 = py0 + ph;
        const Y = (v) => py1 - (v / top) * ph;
        s += `<text x="${px + pw / 2}" y="${py0 - 12}" text-anchor="middle" style="fill:${tcol};font-weight:600;font-size:12px">${title}</text>`;
        for (const t of ticks) {
          const y = Y(t);
          s += `<line x1="${px}" x2="${px + pw}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" stroke="${c.rule}"/>`;
          if (pi === 0 || narrow) s += `<text x="${px - 7}" y="${(y + 4).toFixed(1)}" text-anchor="end">${fmt(t)}</text>`;
        }
        s += `<line x1="${px}" x2="${px + pw}" y1="${py1}" y2="${py1}" stroke="${c.ink2}" stroke-opacity="0.45"/>`;
        const colW = pw / Cs.length, bw = Math.min(44, colW * 0.62), sc = tokScale(m, st.B);
        Cs.forEach((C, ci) => {
          const cx = px + (ci + 0.5) * colW, bx = cx - bw / 2;
          const row = D.time2[m][key(st.B, C)];
          const isSel = st.sel[0] === m && st.sel[1] === C;
          s += `<text x="${cx.toFixed(1)}" y="${py1 + 16}" text-anchor="middle">${kc(C)}</text>`;
          if (!row) {
            const oh = Math.min(30, ph * 0.22);
            s += `<rect x="${bx.toFixed(1)}" y="${(py1 - oh).toFixed(1)}" width="${bw.toFixed(1)}" height="${oh.toFixed(1)}" rx="2" fill="none" stroke="${c.muted}" stroke-dasharray="3 3" stroke-opacity="0.65"/>`;
            s += `<text x="${cx.toFixed(1)}" y="${(py1 - oh / 2 + 4).toFixed(1)}" text-anchor="middle" style="fill:${c.muted};font-size:11.5px">OOM</text>`;
            return;
          }
          let acc = 0;
          s += `<g class="bk-bar" data-m="${m}" data-c="${C}" style="cursor:pointer">`;
          for (const p of pal) {
            const v = val(m, C, row, p.k), tok = (v * 1e3) / sc;
            if (tok <= 0) continue;
            const yTop = Y(acc + tok), yBot = Y(acc), h = Math.max(0.6, yBot - yTop);
            s += `<rect x="${bx.toFixed(1)}" y="${yTop.toFixed(1)}" width="${bw.toFixed(1)}" height="${h.toFixed(1)}" fill="${p.col}" fill-opacity="${p.op}"><title>${p.lab}: ${st.view === 'rec' ? 'recoverable ' : ''}${fmtMs(tok)} ms/tok (${pc(v / row.t)} of the step)</title></rect>`;
            acc += tok;
          }
          const yAll = Y(acc);
          if (isSel) s += `<rect x="${(bx - 2).toFixed(1)}" y="${(yAll - 2).toFixed(1)}" width="${(bw + 4).toFixed(1)}" height="${(py1 - yAll + 3).toFixed(1)}" rx="2" fill="none" stroke="${c.ink}" stroke-width="1.6"/>`;
          s += `<text x="${cx.toFixed(1)}" y="${(yAll - 6).toFixed(1)}" text-anchor="middle" style="fill:${isSel ? c.ink : c.ink2};font-weight:${isSel ? 600 : 400};font-size:11.5px">${fmtMs(st.view === 'rec' ? acc : (row.t * 1e3) / sc)}</text>`;
          // transparent hit target over the full column height
          s += `<rect x="${(px + ci * colW).toFixed(1)}" y="${py0}" width="${colW.toFixed(1)}" height="${ph}" fill="transparent"/></g>`;
        });
        s += `<text x="${px + pw / 2}" y="${py1 + 32}" text-anchor="middle" style="fill:${c.muted};font-size:12px">context C (tokens)</text>`;
      });
      const legend = `<div class="mlegend">${pal.map((p) => `<span><svg width="12" height="10" aria-hidden="true"><rect x="0" y="1" width="11" height="8" rx="1.5" fill="${p.col}" fill-opacity="${p.op}"/></svg>${p.lab}</span>`).join('')}</div>`;
      pic.innerHTML = `${s}</svg>${legend}`;
      pic.querySelectorAll('.bk-bar').forEach((g) => {
        const pick = () => { st.sel = [g.dataset.m, +g.dataset.c]; draw(); };
        g.addEventListener('pointerenter', pick);
        g.addEventListener('pointerdown', pick);
      });
      renderReadout();
    }
    draw(); watch(pic, draw);
  }

  // ---------------------------------------------------------------- efficiency grid: 6 mini-heatmaps (Option B)
  const EGRID_PANELS = [
    ['experts', 'experts'],
    ['attnG', 'global attention'],
    ['dense', 'dense GEMMs & router'],
    ['attnW', 'window attention'],
    ['head', 'head, sampler, self-cond.'],
    ['step', 'whole step'],
  ];
  function hexToRgb(h) {
    const m = h.replace('#', '');
    const n = parseInt(m.length === 3 ? m.split('').map((x) => x + x).join('') : m, 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  function lerpRgb(a, b, t) {
    const u = Math.max(0, Math.min(1, t));
    return [Math.round(a[0] + (b[0] - a[0]) * u), Math.round(a[1] + (b[1] - a[1]) * u), Math.round(a[2] + (b[2] - a[2]) * u)];
  }
  // the text colour, light or dark, with the higher WCAG contrast on a fill
  const inkOn = (rgb) => {
    const [r, g, b] = rgb.map((v) => (v / 255 <= 0.04045 ? v / 255 / 12.92 : ((v / 255 + 0.055) / 1.055) ** 2.4));
    return 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.179 ? '#ffffff' : '#000000';
  };
  function etaStyle(v, dark, vmax = 1.45) {
    const lo = hexToRgb(dark ? '#9e3b33' : '#c95544');
    const mid = hexToRgb(dark ? '#4c4536' : '#efe3c6');
    const hi = hexToRgb(dark ? '#2f6a92' : '#4a86b0');
    const over = hexToRgb(dark ? '#6fb0d8' : '#1f4e79');
    const x = Math.max(0.15, Math.min(vmax, v));
    const rgb = x <= 0.50 ? lerpRgb(lo, mid, (x - 0.15) / 0.35)
      : x <= 1.00 || vmax <= 1.00 ? lerpRgb(mid, hi, (x - 0.50) / (Math.min(1.00, vmax) - 0.50))
      : lerpRgb(hi, over, (x - 1.00) / (vmax - 1.00));
    const fg = inkOn(rgb);
    return { bg: `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`, fg };
  }
  function mEtaGrid(root) {
    const src1 = root.dataset.src || 'eta2', src2 = root.dataset.src2;
    let src = src1;
    const st = { m: 'td', sel: [16, 16384] };
    const { ctl, pic, out } = frame(root);
    ctl.append(seg('decoder', [['td', 'TD'], ['ar', 'AR']], st.m, (v) => { st.m = v; draw(); }));
    if (src2) ctl.append(seg('roofline', [[src1, 'empirical (Part 5)'], [src2, 'complete (Definition 6)']], src, (v) => { src = v; draw(); }));
    const complete = () => root.dataset.roof === 'complete' || src !== src1;  // data-roof="complete": one source, the complete efficiencies
    const panels = () => (complete() ? [...EGRID_PANELS.slice(0, 5), ['outside', 'other kernels'], EGRID_PANELS[5]] : EGRID_PANELS);
    function renderReadout() {
      const [B, C] = st.sel, row = (D[src][st.m] || {})[key(B, C)];
      const name = st.m === 'td' ? 'TD' : 'AR';
      if (!row) { out.innerHTML = ro(`${name}, B = ${B}, C = ${kc(C)}`, [['not measured', 'out of memory']]); return; }
      const stepMs = row.t != null ? ` (${(row.t * 1e3).toFixed(1)} ms/step)` : '';
      const items = [
        [complete() ? 'whole step η̄' : 'whole step η', f2(row.step), st.m],
        ...COMPS.map(([k, lab]) => {
          const tgt = TARGET(st.m, k);
          return [lab.replace('head, sampler, self-cond.', 'vocabulary head, sampler and self-conditioning'), complete() ? f2(row[k]) : `${f2(row[k])} (target η<sup>⋆</sup> = ${tgt.toFixed(2)})`, ''];
        }),
        ...(complete() ? [['other kernels', f2(row.outside), '']] : []),
      ];
      out.innerHTML = ro(`${name}, B = ${B}, C = ${kc(C)}${stepMs}`, items);
    }
    function draw() {
      const c = colors(), W = widthOf(pic), narrow = W < 540;
      const bgRgb = hexToRgb(c.bg.startsWith('#') ? c.bg : '#f6f4ef');
      const dark = (0.299 * bgRgb[0] + 0.587 * bgRgb[1] + 0.114 * bgRgb[2]) / 255 < 0.5;
      const PANELS = panels(), ncols = narrow ? 2 : 3, nrows = Math.ceil(PANELS.length / ncols);
      const ylw = 46, colGap = 14, rowGap = 38, padR = 6, topBar = 38;
      const pw = (W - ylw - (ncols - 1) * colGap - padR) / ncols;
      const cw = pw / Cs.length, ch = 23, RB = [...Bs].reverse();  // context across, batch up
      const ph = ch * RB.length;
      const headH = 20, footH = 20;
      const H = topBar + nrows * (headH + ph + footH) + (nrows - 1) * (rowGap - footH) + 20;
      const vmax = complete() ? 1.45 : 0.90;
      let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Efficiency heatmap across batch and context for each component (${st.m.toUpperCase()})">`;
      // colorbar legend
      const cbW = narrow ? 130 : 170, cbH = 9, cbX = W - padR - cbW, cbY = 8;
      s += `<text x="4" y="16" class="ink">${complete() ? (narrow ? 'η̄ = complete roofline<tspan x="4" dy="14">/ time</tspan>' : 'efficiency η̄ = complete roofline / measured time') : (narrow ? 'η = roofline<tspan x="4" dy="14">/ time</tspan>' : 'efficiency η = roofline / measured time')}</text>`;
      const nStops = 28;
      for (let i = 0; i < nStops; i++) {
        const v = 0.15 + (i / (nStops - 1)) * (vmax - 0.15);
        s += `<rect x="${(cbX + (i / nStops) * cbW).toFixed(1)}" y="${cbY}" width="${(cbW / nStops + 0.6).toFixed(1)}" height="${cbH}" fill="${etaStyle(v, dark, vmax).bg}"/>`;
      }
      s += `<rect x="${cbX}" y="${cbY}" width="${cbW}" height="${cbH}" fill="none" stroke="${c.rule}"/>`;
      const ticks = complete() ? (narrow ? [0.15, 1.00, 1.45] : [0.15, 0.50, 1.00, 1.45]) : [0.15, 0.50, 0.90];
      ticks.forEach((tv, ti) => {
        const tx = cbX + ((tv - 0.15) / (vmax - 0.15)) * cbW;
        const anc = ti === 0 ? 'start' : ti === ticks.length - 1 ? 'end' : 'middle';
        s += `<text x="${tx.toFixed(1)}" y="${cbY + 22}" text-anchor="${anc}" style="fill:${c.muted};font-size:11px">${tv.toFixed(2)}</text>`;
      });
      const data = D[src][st.m] || {};
      const cellFs = cw < 38 ? 10.5 : 11;
      PANELS.forEach(([comp, title], idx) => {
        const gc = idx % ncols, gr = Math.floor(idx / ncols);
        const px = ylw + gc * (pw + colGap);
        const py = topBar + gr * (headH + ph + rowGap) + headH;
        const shortTitle = title.replace('head, sampler, self-cond.', 'head & sampler').replace('dense GEMMs & router', 'dense GEMMs');
        s += `<text x="${px}" y="${py - 6}" style="fill:${c.ink};font-weight:600;font-size:12px">${shortTitle}</text>`;
        if (comp !== 'step' && comp !== 'outside' && !complete()) {
          const tgt = TARGET(st.m, comp);
          s += `<text x="${(px + pw).toFixed(1)}" y="${py - 6}" text-anchor="end" style="fill:${c.muted};font-size:11px">η<tspan baseline-shift="super" font-size="0.72em">⋆</tspan> ${tgt.toFixed(2)}</text>`;
        }
        RB.forEach((B, ri) => {
          const y = py + ri * ch;
          if (gc === 0) s += `<text x="${px - 6}" y="${(y + ch / 2 + 4).toFixed(1)}" text-anchor="end" style="fill:${c.muted};font-size:11.5px">${B}</text>`;
          Cs.forEach((C, ci) => {
            const x = px + ci * cw, row = data[key(B, C)], v = row ? row[comp] : null;
            const isSel = st.sel[0] === B && st.sel[1] === C;
            if (v == null) {
              s += `<rect x="${(x + 0.8).toFixed(1)}" y="${(y + 0.8).toFixed(1)}" width="${(cw - 1.6).toFixed(1)}" height="${(ch - 1.6).toFixed(1)}" rx="2" fill="${c.surface}" stroke="${c.rule}" stroke-dasharray="2 2"/>`;
              s += `<text x="${(x + cw / 2).toFixed(1)}" y="${(y + ch / 2 + 4).toFixed(1)}" text-anchor="middle" style="fill:${c.muted};font-size:11px">–</text>`;
            } else {
              const stC = etaStyle(v, dark, vmax);
              s += `<g class="eg-cell" data-b="${B}" data-c="${C}" style="cursor:pointer">`;
              s += `<rect x="${(x + 0.8).toFixed(1)}" y="${(y + 0.8).toFixed(1)}" width="${(cw - 1.6).toFixed(1)}" height="${(ch - 1.6).toFixed(1)}" rx="2" fill="${stC.bg}"><title>${shortTitle}, B=${B}, C=${kc(C)}: ${v.toFixed(2)}</title></rect>`;
              s += `<text x="${(x + cw / 2).toFixed(1)}" y="${(y + ch / 2 + 4).toFixed(1)}" text-anchor="middle" style="fill:${stC.fg};font-size:${cellFs}px;font-weight:${isSel ? 700 : 500}">${v.toFixed(2)}</text>`;
              if (isSel) s += `<rect x="${(x + 0.8).toFixed(1)}" y="${(y + 0.8).toFixed(1)}" width="${(cw - 1.6).toFixed(1)}" height="${(ch - 1.6).toFixed(1)}" rx="2" fill="none" stroke="${c.ink}" stroke-width="1.8"/>`;
              s += `</g>`;
            }
          });
        });
        // context ticks under each panel
        Cs.forEach((C, ci) => {
          s += `<text x="${(px + (ci + 0.5) * cw).toFixed(1)}" y="${py + ph + 15}" text-anchor="middle" style="fill:${c.muted};font-size:11px">${kc(C)}</text>`;
        });
      });
      s += `<text x="${(ylw + (W - padR)) / 2}" y="${H - 3}" text-anchor="middle" style="fill:${c.muted};font-size:12px">context C (tokens)</text>`;
      s += `<text transform="translate(13 ${(topBar + (H - topBar) / 2).toFixed(1)}) rotate(-90)" text-anchor="middle" style="fill:${c.muted};font-size:12px">batch B</text>`;
      pic.innerHTML = `${s}</svg>`;
      pic.querySelectorAll('.eg-cell').forEach((g) => {
        const pick = () => { st.sel = [+g.dataset.b, +g.dataset.c]; draw(); };
        g.addEventListener('pointerenter', pick);
        g.addEventListener('pointerdown', pick);
      });
      renderReadout();
    }
    draw(); watch(pic, draw);
  }

  // ---------------------------------------------------------------- Part 6: the complete roofline of a step, term by term
  // Per generated token, in microseconds (bin/roofline_complete.py, breakdown): the sustained roofline max of each
  // component, then the two terms outside the maxima (activation and logit bytes, launches), drawn as the overhead.
  const TERMS = [
    ['attnG', 'global attention', () => css('--bdr-ar') || '#3c6480', 0.92, 0],
    ['experts', 'experts', () => css('--bdr-td') || '#b8582e', 0.92, 0],
    ['head', 'vocabulary head', () => css('--bdr-s4') || '#b98410', 0.88, 0],
    ['sc', 'self-conditioning', () => css('--bdr-s4') || '#b98410', 0.42, 0],
    ['dense', 'dense GEMMs & router', () => css('--bdr-int-comp') || '#5a4fa0', 0.88, 0],
    ['attnW', 'window attention', () => css('--bdr-int-mem') || '#2f7d63', 0.88, 0],
    ['act', 'activation & logit bytes', () => css('--bdr-muted') || '#6e6f77', 0.5, 1],
    ['launch', 'launch floor', () => css('--bdr-ink-2') || '#3d3d3a', 0.75, 1],
  ];
  function mTerms(root) {
    if (!D.terms) return;
    const st = { B: 1, C: 1024, hover: null };
    const has = (B, C) => !!D.terms[key(B, C)];
    const { ctl, pic, out } = frame(root);
    const bSeg = seg('batch B', Bs.map((B) => [B, String(B)]), st.B, (v) => { st.B = v; fix(); draw(); });
    const cSeg = seg('context C', Cs.map((C) => [C, kc(C)]), st.C, (v) => { st.C = v; fix(); draw(); });
    ctl.append(bSeg, cSeg);
    // a point outside the grid (BC > 2^21) moves to the longest context measured at that batch
    function fix() {
      if (has(st.B, st.C)) return;
      st.C = [...Cs].reverse().find((C) => has(st.B, C));
      cSeg.querySelectorAll('button').forEach((x) => x.setAttribute('aria-pressed', String(x.textContent === kc(st.C))));
    }
    const us = (v) => (v >= 100 ? Math.round(v).toLocaleString('en') : v.toFixed(1));
    const split = (r) => { const plus = r.act + r.launch, tot = TERMS.reduce((a, [k]) => a + r[k], 0); return { tot, plus, base: tot - plus }; };
    function ticksFor(vmax) {
      const raw = vmax / 4, p10 = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 2.5, 5, 10].map((m) => m * p10).find((s) => s >= raw);
      const ticks = []; for (let v = 0; v <= vmax + 1e-9; v += step) ticks.push(v);
      return { ticks, top: ticks[ticks.length - 1] < vmax ? ticks[ticks.length - 1] + step : ticks[ticks.length - 1] };
    }
    function renderReadout() {
      const r = D.terms[key(st.B, st.C)], a = split(r.ar), d = split(r.td);
      const rows = TERMS.map(([k, lab, fn, op]) => {
        const sw = `<span style="display:inline-block;width:8px;height:8px;border-radius:1.5px;background:${fn()};opacity:${op};margin-right:6px;vertical-align:baseline"></span>`;
        return [`${sw}${lab}`, `AR ${r.ar[k] > 0 ? us(r.ar[k]) : '–'} · TD ${us(r.td[k])} µs/token`, st.hover === k ? 'hi' : ''];
      });
      out.innerHTML = ro(`B = ${st.B}, C = ${kc(st.C)}: complete gain ${f2(a.tot / d.tot)}`, rows);
    }
    function draw() {
      const c = colors(), W = widthOf(pic), narrow = W < 520;
      const r = D.terms[key(st.B, st.C)];
      const S = { ar: split(r.ar), td: split(r.td) };
      const { ticks, top } = ticksFor(Math.max(S.ar.tot, S.td.tot));
      const ml = 34, mr = narrow ? 10 : 112, bh = 30, gap = 62, mt = 52;
      const X = (v) => ml + (v / top) * (W - ml - mr);
      const H = mt + 2 * bh + gap + (narrow ? 58 : 40);
      let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Complete roofline time per generated token of AR and TD at batch ${st.B} and context ${kc(st.C)}, split into its terms">`;
      s += '<defs>' + TERMS.filter((t) => t[4]).map(([k, , fn, op]) => `<pattern id="bdr-terms-${k}" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="5" height="5" fill="${fn()}" fill-opacity="${op * 0.45}"/><line x1="0" y1="0" x2="0" y2="5" stroke="${fn()}" stroke-opacity="${op}" stroke-width="2.4"/></pattern>`).join('') + '</defs>';
      s += `<text x="4" y="14" class="ink">µs per generated token, complete roofline</text>`;
      for (const t of ticks) {
        s += `<line x1="${X(t).toFixed(1)}" x2="${X(t).toFixed(1)}" y1="${mt - 18}" y2="${H - 26}" stroke="${c.rule}"/>`;
        s += `<text x="${X(t).toFixed(1)}" y="${H - 12}" text-anchor="middle">${t.toLocaleString('en')}</text>`;
      }
      [['ar', 'AR', c.ink], ['td', 'TD', c.ink]].forEach(([m, name, col], i) => {
        const y = mt + i * (bh + gap), row = r[m], sp = S[m];
        s += `<text x="${ml - 6}" y="${y + bh / 2 + 4}" text-anchor="end" style="fill:${col};font-weight:600;font-size:12px">${name}</text>`;
        let acc = 0;
        for (const [k, lab, fn, op, plus] of TERMS) {
          const v = row[k];
          if (v <= 0) continue;
          const x0 = X(acc), x1 = X(acc + v), w = Math.max(0.8, x1 - x0), isH = st.hover === k;
          s += `<g class="tm-seg" data-k="${k}" style="cursor:pointer"><rect x="${x0.toFixed(1)}" y="${y}" width="${w.toFixed(1)}" height="${bh}" fill="${plus ? `url(#bdr-terms-${k})` : fn()}" fill-opacity="${plus ? 1 : op}" stroke="${isH ? c.ink : c.bg}" stroke-width="${isH ? 1.8 : 0.8}"><title>${lab}: ${us(v)} µs per token</title></rect></g>`;
          acc += v;
        }
        // bracket: the overhead, the terms outside the components' maxima
        const xb = X(sp.base), xe = X(sp.tot), yb = y - 7;
        const br = (x0, x1, lab) => `<path d="M${(x0 + 1).toFixed(1)} ${yb + 4} V${yb} H${(x1 - 1).toFixed(1)} V${yb + 4}" fill="none" stroke="${c.ink2}" stroke-width="1"/>` +
          (x1 - x0 > 7.5 * lab.length + 6 ? `<text x="${((x0 + x1) / 2).toFixed(1)}" y="${yb - 4}" text-anchor="middle" style="fill:${c.ink};font-size:13px">${lab}</text>` : '');
        s += br(xb, xe, 'overhead');
        const lbl = `${us(sp.tot)} µs`;
        if (narrow) s += `<text x="${(W - mr).toFixed(1)}" y="${y + bh + 15}" text-anchor="end" style="fill:${c.ink};font-size:12px">${lbl}</text>`;
        else s += `<text x="${(xe + 8).toFixed(1)}" y="${y + bh / 2 + 4}" style="fill:${c.ink};font-size:12px">${us(sp.tot)} µs</text>`;
      });
      const legend = `<div class="mlegend">${TERMS.map(([k, lab, fn, op, plus]) => `<span><svg width="12" height="10" aria-hidden="true"><rect x="0" y="1" width="11" height="8" rx="1.5" fill="${plus ? `url(#bdr-terms-${k})` : fn()}" fill-opacity="${plus ? 1 : op}"/></svg>${lab}</span>`).join('')}</div>`;
      pic.innerHTML = `${s}</svg>${legend}`;
      pic.querySelectorAll('.tm-seg').forEach((g) => {
        const pick = () => { st.hover = g.dataset.k; draw(); };
        g.addEventListener('pointerenter', pick);
        g.addEventListener('pointerdown', pick);
      });
      renderReadout();
    }
    draw(); watch(pic, draw);
  }

  // ---------------------------------------------------------------- Part 6: from Proposition 1 to the complete gain
  // One panel per step of the ladder, each changing one input of the previous one. A cell shows the gain at (B, C);
  // its colour is the ratio of that gain to the gain measured with vLLM's kernels, on a log scale, pale at 1.
  const GLADDER = [
    ['p1', 'Proposition 1', 'Prop. 1', 'Proposition 1: datasheet rates, (A3), no vocabulary head'],
    ['sum', 'per-component rooflines', 'per component', '+ per-component rooflines'],
    ['masks', 'masks, embeddings, KV', 'masks', '+ masks, embeddings and KV writes'],
    ['vocab', 'vocabulary head', 'vocabulary', '+ vocabulary head'],
    ['roof_ind_ds', 'self-conditioning', 'self-cond.', '+ self-conditioning: exact roofline gain, (a) of Figure 3'],
    ['law', 'routing law', 'law', '+ routing law'],
    ['act', 'activations, logits', 'bytes', '+ activation and logit bytes'],
    ['floor', 'launch floor', 'floor', '+ launch floor'],
    ['h', 'sustained ceilings', 'sustained', '+ sustained ceilings: complete gain'],
    ['measured2', 'measured, vLLM kernels', 'measured', 'measured with vLLM kernels'],
  ].map((r) => [...r, r[0] === 'measured2' ? null : 'measured2']);
  // Part 7: the complete and the measured gain with each set of kernels; each complete panel is compared with the measured one beside it.
  const GKERN = [
    ['h', "complete, vLLM's kernels", 'complete, vLLM', "complete gain Γ̄, vLLM's kernels", 'measured2'],
    ['measured2', "measured, vLLM's kernels", 'measured, vLLM', "measured gain, vLLM's kernels", null],
    ['pred', 'complete, new kernels', 'complete, new', 'complete gain Γ̄, new kernels', 'measured'],
    ['measured', 'measured, new kernels', 'measured, new', 'measured gain, new kernels', null],
  ];
  const GPANELS = { ladder: GLADDER, kernels: GKERN };
  function ratioStyle(r, dark) {
    const under = hexToRgb(dark ? '#6a5a9a' : '#7d68b3'), mid = hexToRgb(dark ? '#4c4536' : '#f1ead9'), over = hexToRgb(dark ? '#9e3b33' : '#c95544');
    const x = Math.max(-1, Math.min(1, Math.log2(r) / 1.5));  // full colour at a factor of 2.8 either way
    const rgb = x < 0 ? lerpRgb(mid, under, -x) : lerpRgb(mid, over, x);
    return { bg: `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`, fg: inkOn(rgb) };
  }
  function mGainGrid(root) {
    const st = { sel: [8, 16384] };
    const { pic, out } = frame(root);
    const P = GPANELS[root.dataset.panels || 'ladder'], two = P.length === 4;
    const meas = (B, C, ref) => (D.gains[key(B, C)] || {})[ref];
    const err = (k, ref) => {
      const rs = Object.values(D.gains).filter((r) => r[ref] != null && r[k] != null).map((r) => Math.abs(r[k] / r[ref] - 1));
      return rs.reduce((a, x) => a + x, 0) / rs.length;
    };
    const ERR = Object.fromEntries(P.filter((p) => p[4]).map(([k, , , , ref]) => [k, err(k, ref)]));
    function renderReadout() {
      const [B, C] = st.sel, g = D.gains[key(B, C)] || {};
      const rows = P.map(([k, , , long, ref]) => {
        const v = g[k];
        return [long, !ref ? `${f2(v)}×` : `${f2(v)}× (${f2(v / g[ref])} of measured)`, !ref ? 'meas' : k === 'h' || k === 'pred' ? 'hi' : ''];
      });
      if (two && g.measured != null && g.measured2 != null) rows.push(["measured gain, new kernels over vLLM's", `${f2(g.measured / g.measured2)}`, '']);
      out.innerHTML = ro(`B = ${B}, C = ${kc(C)}: gain, and ratio to the measured gain`, rows);
    }
    function draw() {
      const c = colors(), W = widthOf(pic), narrow = W < 540;
      const bgRgb = hexToRgb(c.bg.startsWith('#') ? c.bg : '#f6f4ef');
      const dark = (0.299 * bgRgb[0] + 0.587 * bgRgb[1] + 0.114 * bgRgb[2]) / 255 < 0.5;
      const ncols = two || narrow ? 2 : 3, nrows = Math.ceil(P.length / ncols);
      const ylw = 46, colGap = 14, rowGap = 38, padR = 6, topBar = 38, RB = [...Bs].reverse();  // context across, batch up
      const pw = (W - ylw - (ncols - 1) * colGap - padR) / ncols, cw = pw / Cs.length, ch = 23, ph = ch * RB.length, headH = 20;
      const H = topBar + nrows * (headH + ph) + (nrows - 1) * rowGap + 38;
      let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${two ? 'Complete and measured gain of TD over AR at each measured batch and context, with vLLM\'s kernels and with the new ones' : 'Gain of TD over AR at each measured batch and context, from Proposition 1 to the complete gain and the measurement'}, coloured by the ratio to the measured gain">`;
      const tiny = cw < 32, cbW = tiny ? 96 : narrow ? 120 : 150, cbH = 9, cbX = W - padR - cbW, cbY = 8;
      s += `<text x="4" y="16" class="ink">${tiny || narrow ? 'colour: gain / measured<tspan x="4" dy="14">%: mean |error|</tspan>' : 'colour: gain / measured · panel %: mean |error|'}</text>`;
      for (let i = 0; i < 24; i++) {
        const r = 2 ** (-1.5 + (3 * i) / 23);
        s += `<rect x="${(cbX + (i / 24) * cbW).toFixed(1)}" y="${cbY}" width="${(cbW / 24 + 0.6).toFixed(1)}" height="${cbH}" fill="${ratioStyle(r, dark).bg}"/>`;
      }
      s += `<rect x="${cbX}" y="${cbY}" width="${cbW}" height="${cbH}" fill="none" stroke="${c.rule}"/>`;
      const tk = (r) => cbX + ((Math.log2(r) + 1.5) / 3) * cbW;
      for (const [r, t] of [[0.5, '½'], [1, '1'], [2, '2']]) s += `<text x="${tk(r).toFixed(1)}" y="${cbY + 22}" text-anchor="middle" style="fill:${c.muted};font-size:11px">${t}</text>`;
      const cellFs = cw < 38 ? 10.5 : 11;
      P.forEach(([k, title, short, , ref], idx) => {
        const gc = idx % ncols, gr = Math.floor(idx / ncols);
        const px = ylw + gc * (pw + colGap), py = topBar + gr * (headH + ph + rowGap) + headH;
        const isMeas = !ref;
        s += `<text x="${px}" y="${py - 6}" style="fill:${isMeas ? c.meas : c.ink};font-weight:600;font-size:12px">${narrow ? short : title}</text>`;
        if (!isMeas) s += `<text x="${(px + pw).toFixed(1)}" y="${py - 6}" text-anchor="end" style="fill:${c.muted};font-size:11px">${two && !narrow ? 'mean |err| ' : ''}${Math.round(100 * ERR[k])}%</text>`;
        RB.forEach((B, ri) => {
          const y = py + ri * ch;
          if (gc === 0) s += `<text x="${px - 6}" y="${(y + ch / 2 + 4).toFixed(1)}" text-anchor="end" style="fill:${c.muted};font-size:11.5px">${B}</text>`;
          Cs.forEach((C, ci) => {
            const x = px + ci * cw, v = (D.gains[key(B, C)] || {})[k], m = meas(B, C, ref || k);
            const box = `x="${(x + 0.8).toFixed(1)}" y="${(y + 0.8).toFixed(1)}" width="${(cw - 1.6).toFixed(1)}" height="${(ch - 1.6).toFixed(1)}" rx="2"`;
            if (v == null || m == null) {
              s += `<rect ${box} fill="${c.surface}" stroke="${c.rule}" stroke-dasharray="2 2"/><text x="${(x + cw / 2).toFixed(1)}" y="${(y + ch / 2 + 4).toFixed(1)}" text-anchor="middle" style="fill:${c.muted};font-size:11px">–</text>`;
              return;
            }
            const sty = ratioStyle(v / m, dark), isSel = st.sel[0] === B && st.sel[1] === C;
            s += `<g class="eg-cell" data-b="${B}" data-c="${C}" style="cursor:pointer"><rect ${box} fill="${sty.bg}"><title>${title}, B=${B}, C=${kc(C)}: ${v.toFixed(2)}× (${(v / m).toFixed(2)} of measured)</title></rect>`;
            s += `<text x="${(x + cw / 2).toFixed(1)}" y="${(y + ch / 2 + 4).toFixed(1)}" text-anchor="middle" style="fill:${sty.fg};font-size:${cellFs}px;font-weight:${isSel ? 700 : 500}">${v.toFixed(tiny ? 1 : 2)}</text>`;
            if (isSel) s += `<rect ${box} fill="none" stroke="${c.ink}" stroke-width="1.8"/>`;
            s += '</g>';
          });
        });
        Cs.forEach((C, ci) => { s += `<text x="${(px + (ci + 0.5) * cw).toFixed(1)}" y="${py + ph + 15}" text-anchor="middle" style="fill:${c.muted};font-size:11px">${kc(C)}</text>`; });
      });
      s += `<text x="${(ylw + (W - padR)) / 2}" y="${H - 3}" text-anchor="middle" style="fill:${c.muted};font-size:12px">context C (tokens)</text>`;
      s += `<text transform="translate(13 ${(topBar + (H - topBar) / 2).toFixed(1)}) rotate(-90)" text-anchor="middle" style="fill:${c.muted};font-size:12px">batch B</text>`;
      pic.innerHTML = `${s}</svg>`;
      pic.querySelectorAll('.eg-cell').forEach((g) => {
        const pick = () => { st.sel = [+g.dataset.b, +g.dataset.c]; draw(); };
        g.addEventListener('pointerenter', pick);
        g.addEventListener('pointerdown', pick);
      });
      renderReadout();
    }
    draw(); watch(pic, draw);
  }
  const MF = { terms: mTerms, gaingrid: mGainGrid, prop1: mProp1, routing: mRouting, lorenz: mLorenz, ladder: mLadder, eff: mEff, comp: mComp, breakdown: mBreakdown, etagrid: mEtaGrid, recover: mRecover, vs2: mVs2, chip: mChip };
  document.querySelectorAll('[data-mfig]').forEach((root) => {
    try { MF[root.dataset.mfig](root); } catch (e) { root.textContent = 'This figure failed to load.'; console.error(e); }
  });
  const redraw = () => redraws.forEach((f) => f());
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', redraw);
  new MutationObserver(redraw).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
})();
