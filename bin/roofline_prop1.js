// Proposition 1 at the measured points of Part 3, for the first panel of the gain ladder of Part 5:
// FP8 linear weights (1 byte) at the H200's FP8 datasheet rate and bandwidth, independent routing (A3),
// no vocabulary head or self-conditioning, one roofline over the whole pass (A1). As in the measured
// windows, the cache holds C + 1024 tokens (the prompt plus four canvases), and TD commits b tokens
// per S + 1 passes, as in every run. Mirrors roofscope's campaigns/book/prop1.js with datasheet rates.
//
//   node bin/roofline_prop1.js        writes _roofline/prop1-data.json  {"B,C": gain}
const fs = require('fs');
const path = require('path');
const ROOT = path.resolve(__dirname, '..');
const src = fs.readFileSync(path.join(ROOT, 'assets/roofline/note.js'), 'utf8');
const i = src.indexOf('(function (root)'), j = src.indexOf('})(typeof window', i);
eval(src.slice(i, src.indexOf('\n', j)));  // defines globalThis.BDModel, the book's cost model
const M = globalThis.BDModel;
const pts = Object.keys(JSON.parse(fs.readFileSync(path.join(ROOT, '_roofline/practice-data.json'), 'utf8')).gains);

const model = { ...M.MODELS.dgemma.build(), V: 0, fSC: 0 };
const w = { B: 1, P: 1024, G: 8192, b: 256, S: 14, r: 1, lambdaAR: 2, lambdaTD: 5 };
const hw = { peak: 1978e12, bw: 4.8e12 };
const o = { bw: 1, bwOther: 2, bkv: 2, ba: 0, bl: 0, kvOnce: false, rkv: 1, honourWindow: true };
const c = M.compact(model, w, o, hw);
const om = w.S * w.r + 1;
const out = {};
for (const k of pts) {
  const [B, C0] = k.split(',').map(Number), C = C0 + 1024;
  const IAR = c.phi(C) / (c.WAR(B) / B + c.qkv(C)), ITD = (w.b * c.phi(C)) / (c.WTD(B) / B + c.qkv(C));
  out[k] = +(Math.min(ITD, c.Istar) / (om * Math.min(IAR, c.Istar))).toFixed(4);
}
fs.writeFileSync(path.join(ROOT, '_roofline/prop1-data.json'), JSON.stringify(out) + '\n');
console.log('wrote _roofline/prop1-data.json', Object.keys(out).length, 'points');
