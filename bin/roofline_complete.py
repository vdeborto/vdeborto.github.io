"""The complete roofline of Part 6 (Definition 6) at the measured points: writes _roofline/complete-data.json.

Run with roofscope's environment (it imports roofscope's cost model and the book campaign's data):
    cd ~/code/roofscope-library && .venv/bin/python -I ~/code/vdeborto.github.io/bin/roofline_complete.py

The complete roofline of a step adds four things to the empirical roofline of Part 5:
  - a latency floor t0 per kernel launch (from the ceiling sweep), times the launches per step;
  - activation bytes of the layers (2 B per element), as memory time of the other kernels;
  - the head's activation, logit and probability bytes added to its memory time, not inside its max;
  - sustained ceilings instead of burst ceilings, and the exponential-effective-canvas routing law.
With t0 = 0, no added bytes, burst ceilings and measured expert counts, it reproduces the book's
component rooflines exactly (checked below).

Output:
  eta2c: per decoder, efficiency of each component, of the other kernels and of the step
         under the complete roofline, vLLM's kernels (the grid of Figure 32);
  eta3c: the same with the kernels of Part 7 for TD;
  gains: per measured point, the gain under each rung of the ladder of Part 6, at datasheet rates and under
         independent routing (A3) up to bound (a): sum (Proposition 1 with one roofline per component at its own
         rate in place of one per pass), masks (+ exact attention pairs, embedding rows and KV writes), vocab
         (+ vocabulary head), then bound (a) (+ self-conditioning, practice-data's roof_ind_ds); law (+ exponential
         routing law), act (+ activation and logit bytes), floor (+ launch floor), h (+ sustained ceilings: the
         complete roofline); and pred, the complete roofline with the kernels of Part 7;
  routing: per decoder and B, the experts per layer under the exponential-effective-canvas law;
  recoverable: per decoder and point (TD with the kernels of Part 7), the recoverable share of the step of each
         component, of the other kernels and of the idle time (Definition 7, complete roofline); recoverable2: the same
         with vLLM's kernels (Figure 33); targets: eta*_c;
  expert_bound: per batch, whether TD's experts are memory- or compute-bound under the law and the sustained ceilings;
  launches, t0, gamma, xi: the constants.
"""
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

LAB = Path.home() / "code/roofscope-library"  # the measurements (private repository roofscope-lab)
SITE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(Path.home() / "code/roofscope-public/src"), str(LAB / "campaigns/book"), str(SITE / "bin")]
import report_data as rd  # noqa: E402
import roofline_numbers  # noqa: E402
from roofscope.core import costmodel as cm  # noqa: E402
from roofscope.core.components import BOOK  # noqa: E402
from roofscope.core.decoders import DECODERS  # noqa: E402
from report_data import book_model  # noqa: E402

D = json.loads(rd.REPORT.read_text())
BURST, SUST = D["ceil"], D["ceil_sust"]
DATASHEET = {"pi_bf16": 989e12, "pi_fp8": 1979e12, "pi_attn": 989e12, "beta": 4.8e12}  # as report_data.DATASHEET
T0 = 3.0e-6  # s per kernel launch: the smallest kernels of the ceiling sweep run 2.8-10.8 us (median 3.4 us) above their roofline
# Exponential per-token popularity (gamma) + effective canvas size b_eff = b^xi, fitted on 16 clean AR
# consecutive-token points (B in {1,2,4,8}, b in {1,4,16,64}) and validated out-of-sample on AR and clean TD.
# The fit is in roofscope's campaigns/book/run_stats.py; the book uses it at the precision it prints.
GAMMA, XI = roofline_numbers.law(json.loads((SITE / "_roofline/run-stats.json").read_text()))
E, K, b = 128, 8, 256
# Target efficiencies eta*_c of Definition 7 against the complete roofline. The reference kernels of Appendix C were
# timed alone in bursts (CUDA-graph replays of 20 calls); in the engine, moe_ws and the pair kernel run at their burst
# rates (Appendix C), so each target keeps its rate: eta* = (burst efficiency) x (burst ceiling) / (sustained ceiling).
TARGET_BURST = {mode: D["targets"][mode] for mode in ("td", "ar")}  # roofscope results/k/*/targets.json
TARGET_DEFAULT = 0.8


def act_per_token(m, layer):
    """Activation elements one token moves through HBM in one layer, under the kernel rule of Remark 2: every
    matmul with weights, the attention kernel and the KV-cache store run alone; the other operations fill one
    fused kernel between two of them (the residual norms in the kernel after attention, the norm of the dense
    output in the last kernel); a tensor crossing a boundary is written once and read once by each kernel that
    uses it, and the first expert matmul reads the expert input once per selected expert.
    Residual 4d; attention 4d + h(6 nq + 2 kp nkv + 2 kc nkv); dense MLP 4d + 6 fD; experts (1 + 3k)d + 6k fE;
    router 2d + 2E + 5k."""
    kp, kc = cm.kappa(layer), cm.cache_tensors(layer, cm.Opts())
    attn = 4 * m.d + layer.h * (6 * layer.nq + 2 * kp * layer.nkv + 2 * kc * layer.nkv)
    dense = (4 * m.d + 6 * m.fD) if m.fD else 0
    moe = ((3 + 3 * m.k) * m.d + 6 * m.k * m.fE + 2 * m.E + 5 * m.k) if m.E else 0
    return 4 * m.d + attn + dense + moe


cm.act_per_token = act_per_token  # the book's rule replaces roofscope's older count (costmodel.act_per_token)


def target(mode, name):
    e = TARGET_BURST[mode].get(name)
    if e is None:
        return TARGET_DEFAULT
    if mode == "ar":  # AR's expert reference is memory-bound
        return e * BURST["beta"] / SUST["beta"]
    cls = "attnG" if name == "attnG" else "expert"
    return e * pi(BURST, cls) / pi(SUST, cls)


def u_exp(B, canvas):
    """Experts per layer touched by B independent sequences of canvas length `canvas` when a single token
    selects rank-j expert with exponential probability rho_(j) = k(1 - e^-gamma)/(1 - e^-gamma E) e^-gamma(j-1)
    and a canvas acts as b_eff = canvas^xi independent draws (N_eff = B * canvas^xi)."""
    c0 = K * (1.0 - math.exp(-GAMMA)) / (1.0 - math.exp(-GAMMA * E))
    neff = B * (canvas ** XI)
    return sum(1.0 - (1.0 - c0 * math.exp(-GAMMA * (j - 1))) ** neff for j in range(1, E + 1))


def launches(mode, B, kern):
    """Kernel launches per step and component, counted in the campaign-4 traces (CUDA-graph runs). They depend on the
    engine and not on the run; bin/roofline_numbers.py checks their sums against the traces of the current campaign."""
    if mode == "ar":
        return {"experts": 330, "dense": 180, "attnW": 62.5, "attnG": 12.5, "head": 11, "outside": 244}
    return {"experts": 240 if kern == "new" else 330, "dense": 180, "attnW": 62.5, "attnG": 12.5,
            "head": 9 + 46 * B, "outside": (174 if kern == "new" else 234) + 16.5 * B}


def step_classes(mode, B, C, U, o):
    """Cycle-averaged FLOPs and bytes per step and cost class (as decoders.step_cost, with free Opts)."""
    model, dec = book_model(mode), DECODERS[mode]
    w = replace(cm.Work(), B=B)
    F = dict.fromkeys(cm.CLASSES, 0.0)
    Q = dict.fromkeys(cm.CLASSES, 0.0)
    for mult, spec in dec.cycle(w, C, U):
        pc = cm.pass_cost(model, spec, o)
        for c in cm.CLASSES:
            F[c] += mult * pc.cls[c]["F"]
            Q[c] += mult * pc.cls[c]["Q"]
    n = dec.steps_per_cycle(w)
    return {c: F[c] / n for c in F}, {c: Q[c] / n for c in Q}


def split_rung(mode, B, C, U, a1=False, masks=True, vocab=True, sc=True):
    """Step time at datasheet rates, without floor or added bytes, with parts of the exact accounting removed.

    a1: one roofline over the step at the FP8 datasheet rate, in place of one per component (assumption A1);
    masks=False: Definition 2's attention (every query reads min(C, window) cached keys, no in-canvas keys),
    no embedding rows and no KV writes; vocab=False: no vocabulary head; sc=False: no self-conditioning.
    All False (a1=True) reproduces Proposition 1 (bin/roofline_prop1.js); all True, bound (a)."""
    global book_model
    keys0, pass0, model0 = cm.attended_keys, cm.pass_cost, book_model

    def keys2(m, layer, C_, n, mask, o):
        return n * min(C_, cm.reach(m, layer, o))

    def pass2(model, spec, o):
        r = pass0(model, replace(spec, kvWrite=0), o)
        r.cls["dense"]["Q"] -= spec.B * spec.n * model.d * o.bwOther
        return r

    book_model = lambda md: replace(model0(md), V=model0(md).V if vocab else 0, self_cond=model0(md).self_cond and sc)
    if not masks:
        cm.attended_keys, cm.pass_cost = keys2, pass2
    try:
        F, Q = step_classes(mode, B, C, U, cm.Opts(bw=1.0, bkv=2.0))
    finally:
        cm.attended_keys, cm.pass_cost, book_model = keys0, pass0, model0
    if a1:
        return max(sum(F.values()) / DATASHEET["pi_fp8"], sum(Q.values()) / DATASHEET["beta"])
    return sum(max(F[cls] / pi(DATASHEET, cls), Q[cls] / DATASHEET["beta"]) for _, (_, cls) in BOOK.accounted.items())


def pi(ceil, cls):
    if cls in ("dense", "expert"):
        return ceil["pi_fp8"]
    if cls in ("attnG", "attnW", "attnS", "index"):
        return ceil["pi_attn"]
    return ceil["pi_bf16"]


def roofline(mode, B, C, U, kern, floor=True, added=True, ceil=SUST):
    """Roofline time per step and component; the book's empirical roofline with floor=False, added=False, ceil=BURST."""
    o0 = cm.Opts(bw=1.0, bkv=2.0, ba=0.0, bl=0.0) if added else cm.Opts(bw=1.0, bkv=2.0)
    F, Q = step_classes(mode, B, C, U, o0)
    n = launches(mode, B, kern)
    tau = {}
    for name, (_, cls) in BOOK.accounted.items():
        tau[name] = (n[name] * T0 if floor else 0.0) + max(F[cls] / pi(ceil, cls), Q[cls] / ceil["beta"])
    tau["outside"] = n["outside"] * T0 if floor else 0.0
    if added:
        _, Qa = step_classes(mode, B, C, U, cm.Opts(bw=1.0, bkv=2.0, ba=2.0, bl=0.0))
        _, Ql = step_classes(mode, B, C, U, cm.Opts(bw=1.0, bkv=2.0, ba=0.0, bl=2.0))
        tau["head"] += ((Qa["head"] - Q["head"]) + (Ql["head"] - Q["head"])) / ceil["beta"]
        tau["outside"] += (Qa["dense"] - Q["dense"]) / ceil["beta"]
    return tau


def breakdown(mode, B, C, U, kern):
    """Complete roofline time of a step, split into the terms that Figure 30 of Part 6 adds: the sustained roofline
    max(F/pi, Q/beta) of each component (the vocabulary head without self-conditioning), the time that self-conditioning
    adds to the head's max, the activation, logit and probability bytes, and the launch floor. Sums to roofline()."""
    global book_model
    tau = roofline(mode, B, C, U, kern, floor=False, added=False)
    model0 = book_model
    book_model = lambda md: replace(model0(md), self_cond=False)
    try:
        head0 = roofline(mode, B, C, U, kern, floor=False, added=False)["head"]
    finally:
        book_model = model0
    full = roofline(mode, B, C, U, kern)
    n = launches(mode, B, kern)
    out = {k: tau[k] for k in ("experts", "dense", "attnW", "attnG")}
    out["head"], out["sc"] = head0, tau["head"] - head0
    out["launch"] = sum(n.values()) * T0
    out["act"] = sum(full.values()) - sum(tau.values()) - out["launch"]
    assert abs(sum(out.values()) / sum(full.values()) - 1) < 1e-12
    return out


def main():
    records = json.loads((rd.RESULTS / "c2" / D["tag"] / "analysis2.json").read_text())
    grids = {"stock": rd.grid_of(records, "tdstock_graph_fp8"), "new": rd.grid_of(records, "td_graph_fp8"),
             "ar": rd.grid_of(records, "ar_graph_fp8")}
    acc = {"stock": D["acc2"]["td"], "new": D["acc"]["td"], "ar": D["acc"]["ar"]}
    worst = 0.0
    out = {"t0": T0, "gamma": GAMMA, "xi": XI, "launches": {
        "ar": launches("ar", 1, "stock"),
        "td_stock": {k: (v if k not in ("head", "outside") else None) for k, v in launches("td", 1, "stock").items()},
        "td_new": {k: (v if k not in ("head", "outside") else None) for k, v in launches("td", 1, "new").items()},
        "td_per_sequence": {"head": 46, "outside": 16.5}, "td_fixed": {"head": 9, "outside_stock": 234, "outside_new": 174}},
        "eta2c": {"td": {}, "ar": {}}, "eta3c": {"td": {}, "ar": {}}, "gains": {}, "routing": {},
        "recoverable": {"td": {}, "ar": {}}, "recoverable2": {"td": {}, "ar": {}}, "targets": {m: {c: round(target(m, c), 4) for c in ("experts", "attnG", "dense")} for m in ("td", "ar")}}
    for run in ("stock", "new", "ar"):
        mode = "ar" if run == "ar" else "td"
        for key, p in grids[run].items():
            if key not in acc[run]:
                continue
            B, C = int(key.split(",")[0]), p["C_mid"]
            book = acc[run][key]
            # the book's component rooflines: burst ceilings, profiled-window expert counts, no floor, no added bytes
            ref = roofline(mode, B, C, p.get("U_P") or p["U_meas"], run, floor=False, added=False, ceil=BURST)
            for name in BOOK.accounted:
                worst = max(worst, abs(ref[name] / book["comp"][name]["roof"] - 1))
            tau = roofline(mode, B, C, u_exp(B, b if mode == "td" else 1), run)
            row = {name: tau[name] / book["comp"][name]["t"] for name in tau}
            row["step"] = sum(tau.values()) / book["t"]
            row["t"] = book["t"]
            tgt = "eta2c" if run in ("stock", "ar") else "eta3c"
            out[tgt][mode][key] = {k: round(v, 4) for k, v in row.items()}
            # recoverable time of Definition 7 as a share of the step: max(0, t_c - taubar_c / eta*_c) / t, idle in full;
            # "recoverable" after the rewrites (Figure 36), "recoverable2" with vLLM's kernels (Figure 33)
            rec = {name: max(0.0, book["comp"][name]["t"] - tau[name] / target(mode, name)) / book["t"] for name in tau}
            rec["idle"] = book["comp"]["idle"]["t"] / book["t"]
            rec = {k: round(v, 5) for k, v in rec.items()}
            if run in ("new", "ar"):
                out["recoverable"][mode][key] = rec
            if run in ("stock", "ar"):
                out["recoverable2"][mode][key] = rec
            if run == "ar":
                out["eta3c"]["ar"][key] = out["eta2c"]["ar"][key]
    print(f"reproduction of the book's component rooflines: max relative difference {worst:.1e}")
    if worst > 1e-9:
        raise SystemExit("the cost model no longer reproduces the book")

    # the ladder of Part 6, from Proposition 1 to the complete roofline, at the measured points
    P1 = json.loads((SITE / "_roofline" / "prop1-data.json").read_text())
    worst_p1 = 0.0
    tps = {k: v["tokens_per_step"] for k, v in grids["new"].items()}
    for C, rows in D["gains"].items():
        for r in rows:
            key = f"{r['B']},{C}"
            B = r["B"]
            pt, pa = grids["new"][key], grids["ar"][key]
            at, aa = D["acc"]["td"][key], D["acc"]["ar"][key]
            gain = lambda tt, ta: (tps[key] / tt) / (B / ta)
            step = lambda mode, p, U, kern, **kw: sum(roofline(mode, B, p["C_mid"], U, kern, **kw).values())
            # (c) itself: the step roofline at the timed window's expert counts (the book's bound (c))
            c = gain(step("td", pt, at["U"], "stock", floor=False, added=False, ceil=BURST),
                     step("ar", pa, aa["U"], "stock", floor=False, added=False, ceil=BURST))
            worst = max(worst, abs(c / r["roof"] - 1))
            Ut, Ua = u_exp(B, b), u_exp(B, 1)
            a3t, a3a = (E * (1 - (1 - K / E) ** (B * n)) for n in (b, 1))  # independent uniform routing (A3)
            rung = lambda Uts, Uas, **kw: gain(step("td", pt, Uts, "stock", **kw), step("ar", pa, Uas, "stock", **kw))
            a = rung(a3t, a3a, floor=False, added=False, ceil=DATASHEET)
            worst = max(worst, abs(a / r["roof_ind_ds"] - 1))
            sr = lambda **kw: gain(split_rung("td", B, pt["C_mid"], a3t, **kw), split_rung("ar", B, pa["C_mid"], a3a, **kw))
            worst = max(worst, abs(sr() / a - 1))
            # Proposition 1, at 1,979 TFLOP/s against 1,978, and at the nominal context of the point as in roofline_prop1.js
            nominal = lambda mode, U: split_rung(mode, B, int(C) + 1024, U, a1=True, masks=False, vocab=False, sc=False)
            p1 = gain(nominal("td", a3t), nominal("ar", a3a))
            worst_p1 = max(worst_p1, abs(p1 / P1[key] - 1))
            split = {"sum": sr(masks=False, vocab=False, sc=False), "masks": sr(vocab=False, sc=False), "vocab": sr(sc=False)}
            law = rung(Ut, Ua, floor=False, added=False, ceil=DATASHEET)
            act = rung(Ut, Ua, floor=False, ceil=DATASHEET)
            flo = rung(Ut, Ua, ceil=DATASHEET)
            h = rung(Ut, Ua)
            pred = gain(step("td", pt, Ut, "new"), step("ar", pa, Ua, "stock"))
            out["gains"][key] = {k: round(v, 4) for k, v in
                                 {**split, "law": law, "act": act, "floor": flo, "h": h, "pred": pred, "pred_ratio": pred / r["measured"]}.items()}
    print(f"bounds (a) and (c) reproduced: max relative difference {worst:.1e}; Proposition 1 (bin/roofline_prop1.js): {worst_p1:.1e}")
    if worst_p1 > 2e-3:
        raise SystemExit("Proposition 1 is not reproduced")
    if worst > 1e-6:
        raise SystemExit("bound (a) or (c) is not reproduced")
    # the complete roofline of a step per generated token, term by term (Figure 30 of Part 6), in microseconds
    out["breakdown"] = {}
    for C, rows in D["gains"].items():
        for r in rows:
            key, B = f"{r['B']},{C}", r["B"]
            row = {}
            for mode, p, canvas, n_tok in (("td", grids["new"][key], b, tps[key]), ("ar", grids["ar"][key], 1, B)):
                parts = breakdown(mode, B, p["C_mid"], u_exp(B, canvas), "stock")
                row[mode] = {k: round(1e6 * v / n_tok, 4) for k, v in parts.items()}
            out["breakdown"][key] = row
    for mode, canvas in (("td", b), ("ar", 1)):
        out["routing"][mode] = {str(B): round(u_exp(B, canvas), 2) for B in D["Bs"]}
    out["expert_bound"] = {}
    for B in D["Bs"]:
        F, Q = step_classes("td", B, 2048, u_exp(B, b), cm.Opts(bw=1.0, bkv=2.0, ba=0.0, bl=0.0))
        out["expert_bound"][str(B)] = "compute" if F["expert"] / pi(SUST, "expert") > Q["expert"] / SUST["beta"] else "memory"
    path = SITE / "_roofline" / "complete-data.json"
    path.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    xs = [v["pred_ratio"] for v in out["gains"].values()]
    print(f"wrote {path}: {len(out['eta2c']['td'])} + {len(out['eta3c']['td'])} TD points, {len(out['gains'])} gain points; "
          f"predicted/measured gain {min(xs):.2f}-{max(xs):.2f}, mean |error| {100 * sum(abs(x - 1) for x in xs) / len(xs):.1f}%")


if __name__ == "__main__":
    main()
