"""The measured numbers of the Rooflines book, computed from the data of the current campaign.

No measured number is typed in the book. The text holds a mark, [[m:NAME]], where a number goes, and the build
(bin/build-roofline.py) replaces it with the value that values() computes from the four data files:

    _roofline/practice-data.json   per-point accounting        (roofscope-lab, campaigns/book/export.py)
    _roofline/run-stats.json       statistics of the raw runs  (roofscope-lab, campaigns/book/run_stats.py)
    _roofline/prop1-data.json      Proposition 1               (bin/roofline_prop1.js)
    _roofline/complete-data.json   the complete roofline       (bin/roofline_complete.py)

[[m:NAME|tex]] is the same value for math mode (1{,}598 instead of 1,598). Marks work in the book's source, in
_roofline/*.html, symbols.txt and latex/abstract.tex, and in the titles and captions of bin/roofline_practice.py.
An unknown mark stops the build.

Words can depend on the data too ("at all 25 points", "from batch 8 on"). claims() lists these statements with the
passage that makes them; the build stops when the data contradict one, since the sentence then needs rewriting. Rewrite
its check here with it.

    python3 bin/roofline_numbers.py              every name with its value, and the claims
    python3 bin/roofline_numbers.py --where      the same, with the lines that use each name
    python3 bin/roofline_numbers.py --source     the book's source with the numbers filled in
    python3 bin/roofline_numbers.py --json FILE  write the values (bin/update-roofline-numbers compares two of them)

To add a number: give it a name in values(), and write [[m:NAME]] in the text.
"""
import json
import math
import os
import re
import statistics as st
import sys
from decimal import ROUND_CEILING, ROUND_HALF_UP, Decimal
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "_roofline"
SRC = Path(os.environ.get("ROOFLINE_SRC", Path.home() / "code/diffusion-roofline/site/block-diffusion-rooflines.html"))
MARK = re.compile(r"\[\[m:([\w-]+)(?:\|(\w+))?\]\]")
DATASHEET = {"pi_fp8": 1979e12, "pi_bf16": 989e12, "pi_attn": 989e12, "beta": 4.8e12}
COMPONENTS = ("experts", "dense", "attnW", "attnG", "head")
T_LAUNCH_US = 3.0  # the launch floor per kernel that Part 5 defines from the sweep's small kernels


# ---------------------------------------------------------------- formats
def num(x, n=0, how=ROUND_HALF_UP):
    """x with n decimals and thousands separators; a tie rounds up (1,972.5 -> 1,973)."""
    q = Decimal(repr(round(float(x), 9))).quantize(Decimal(1).scaleb(-n), rounding=how)
    return f"{q:,.{n}f}"


def ceil(x, n=0):
    """The smallest number with n decimals that is at least x: for "at most" and "less than"."""
    return num(x, n, ROUND_CEILING)


def rng(xs, n=0, scale=1.0):
    """"lo–hi" over the values, or one number when both ends print the same."""
    xs = [scale * x for x in xs if x is not None]
    lo, hi = num(min(xs), n), num(max(xs), n)
    return lo if lo == hi else f"{lo}–{hi}"


def share(xs):
    """A range of shares in %, "up to hi" when the smallest one prints as 0."""
    xs = list(xs)
    lo = num(100 * min(xs))
    return f"up to {num(100 * max(xs))}%" if lo == "0" else f"{rng(xs, 0, 100)}%"


def kc(C):
    return f"{C // 1024}k"


def words(items, conj="and"):
    items = [str(x) for x in items]
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} {conj} {items[-1]}"


def span(items, grid, show=str, conj="or"):
    """Values of a grid in words: "1 to 8" when at least three are consecutive, else a list."""
    items = sorted(set(items))
    i = [list(grid).index(x) for x in items]
    if len(i) > 2 and i == list(range(i[0], i[-1] + 1)):
        return f"{show(items[0])} to {show(items[-1])}"
    return words([show(x) for x in items], conj)


COUNT = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")


def count(n):
    return COUNT[n] if n < len(COUNT) else str(n)


# ---------------------------------------------------------------- data
def key(k):
    return tuple(map(int, k.split(",")))


class Data:
    """The four data files and the few quantities that several numbers share."""

    def __init__(self, root=DATA):
        read = lambda name: json.loads((Path(root) / name).read_text())
        self.p, self.r, self.p1, self.c = (read(f"{n}.json") for n in ("practice-data", "run-stats", "prop1-data", "complete-data"))
        self.g, self.cg = self.p["gains"], self.c["gains"]
        self.pts = sorted(self.g, key=key)
        self.Bs, self.Cs = self.p["Bs"], self.p["Cs"]
        self.gamma, self.xi = law(self.r)
        # the gain after each rung of the ladder of Part 6
        self.rungs = {"p1": self.p1, **{n: {k: self.cg[k][n] for k in self.pts} for n in ("sum", "masks", "vocab")},
                      "exact": {k: self.g[k]["roof_ind_ds"] for k in self.pts},
                      **{n: {k: self.cg[k][n] for k in self.pts} for n in ("law", "act", "floor", "h")}}
        self.stock = {k: self.g[k]["measured2"] for k in self.pts}
        self.new = {k: self.g[k]["measured"] for k in self.pts}
        self.pred = {k: self.cg[k]["pred"] for k in self.pts}
        runs = self.r["routing_runs"]
        self.clean_td = [r for r in runs if r["variant"] != "ar" and r["text_timed"] >= self.r["clean"]]
        # TD's expert count on text-like canvases, by batch, and the number of runs behind it
        self.td_u = {B: st.mean(u) for B in self.Bs if (u := [r["meas"] for r in self.clean_td if r["B"] == B])}

    def at(self, B=None, C=None, where=None):
        ok = lambda v, want: want is None or (want(v) if callable(want) else v == want)
        return [k for k in self.pts if ok(key(k)[0], B) and ok(key(k)[1], C)]

    def step(self, a, b, B=None):
        """The factor that rung b applies to rung a, at each point."""
        return [self.rungs[b][k] / self.rungs[a][k] for k in self.at(B)]

    def text_like(self, variant):
        """Share of text-like canvases in the timed window: per point, averaged over the repeats."""
        pts = {}
        for r in self.r["routing_runs"]:
            if r["variant"] == variant:
                pts.setdefault((r["B"], r["C"]), []).append(r["text_timed"])
        return {k: st.mean(v) for k, v in pts.items()}

    def ratio(self, mode, C=None):
        """measured / frequency count at each point (the token-dependence factor of Definition 5)."""
        return [v["meas"] / v["pop"] for k, v in self.p["routing"][mode].items() if C is None or key(k)[1] in C]


def law(stats):
    """(gamma, xi) of the routing law at the precision the book prints."""
    return round(stats["law"]["gamma"], 3), round(stats["law"]["xi"], 2)


def law_u(N, gamma, E=128, k=8):
    """U_exp at N effective tokens."""
    c = k * (1 - math.exp(-gamma)) / (1 - math.exp(-gamma * E))
    return sum(1 - (1 - c * math.exp(-gamma * j)) ** N for j in range(E))


def launches(d):
    """Launches per step in the complete roofline: AR's, and TD's a, c in a + c B with vLLM's kernels and with ours.
    They sum the table of bin/roofline_complete.py; claims() checks them against the traces."""
    L = d.c["launches"]
    add = lambda name: sum(x for x in L[name].values() if x is not None)
    fixed, per_B = L["td_fixed"], add("td_per_sequence")
    return (add("ar"), (add("td_stock") + fixed["head"] + fixed["outside_stock"], per_B),
            (add("td_new") + fixed["head"] + fixed["outside_new"], per_B))


def crossing(gain, Bs, C):
    """The two batches of the grid between which the gain falls below 1 at context C, or None."""
    row = [(B, gain[f"{B},{C}"]) for B in Bs if f"{B},{C}" in gain]
    for (B0, g0), (B1, g1) in zip(row, row[1:]):
        if g0 >= 1 > g1:
            return B0, B1
    return None


# ---------------------------------------------------------------- the numbers
def values(d=None):
    """{name: text} for every measured number of the book."""
    d = d or Data()
    p, r, c = d.p, d.r, d.c
    a = "1,1024"
    v = {}

    # Part 0, and the abstract of the PDF
    v["points"], v["points_ar"] = str(len(d.pts)), str(len(p["time2"]["ar"]))
    v["launch_factor_1_1k"] = num(d.rungs["floor"][a] / d.rungs["act"][a], 1)
    v["complete_1_1k"] = num(d.rungs["h"][a], 1)
    v["stock_1_1k"] = num(d.stock[a], 1)
    v["new_1_1k"] = num(d.new[a], 1)
    v["new_32_1k"] = num(d.new["32,1024"], 2)
    ups = [p["vs2"]["td"][k]["ratio"] - 1 for k in d.pts]
    v["kernels_gain_max"] = num(100 * max(ups))
    exact = [d.rungs["exact"][k] / d.stock[k] for k in d.pts]
    full = [d.rungs["h"][k] / d.stock[k] for k in d.pts]
    v["exact_within"] = ceil(max(max(exact), 1 / min(exact)), 1)
    v["exact_lo_inv"] = num(1 / min(exact), 1)
    v["exact_hi"] = num(max(exact), 1)
    v["complete_within"] = ceil(max(max(full), 1 / min(full)), 1)
    v["complete_lo"], v["complete_hi"] = num(min(full), 2), num(max(full), 2)

    # Part 4
    h = r["ahead"]
    v["ahead_B"], v["ahead_C"] = str(h["B"]), kc(h["C"])
    v["ahead_n"], v["ahead_canvases"] = num(h["requests"]), num(h["canvases"], 1)
    td = d.text_like("td")
    for C in d.Cs:
        v[f"text_td_{kc(C)}"] = num(100 * st.mean(x for (_, c_), x in td.items() if c_ == C))
    v["text_ar"] = rng(d.text_like("ar").values(), 0, 100)
    v["text_clean"] = num(100 * r["clean"])
    v["clock_eager"], v["clock_graph"] = rng(r["clocks"]["eager"].values()), rng(r["clocks"]["graph"].values())
    rec = r["records"]
    v["unmatched_max"] = ceil(100 * rec["unmatched_max"], 1)
    over = rec["over"]
    v["runs_full"], v["over_n"] = num(sum(rec["full"].values())), num(len(over))
    v["over_B"] = span([o[1] for o in over], d.Bs, conj="and")
    v["over_C"] = span([o[2] for o in over], d.Cs, kc)
    v["over_max"], v["over_rest"] = num(100 * over[0][3], 1), ceil(100 * over[1][3])
    v["over_max_B"], v["over_max_C"] = str(over[0][1]), kc(over[0][2])
    v["overlap_max"] = ceil(100 * r["traces"]["overlap_max"])

    # Part 5: ceilings
    for name in ("pi_fp8", "pi_bf16", "pi_attn", "beta"):
        n, unit = (2, 1e12) if name == "beta" else (0, 1e12)
        for mode, ce in (("burst", p["ceil"]), ("sust", p["ceil_sust"])):
            v[f"{name}_{mode}"] = num(ce[name] / unit, n)
            v[f"{name}_{mode}_frac"] = num(ce[name] / DATASHEET[name], 2)
    s = r["sweep"]
    v["const_power"], v["const_clock"] = rng(s["constant_power_w"]), rng(s["constant_mhz"])
    v["clock_max"] = num(s["clock_max"])
    v["fp8_no_fast"] = num(s["fp8_burst_no_fast"])
    v["sust_slower"] = num(100 * (1 - s["sustained_over_burst"]))
    v["clock_scaled"] = rng(s["clock_scaled"], 0, 100)
    v["const_faster"] = num(100 * (s["constant_over_normal"] - 1))
    v["attn_below_bf16"] = num(100 * (1 - p["ceil"]["pi_attn"] / p["ceil"]["pi_bf16"]))
    v["fa4_burst"], v["fa4_sust"] = rng(s["fa4"]["burst"]), rng(s["fa4"]["sustained"])
    v["beta_agree"] = num(100 * abs(p["ceil_sust"]["beta"] / p["ceil"]["beta"] - 1), 1)

    # Part 5: routing
    n = r["repeats"]
    v["repeats"] = f"{count(n['td'])} repeats on different prompts" + (
        f" ({count(n['tdstock'])} for TD with vLLM's kernels)" if n["tdstock"] != n["td"] else "")
    v["ar_ratio"] = rng(d.ratio("ar"), 2)
    short = [C for C in d.Cs if C <= 16384]
    v["td_popularity"] = rng([1 - x["pop"] / x["uni"] for k, x in p["routing"]["td"].items() if key(k)[1] in short], 0, 100)
    v["td_ratio_clean"] = rng([x["meas"] / x["pop"] for x in d.clean_td if x["variant"] == "td" and x["C"] in short], 2)
    v["td_ratio_64k"] = rng(d.ratio("td", [65536]), 2)
    g, xi = d.gamma, d.xi
    v["law_gamma"], v["law_xi"] = f"{g:.3f}", f"{xi:.2f}"
    v["law_rho1"] = num(8 * (1 - math.exp(-g)) / (1 - math.exp(-g * 128)), 3)
    above = {B: law_u(B * 256 ** xi, g) / u - 1 for B, u in d.td_u.items()}
    v["law_above"] = rng(above.values(), 0, 100)
    v["law_above_16"] = rng([x for B, x in above.items() if B >= 16], 0, 100)
    v["law_ar_within"] = num(100 * max(abs(law_u(int(B) * b ** xi, g) / u - 1) for B, us in r["ar_union"].items() for b, u in zip(r["ar_union_blocks"], us)))
    v["law_canvas_256"], v["law_canvas_16"] = (num(law_u(b ** xi, g), 1) for b in (256, 16))
    v["ar_points_other"] = str(sum(len(u) for u in r["ar_union"].values()) - 16)
    passes = [x["passes"] for x in r["routing_runs"] if x["variant"] == "td" and x["B"] == 1 and x["C"] == 1024 and x["text"] == 1]
    mean = [st.mean(x) for x in zip(*passes)]
    v["passes_first"], v["passes_last"] = rng(mean[:2]), num(st.mean(mean[-5:]))

    # Part 5: launch floor
    k = r["small_kernels"]
    v["small_n"], v["small_median"] = str(k["n"]), num(k["median_us"], 1)
    v["small_range"] = rng([k["min_us"], k["max_us"]], 1)
    ar, (td0, td1), (new0, _) = launches(d)
    v["launch_ar"], v["launch_td"], v["launch_td_B"] = num(ar), num(td0), num(td1, 1)
    v["floor_ar"], v["floor_td"] = num(ar * T_LAUNCH_US / 1e3, 1), num(td0 * T_LAUNCH_US / 1e3, 1)
    v["floor_td_B"] = num(td1 * T_LAUNCH_US / 1e3, 2)

    # Part 6: the ladder
    q = {k_: d.p1[k_] / d.stock[k_] for k_ in d.pts}
    v["p1_low_1"] = rng([q[k_] for k_ in d.at(B=1)], 2)
    v["p1_factor"] = num(max(q.values()), 1)
    v["sum_factor"] = rng(d.step("p1", "sum"), 2)
    v["masks_max"] = ceil(100 * max(abs(x - 1) for x in d.step("sum", "masks")))
    drop = lambda x, y, B: rng([1 - z for z in d.step(x, y, B)], 0, 100)
    v["sc_1"], v["sc_64"] = drop("vocab", "exact", 1), drop("vocab", "exact", 64)
    v["law_1"], v["law_2"] = (rng([x - 1 for x in d.step("exact", "law", B)], 0, 100) for B in (1, 2))
    v["law_1_lo"], v["law_1_hi"] = (num(100 * (f(d.step("exact", "law", 1)) - 1)) for f in (min, max))
    v["act_1"], v["act_64"] = drop("law", "act", 1), drop("law", "act", 64)
    v["floor_1"], v["floor_64"] = rng(d.step("act", "floor", 1), 1), rng(d.step("act", "floor", 64), 2)
    v["floor_1_lo"], v["floor_1_hi"] = (num(f(d.step("act", "floor", 1)), 1) for f in (min, max))
    per_token = lambda B: (ar / B) / ((td0 + td1 * B) * 15 / (256 * B))
    v["launch_ratio_64"], v["launch_ratio_1"] = num(per_token(64)), num(per_token(1))
    v["sust_drop"] = drop("floor", "h", None)

    # Part 7
    t = c["targets"]
    v["target_td_experts"], v["target_td_attn"] = num(t["td"]["experts"], 2), num(t["td"]["attnG"], 2)
    v["target_ar_experts"], v["target_other"] = num(t["ar"]["experts"], 2), num(t["td"]["dense"], 2)
    big = lambda C, table: [k_ for k_ in table if key(k_)[0] >= 8 and key(k_)[1] == C]
    e2, t2, rec2 = c["eta2c"]["td"], p["time2"]["td"], c["recoverable2"]["td"]
    for comp, C, name in (("experts", 1024, "experts_1k"), ("attnG", 65536, "attn_64k")):
        ks = big(C, e2)
        v[f"share_{name}"] = rng([t2[k_][comp] / t2[k_]["t"] for k_ in ks], 0, 100)
        v[f"eff_{name}"] = num(10 * round(10 * st.mean(e2[k_][comp] for k_ in ks)))
        v[f"rec_{name}"] = rng([rec2[k_][comp] for k_ in ks], 0, 100)
    v["kernels_gain"] = rng(ups, 0, 100)
    v["error_new"] = num(100 * st.mean(abs(d.pred[k_] / d.new[k_] - 1) for k_ in d.pts))
    v["error_stock"] = num(100 * st.mean(abs(x - 1) for x in full))
    for name, gain in (("new", d.new), ("stock", d.stock)):
        x = crossing(gain, d.Bs, 1024)
        v[f"parity_{name}"] = f"{x[0]} and {x[1]}" if x else "none"
    v["complete_1_1k_2"], v["pred_1_1k_2"] = num(d.rungs["h"][a], 2), num(d.pred[a], 2)
    v["launch_saved"] = num(td0 - new0)
    t_end = p["time2"]["td"]["16,16384"]["t"] * 1e3  # Figure 58: the fixes save 14 ms (sampler) and 47.1 ms (window)
    v["defects_saving"] = num(100 * (1 - t_end / (t_end + 14 + 47.1)))
    rec3, e3 = c["recoverable"]["td"], c["eta3c"]["td"]
    v["rec_experts_new"] = share(rec3[k_]["experts"] for k_ in rec3 if key(k_)[0] >= 2)
    one = [k_ for k_ in rec3 if key(k_)[0] == 1 and key(k_)[1] >= 16384]
    v["rec_attn_1"] = rng([rec3[k_]["attnG"] for k_ in one], 0, 100)
    v["eff_attn_1"] = num(st.mean(e3[k_]["attnG"] for k_ in one), 2)
    v["repeats_stock"], v["repeats_td"] = count(n["tdstock"]), count(n["td"])
    one = n["tdstock"] == 1
    v["median_td"] = "one run" if n["td"] == 1 else f"the median of {count(n['td'])} repeats"
    v["median_stock"] = "one run" if one else f"the median of {count(n['tdstock'])} repeats"
    v["median_stock_prompts"] = "one run on the first repeat's prompts" if one else f"{v['median_stock']} on the same prompts"

    # Part 8: the calculator's preset and defaults, without separators
    plain = lambda x, n_=0: num(x, n_).replace(",", "")
    v["calc_bf16"], v["calc_fp8"] = plain(p["ceil_sust"]["pi_bf16"] / 1e12), plain(p["ceil_sust"]["pi_fp8"] / 1e12)
    v["calc_attn"], v["calc_beta"] = plain(p["ceil_sust"]["pi_attn"] / 1e12), plain(p["ceil_sust"]["beta"] / 1e12, 2)
    return v


# ---------------------------------------------------------------- the words around the numbers
def claims(d=None):
    """[(place, statement, holds, what the data say)]: statements of the text that a rerun could make false."""
    d = d or Data()
    p, r, c = d.p, d.r, d.c
    text = SRC.read_text()  # a statement that a rewrite takes out of the text is no longer checked
    out = []

    def say(place, statement, ok, seen=""):
        out.append((place, statement, bool(ok), str(seen)))
    show = lambda xs, n=2: rng(xs, n)
    B_of, C_of = (lambda k: key(k)[0]), (lambda k: key(k)[1])

    # Part 0
    q1 = {k: d.p1[k] / d.stock[k] for k in d.pts}
    say("Part 0", "the kernels furthest from their complete rooflines are the two we rewrite (experts, global attention)",
        all(min(c["eta2c"]["td"][k][x] for x in ("dense", "attnW", "head")) > min(c["eta2c"]["td"][k][x] for x in ("experts", "attnG"))
            for k in c["eta2c"]["td"] if B_of(k) >= 8))
    # Part 4
    grid = [(B, C) for B in d.Bs for C in d.Cs if (B, C) != (64, 65536)]
    say("Part 4, Profiled and timed windows", "TD with the new kernels is not full-batch at (32, 64k) and (64, 16k), and every other run is",
        [tuple(x) for x in r["records"]["partial"]] == [("td", 32, 65536), ("td", 64, 16384)], r["records"]["partial"])
    say("Part 0", "AR and TD are compared up to batch 64 at 1k and 4k, 32 at 16k and 16 at 64k",
        [max(B_of(k) for k in d.at(C=C)) for C in d.Cs] == [64, 64, 32, 16])
    say("Part 6", "the measured points are the grid without (32, 64k), (64, 16k) and (64, 64k)",
        [key(k) for k in d.pts] == [x for x in grid if x not in ((32, 65536), (64, 16384))], len(d.pts))
    ahead = [k for k in r["ahead"]["per_run"]]
    say("Part 4, footnote on requests ahead", "the number of requests ahead is the same in every repeat", len({x[0] for x in ahead}) == 1, ahead)
    td, ar = d.text_like("td"), d.text_like("ar")
    by_C = [st.mean(x for (_, C_), x in td.items() if C_ == C) for C in d.Cs]
    say("Parts 4 and 7", "TD's canvases loop, mostly at long context", by_C == sorted(by_C, reverse=True) and by_C[-1] < min(ar.values()), by_C)
    say("Part 4, footnote on clocks", "TD's clock is higher in eager mode", min(r["clocks"]["eager"].values()) > max(r["clocks"]["graph"].values()), r["clocks"])
    over = r["records"]["over"]
    say("Part 4, Summing by component", "each run whose components exceed the step is a TD run, and there are at least two",
        len(over) >= 2 and all(o[0] != "ar" for o in over), len(over))
    say("Figure 19", "under 1% of the kernel time is ambiguous or unmatched", max(x["unmatched"] for x in r["traces"]["paths"].values()) < 0.01)
    # Part 5
    ce, cs, src = p["ceil"], p["ceil_sust"], p["ceil_src"]
    say("Part 5, GEMM", "both GEMM ceilings are reached by cuBLAS on 4096 × 4096 × 32768, FP8 with fast accumulation",
        all("4096x4096x32768" in src[x]["case_id"] and src[x]["kernel"] == kern for x, kern in (("pi_fp8", "cublas_fp8_fast"), ("pi_bf16", "cublas_bf16"))))
    say("Part 5, GEMM", "the burst ceilings are approximately 80% of the datasheet", all(0.75 <= ce[x] / DATASHEET[x] < 0.85 for x in ("pi_fp8", "pi_bf16")))
    say("The memory diagram of measured.js", "its HBM bandwidth is the measured one, 4.26 TB/s", f"{ce['beta'] / 1e12:.2f}" == "4.26", f"{ce['beta'] / 1e12:.3f}")
    ridge = cs["pi_fp8"] / cs["beta"]
    say("Part 10, Exercise 16", "the solution uses the sustained ceilings 1,327 TFLOP/s and 4.27 TB/s, whose ridge is 311",
        (round(cs["pi_fp8"] / 1e12), f"{cs['beta'] / 1e12:.2f}", round(ridge)) == (1327, "4.27", 311), f"ridge {ridge:.1f}")
    s = r["sweep"]
    say("Part 5, GEMM", "constant inputs exceed both ceilings in bursts and their sustained runs stay below the power cap",
        s["constant_burst_above"] and s["constant_power_w"][1] < 700, s["constant_power_w"])
    say("Part 5, Attention", "the attention ceiling is FlashAttention 3's on two sequences of 16,384 tokens", src["pi_attn"]["case_id"].startswith("attn_ref:fa3_d128:B2_S16384"))
    say("Part 5, Attention", "FlashAttention 4 is well below FlashAttention 3", s["fa4"]["burst"][1] < 0.6 * ce["pi_attn"] / 1e12, s["fa4"]["burst"])
    k = r["small_kernels"]
    say("Part 5, Launch floor", "3 µs per launch is close to the smallest kernels' median time above their roofline", k["min_us"] <= T_LAUNCH_US <= k["median_us"] + 0.5, k)
    power = {(m, B): st.median(x["power_w"] for x in p["engine_clock"] if x["mode"] == m and x["B"] == B and x["C"] == 1024) for m in ("ar", "td") for B in d.Bs}
    say("Part 5, Figure 22", "at 1k, TD reaches the power cap from batch 8 on and AR stays below it",
        all(power["td", B] > 0.95 * 700 for B in d.Bs if B >= 8) and all(power["td", B] < 0.95 * 700 for B in d.Bs if B < 8)
        and max(power["ar", B] for B in d.Bs) < 0.95 * 700, {f"{m} {B}": round(w) for (m, B), w in power.items()})
    long_ = max((x["text_timed"] for x in r["routing_runs"] if x["variant"] == "td" and x["C"] == 65536))
    long_any = max((x["text_timed"] for x in d.r["routing_runs"] if x["variant"] != "ar" and x["C"] == 65536))
    if "where no TD run reaches" in text:
        say("Part 5, Uneven popularity or token dependence", "no TD run at 64k has 75% of text-like canvases", long_any < r["clean"], f"new kernels {long_:.2f}, all kernels {long_any:.2f}")
    if "where no run with the new kernels reaches" in text:
        say("Part 5, Uneven popularity or token dependence", "no run with the new kernels at 64k has 75% of text-like canvases", long_ < r["clean"], f"{long_:.2f}")
    say("Part 5, Uneven popularity or token dependence", "AR's measured count is close to its frequency count", all(0.95 < x < 1.05 for x in d.ratio("ar")), show(d.ratio("ar")))
    bad = [(m, k_) for m in ("ar", "td") for k_, x in p["routing"][m].items()
           if x["N"] > 1 and C_of(k_) <= 16384 and not x["pop"] / x["uni"] < x["meas"] / x["pop"]]
    say("Part 5, Uneven popularity or token dependence", "the popularity factor is the smaller one at every point with N > 1 at 1k–16k", not bad, bad)
    say("Part 5, An exponential–effective-canvas law", "the law lies above TD's count at every batch",
        all(law_u(B * 256 ** d.xi, d.gamma) > u for B, u in d.td_u.items()), {B: round(u, 1) for B, u in d.td_u.items()})
    bound = c["expert_bound"]
    say("Parts 5–7", "TD's experts are compute-bound from batch 16 on and memory-bound at batch 2–8, under the law",
        [B for B in d.Bs if bound[str(B)] == "compute"] == [B for B in d.Bs if B >= 16], bound)
    ar_n, (td0, td1), (new0, _) = launches(d)
    seen = r["traces"]["launches"]
    off = {f"{m} {B}": x / (a0 + a1 * int(B)) - 1 for m, (a0, a1) in (("ar", (ar_n, 0)), ("tdstock", (td0, td1)), ("td", (new0, td1))) for B, x in seen[m].items()}
    say("Parts 5 and 6", "the launch counts of the complete roofline are within 4% of the median step of the traces at every batch",
        max(map(abs, off.values())) < 0.04, {k_: f"{100 * x:+.1f}%" for k_, x in off.items()})
    t1 = {m: p["time2"][m]["1,1024"]["t"] * 1e3 for m in ("ar", "td")}
    say("Figure 29", "the launch floor is most of AR's step at batch 1", ar_n * T_LAUNCH_US / 1e3 > 0.5 * t1["ar"], t1)
    say("Figure 29", "the launch floor is a small share of TD's step", (td0 + td1) * T_LAUNCH_US / 1e3 < 0.3 * t1["td"], t1)
    # Part 6
    say("Part 6, ladder", "Proposition 1 lies below the measured gain at batch 1, and at batch 2 below 64k only",
        all(q1[k_] < 1 for k_ in d.at(B=1)) and all((q1[k_] < 1) == (C_of(k_) < 65536) for k_ in d.at(B=2)), {k_: round(q1[k_], 2) for k_ in d.at(B=2)})
    say("Part 6, ladder", "Proposition 1 lies above the measured gain from batch 4 on", all(q1[k_] > 1 for k_ in d.at(B=lambda B: B >= 4)))
    f = d.step("p1", "sum")
    long_f, short_f = (st.mean(d.rungs["sum"][k_] / d.rungs["p1"][k_] for k_ in d.pts if C_of(k_) == C) for C in (65536, 1024))
    say("Part 6, ladder", "per-component rooflines lower the gain, most at long context", max(f) < 1 and long_f < short_f)
    v1, v64 = d.step("masks", "vocab", 1), d.step("masks", "vocab", 64)
    say("Part 6, ladder", "the vocabulary head raises the gain at batch 1 and lowers it at batch 64, at every context", min(v1) > 1 > max(v64))
    say("Part 6, ladder", "the routing law lowers the gain from batch 4 on, and raises it at batches 1 and 2",
        max(d.step("exact", "law", lambda B: B >= 4)) < 1 < min(d.step("exact", "law", lambda B: B <= 2)), show(d.step("exact", "law", 4)))
    drop = {k_: 1 - d.rungs["h"][k_] / d.rungs["floor"][k_] for k_ in d.pts}
    say("Part 6, ladder", "sustained ceilings lower the gain, most at long context and large batch",
        min(drop.values()) > 0 and st.mean(drop[k_] for k_ in d.at(C=65536)) > st.mean(drop[k_] for k_ in d.at(C=1024)) and st.mean(drop[k_] for k_ in d.at(B=32)) > st.mean(drop[k_] for k_ in d.at(B=1)))
    x = d.rungs["floor"]["1,1024"] / d.rungs["law"]["1,1024"]
    say("Part 2, Neglected effects", "at batch 1 and context 1k, launches and activations together nearly double the gain", 1.8 <= x < 2, round(x, 2))
    say("Part 6", "the complete gain lies above the measured gain at every point", all(d.rungs["h"][k_] > d.stock[k_] for k_ in d.pts))
    # Part 7
    e2, e3, ea = c["eta2c"]["td"], c["eta3c"]["td"], c["eta2c"]["ar"]
    at = lambda x, C: [e2[k_][x] for k_ in e2 if B_of(k_) >= 8 and C_of(k_) == C]
    say("Part 7, Kernel efficiency", "from batch 8 on, the experts at 1k and global attention at 64k run at close to one efficiency each",
        all(max(xs) - min(xs) < 0.12 for xs in (at("experts", 1024), at("attnG", 65536))), f"experts {show(at('experts', 1024))}, attention {show(at('attnG', 65536))}")
    rec2 = c["recoverable2"]["td"]
    say("Part 7, Kernel efficiency", "at these points they have the largest recoverable time of TD's step",
        all(max(rec2[k_], key=rec2[k_].get) == x for x, C in (("experts", 1024), ("attnG", 65536)) for k_ in rec2 if B_of(k_) >= 8 and C_of(k_) == C))
    say("Part 7, Two kernel rewrites", "from batch 8 on, both rewritten components remain below AR's efficiency",
        all(e3[k_][x] < ea[k_][x] for k_ in e3 if k_ in ea and B_of(k_) >= 8 for x in ("experts", "attnG")))
    ups = [p["vs2"]["td"][k_]["ratio"] for k_ in d.pts]
    say("Part 7, Two kernel rewrites", "TD's throughput rises at every measured point", min(ups) > 1, show(ups, 3))
    par = {n: {C: crossing(g, d.Bs, C) for C in (1024, 4096)} for n, g in (("new", d.new), ("stock", d.stock))}
    say("Part 7, Two kernel rewrites", "AR overtakes TD between the same two batches at 1k and at 4k, later with the new kernels",
        all(len(set(x.values())) == 1 and None not in x.values() for x in par.values()) and par["new"][1024] > par["stock"][1024], par)
    say("Part 7, Two kernel rewrites", "the new kernels make 150 fewer launches (90 on the expert path and 60 memory fills)", all(abs(seen["tdstock"][B] - x - 150) < 3 for B, x in seen["td"].items()), {B: seen["tdstock"][B] - x for B, x in seen["td"].items()})
    e2a = c["eta2c"]["td"]
    both = ("experts", "attnG")
    mean = lambda e, x: st.mean(v_[x] for k_, v_ in e.items() if B_of(k_) >= 8 and v_.get(x) is not None)
    say("Figure 26", "both decoders touch fewer experts than uniform routing at every point with more than one token",
        all(x["meas"] < x["uni"] for m in ("ar", "td") for x in p["routing"][m].values() if x["N"] > 1))
    say("Figure 32", "with vLLM's kernels, TD's experts and global attention are below their complete roofline on average, and are its two least efficient components",
        sorted(COMPONENTS, key=lambda x: mean(e2a, x))[:2] in (list(both), list(both)[::-1]) and max(mean(e2a, x) for x in both) < 0.8, {x: round(mean(e2a, x), 2) for x in COMPONENTS})
    say("Figure 34", "the new kernels raise the mean efficiency of the experts and of global attention", all(mean(e3, x) > mean(e2a, x) for x in both),
        {x: (round(mean(e2a, x), 2), round(mean(e3, x), 2)) for x in both})
    gap = {"new": st.mean(abs(d.pred[k_] / d.new[k_] - 1) for k_ in d.pts), "stock": st.mean(abs(d.rungs["h"][k_] / d.stock[k_] - 1) for k_ in d.pts)}
    say("Figure 35", "the complete gain is closer to the measured gain with the new kernels", gap["new"] < gap["stock"], {k_: round(x, 3) for k_, x in gap.items()})
    rec3 = c["recoverable"]["td"]
    total = {x: st.mean(rec3[k_][x] for k_ in rec3) for x in (*COMPONENTS, "idle")}
    say("Figure 36", "with the new kernels, experts still have the largest recoverable time of TD on average",
        max(total, key=total.get) == "experts", {x: round(y, 3) for x, y in total.items()})
    shr = lambda C, x: st.mean(y[x] for k_, y in p["share"]["td"].items() if C_of(k_) == C)
    top2 = {C: set(sorted(COMPONENTS, key=lambda x: shr(C, x))[-2:]) for C in (1024, 65536)}
    say("Figure 33", "experts and vocabulary take most of TD's step at 1k, and global attention at 64k",
        top2[1024] == {"experts", "head"} and max(COMPONENTS, key=lambda x: shr(65536, x)) == "attnG", {C: {x: round(shr(C, x), 2) for x in COMPONENTS} for C in (1024, 65536)})
    n = r["repeats"]
    if "The stock-kernel reference of Part 7 has" in text:
        say("Part 7, Scope of the measurements", "the stock-kernel reference has fewer repeats per point than the new kernels, and AR as many as the new kernels",
            n["tdstock"] < n["td"] == n["ar"], n)
    if "the rooflines evaluate the context of the last request" in text:
        say("Part 7, Scope of the measurements", "the rooflines evaluate the context of the last request of a point", r["records"]["context_excess"] < 0.01, f"up to {100 * r['records']['context_excess']:.0f}% above it")
    return out


# ---------------------------------------------------------------- filling the text
FILES = [DATA / f"{n}.json" for n in ("practice-data", "run-stats", "prop1-data", "complete-data")]


@lru_cache(maxsize=1)
def _values(stamp):
    return values()


def current():
    """The numbers of the data on disk, recomputed when a data file changes (the site editor runs for days)."""
    return _values(tuple(f.stat().st_mtime for f in FILES))


def fill(text, vals=None, unknown=None):
    """`text` with its marks replaced. Unknown names go to the list `unknown`, or raise a KeyError."""
    if "[[m:" not in text:
        return text
    vals = vals if vals is not None else current()

    def put(m):
        name, form = m.groups()
        if name not in vals or form not in (None, "tex"):
            if unknown is None:
                raise KeyError(f"unknown number {m.group(0)}")
            unknown.append(m.group(0))
            return m.group(0)
        return vals[name].replace(",", "{,}") if form == "tex" else vals[name]
    text = MARK.sub(put, text)
    if unknown is not None and "[[m:" in text:  # a mark that the pattern does not read, such as [[m:a b]]
        unknown += [x for x in re.findall(r"\[\[m:[^\n]{0,30}", text) if x not in unknown]
    return text


def used():
    """{name: [file:line, ...]} over every file that may hold marks."""
    files = [SRC, *sorted(DATA.glob("*.html")), DATA / "symbols.txt", DATA / "latex/abstract.tex", ROOT / "bin/roofline_practice.py"]
    out = {}
    for f in files:
        for i, line in enumerate(f.read_text().splitlines(), 1):
            for m in MARK.finditer(line):
                out.setdefault(m.group(1), []).append(f"{f.name}:{i}")
    return out


def main(argv):
    if "--source" in argv:
        sys.stdout.write(fill(SRC.read_text()))
        return 0
    d = Data()
    vals = values(d)
    if "--json" in argv:
        dest, text = argv[argv.index("--json") + 1], json.dumps(vals, indent=1, ensure_ascii=False) + "\n"
        sys.stdout.write(text) if dest == "-" else Path(dest).write_text(text)
        return 0
    where = used()
    if "--claims" not in argv:
        print(f"campaign {d.r['tag']}: {len(vals)} numbers")
        for name, x in vals.items():
            at = where.get(name, [])
            print(f"  {name:22} {x:28} " + (", ".join(at) if "--where" in argv else f"{len(at)} use(s)"))
    bad = [x for x in claims(d) if not x[2]]
    print(f"{len(claims(d))} statements checked, {len(bad)} contradicted by the data")
    for place, statement, _, seen in bad:
        print(f"  {place}: “{statement}” ({seen})")
    lost = sorted(set(where) - set(vals))
    if lost:
        print("unknown names in the text:", ", ".join(f"{x} ({where[x][0]})" for x in lost))
    return 1 if bad or lost else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
