"""Figures and tables of the book's practice chapters (Parts 0, 4-7 and the appendices), as static HTML/SVG.

Imported by bin/build-roofline.py, which replaces each <!-- pfig:NAME --> placeholder in the
note's text with blocks()[NAME]. Numbers come from _roofline/practice-data.json, written by
campaigns/book/export.py of roofscope-lab from the current campaign (H200, vLLM 0.28, FP8 weights). Colours are the book's tokens: AR blue (--bdr-ar), TD orange (--bdr-td), measured
quantities magenta (--bdr-meas), neutral highlights --bdr-hi; bounds are drawn in ink.
"""
import json
import math
import re
import subprocess
from pathlib import Path

import roofline_numbers  # the data of the current campaign; the build fills the number marks of titles and captions

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "_roofline/practice-data.json"
NUM = roofline_numbers.Data()

AR, TD, MUT, INK, RULE = "var(--bdr-ar)", "var(--bdr-td)", "var(--bdr-muted)", "var(--ink)", "var(--rule)"
GREEN, AMBER, AMBER_INK, CRIT = "var(--bdr-s3)", "var(--bdr-s4)", "var(--bdr-s4-ink)", "var(--bdr-critical)"
MEAS, HI, INK2, BG = "var(--bdr-meas)", "var(--bdr-hi)", "var(--bdr-ink-2)", "var(--bdr-bg)"
# Part 5's measurement figures (21-24) colour by kernel family: GEMMs GEMM_C, attention AMBER, memory traffic GREEN;
# measured ceilings MEAS, datasheet values MUT.
GEMM_C = "var(--bdr-int-comp)"


def f(x, n=2):
    return "–" if x is None or not math.isfinite(x) else f"{x:.{n}f}"


def kc(C):
    return f"{C // 1024}k"


def sub(a, b):
    return f'{a}<tspan baseline-shift="sub" font-size="0.75em">{b}</tspan>'


_TEXT = re.compile(r"<text\b([^>]*)>")
_ATTR = re.compile(r'\s(fill|font-size|font-weight|letter-spacing)="([^"]*)"')


def _inline(m):
    """The book's CSS sets fill and font-size on every figure <text>, and CSS beats SVG
    presentation attributes: move them into an inline style, which beats the CSS."""
    attrs = m.group(1)
    props = {k: v for k, v in _ATTR.findall(attrs)}
    rest = _ATTR.sub("", attrs)
    st = re.search(r'\sstyle="([^"]*)"', rest)
    pre = st.group(1).rstrip(";") + ";" if st else ""
    rest = re.sub(r'\sstyle="[^"]*"', "", rest)
    css = pre + ";".join(f"{k}:{v}{'px' if k == 'font-size' and v.replace('.', '').isdigit() else ''}" for k, v in props.items())
    return f'<text{rest} style="{css}">' if css else f"<text{rest}>"


def svg(w, h, label, body, extra="", role="img"):
    """`role="group"` for a figure whose links must stay reachable by screen readers (role=img hides them)."""
    body = _TEXT.sub(_inline, body)
    out = (f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" role="{role}" aria-label="{label}" '
           f'class="pfig-svg{" pfig-wide" if w >= 560 else ""}" style="max-width:{w}px"{extra}>' + body + "</svg>")
    # wide diagrams keep a readable size on phones and scroll sideways instead of shrinking
    return f'<div class="pfig-scroll">{out}</div>' if w >= 560 else out


def arrow_defs(i, color="currentColor", tag=""):
    suf = f"-{tag}" if tag else ""
    return (f'<defs><marker id="pa{i}{suf}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{color}"/></marker></defs>')


def fig(fid, kicker, title, lede, inner, cap, wide=False):
    return (f'  <div class="bdr-fig pfig{" breakout" if wide else ""}" id="{fid}">\n'
            f'    <div class="fig-k">{kicker}</div>\n' + (f'    <p class="fig-title">{title}</p>\n' if title else "")
            + (f'    <p class="fig-lede">{lede}</p>\n' if lede else "")
            + f'    {inner}\n' + (f'    <p class="fig-cap">{cap}</p>\n' if cap.strip() else "") + '  </div>\n')


def table(caption, head, rows, cls="pt", fold=None):
    """A table; with `fold` (the figure it backs, e.g. "Figure 17"), collapsed under a disclosure."""
    th = "".join(f'<th class="l">{h}</th>' for h in head)
    tr = "".join("<tr>" + "".join(f'<td class="l">{c}</td>' for c in r) + "</tr>" for r in rows)
    t = (f'  <div class="table-wrap nofold"><table class="{cls}">\n    <caption>{caption}</caption>\n'
         f'    <thead><tr>{th}</tr></thead>\n    <tbody>{tr}</tbody>\n  </table></div>\n')
    if not fold:
        return t
    n = re.match(r"Table (\d+)", caption).group(1)
    return f'  <details class="numbers"><summary>Table {n}: the numbers behind {fold}</summary>\n{t}  </details>\n'



def rng(xs, n=2):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    if not xs:
        return "–"
    lo, hi = f"{min(xs):.{n}f}", f"{max(xs):.{n}f}"
    return lo if lo == hi else f"{lo}–{hi}"


# ---------------------------------------------------------------- Part 0: diagrams


# ---------------------------------------------------------------- Part 5
def heat(d, key, title, scale, Bs=None, Cs=None, fmtv=None, color=None, size=(62, 30)):
    g = d["gains"]
    Bs, Cs = Bs or d["Bs"], Cs or d["Cs"]
    cw, ch = size
    ml, mt = 58, 42
    W, H = ml + cw * len(Cs) + 8, mt + ch * len(Bs) + 30
    s = [f'<text x="{ml}" y="16" font-size="12.5" font-weight="600" fill="{INK}">{title}</text>']
    for j, C in enumerate(Cs):
        s.append(f'<text x="{ml + j * cw + cw / 2}" y="{mt - 8}" text-anchor="middle" font-size="12" fill="{MUT}">{kc(C)}</text>')
    for i, B in enumerate(reversed(Bs)):
        y = mt + i * ch
        s.append(f'<text x="{ml - 8}" y="{y + ch / 2 + 4}" text-anchor="end" font-size="12" fill="{MUT}">B = {B}</text>')
        for j, C in enumerate(Cs):
            r = g.get(f"{B},{C}")
            v = None if r is None else (key(r) if callable(key) else r.get(key))
            v = None if v is None or (isinstance(v, float) and math.isnan(v)) else v
            x = ml + j * cw
            if v is None:
                s.append(f'<rect x="{x + 1}" y="{y + 1}" width="{cw - 2}" height="{ch - 2}" rx="2" fill="{RULE}" fill-opacity="0.5"/>'
                         f'<text x="{x + cw / 2}" y="{y + ch / 2 + 4}" text-anchor="middle" font-size="12" fill="{MUT}">–</text>')
                continue
            fill, a = (color or (lambda v: (TD if v >= 1 else AR, min(1, abs(math.log(v)) / scale))))(v)
            a = max(0.06, a)
            txt = "var(--bdr-bg)" if a > 0.55 else INK  # page background: white on dark cells, dark on bright cells in dark mode
            s.append(f'<rect x="{x + 1}" y="{y + 1}" width="{cw - 2}" height="{ch - 2}" rx="2" fill="{fill}" fill-opacity="{a:.2f}"><title>B = {B}, C = {kc(C)}: {(fmtv or (lambda v: f"{v:.2f}"))(v)}</title></rect>'
                     f'<text x="{x + cw / 2}" y="{y + ch / 2 + 4}" text-anchor="middle" font-size="12" style="fill:{txt};font-weight:{600 if a > 0.55 else 400}">{(fmtv or (lambda v: f"{v:.2f}"))(v)}</text>')
    s.append(f'<text x="{ml + cw * len(Cs) / 2}" y="{H - 6}" text-anchor="middle" font-size="12" fill="{MUT}">context C</text>')
    return svg(W, H, title, "".join(s))


def stepper(name, panels, label="Show"):
    """Panels shown one at a time, chosen by buttons (reading.js); without JavaScript all are shown."""
    btns = "".join(f'<button type="button" data-k="{i}" aria-pressed="{str(i == 0).lower()}">{t}</button>' for i, (t, _) in enumerate(panels))
    body = "".join(f'<div class="pfig-step" data-k="{i}">{h}</div>' for i, (_, h) in enumerate(panels))
    return (f'<div class="pfig-steps" data-name="{name}"><div class="pfig-step-buttons" role="group" aria-label="{label}">'
            f'<span>{label}</span>{btns}</div>{body}</div>')


ETA_COMPS = [("step", "whole step"), ("experts", "experts"), ("dense", "dense GEMMs and router"), ("attnG", "global attention"),
             ("attnW", "window attention"), ("head", "head, sampler, self-cond.")]


def eta_heat(d, mode, comp, title, src="eta3"):
    """Efficiency map of one component (or the whole step) of one decoder, on a 0-1 scale;
    `src` is "eta3" (after the kernel work) or "eta2" (vLLM's own kernels)."""
    e = d[src][mode]
    g = {k: {"v": (v.get(comp) if comp != "step" else v.get("step"))} for k, v in e.items()}
    col = TD if mode == "td" else AR
    return heat({"gains": g, "Bs": d["Bs"], "Cs": d["Cs"]}, lambda r: r["v"], title, 1,
                color=lambda v: (col, min(1.0, v)), fmtv=lambda v: f"{v:.2f}")


def gain_scale(d, keys):
    vals = [r[k] for r in d["gains"].values() for k in keys if r.get(k)]
    return max(abs(math.log(v)) for v in vals)


def maps(d, specs):
    sc = gain_scale(d, [k for k, _ in specs])
    return '<div class="pfig-grid">' + "".join(f"<div>{heat(d, k, t, sc)}</div>" for k, t in specs) + "</div>"


# ---------------------------------------------------------------- Part 4: diagrams
# ---------------------------------------------------------------- Part 7 and Appendix C: diagrams (from the kernel note)





CHW = 0.61  # IBM Plex Mono advance width, in em


def tw(text, fs):
    """Estimated rendered width of a monospace label (tspans count by their characters)."""
    return len(re.sub(r"<[^>]+>", "", text)) * CHW * fs


FIT = []  # labels that do not fit their box, reported by blocks()


def fits(text, fs, width, where):
    if tw(text, fs) > width:
        FIT.append(f"{where}: {re.sub(r'<[^>]+>', '', text)!r} needs {tw(text, fs):.0f} px, has {width}")
    return text


BOOK_URL = ""  # the map is on the book's first page, so chapter links are relative to it


def tbox(x, y, w, h, lines, col=MUT, title=None, part=None, where="", href=None):
    """A box with an optional small part label, a bold title and lines of text, left-aligned;
    with `href`, the whole box is a link."""
    r = [f'<a href="{href}" class="pfig-link">' if href else "", f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="var(--bdr-surface)" stroke="{col}" stroke-width="1.4"/>']
    yy = y + 18
    if part:
        r.append(f'<text x="{x + 10}" y="{yy}" font-size="10" letter-spacing=".06em" fill="{MUT}">{fits(part, 10, w - 20, where)}</text>')
        yy += 17
    if title:
        r.append(f'<text x="{x + 10}" y="{yy}" font-size="12.5" font-weight="600" fill="{INK}">{fits(title, 12.5, w - 20, where)}</text>')
        yy += 17
    for t in lines:
        r.append(f'<text x="{x + 10}" y="{yy}" font-size="12" fill="var(--bdr-ink-2)">{fits(t, 12, w - 20, where)}</text>')
        yy += 15
    if href:
        r.append("</a>")
    return "".join(r)




def fig_eff_roofline(d):
    ce = d["ceil"]
    W, H, ml, mr, mt, mb = 660, 360, 62, 150, 24, 50
    x_lo, x_hi, y_lo, y_hi = 10, 10000, 40, 3000
    X = lambda I: ml + (math.log10(I) - math.log10(x_lo)) / (math.log10(x_hi) - math.log10(x_lo)) * (W - ml - mr)
    Y = lambda p: mt + (1 - (math.log10(p) - math.log10(y_lo)) / (math.log10(y_hi) - math.log10(y_lo))) * (H - mt - mb)
    s = []
    for v in (10, 100, 1000, 10000):
        s.append(f'<line x1="{X(v)}" y1="{mt}" x2="{X(v)}" y2="{H - mb}" stroke="{RULE}"/><text x="{X(v)}" y="{H - mb + 18}" text-anchor="middle" font-size="12" fill="{MUT}">{v:,}</text>')
    for v in (50, 100, 200, 500, 1000, 2000):
        s.append(f'<line x1="{ml}" y1="{Y(v)}" x2="{W - mr}" y2="{Y(v)}" stroke="{RULE}"/><text x="{ml - 8}" y="{Y(v) + 4}" text-anchor="end" font-size="12" fill="{MUT}">{v:,}</text>')
    s.append(f'<text x="{(ml + W - mr) / 2}" y="{H - 10}" text-anchor="middle" font-size="12" fill="{MUT}">arithmetic intensity I (FLOP per byte of HBM traffic)</text>')
    s.append(f'<text x="{ml - 60}" y="{mt - 10}" font-size="12" fill="{MUT}">attainable TFLOP/s</text>')
    def roof(pi, beta, col, dash, lab, above):
        ridge = pi / beta
        pts = [(x_lo, x_lo * beta / 1e12), (ridge, pi / 1e12), (x_hi, pi / 1e12)]
        out = f'<polyline points="{" ".join(f"{X(a)},{Y(b)}" for a, b in pts)}" fill="none" stroke="{col}" stroke-width="2.2" stroke-dasharray="{dash}"/>'
        out += f'<circle cx="{X(ridge)}" cy="{Y(pi / 1e12)}" r="3.5" fill="{col}"/>'
        ty = Y(pi / 1e12) - 10 if above else Y(pi / 1e12) + 20
        out += f'<text x="{X(ridge) + 6}" y="{ty}" font-size="12" fill="{col}">ridge {ridge:.0f}</text>'
        out += f'<text x="{W - mr + 8}" y="{Y(pi / 1e12) + 4 - (6 if above else -6)}" font-size="12" fill="{col}">{lab}</text>'
        return out
    s.append(roof(1979e12, 4.8e12, MUT, "6 4", "datasheet FP8 1,979", True))
    s.append(roof(ce["pi_fp8"], ce["beta"], MEAS, "", f"empirical FP8 {ce['pi_fp8'] / 1e12:,.0f}", False))
    pa = ce["pi_attn"] / 1e12
    s.append(f'<line x1="{X(ce["pi_attn"] / ce["beta"])}" y1="{Y(pa)}" x2="{W - mr}" y2="{Y(pa)}" stroke="{MEAS}" stroke-width="2" stroke-dasharray="2 3"/>')
    s.append(f'<text x="{W - mr + 8}" y="{Y(pa) + 4}" font-size="12" fill="{MEAS}">attention {pa:,.0f}</text>')
    s.append(f'<text x="{X(11)}" y="{Y(1500)}" font-size="12" fill="{MUT}">slope: bandwidth, 4.80 TB/s</text>')
    s.append(f'<text x="{X(11)}" y="{Y(1500) + 16}" font-size="12" fill="{MUT}">datasheet, {ce["beta"] / 1e12:.2f} empirical</text>')
    return svg(W, H, "The empirical FP8 roofline lies below the datasheet one, more in compute than in bandwidth, so its ridge point moves left", "".join(s))


def fig_gemm_clock(d):
    """Figure 24: sustained GEMM rate against the SM clock held during the run, for the sweep shapes
    from 4096^3 up, against the datasheet rate scaled by the clock."""
    rows = [r for r in d["gemm_sweep"] if r["M"] * r["N"] * r["K"] >= 4096 ** 3]
    W, H, ml, mr, mt, mb = 660, 430, 62, 150, 84, 50
    x_lo, x_hi, y_lo, y_hi = 1200, 2000, 500, 2000
    X = lambda mhz: ml + (mhz - x_lo) / (x_hi - x_lo) * (W - ml - mr)
    Y = lambda t: mt + (1 - (t - y_lo) / (y_hi - y_lo)) * (H - mt - mb)
    s = []
    for v in range(1200, 2001, 200):
        s.append(f'<line x1="{X(v)}" y1="{mt}" x2="{X(v)}" y2="{H - mb}" stroke="{RULE}"/><text x="{X(v)}" y="{H - mb + 18}" text-anchor="middle" font-size="12" fill="{MUT}">{v:,}</text>')
    for v in range(500, 2001, 250):
        s.append(f'<line x1="{ml}" y1="{Y(v)}" x2="{W - mr}" y2="{Y(v)}" stroke="{RULE}"/><text x="{ml - 8}" y="{Y(v) + 4}" text-anchor="end" font-size="12" fill="{MUT}">{v:,}</text>')
    s.append(f'<text x="{(ml + W - mr) / 2}" y="{H - 10}" text-anchor="middle" font-size="12" fill="{MUT}">SM clock during the run (MHz)</text>')
    s.append(f'<text x="{ml - 56}" y="{mt - 14}" font-size="12" fill="{MUT}">sustained TFLOP/s</text>')
    F0 = 1830  # MHz: the clock at which the datasheet states its peak rates (132 SMs x 4,096 BF16 FLOP per cycle)
    s.append(f'<line x1="{X(F0)}" y1="{mt}" x2="{X(F0)}" y2="{H - mb}" stroke="{MUT}" stroke-width="1" stroke-dasharray="2 3"/>')
    s.append(f'<text x="{X(F0) - 6}" y="{H - mb - 8}" text-anchor="end" font-size="12" fill="{MUT}">datasheet clock</text>')
    for peak, lab in ((989.4, "BF16 datasheet"), (1978.9, "FP8 datasheet")):
        y1 = min(peak * x_hi / F0, y_hi)
        x1 = x_hi if y1 < y_hi else F0 * y_hi / peak
        s.append(f'<line x1="{X(x_lo)}" y1="{Y(peak * x_lo / F0)}" x2="{X(x1)}" y2="{Y(y1)}" stroke="{MUT}" stroke-width="1.6" stroke-dasharray="6 4"/>')
        s.append(f'<circle cx="{X(F0)}" cy="{Y(peak)}" r="3.5" fill="{MUT}"/>')
        s.append(f'<text x="{W - mr + 8}" y="{Y(min(peak * x_hi / F0, y_hi)) + 2}" font-size="12" fill="{MUT}">{lab}</text>')
        s.append(f'<text x="{W - mr + 8}" y="{Y(min(peak * x_hi / F0, y_hi)) + 17}" font-size="12" fill="{MUT}">× clock / 1,830</text>')

    def mark(kind, x, y, col, filled):
        fill = col if filled else BG
        if kind == "circle":
            return f'<circle cx="{x}" cy="{y}" r="4.2" fill="{fill}" stroke="{col}" stroke-width="1.6"/>'
        if kind == "square":
            return f'<rect x="{x - 3.8}" y="{y - 3.8}" width="7.6" height="7.6" fill="{fill}" stroke="{col}" stroke-width="1.6"/>'
        return f'<path d="M{x},{y - 5} L{x + 4.6},{y + 3.6} L{x - 4.6},{y + 3.6} Z" fill="{fill}" stroke="{col}" stroke-width="1.6"/>'
    series = (("bf16", False, "circle", "var(--bdr-gemm-bf16)", "BF16"), ("fp8", False, "square", "var(--bdr-gemm-fp8)", "FP8"),
              ("fp8", True, "triangle", "var(--bdr-gemm-fp8f)", "FP8, fast accumulation"))
    for dt, fast, kind, col, _ in series:
        for r in rows:
            if r["dtype"] == dt and bool(r.get("fast_accum")) == fast:
                s.append(mark(kind, X(r["sm_mhz"]), Y(r["TFLOPs"]), col, r["data"] == "normal"))
    x = ml
    for dt, fast, kind, col, lab in series:
        s.append(mark(kind, x + 5, 14, col, True) + f'<text x="{x + 14}" y="18" font-size="12" fill="{INK}">{lab}</text>')
        x += 40 + 7.5 * len(lab)
    s.append(mark("circle", ml + 5, 36, INK2, True) + f'<text x="{ml + 14}" y="40" font-size="12" fill="{MUT}">filled: random inputs</text>')
    s.append(mark("circle", ml + 215, 36, INK2, False) + f'<text x="{ml + 224}" y="40" font-size="12" fill="{MUT}">hollow: constant inputs</text>')
    return svg(W, H, "Sustained GEMM rate against SM clock: every run lies at 0.71 to 0.89 of the datasheet rate scaled by its clock", "".join(s))


def fig_power_clock(d):
    """Figure 21: SM clock against board power, as sampled during each sustained run of Part 5:
    GEMMs from 4096^3 up, attention, and the bandwidth runs."""
    gemm = [r for r in d["gemm_sweep"] if r["M"] * r["N"] * r["K"] >= 4096 ** 3]
    attn = [r for r in d["attn_sweep"] if r["power_w"] >= 200]  # three runs whose samples missed the run read ~125 W
    W, H, ml, mr, mt, mb = 660, 420, 62, 40, 84, 50
    x_lo, x_hi, y_lo, y_hi = POWER_AXES
    X = lambda w: ml + (w - x_lo) / (x_hi - x_lo) * (W - ml - mr)
    Y = lambda f: mt + (1 - (f - y_lo) / (y_hi - y_lo)) * (H - mt - mb)
    s = []
    s += power_axes(X, Y, W, H, ml, mr, mt, mb, "board power during the run (W)")

    def mark(kind, x, y, col, filled):
        fill = col if filled else BG
        if kind == "circle":
            return f'<circle cx="{x}" cy="{y}" r="4.2" fill="{fill}" stroke="{col}" stroke-width="1.6"/>'
        if kind == "square":
            return f'<rect x="{x - 3.8}" y="{y - 3.8}" width="7.6" height="7.6" fill="{fill}" stroke="{col}" stroke-width="1.6"/>'
        return f'<path d="M{x},{y - 5} L{x + 4.6},{y + 3.6} L{x - 4.6},{y + 3.6} Z" fill="{fill}" stroke="{col}" stroke-width="1.6"/>'
    for r in gemm:
        s.append(mark("circle", X(r["power_w"]), Y(r["sm_mhz"]), GEMM_C, r["data"] == "normal"))
    for r in attn:
        s.append(mark("triangle", X(r["power_w"]), Y(r["sm_mhz"]), AMBER, True))
    for r in d["bw_sweep"]:
        s.append(mark("square", X(r["power_w"]), Y(r["sm_mhz"]), GREEN, True))
    legend = (("circle", GEMM_C, True, "GEMM, random inputs"), ("circle", GEMM_C, False, "GEMM, constant inputs"),
              ("triangle", AMBER, True, "attention"), ("square", GREEN, True, "reads, copies, writes"))
    for i, (kind, col, filled, lab) in enumerate(legend):
        x, y = ml + (i % 2) * 230, 14 + (i // 2) * 22
        s.append(mark(kind, x + 5, y, col, filled) + f'<text x="{x + 14}" y="{y + 4}" font-size="12" fill="{INK}">{lab}</text>')
    return svg(W, H, "SM clock against board power: memory-bound runs keep the highest clock, and most GEMMs lose it, those on constant inputs far below the power cap", "".join(s))


POWER_AXES = (100, 800, 1200, 2050)  # W and MHz, shared by Figure 21 (microbenchmarks) and Figure 22 (engine)


def power_axes(X, Y, W, H, ml, mr, mt, mb, xtitle, clock_label=None):
    """Grid, axis titles, the 700 W power cap and the 1,980 MHz line of Figures 21 and 22."""
    s = []
    for v in range(100, 801, 100):
        s.append(f'<line x1="{X(v)}" y1="{mt}" x2="{X(v)}" y2="{H - mb}" stroke="{RULE}"/><text x="{X(v)}" y="{H - mb + 18}" text-anchor="middle" font-size="12" fill="{MUT}">{v}</text>')
    for v in range(1200, 2001, 200):
        s.append(f'<line x1="{ml}" y1="{Y(v)}" x2="{W - mr}" y2="{Y(v)}" stroke="{RULE}"/><text x="{ml - 8}" y="{Y(v) + 4}" text-anchor="end" font-size="12" fill="{MUT}">{v:,}</text>')
    s.append(f'<text x="{(ml + W - mr) / 2}" y="{H - 10}" text-anchor="middle" font-size="12" fill="{MUT}">{xtitle}</text>')
    s.append(f'<text x="{ml - 56}" y="{mt - 14}" font-size="12" fill="{MUT}">SM clock (MHz)</text>')
    s.append(f'<line x1="{X(700)}" y1="{mt}" x2="{X(700)}" y2="{H - mb}" stroke="{INK2}" stroke-width="1.6" stroke-dasharray="6 4"/>')
    s.append(f'<text x="{X(700) + 6}" y="{H - mb - 24}" font-size="12" fill="{MUT}">power cap</text><text x="{X(700) + 6}" y="{H - mb - 8}" font-size="12" fill="{MUT}">700 W</text>')
    s.append(f'<line x1="{ml}" y1="{Y(1980)}" x2="{W - mr}" y2="{Y(1980)}" stroke="{MUT}" stroke-width="1" stroke-dasharray="2 3"/>')
    if clock_label is None:  # below the line, at the left
        s.append(f'<text x="{X(105)}" y="{Y(1980) + 18}" font-size="12" fill="{MUT}">highest clock, 1,980 MHz</text>')
    else:  # above the line, ending at power clock_label (W)
        s.append(f'<text x="{X(clock_label)}" y="{Y(1980) - 7}" text-anchor="end" font-size="12" fill="{MUT}" stroke="{BG}" stroke-width="8" paint-order="stroke">highest clock, 1,980 MHz</text>')
    return s


def fig_engine_power(d, C=1024):
    """Figure 22: board power and SM clock of the engine at the end of each timed window, on the axes of
    Figure 21 (one point per repeat). The marker's size gives the
    batch: its radius grows with log2 of the batch, and a key at the top maps sizes to batches."""
    W, H, ml, mr, mt, mb = 672, 430, 62, 40, 94, 50
    x_lo, x_hi, y_lo, y_hi = POWER_AXES
    X = lambda w: ml + (w - x_lo) / (x_hi - x_lo) * (W - ml - mr)
    Y = lambda f: mt + (1 - (f - y_lo) / (y_hi - y_lo)) * (H - mt - mb)
    s = power_axes(X, Y, W, H, ml, mr, mt, mb, "board power at the end of the timed window (W)", clock_label=790)
    rows = [r for r in d["engine_clock"] if r["C"] == C]
    shape = {"ar": "circle", "td": "triangle"}
    size = lambda B: 3 + 1.15 * math.log2(B)  # circle radius; triangles get the same area
    def mark(kind, x, y, col, rad, tip, op=0.35):
        t = f"<title>{tip}</title>" if tip else ""
        st = f'fill="{col}" fill-opacity="{op}" stroke="{col}" stroke-width="1.2"'
        if kind == "circle":
            return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rad:.1f}" {st}>{t}</circle>'
        R = rad * 1.56  # equal area: (3 sqrt 3 / 4) R^2 = pi r^2
        return (f'<path d="M{x:.1f},{y - R:.1f} L{x + 0.866 * R:.1f},{y + R / 2:.1f} L{x - 0.866 * R:.1f},{y + R / 2:.1f} Z" '
                f'{st} stroke-linejoin="round">{t}</path>')
    for mode, col in (("ar", AR), ("td", TD)):
        Bs = sorted({r["B"] for r in rows if r["mode"] == mode})
        for B in reversed(Bs):  # large markers first, so that small ones stay on top
            for r in (r for r in rows if r["mode"] == mode and r["B"] == B):
                s.append(mark(shape[mode], X(r["power_w"]), Y(r["sm_mhz"]), col, size(B),
                              f"{mode.upper()}, batch {B}, repeat {r['r']}: {r['power_w']:.0f} W, {r['sm_mhz']:.0f} MHz"))
    legend = (("circle", AR, "AR, Gemma 4 26B-A4B"), ("triangle", TD, "TD, DiffusionGemma"))
    for i, (kind, col, lab) in enumerate(legend):
        x, y = ml + i * 230, 16
        s.append(mark(kind, x + 6, y, col, 5, lab, 0.6) + f'<text x="{x + 18}" y="{y + 4}" font-size="12" fill="{INK}">{lab}</text>')
    s.append(f'<text x="{W - 12}" y="20" text-anchor="end" font-size="12" fill="{MUT}">context {C:,} tokens</text>')
    lab = "marker size: batch"
    s.append(f'<text x="{ml}" y="58" font-size="12" fill="{MUT}">{lab}</text>')
    x = ml + tw(lab, 12) + 16
    for B in (1, 2, 4, 8, 16, 32, 64):
        r = size(B)
        s.append(mark("circle", x + r, 54, MUT, r, "", 0.25) + f'<text x="{x + 2 * r + 5:.1f}" y="58" font-size="12" fill="{MUT}">{B}</text>')
        x += 2 * r + 5 + tw(str(B), 12) + 14
    return svg(W, H, "Engine power and clock at the end of the timed window, context 1k, marker size by batch: AR stays below the power cap at every batch, TD reaches it from batch 8", "".join(s))


def fig_run_protocol():
    """Figure 23: schematic of the SM clock during one case of the burst/sustained sweep (not to scale): setup,
    a burst of five timed windows W1-W5 (each after an idle gap, with an untimed pre-roll if the pilot finds a
    clock ramp-up), the sustained run (lead-in, then S1-S5 inside the tail t_tail), and the release of the inputs."""
    W, H = 684, 280
    xl, xr, yb = 92, 674, 200
    yB, yS, yI = 66, 132, 184
    mix = lambda c, p: f"color-mix(in srgb, {c} {p}%, {BG})"
    s = []
    # phase headers
    for x0, x1, lab, col in ((xl, 162, "setup", MUT), (166, 406, "burst", GEMM_C),
                             (410, 602, "sustained", GREEN), (606, xr, "free", MUT)):
        s.append(f'<rect x="{x0}" y="6" width="{x1 - x0}" height="24" rx="4" style="fill:{mix(col, 14)}" stroke="{col}" stroke-opacity="0.5"/>'
                 f'<text x="{(x0 + x1) / 2}" y="22" text-anchor="middle" font-size="12" font-weight="600" fill="{INK}">{lab}</text>')
    for x in (164, 408, 604):
        s.append(f'<line x1="{x}" y1="34" x2="{x}" y2="{yb}" stroke="{RULE}" stroke-dasharray="3 3"/>')
    # levels and axes
    for y, a, b, note in ((yB, "f", "boost", "1,980 MHz"), (yS, "f", "sust", "700 W cap"), (yI, "f", "idle", "")):
        s.append(f'<line x1="{xl}" y1="{y}" x2="{xr}" y2="{y}" stroke="{RULE}" stroke-dasharray="3 4"/>'
                 f'<text x="{xl - 6}" y="{y + 3}" text-anchor="end" font-size="13" fill="{INK}">{sub(a, b)}</text>')
        if note:  # below the label and its subscript, clear of both
            s.append(f'<text x="{xl - 6}" y="{y + 25}" text-anchor="end" font-size="12" fill="{MUT}">{note}</text>')
    s.append(f'<line x1="{xl}" y1="{yb}" x2="{xr}" y2="{yb}" stroke="{MUT}"/><line x1="{xl}" y1="38" x2="{xl}" y2="{yb}" stroke="{MUT}"/>')
    # setup: warm-up calls, then the clock falls to idle during g_sustained
    s.append(f'<path d="M{xl},{yI} L100,{yI} L104,{yB + 18} L118,{yB + 18} L121,{yB + 48} L124,{yB} L138,{yB} L141,{yB + 40} '
             f'L144,{yB} L156,{yB} C166,{yB} 174,{yI} 186,{yI} L214,{yI}" fill="none" stroke="{MUT}" stroke-width="2.2" stroke-linejoin="round"/>')
    # burst: pre-roll (untimed), window at boost, then the idle governor (dashed) until the next pre-roll
    x, y_prev = 214, yI
    for k in range(5):
        s.append(f'<rect x="{x}" y="38" width="6" height="{yb - 38}" style="fill:{mix(AMBER, 40)}"/>'
                 f'<rect x="{x + 6}" y="38" width="14" height="{yb - 38}" style="fill:{mix(GEMM_C, 22)}"/>')
        s.append(f'<path d="M{x},{y_prev} L{x + 6},{yB}" fill="none" stroke="{AMBER}" stroke-width="2.2"/>'
                 f'<path d="M{x + 6},{yB} L{x + 20},{yB}" fill="none" stroke="{GEMM_C}" stroke-width="2.6"/>')
        s.append(f'<text x="{x + 13}" y="{yB - 8}" text-anchor="middle" font-size="12" fill="{INK}">{sub("W", k + 1)}</text>')
        if k < 4:
            y_prev = yS + 22
            s.append(f'<path d="M{x + 20},{yB} C{x + 30},{yB} {x + 34},{y_prev} {x + 44},{y_prev}" fill="none" stroke="{GEMM_C}" stroke-width="1.6" stroke-dasharray="3 3"/>')
        x += 44
    x_s = x - 24  # end of W5: the sustained run starts at once
    # sustained: lead-in at boost, throttling to the capped clock, S1-S5 inside the tail
    s.append(f'<rect x="534" y="38" width="70" height="{yb - 38}" style="fill:{mix(GREEN, 16)}"/>')
    s.append(f'<path d="M{x_s},{yB} L424,{yB} C454,{yB} 459,{yS} 489,{yS} L604,{yS}" fill="none" stroke="{GREEN}" stroke-width="2.4"/>')
    s.append(f'<text x="466" y="{yB + 22}" font-size="12" fill="{MUT}">throttling</text>')
    for k in range(5):
        s.append(f'<rect x="{579 + 5 * k}" y="{yS}" width="5" height="{yb - yS}" style="fill:{mix(GREEN, 55)}" stroke="{BG}" stroke-width="0.6"/>')
    s.append(f'<text x="568" y="{yS - 23}" text-anchor="middle" font-size="12" fill="{INK}">{sub("t", "tail")} = 200 ms</text>'
             f'<text x="591" y="{yS - 6}" text-anchor="middle" font-size="12" fill="{INK}">{sub("S", "1")}–{sub("S", "5")}</text>')
    s.append(f'<circle cx="604" cy="{yb}" r="3.5" fill="{GREEN}"/><text x="639" y="{yb + 16}" text-anchor="middle" font-size="12" fill="{GREEN}">end of run</text>')
    # free: the clock falls back to idle; the next case's setup starts at once
    s.append(f'<path d="M604,{yS} C619,{yS} 624,{yI} 639,{yI} L{xr},{yI}" fill="none" stroke="{MUT}" stroke-width="2.2"/>')
    # the quantities the text defines: t_sustained, t_burst, t_rep, t_lead (and t_tail, above)
    def span(x0, x1, y, col):
        s.append(f'<line x1="{x0 + 2}" y1="{y}" x2="{x1 - 2}" y2="{y}" stroke="{col}" stroke-width="1.4"/>'
                 f'<path d="M{x0},{y} l5,-3.5 v7 z M{x1},{y} l-5,-3.5 v7 z" fill="{col}"/>')
    y1, y2 = 218, 237
    span(164, 214, y1, GEMM_C)
    s.append(f'<text x="189" y="{y2}" text-anchor="middle" font-size="12" fill="{INK}">{sub("t", "sustained")}</text>')
    span(234, 258, y1, GEMM_C)
    s.append(f'<text x="246" y="{y2}" text-anchor="middle" font-size="12" fill="{INK}">{sub("t", "burst")}</text>')
    span(308, 322, y1, GEMM_C)
    s.append(f'<text x="315" y="{y2}" text-anchor="middle" font-size="12" fill="{INK}">{sub("t", "rep")}</text>')
    span(x_s, 579, y1, GREEN)
    s.append(f'<text x="{(x_s + 579) / 2}" y="{y2}" text-anchor="middle" font-size="12" fill="{INK}">lead-in ≥ {sub("t", "lead")}</text>')
    # key
    yk = 268
    s.append(f'<rect x="{xl}" y="{yk - 10}" width="10" height="12" style="fill:{mix(AMBER, 40)}"/>'
             f'<text x="{xl + 16}" y="{yk}" font-size="12" fill="{MUT}">untimed pre-roll, if needed</text>')
    xk = xl + 16 + tw("untimed pre-roll, if needed", 12) + 24
    s.append(f'<line x1="{xk}" y1="{yk - 4}" x2="{xk + 20}" y2="{yk - 4}" stroke="{GEMM_C}" stroke-width="1.6" stroke-dasharray="3 3"/>'
             f'<text x="{xk + 26}" y="{yk}" font-size="12" fill="{MUT}">idle: clock set</text>')
    return svg(W, H, "Schematic of the SM clock during one case: setup, a burst of five timed windows each after an idle gap, a sustained run of a lead-in then five windows inside the 200 ms tail, and the release of the inputs", "".join(s))


def fig_attn_rate(d):
    """Figure 25: burst and sustained rate of each attention run from the unified sweep, by kernel
    and head dimension, against the burst attention ceiling and sustained reference."""
    rows = d["attn_sweep"]
    groups = [
        (("FlashAttention 3,", "d = 128"), lambda r: r["kernel"] == "fa3" and r["d"] == 128),
        (("FlashAttention 4,", "d = 512 (B ≥ 8)"), lambda r: r["kernel"] == "fa4" and r["d"] == 512 and r["B"] >= 8),
        (("FlashAttention 4,", "d = 512 (B = 1)"), lambda r: r["kernel"] == "fa4" and r["d"] == 512 and r["B"] == 1),
    ]
    W, H, ml, mr, mt, mb = 660, 260, 170, 40, 44, 50
    x_lo, x_hi = 0, 820
    X = lambda t: ml + (t - x_lo) / (x_hi - x_lo) * (W - ml - mr)
    row_h = (H - mt - mb) / len(groups)
    s = []
    for v in range(0, 801, 200):
        s.append(f'<line x1="{X(v)}" y1="{mt}" x2="{X(v)}" y2="{H - mb}" stroke="{RULE}"/><text x="{X(v)}" y="{H - mb + 18}" text-anchor="middle" font-size="12" fill="{MUT}">{v:,}</text>')
    s.append(f'<text x="{(ml + W - mr) / 2}" y="{H - 10}" text-anchor="middle" font-size="12" fill="{MUT}">TFLOP/s</text>')
    pa = d["ceil"]["pi_attn"] / 1e12
    pa_s = (d.get("ceil_sust") or {}).get("pi_attn")
    if pa_s:
        pa_s /= 1e12
        s.append(f'<line x1="{X(pa_s)}" y1="{mt}" x2="{X(pa_s)}" y2="{H - mb}" stroke="{MUT}" stroke-width="1.4" stroke-dasharray="4 4"/>')
        s.append(f'<text x="{X(pa_s) - 6}" y="{H - mb - 8}" text-anchor="end" font-size="12" fill="{MUT}">sustained {pa_s:,.0f}</text>')
    for i, (lines, pred) in enumerate(groups):
        y = mt + (i + 0.5) * row_h
        s.append(f'<text x="{ml - 12}" y="{y - 2}" text-anchor="end" font-size="12" fill="{INK}">{lines[0]}</text>')
        s.append(f'<text x="{ml - 12}" y="{y + 13}" text-anchor="end" font-size="12" fill="{MUT}">{lines[1]}</text>')
        for r in rows:
            if pred(r):
                s.append(f'<circle cx="{X(r["TFLOPs"])}" cy="{y}" r="4.6" fill="{BG}" stroke="{AMBER}" stroke-width="1.8"/>')
                if r.get("burst_TFLOPs"):
                    s.append(f'<circle cx="{X(r["burst_TFLOPs"])}" cy="{y}" r="4.6" fill="{AMBER}" fill-opacity="0.88"/>')
    s.append(f'<line x1="{X(pa)}" y1="{mt - 4}" x2="{X(pa)}" y2="{H - mb}" stroke="{MEAS}" stroke-width="2" stroke-dasharray="2 3"/>')
    s.append(f'<text x="{X(pa) - 6}" y="{mt - 8}" text-anchor="end" font-size="12" fill="{MEAS}">burst ceiling {pa:,.0f}</text>')
    s.append(f'<circle cx="{ml + 5}" cy="16" r="4.5" fill="{AMBER}"/><text x="{ml + 15}" y="20" font-size="12" fill="{MUT}">filled: burst</text>')
    s.append(f'<circle cx="{ml + 145}" cy="16" r="4.5" fill="{BG}" stroke="{AMBER}" stroke-width="1.8"/><text x="{ml + 155}" y="20" font-size="12" fill="{MUT}">hollow: sustained</text>')
    return svg(W, H, "Burst and sustained attention rate by kernel and head dimension: below half the burst ceiling at head dimension 512", "".join(s))


def spread(ys, gap=15):
    """Push label positions apart so that consecutive labels are at least `gap` apart."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for a, b in zip(order, order[1:]):
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out


def fig_eff_routing(d, C=1024):
    R, Bs, G = d["routing"], d["Bs"], d["gains"]
    out = []
    for mode, col, name in (("td", TD, "TD: 256 positions per sequence"), ("ar", AR, "AR: one token per sequence")):
        W, H, ml, mr, mt, mb = 320, 300, 40, 84, 50, 44
        X = lambda i: ml + i / (len(Bs) - 1) * (W - ml - mr)
        Y = lambda u: mt + (1 - u / 140) * (H - mt - mb)
        s = [f'<text x="{ml - 40}" y="16" font-size="12.5" font-weight="600" fill="{col}">{fits(name, 12.5, W - 10, "routing")}</text>',
             f'<text x="{ml - 36}" y="34" font-size="12" fill="{MUT}">distinct experts per layer, pass: U</text>']
        for v in range(0, 141, 20):
            s.append(f'<line x1="{ml}" y1="{Y(v)}" x2="{W - mr}" y2="{Y(v)}" stroke="{RULE}"/><text x="{ml - 6}" y="{Y(v) + 4}" text-anchor="end" font-size="12" fill="{MUT}">{v}</text>')
        for i, B in enumerate(Bs):
            s.append(f'<text x="{X(i)}" y="{H - mb + 16}" text-anchor="middle" font-size="12" fill="{MUT}">{B}</text>')
        s.append(f'<text x="{(ml + W - mr) / 2}" y="{H - 8}" text-anchor="middle" font-size="12" fill="{MUT}">batch B</text>')
        pts = [(i, R[mode].get(f"{B},{C}")) for i, B in enumerate(Bs)]
        pts = [(i, dict(v, meas=G[f"{Bs[i]},{C}"]["U_td" if mode == "td" else "U_ar"])) for i, v in pts if v and f"{Bs[i]},{C}" in G]
        band = " ".join(f"{X(i)},{Y(v['meas_hi'])}" for i, v in pts) + " " + " ".join(f"{X(i)},{Y(v['meas_lo'])}" for i, v in reversed(pts))
        s.append(f'<polygon points="{band}" fill="{col}" fill-opacity="0.15"/>')
        keys = [("uni", "2 4", "uniform", 1.8), ("pop", "7 4", "popularity", 1.8), ("meas", "", "", 2.4)]
        i_, last = pts[-1]
        ly = spread([Y(last[k]) + 4 for k, *_ in keys], 15)
        for (key, dash, lab, w_), yl in zip(keys, ly):
            c = col if key == "meas" else MUT
            s.append(f'<polyline points="{" ".join(f"{X(i)},{Y(v[key])}" for i, v in pts)}" fill="none" stroke="{c}" stroke-width="{w_}" stroke-dasharray="{dash}"/>')
            if key == "meas":
                s += [f'<circle cx="{X(i)}" cy="{Y(v[key])}" r="3" fill="{c}"><title>B = {Bs[i]}: U = {v[key]:.1f} (repeats {v["meas_lo"]:.0f}–{v["meas_hi"]:.0f})</title></circle>' for i, v in pts]
            s.append(f'<text x="{X(i_) + 8}" y="{yl}" font-size="12" fill="{c}">{lab}</text>')
        out.append(svg(W, H, f"{name}: distinct experts per layer against batch, measured and predicted for independent tokens", "".join(s)))
    return '<div class="pfig-pair">' + "".join(f"<div>{o}</div>" for o in out) + "</div>"


def fig_lorenz(d, B=16, Cs=(1024, 4096, 16384, 65536)):
    """Concentration of routing: Φ(j), the share of a layer's selections taken by its j most selected experts
    (frequencies of Definition 5, per repeat), mean over the 30 MoE layers and the repeats, with a band of
    one standard deviation; AR and TD at batch B and each context (data: export.py, lorenz)."""
    E, k, R = 128, 8, 64  # x axis: the R most selected experts; beyond, every curve is within a few percent of 1
    L = d["lorenz"]
    W, H, ml, mr, mt, mb = 660, 440, 62, 24, 92, 52
    X = lambda r: ml + r / R * (W - ml - mr)
    Y = lambda v: mt + (1 - v) * (H - mt - mb)
    s = []
    for v in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
        s.append(f'<line x1="{ml}" y1="{Y(v):.1f}" x2="{W - mr}" y2="{Y(v):.1f}" stroke="{RULE}"/>'
                 f'<text x="{ml - 6}" y="{Y(v) + 4:.1f}" text-anchor="end" font-size="12" fill="{MUT}">{v:.1f}</text>')
    for r in range(0, R + 1, 8):
        s.append(f'<text x="{X(r):.1f}" y="{H - mb + 16}" text-anchor="middle" font-size="12" fill="{MUT}">{r}</text>')
    s.append(f'<text x="{(ml + W - mr) / 2}" y="{H - 10}" text-anchor="middle" font-size="12" fill="{MUT}">j, the number of most selected experts of a layer (of E = 128)</text>')
    s.append(f'<text transform="translate(16,{(mt + H - mb) / 2}) rotate(-90)" text-anchor="middle" font-size="12" fill="{MUT}">share of the layer\'s selections, Φ(j)</text>')
    # uniform routing, Φ(j) = j/E, and the guide at j = k
    s.append(f'<line x1="{X(0)}" y1="{Y(0)}" x2="{X(R)}" y2="{Y(R / E):.1f}" stroke="{MUT}" stroke-width="1.4" stroke-dasharray="6 4"/>')
    ang = -math.degrees(math.atan2(Y(0) - Y(R / E), X(R) - X(0)))
    s.append(f'<text transform="translate({X(48):.1f},{Y(48 / E) + 16:.1f}) rotate({ang:.1f})" text-anchor="middle" font-size="12" fill="{MUT}">uniform routing, Φ(j) = j/E</text>')
    s.append(f'<line x1="{X(k):.1f}" y1="{Y(0)}" x2="{X(k):.1f}" y2="{Y(1) - 4}" stroke="{MUT}" stroke-width="1" stroke-dasharray="2 3"/>'
             f'<text x="{X(k) + 4:.1f}" y="{Y(0) - 6:.1f}" font-size="12" fill="{MUT}">j = k = 8</text>')
    shade = lambda col, p: f"color-mix(in srgb, {col} {p}%, {BG})"
    series = [("ar", AR, C, 100, 1.6) for C in Cs] + [("td", TD, C, p, 2.2) for C, p in zip(Cs, (38, 60, 80, 100))]
    for mode, col, C, p, w_ in series:
        v = L[mode][f"{B},{C}"]
        m, sd = v["mean"], v["sd"]
        band = " ".join(f"{X(r):.1f},{Y(min(1, m[r] + sd[r])):.1f}" for r in range(R + 1)) + " " + \
               " ".join(f"{X(r):.1f},{Y(max(0, m[r] - sd[r])):.1f}" for r in range(R, -1, -1))
        s.append(f'<polygon points="{band}" style="fill:{shade(col, p)}" fill-opacity="0.10"/>')
    for mode, col, C, p, w_ in series:
        v = L[mode][f"{B},{C}"]
        m, sd = v["mean"], v["sd"]
        r50, r80 = (next(r for r, x in enumerate(m) if x >= q) for q in (0.5, 0.8))
        tip = (f"{mode.upper()}, batch {B}, context {C // 1024}k: the 8 most selected experts of a layer take {m[k]:.0%} of its selections "
               f"(standard deviation {sd[k]:.2f}); half of them go to {r50} experts, 80% to {r80}")
        s.append(f'<polyline points="{" ".join(f"{X(r):.1f},{Y(m[r]):.1f}" for r in range(R + 1))}" fill="none" '
                 f'style="stroke:{shade(col, p)}" stroke-width="{w_}" stroke-linejoin="round"><title>{tip}</title></polyline>'
                 f'<circle cx="{X(k):.1f}" cy="{Y(m[k]):.1f}" r="3.5" style="fill:{shade(col, p)}"><title>{tip}</title></circle>')
    # key: TD's shades by context, AR's four curves together
    head = f"TD, DiffusionGemma, batch {B}, context:"
    s.append(f'<text x="{ml}" y="18" font-size="12" fill="{INK}">{head}</text>')
    x0 = ml + tw(head, 12) + 14
    for i, (C, p) in enumerate(zip(Cs, (38, 60, 80, 100))):
        x = x0 + i * 74
        s.append(f'<line x1="{x}" y1="14" x2="{x + 24}" y2="14" style="stroke:{shade(TD, p)}" stroke-width="3"/>'
                 f'<text x="{x + 30}" y="18" font-size="12" fill="{INK}">{C // 1024}k</text>')
    s.append(f'<line x1="{ml}" y1="38" x2="{ml + 24}" y2="38" stroke="{AR}" stroke-width="2"/>'
             f'<text x="{ml + 30}" y="42" font-size="12" fill="{INK}">AR, Gemma 4 26B-A4B, batch {B}, contexts 1k–64k (the four curves coincide)</text>')
    s.append(f'<text x="{ml}" y="66" font-size="12" fill="{MUT}">band: ±1 standard deviation over layers and repeats; hover for values</text>')
    return svg(W, H, f"Share of a layer's expert selections taken by its most selected experts, batch {B}: AR's curve does not change with the context, TD's rises as the context grows", "".join(s))


def fig_td_steps(d):
    """Distinct experts U across the 15 passes of a TD canvas (14 denoising passes and the causal commit
    pass) at context 1k, for in-phase batches B = 1, 4, 8, 16 (data: export.py, td_passes)."""
    tp = d["td_passes"]
    W, H, ml, mr, mt, mb = 660, 336, 58, 144, 36, 52
    pw, ph = W - ml - mr, H - mt - mb
    X = lambda s: ml + (s if s < 14 else 14.6) / 14.6 * pw
    Y = lambda v: mt + (1 - v / 128) * ph
    x_sep = (X(13) + X(14)) / 2
    s = []
    # subtle tint behind the causal commit column
    s.append(f'<rect x="{x_sep:.1f}" y="{mt}" width="{W - mr - x_sep + 8:.1f}" height="{ph}" fill="{MUT}" fill-opacity="0.08"/>')
    for v in (0, 32, 64, 96, 128):
        dash = ' stroke-dasharray="5 4"' if v == 128 else ""
        s.append(f'<line x1="{ml}" y1="{Y(v):.1f}" x2="{W - mr + 8}" y2="{Y(v):.1f}" stroke="{MUT if v == 128 else RULE}"{dash}/>'
                 f'<text x="{ml - 8}" y="{Y(v) + 4:.1f}" text-anchor="end" font-size="12" fill="{MUT}">{v}</text>')
    s.append(f'<text x="{ml + 6}" y="{Y(128) + 15:.1f}" font-size="12" fill="{MUT}">all E = 128 experts, (A3)</text>')
    s.append(f'<line x1="{x_sep:.1f}" y1="{mt - 6}" x2="{x_sep:.1f}" y2="{H - mb}" stroke="{MUT}" stroke-dasharray="3 3"/>')
    s.append(f'<text x="{(X(0) + X(13)) / 2:.1f}" y="20" text-anchor="middle" font-size="12" fill="{MUT}">14 bidirectional denoising passes</text>')
    s.append(f'<text x="{X(14):.1f}" y="20" text-anchor="middle" font-size="12" font-weight="600" fill="{INK}">commit</text>')
    for i in range(14):
        s.append(f'<text x="{X(i):.1f}" y="{H - mb + 17}" text-anchor="middle" font-size="12" fill="{MUT}">{i + 1}</text>')
    s.append(f'<text x="{X(14):.1f}" y="{H - mb + 17}" text-anchor="middle" font-size="12" font-weight="600" fill="{INK}">cm</text>')
    s.append(f'<text x="{(ml + W - mr) / 2:.1f}" y="{H - 10}" text-anchor="middle" font-size="12" fill="{MUT}">pass within a canvas (denoising 1–14, then causal commit)</text>')
    s.append(f'<text transform="translate(16,{(mt + H - mb) / 2:.1f}) rotate(-90)" text-anchor="middle" font-size="12" fill="{MUT}">distinct experts per MoE layer, U (of 128)</text>')
    shade = lambda p: f"color-mix(in srgb, {TD} {p}%, {BG})"
    spec = [("16", 100, 2.7, "B = 16"), ("8", 84, 2.3, "B = 8"), ("4", 68, 2.1, "B = 4"), ("1", 54, 1.9, "B = 1 (text-like)")]
    ly = spread([Y(tp["U"][b][14]) + 4 for b, *_ in spec], 17)
    for (b, p, w_, lab), yl in zip(spec, ly):
        ys = tp["U"][b]
        col = shade(p)
        pts_d = " ".join(f"{X(i):.1f},{Y(ys[i]):.1f}" for i in range(14))
        s.append(f'<polyline points="{pts_d}" fill="none" style="stroke:{col}" stroke-width="{w_}" stroke-linejoin="round"/>')
        s.append(f'<line x1="{X(13):.1f}" y1="{Y(ys[13]):.1f}" x2="{X(14):.1f}" y2="{Y(ys[14]):.1f}" style="stroke:{col}" stroke-width="{w_}" stroke-dasharray="3 3"/>')
        for i, u in enumerate(ys):
            pn = f"denoising pass {i + 1}" if i < 14 else "causal commit pass"
            r = 4.0 if i in (0, 14) else 2.8
            s.append(f'<circle cx="{X(i):.1f}" cy="{Y(u):.1f}" r="{r}" style="fill:{col}"><title>B = {b}, {pn}: U = {u:.1f} experts per layer</title></circle>')
        y_end = Y(ys[14])
        if abs(yl - 4 - y_end) > 3:
            s.append(f'<line x1="{X(14) + 6:.1f}" y1="{y_end:.1f}" x2="{X(14) + 12:.1f}" y2="{yl - 4:.1f}" stroke="{RULE}"/>')
        s.append(f'<text x="{X(14) + 14:.1f}" y="{yl:.1f}" font-size="12" font-weight="{600 if b == "16" else 400}" style="fill:{col}">{fits(lab, 12, mr - 16, "td_steps")}</text>')
    return svg(W, H, "Distinct experts touched per MoE layer across the 15 passes of a TD canvas at context 1k: U rises over the first ten denoising passes as positions unmask and stays at its peak on the causal commit pass", "".join(s))


def fig_td_shift(d):
    """Expert concentration S(8), share of pass 1's top-8 experts, and total variation distance to AR
    across the 15 passes of an in-phase TD canvas at batch 16, context 1k (data: export.py, td_passes)."""
    sh = d["td_passes"]["shift16"]
    W, H, ml, mr, mt, mb = 660, 348, 58, 168, 36, 52
    pw, ph = W - ml - mr, H - mt - mb
    ymax = 0.70
    X = lambda s: ml + (s if s < 14 else 14.6) / 14.6 * pw
    Y = lambda v: mt + (1 - v / ymax) * ph
    x_sep = (X(13) + X(14)) / 2
    s = []
    s.append(f'<rect x="{x_sep:.1f}" y="{mt}" width="{W - mr - x_sep + 8:.1f}" height="{ph}" fill="{MUT}" fill-opacity="0.08"/>')
    for k in range(8):
        v = k * 0.1
        s.append(f'<line x1="{ml}" y1="{Y(v):.1f}" x2="{W - mr + 8}" y2="{Y(v):.1f}" stroke="{RULE}"/>'
                 f'<text x="{ml - 8}" y="{Y(v) + 4:.1f}" text-anchor="end" font-size="12" fill="{MUT}">{v:.1f}</text>')
    s.append(f'<line x1="{x_sep:.1f}" y1="{mt - 6}" x2="{x_sep:.1f}" y2="{H - mb}" stroke="{MUT}" stroke-dasharray="3 3"/>')
    s.append(f'<text x="{(X(0) + X(13)) / 2:.1f}" y="20" text-anchor="middle" font-size="12" fill="{MUT}">14 bidirectional denoising passes</text>')
    s.append(f'<text x="{X(14):.1f}" y="20" text-anchor="middle" font-size="12" font-weight="600" fill="{INK}">commit</text>')
    for i in range(14):
        s.append(f'<text x="{X(i):.1f}" y="{H - mb + 17}" text-anchor="middle" font-size="12" fill="{MUT}">{i + 1}</text>')
    s.append(f'<text x="{X(14):.1f}" y="{H - mb + 17}" text-anchor="middle" font-size="12" font-weight="600" fill="{INK}">cm</text>')
    s.append(f'<text x="{(ml + W - mr) / 2:.1f}" y="{H - 10}" text-anchor="middle" font-size="12" fill="{MUT}">pass within a canvas (denoising 1–14, then causal commit)</text>')
    s.append(f'<text transform="translate(16,{(mt + H - mb) / 2:.1f}) rotate(-90)" text-anchor="middle" font-size="12" fill="{MUT}">share of a layer\'s selections / TV distance</text>')
    # AR top-8 share horizontal reference line
    ar_s8 = sh["ar_s8"]
    s.append(f'<line x1="{ml}" y1="{Y(ar_s8):.1f}" x2="{W - mr + 8}" y2="{Y(ar_s8):.1f}" stroke="{AR}" stroke-width="1.6" stroke-dasharray="5 4"/>')
    curves = [
        ("ar_ref", None, AR, 1.6, "5 4", f"AR top-8 ({ar_s8:.2f})", ar_s8, False),
        ("s8", sh["s8"], TD, 2.6, "", "top-8 share, S(8)", sh["s8"][14], True),
        ("tv_ar", sh["tv_ar"], MEAS, 2.6, "", "TV distance to AR", sh["tv_ar"][14], True),
        ("d1_top8", sh["d1_top8"], TD, 2.0, "6 4", "pass 1 top-8 experts", sh["d1_top8"][14], False),
    ]
    ly = spread([Y(y_end) + 4 for *_, y_end, _ in curves], 18)
    # draw dashed d1_top8 before solid tv_ar so the magenta commit marker sits cleanly in front
    draw_order = [0, 3, 1, 2]
    for idx in draw_order:
        (key, ys, col, w_, dash, lab, y_val, bold), yl = curves[idx], ly[idx]
        if ys is not None:
            pts_d = " ".join(f"{X(i):.1f},{Y(ys[i]):.1f}" for i in range(14))
            d_attr = f' stroke-dasharray="{dash}"' if dash else ""
            s.append(f'<polyline points="{pts_d}" fill="none" stroke="{col}" stroke-width="{w_}"{d_attr} stroke-linejoin="round"/>')
            s.append(f'<line x1="{X(13):.1f}" y1="{Y(ys[13]):.1f}" x2="{X(14):.1f}" y2="{Y(ys[14]):.1f}" stroke="{col}" stroke-width="{w_}" stroke-dasharray="3 3"/>')
            for i, v in enumerate(ys):
                pn = f"denoising pass {i + 1}" if i < 14 else "causal commit pass"
                r = 4.0 if i in (0, 14) else 2.8
                fill = BG if dash else col
                extra_s = f' stroke="{col}" stroke-width="1.6"' if dash else ""
                s.append(f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="{r}" fill="{fill}"{extra_s}><title>{lab}, {pn}: {v:.3f}</title></circle>')
        y_end = Y(y_val)
        if abs(yl - 4 - y_end) > 3:
            s.append(f'<line x1="{X(14) + 6:.1f}" y1="{y_end:.1f}" x2="{X(14) + 12:.1f}" y2="{yl - 4:.1f}" stroke="{RULE}"/>')
        s.append(f'<text x="{X(14) + 14:.1f}" y="{yl:.1f}" font-size="12" font-weight="{600 if bold else 400}" fill="{col}">{fits(lab, 12, mr - 16, "td_shift")}</text>')
    return svg(W, H, "Concentration S(8), share of pass 1's top-8 experts, and total variation distance to AR across the 15 passes of a TD canvas at batch 16, context 1k", "".join(s))


def fig_eager():
    """Eager mode against CUDA-graph replay: CPU and GPU lanes, same structure for both. Narrow enough
    (300 px) to be drawn at full size on a phone; the notes sit under each pair of lanes."""
    W, H, x0, L, K = 300, 236, 46, 50, 30
    s = [arrow_defs(9)]
    def row(y0, title, launches, kernels, note):
        r = [f'<text x="6" y="{y0}" font-size="12" font-weight="600" fill="{INK}">{title}</text>',
             f'<text x="{x0 - 8}" y="{y0 + 23}" text-anchor="end" font-size="12" fill="{MUT}">CPU</text>',
             f'<text x="{x0 - 8}" y="{y0 + 51}" text-anchor="end" font-size="12" fill="{MUT}">GPU</text>']
        for x, t in launches:
            r.append(f'<rect x="{x}" y="{y0 + 9}" width="{L}" height="20" rx="3" fill="none" stroke="{MUT}"/>'
                     f'<text x="{x + L / 2}" y="{y0 + 23}" text-anchor="middle" font-size="12" fill="{INK}">{t}</text>')
        for x, t in kernels:
            r.append(f'<rect x="{x}" y="{y0 + 37}" width="{K}" height="20" rx="3" fill="{MUT}" fill-opacity="0.35"/>'
                     f'<text x="{x + K / 2}" y="{y0 + 51}" text-anchor="middle" font-size="12" fill="{INK}">{t}</text>')
        r.append(f'<text x="{x0}" y="{y0 + 74}" font-size="12" fill="var(--bdr-ink-2)">{fits(note, 12, W - x0 - 2, "eager")}</text>')
        return "".join(r)
    s.append(row(14, "eager mode", [(x0 + i * (L + 4), "launch") for i in range(4)],
                 [(x0 + L + i * (L + 4), f"k{i + 1}") for i in range(4)], "a launch per kernel; GPU waits"))
    s.append(row(110, "CUDA graph", [(x0, "replay")], [(x0 + L + i * (K + 2), f"k{i + 1}") for i in range(4)],
                 "one launch; kernels back to back"))
    s.append(f'<line x1="{x0}" y1="208" x2="{W - 8}" y2="208" stroke="currentColor" marker-end="url(#pa9)"/>')
    s.append(f'<text x="{(x0 + W - 8) / 2}" y="228" text-anchor="middle" font-size="12" fill="{MUT}">time</text>')
    return svg(W, H, "In eager mode the CPU launches each kernel separately and the GPU waits between short kernels; a CUDA graph is launched once and its kernels run back to back", "".join(s))

def fig_run():
    """One measured point for each decoder: the same four phases in time order, each box ending at the
    context the last request has reached; the boundary between the two windows is aligned at C + 1024."""
    W, H = 640, 382
    s = [arrow_defs(10)]
    def box(x, y, w, h, title, lines, col=MUT):
        r = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="var(--bdr-surface)" stroke="{col}"/>']
        yy = y + 16
        if title:
            r.append(f'<text x="{x + 8}" y="{yy}" font-size="12" font-weight="600" fill="{INK}">{fits(title, 12, w - 14, "run")}</text>')
            yy += 15
        for t in lines:
            r.append(f'<text x="{x + 8}" y="{yy}" font-size="12" fill="var(--bdr-ink-2)">{fits(t, 12, w - 14, "run")}</text>')
            yy += 14
        return "".join(r)
    cols = [(6, 104), (116, 106), (228, 200), (434, 200)]
    rows = [("TD", TD, 30, [("prefill", ["C tokens,", "canvas 1"]), ("warm-up", ["canvas 2,", "15 passes"]),
                            ("profiled window", ["canvases 3–4, 30 passes,", "profiler on: kernels"]),
                            ("timed window", ["canvases 5–6, 30 passes,", "profiler off: step time t"])],
             ["C + 256", "C + 512", "C + 1024", "C + 1536"]),
            ("AR", AR, 136, [("prefill", ["C tokens,", "token 1"]), ("warm-up", ["976 passes"]),
                             ("profiled window", ["48 passes,", "profiler on: kernels"]),
                             ("timed window", ["48 passes,", "profiler off: step time t"])],
             ["C + 1", "C + 977", "C + 1025", "C + 1073"])]
    xb = 431  # the boundary between the two windows
    s.append(f'<line x1="{xb}" y1="20" x2="{xb}" y2="240" stroke="{INK}" stroke-dasharray="4 3"/>')
    for name, col, y, segs, ctx in rows:
        s.append(f'<text x="6" y="{y - 6}" font-size="12" font-weight="600" fill="{col}">{name}, graph run</text>')
        for (x, w), (t, lines) in zip(cols, segs):
            s.append(box(x, y, w, 62, t, lines, col))
        for (x, w), c in zip(cols, ctx):
            bold = ' font-weight="600"' if x + w == 428 else ""
            s.append(f'<text x="{x + w - 2}" y="{y + 78}" text-anchor="end" font-size="12"{bold} fill="{INK if bold else MUT}">{c}</text>')
    s.append(box(228, 248, 406, 24, None, ["expert counter: tokens per expert, layer, pass"]))
    s.append(f'<line x1="6" y1="290" x2="{W - 6}" y2="290" stroke="currentColor" marker-end="url(#pa10)"/>')
    s.append(f'<text x="6" y="308" font-size="12" fill="{MUT}">passes in time order (not to scale)</text>')
    s.append(f'<text x="6" y="340" font-size="12" font-weight="600" fill="{INK}">eager run, once per decoder</text>')
    s.append(box(6, 350, 370, 24, None, ["same point; kernels launched from their modules"]))
    return svg(W, H, "One measured point for TD and for AR: prefill, warm-up, a profiled window that records every kernel and a timed window without the profiler that gives the step time; the boundary between the two windows lies at context C + 1024 for TD and C + 1025 for AR; an expert counter covers both windows; one eager run of the same point follows", "".join(s))



def fig_labels():
    """Labelling (Part 4): a graph-mode kernel takes the module of the eager kernel with the same key
    (name, grid g, block b, occurrence #); compiler-fused kernels have no eager kernel and go to the
    other kernels by name; the vocabulary head runs outside the graph and keeps its own range."""
    W, H = 688, 274
    s = [arrow_defs(12)]
    X0, CW, GAP = 66, 94, 7
    cx = [X0 + i * (CW + GAP) for i in range(5)]
    hx, hw = cx[4] + CW + 20, W - 6 - (cx[4] + CW + 20)
    def rect(x, y, w, h, dash=False, col=MUT):
        return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="var(--bdr-surface)" stroke="{col}"'
                + (' stroke-dasharray="4 3"' if dash else "") + "/>")
    def ctext(x, y, t, fs=12, col=INK, bold=False, w=CW):
        fits(t, fs, w - 8, "labels")
        return (f'<text x="{x}" y="{y}" text-anchor="middle" font-size="{fs}"'
                + (' font-weight="600"' if bold else "") + f' fill="{col}">{t}</text>')
    def key(g, b, n):
        return f"({sub('g', g)},{sub('b', b)}) #{n}"
    def ltext(y, t, col=INK, bold=False, fs=12):
        return f'<text x="6" y="{y}" font-size="{fs}"' + (' font-weight="600"' if bold else "") + f' fill="{col}">{t}</text>'
    # where the kernels run
    s.append(f'<text x="{X0}" y="15" font-size="12" fill="{MUT}">inside the CUDA graph</text>')
    s.append(f'<text x="{hx}" y="15" font-size="12" fill="{MUT}">outside it</text>')
    xd = (cx[4] + CW + hx) / 2
    s.append(f'<line x1="{xd}" y1="4" x2="{xd}" y2="{H - 4}" stroke="{MUT}" stroke-dasharray="3 3"/>')
    # eager run: module ranges, then kernels with their keys
    s.append(ltext(41, "ranges", MUT))
    s.append(rect(cx[0], 26, 2 * CW + GAP, 22) + ctext(cx[0] + CW + GAP / 2, 41, "qkv_proj", w=2 * CW))
    s.append(ctext(cx[2] + CW / 2, 41, "no module", 12, MUT))
    s.append(rect(cx[3], 26, 2 * CW + GAP, 22) + ctext(cx[3] + CW + GAP / 2, 41, "moe", w=2 * CW))
    s.append(ltext(69, "eager", bold=True) + ltext(84, "labels", MUT))
    eager = [(0, "fp8_quant", key("1", "1", 1)), (1, "gemm_fp8", key("2", "2", 1)),
             (3, "fp8_quant", key("1", "1", 2)), (4, "moe_gemm", key("3", "3", 1))]
    for i, name, k in eager:
        s.append(rect(cx[i], 54, CW, 42) + ctext(cx[i] + CW / 2, 70, name) + ctext(cx[i] + CW / 2, 87, k, 12, INK2))
    nw = (CW - 4) / 2
    for j, name in enumerate(("norm", "add")):
        x = cx[2] + j * (nw + 4)
        s.append(rect(x, 54, nw, 42) + ctext(x + nw / 2, 79, name, w=nw))
    # matches: same key in both runs
    for i, _, _ in eager:
        c = cx[i] + CW / 2
        s.append(f'<line x1="{c}" y1="97" x2="{c}" y2="140" stroke="{INK}" marker-end="url(#pa12)"/>')
    s.append(f'<text x="{cx[0] + CW / 2 + 6}" y="123" font-size="12" fill="{MUT}">same key</text>')
    # graph run: kernels with key and duration
    s.append(ltext(164, "graph", bold=True) + ltext(179, "timings", MUT))
    graph = [(0, "fp8_quant", key("1", "1", 1), sub("d", "1")), (1, "gemm_fp8", key("2", "2", 1), sub("d", "2")),
             (3, "fp8_quant", key("1", "1", 2), sub("d", "4")), (4, "moe_gemm", key("3", "3", 1), sub("d", "5"))]
    for i, name, k, d in graph:
        s.append(rect(cx[i], 142, CW, 58) + ctext(cx[i] + CW / 2, 159, name) + ctext(cx[i] + CW / 2, 175, k, 12, INK2)
                 + ctext(cx[i] + CW / 2, 192, d))
    s.append(rect(cx[2], 142, CW, 58, dash=True) + ctext(cx[2] + CW / 2, 159, "triton_*") + ctext(cx[2] + CW / 2, 175, "no eager", 12, MUT)
             + ctext(cx[2] + CW / 2, 192, sub("d", "3")))
    s.append(rect(hx, 142, hw, 58) + ctext(hx + hw / 2, 159, "gemm_vocab", w=hw) + ctext(hx + hw / 2, 192, sub("d", "6"), w=hw))
    # graph run: ranges
    s.append(ltext(221, "ranges", MUT))
    s.append(rect(cx[0], 207, 5 * CW + 4 * GAP, 22) + ctext(cx[0] + (5 * CW + 4 * GAP) / 2, 222, "rs:step: one range for the whole pass", 12, MUT, w=5 * CW))
    s.append(rect(hx, 207, hw, 22) + ctext(hx + hw / 2, 222, "lm_head", w=hw))
    # booked to
    s.append(ltext(262, "booked", MUT))
    def bracket(x1, x2, t, w=None):
        return (f'<path d="M{x1 + 2},236 V242 H{x2 - 2} V236" fill="none" stroke="{MUT}"/>'
                + ctext((x1 + x2) / 2, 262, t, 12, INK, w=w or x2 - x1 + 16))
    s.append(bracket(cx[0], cx[1] + CW, f"{sub('d', '1')} + {sub('d', '2')} → dense"))
    s.append(bracket(cx[2], cx[2] + CW, f"{sub('d', '3')} → other kernels", w=160))
    s.append(bracket(cx[3], cx[4] + CW, f"{sub('d', '4')} + {sub('d', '5')} → experts"))
    s.append(bracket(hx, hx + hw, f"{sub('d', '6')} → head"))
    return svg(W, H, "Labelling the kernels of a graph-mode step: each kernel takes the module of the eager kernel with the same name, grid, block and occurrence number; the second fp8_quant goes to the experts because it is the second occurrence of its key; a compiler-fused triton kernel has no eager kernel and goes to the other kernels; the vocabulary head runs outside the graph under its own range", "".join(s))


def fig_launch_floor():
    """Share of the timed step t taken by the launch floor at context 1k (H200, vLLM 0.28, FP8, CUDA-graph runs of
    the current campaign): t, the median over the repeats, for AR and for TD with vLLM's kernels (time2 of
    practice-data.json); floor = launches per step x 3 us, 840 (AR) and 828 + 62.5 B (TD)."""
    Bs, time2 = NUM.p["Bs"], NUM.p["time2"]
    t_ms = {dec.upper(): [round(1e3 * time2[dec][f"{B},1024"]["t"], 2) for B in Bs] for dec in ("ar", "td")}
    ar, (td0, td1), _ = roofline_numbers.launches(NUM)
    floor_ms = {"AR": lambda B: ar * 3e-3, "TD": lambda B: (td0 + td1 * B) * 3e-3}
    col = {"AR": AR, "TD": TD}
    W, H = 680, 332
    ml, mr, top, ph = 56, 12, 64, 200
    gw = (W - ml - mr) / len(Bs)
    bw, gap = 30, 7
    yb = top + ph
    Y = lambda v: yb - ph * v / 100.0
    s = []
    # legend
    s.append(f'<rect x="{ml}" y="14" width="14" height="12" fill="{INK2}"/>'
             f'<text x="{ml + 20}" y="24" font-size="12" fill="{INK}">launch floor: launches per step \u00d7 3 \u00b5s</text>')
    s.append(f'<rect x="{ml + 320}" y="14" width="14" height="12" fill="{INK2}" fill-opacity=".22" stroke="{INK2}" stroke-width=".8"/>'
             f'<text x="{ml + 340}" y="24" font-size="12" fill="{INK}">rest of the step</text>')
    s.append(f'<text x="{ml}" y="44" font-size="12" fill="{MUT}">above each bar: measured step time t (ms)</text>')
    # axis and grid
    for v in (0, 20, 40, 60, 80, 100):
        s.append(f'<line x1="{ml}" y1="{Y(v):.1f}" x2="{W - mr}" y2="{Y(v):.1f}" stroke="{RULE}" stroke-width="{1 if v == 0 else .6}"/>'
                 f'<text x="{ml - 6}" y="{Y(v) + 4:.1f}" text-anchor="end" font-size="12" fill="{MUT}">{v}%</text>')
    s.append(f'<text transform="translate(14 {top + ph / 2}) rotate(-90)" text-anchor="middle" font-size="12" fill="{INK2}">share of the step time t</text>')
    for i, B in enumerate(Bs):
        cx = ml + gw * (i + .5)
        for j, dec in enumerate(("AR", "TD")):
            x = cx - bw - gap / 2 + j * (bw + gap)
            t = t_ms[dec][i]
            f = 100 * floor_ms[dec](B) / t
            c = col[dec]
            s.append(f'<rect x="{x:.1f}" y="{Y(100):.1f}" width="{bw}" height="{ph:.1f}" fill="{c}" fill-opacity=".22" stroke="{c}" stroke-width=".8">'
                     f'<title>{dec}, batch {B}: step {t:.2f} ms, launch floor {floor_ms[dec](B):.2f} ms ({f:.0f}%)</title></rect>')
            s.append(f'<rect x="{x:.1f}" y="{Y(f):.1f}" width="{bw}" height="{Y(0) - Y(f):.1f}" fill="{c}"/>')
            lab = f"{f:.0f}%"
            if Y(0) - Y(f) >= 18:
                s.append(f'<text x="{x + bw / 2:.1f}" y="{Y(f) + 14:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="{BG}">{fits(lab, 12, bw, "launch floor")}</text>')
            else:
                s.append(f'<text x="{x + bw / 2:.1f}" y="{Y(f) - 4:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="{INK}">{lab}</text>')
            tl = f"{t:.1f}" if t < 100 else f"{t:.0f}"
            s.append(f'<text x="{x + bw / 2:.1f}" y="{Y(100) - 5:.1f}" text-anchor="middle" font-size="12" fill="{MUT}">{fits(tl, 12, bw + gap, "launch floor")}</text>')
            s.append(f'<text x="{x + bw / 2:.1f}" y="{yb + 15}" text-anchor="middle" font-size="12" font-weight="600" fill="{c}">{dec}</text>')
        s.append(f'<text x="{cx:.1f}" y="{yb + 32}" text-anchor="middle" font-size="12" fill="{INK}">{B}</text>')
    s.append(f'<text x="{ml + (W - ml - mr) / 2:.1f}" y="{yb + 54}" text-anchor="middle" font-size="12" fill="{INK2}">batch B (context 1k)</text>')
    return svg(W, H, "Share of the timed step taken by the launch floor, for AR and TD, at batch 1 to 64 and context 1k", "".join(s))


def fig_ulaw():
    """Expert counts of both decoders against the effective token count N_eff = B b^xi (H200, vLLM 0.28, FP8,
    CUDA-graph runs of the current campaign, _roofline/run-stats.json).
    AR: distinct experts per layer in the union of b consecutive decode steps (non-overlapping blocks of the
    96 recorded steps), averaged over layers, blocks, contexts 1k-64k and repeats. TD: distinct experts
    per layer and pass, averaged over the runs (vLLM's and the new kernels, contexts 1k-64k) whose canvases
    are at least 75% text-like in the timed window. The law is fitted by relative least squares on the 16 AR
    points with B <= 8 and b in {1, 4, 16, 64} (campaigns/book/run_stats.py of roofscope-lab)."""
    E_, K_, G_, X_ = 128, 8, NUM.gamma, NUM.xi
    bs = NUM.r["ar_union_blocks"]
    AR_U = {int(B): [round(u, 1) for u in row] for B, row in NUM.r["ar_union"].items()}
    TD_U = {B: round(u, 1) for B, u in NUM.td_u.items()}
    c0 = K_ * (1 - math.exp(-G_)) / (1 - math.exp(-G_ * E_))
    law = lambda N: sum(1 - (1 - c0 * math.exp(-G_ * j)) ** N for j in range(E_))
    uni = lambda N: E_ * (1 - (1 - K_ / E_) ** N)
    W, H = 640, 430
    ml, mr, top, ph = 58, 22, 78, 270
    pw, yb, xmax = W - ml - mr, top + ph, 13.0
    X = lambda N: ml + pw * math.log2(N) / xmax
    Y = lambda u: yb - ph * u / E_
    s = []
    # legend: two rows
    lx = [ml, ml + 300]
    s.append(f'<circle cx="{lx[0] + 6}" cy="18" r="4" fill="{AR}"/>'
             f'<text x="{lx[0] + 18}" y="22" font-size="12" fill="{INK}">AR, the 16 fitting points</text>')
    s.append(f'<circle cx="{lx[1] + 6}" cy="18" r="3.6" fill="{BG}" stroke="{AR}" stroke-width="1.5"/>'
             f'<text x="{lx[1] + 18}" y="22" font-size="12" fill="{INK}">AR, the [[m:ar_points_other]] other points</text>')
    s.append(f'<path d="M{lx[0] + 6},{38 - 5.5} L{lx[0] + 11.5},38 L{lx[0] + 6},{38 + 5.5} L{lx[0] + 0.5},38 Z" fill="{TD}"/>'
             f'<text x="{lx[0] + 18}" y="42" font-size="12" fill="{INK}">TD, canvases of b = 256</text>')
    s.append(f'<line x1="{lx[1]}" y1="38" x2="{lx[1] + 13}" y2="38" stroke="{INK}" stroke-width="2.2"/>'
             f'<text x="{lx[1] + 18}" y="42" font-size="12" fill="{INK}">law {sub("U", "exp")}, γ = [[m:law_gamma]], ξ = [[m:law_xi]]</text>')
    s.append(f'<line x1="{lx[0]}" y1="58" x2="{lx[0] + 13}" y2="58" stroke="{MUT}" stroke-width="1.6" stroke-dasharray="5 4"/>'
             f'<text x="{lx[0] + 18}" y="62" font-size="12" fill="{INK}">independent, uniform routing (A3)</text>')
    # grid and axes
    for u in (0, 32, 64, 96, 128):
        s.append(f'<line x1="{ml}" y1="{Y(u):.1f}" x2="{W - mr}" y2="{Y(u):.1f}" stroke="{RULE}" stroke-width="{1 if u == 0 else .6}"/>'
                 f'<text x="{ml - 7}" y="{Y(u) + 4:.1f}" text-anchor="end" font-size="12" fill="{MUT}">{u}</text>')
    for e in range(0, 14, 2):
        n = 2 ** e
        lab = f"{n // 1024}k" if n >= 1024 else str(n)
        s.append(f'<line x1="{X(n):.1f}" y1="{yb}" x2="{X(n):.1f}" y2="{yb + 4}" stroke="{MUT}"/>'
                 f'<text x="{X(n):.1f}" y="{yb + 17}" text-anchor="middle" font-size="12" fill="{MUT}">{lab}</text>')
    s.append(f'<text x="{ml + pw / 2:.1f}" y="{yb + 40}" text-anchor="middle" font-size="12" fill="{INK2}">'
             f'effective tokens per pass, {sub("N", "eff")} = B b<tspan baseline-shift="super" font-size="0.75em">ξ</tspan> (log scale)</text>')
    s.append(f'<text transform="translate(16 {top + ph / 2}) rotate(-90)" text-anchor="middle" font-size="12" fill="{INK2}">distinct experts per layer, U (of 128)</text>')
    # curves
    xs = [2 ** (xmax * i / 260) for i in range(261)]
    pts = lambda fn: " ".join(f"{X(n):.1f},{Y(fn(n)):.1f}" for n in xs)
    s.append(f'<polyline points="{pts(uni)}" fill="none" stroke="{MUT}" stroke-width="1.6" stroke-dasharray="5 4"/>')
    s.append(f'<polyline points="{pts(law)}" fill="none" stroke="{INK}" stroke-width="2.2"/>')
    # AR points: held-out first, fitting points on top
    for train in (False, True):
        for B, row in AR_U.items():
            for b, u in zip(bs, row):
                if (B <= 8 and b in (1, 4, 16, 64)) != train:
                    continue
                N = B * b ** X_
                p = law(N)
                tip = f"AR, B = {B}, b = {b}: measured {u:.1f}, law {p:.1f} ({100 * (p / u - 1):+.1f}%)"
                if train:
                    s.append(f'<circle cx="{X(N):.1f}" cy="{Y(u):.1f}" r="4" fill="{AR}"><title>{tip}, fitting point</title></circle>')
                else:
                    s.append(f'<circle cx="{X(N):.1f}" cy="{Y(u):.1f}" r="3.6" fill="{BG}" stroke="{AR}" stroke-width="1.5"><title>{tip}</title></circle>')
    # TD points with their batch
    for B, u in TD_U.items():
        N = B * 256 ** X_
        p = law(N)
        x, y = X(N), Y(u)
        s.append(f'<path d="M{x:.1f},{y - 6:.1f} L{x + 6:.1f},{y:.1f} L{x:.1f},{y + 6:.1f} L{x - 6:.1f},{y:.1f} Z" fill="{TD}" stroke="{BG}" stroke-width=".8">'
                 f'<title>TD, B = {B}, b = 256: measured {u:.1f}, law {p:.1f} ({100 * (p / u - 1):+.1f}%)</title></path>')
        lx, ly, anchor = (x + 9, y + 4, "start") if B == max(TD_U) else (x, y + 20, "middle")
        s.append(f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" font-size="12" font-weight="600" fill="{TD}">{"B = 1" if B == 1 else B}</text>')
    return svg(W, H, "Distinct experts per layer against the effective token count, for AR with b consecutive steps per sequence and TD canvases, with the fitted law and the uniform independent count", "".join(s))


def fig_sum_one():
    """Exercise 8, Question 2: T_sum / T_one against the batch for TD's linear layers of DiffusionGemma at a 1k
    context on an H200 in FP8 (datasheet 1,979 TFLOP/s and 4.8 TB/s), b = 256, W_ne = 1.7 B (all active),
    W_exp = 22.8 B read, L k W^e = 1.43 B active. T_sum sums the roofline time of each component; T_one takes
    one roofline over the summed FLOPs and bytes."""
    pi, beta, b = 1979e12, 4.8e12, 256
    nF, nQ = 2 * 1.7e9 * b / pi * 1e3, 1.7e9 / beta * 1e3
    eF, eQ = 2 * 1.43e9 * b / pi * 1e3, 22.8e9 / beta * 1e3
    T_sum = lambda B: max(nF * B, nQ) + max(eF * B, eQ)
    T_one = lambda B: max((nF + eF) * B, nQ + eQ)
    ratio = lambda B: T_sum(B) / T_one(B)
    B_ridge, B_exp = (nQ + eQ) / (nF + eF), eQ / eF
    assert abs(ratio(8) - 1.276) < 1e-3 and abs(B_ridge - 6.30) < 0.01
    Wd, H = 640, 340
    ml, mr, top, ph = 58, 24, 30, 236
    pw, yb, y0, y1, Bmax = Wd - ml - mr, top + ph, 0.9, 1.6, 16
    X = lambda B: ml + pw * B / Bmax
    Y = lambda r: yb - ph * (r - y0) / (y1 - y0)
    s = []
    for r in (0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6):
        s.append(f'<line x1="{ml}" y1="{Y(r):.1f}" x2="{ml + pw}" y2="{Y(r):.1f}" stroke="{RULE}" stroke-width="{1 if r == 1.0 else .6}"/>'
                 f'<text x="{ml - 7}" y="{Y(r) + 4:.1f}" text-anchor="end" font-size="12" fill="{MUT}">{r:.1f}</text>')
    for B in (0, 2, 4, 6, 8, 10, 12, 14, 16):
        s.append(f'<line x1="{X(B):.1f}" y1="{yb}" x2="{X(B):.1f}" y2="{yb + 4}" stroke="{MUT}"/>'
                 f'<text x="{X(B):.1f}" y="{yb + 17}" text-anchor="middle" font-size="12" fill="{MUT}">{B}</text>')
    s.append(f'<text x="{ml + pw / 2:.1f}" y="{yb + 38}" text-anchor="middle" font-size="12" fill="{INK2}">batch B (sequences)</text>')
    s.append(f'<text transform="translate(16 {top + ph / 2}) rotate(-90)" text-anchor="middle" font-size="12" fill="{INK2}">T<tspan baseline-shift="sub" font-size="10">sum</tspan> / T<tspan baseline-shift="sub" font-size="10">one</tspan></text>')
    # the two batches where a regime changes: the whole pass reaches the ridge, then the experts do
    for Bx in (B_ridge, B_exp):
        s.append(f'<line x1="{X(Bx):.1f}" y1="{top}" x2="{X(Bx):.1f}" y2="{yb}" stroke="{MUT}" stroke-width="1" stroke-dasharray="6 4"/>')
    s.append(f'<text x="{X(B_ridge) - 6:.1f}" y="{top + 12}" text-anchor="end" font-size="12" fill="{INK2}">B ≈ {B_ridge:.1f}: summed compute</text><text x="{X(B_ridge) - 6:.1f}" y="{top + 27}" text-anchor="end" font-size="12" fill="{INK2}">= summed memory</text>')
    s.append(f'<text x="{X(B_exp) + 6:.1f}" y="{Y(1.0) - 30:.1f}" font-size="12" fill="{INK2}">B ≈ {B_exp:.0f}: experts</text>'
             f'<text x="{X(B_exp) + 6:.1f}" y="{Y(1.0) - 15:.1f}" font-size="12" fill="{INK2}">compute-bound</text>')
    Bs = [1 + (Bmax - 1) * i / 300 for i in range(301)]
    pts = " ".join(f"{X(B):.1f},{Y(ratio(B)):.1f}" for B in Bs)
    s.append(f'<polyline points="{pts}" fill="none" stroke="{TD}" stroke-width="2.2"/>')
    for B, dx, dy, anchor in ((1, 8, 16, "start"), (B_ridge, 8, -4, "start"), (8, 8, -6, "start")):
        r = ratio(B)
        name = "peak" if B == B_ridge else f"B = {B:g}"
        s.append(f'<circle cx="{X(B):.1f}" cy="{Y(r):.1f}" r="3.5" fill="{TD}"><title>B = {B:.1f}: T_sum = {T_sum(B):.2f} ms, '
                 f'T_one = {T_one(B):.2f} ms, ratio {r:.2f}</title></circle>'
                 f'<text x="{X(B) + dx:.1f}" y="{Y(r) + dy:.1f}" text-anchor="{anchor}" font-size="12" font-weight="600" fill="{TD}">{name}: {r:.1f}</text>')
    return svg(Wd, H, "Ratio of the summed per-component roofline times to the single roofline time against the batch, for TD's linear layers", "".join(s))


def fig_hydragen():
    """Exercise 14, Question 2: parity batch B_x and HBM capacity B_max against shared prefix length C_sys
    (with C_priv = 4k) on DiffusionGemma, H200 BF16 (Table 3: 20 kB/tok global, 0.2 GB window, 77 GB cache)."""
    pi, beta = 989e12, 4.8e12
    Istar, om = pi / beta, 15.0
    Wne, We, L, E, k = 1.7e9, 6e6, 30, 128, 8
    Nact = Wne + L * k * We
    qG, qW, Cpriv, Mcache = 20e3, 0.2e9, 4000.0, 77e9
    aG, aW = 8 * qG, 2 * qW
    U = lambda N: E * (1 - (1 - k / E) ** N)
    W = lambda N: Wne + L * U(N) * We

    def Bx_of(Csys):
        C = Csys + Cpriv
        f = 2 * Nact + aG * C + aW
        I_ar = lambda B: f / (2 * W(B) / B + qG * (Cpriv + Csys / B) + qW)
        lo, hi = 1.0, 400.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if I_ar(mid) < Istar / om:
                lo = mid
            else:
                hi = mid
        return lo

    Bmax_sh = lambda Csys: (Mcache - qG * Csys) / (qW + qG * Cpriv)
    Bmax_unsh = lambda Csys: Mcache / (qW + qG * (Csys + Cpriv))
    assert 75 < Bx_of(32000) < 84 and 21 < Bx_of(128000) < 27 and 2 < Bx_of(1000000) < 4
    assert 268 < Bmax_sh(32000) < 276 and 80 < Bmax_unsh(32000) < 86

    Wd, H = 640, 336
    ml, mr, top, ph = 54, 24, 26, 250
    pw, yb, yMax = Wd - ml - mr, top + ph, 300.0
    c0, c1 = math.log10(8000.0), math.log10(1000000.0)
    X = lambda c: ml + pw * (math.log10(c) - c0) / (c1 - c0)
    Y = lambda b: yb - ph * b / yMax

    s = []
    for yv in (0, 50, 100, 150, 200, 250, 300):
        s.append(f'<line x1="{ml}" y1="{Y(yv):.1f}" x2="{ml + pw}" y2="{Y(yv):.1f}" stroke="{RULE}" stroke-width="{1 if yv == 0 else .6}"/>'
                 f'<text x="{ml - 7}" y="{Y(yv) + 4:.1f}" text-anchor="end" font-size="11" fill="{MUT}">{yv}</text>')
    for cv, lbl in ((8000, "8k"), (16000, "16k"), (32000, "32k"), (64000, "64k"), (128000, "128k"), (256000, "256k"), (512000, "512k"), (1000000, "1M")):
        s.append(f'<line x1="{X(cv):.1f}" y1="{yb}" x2="{X(cv):.1f}" y2="{yb + 4}" stroke="{MUT}"/>'
                 f'<text x="{X(cv):.1f}" y="{yb + 17}" text-anchor="middle" font-size="11" fill="{MUT}">{lbl}</text>')
    s.append(f'<text x="{ml + pw / 2:.1f}" y="{yb + 38}" text-anchor="middle" font-size="12" fill="{INK2}">shared prefix length {sub("C", "sys")} (tokens, log scale)</text>')
    s.append(f'<text transform="translate(15 {top + ph / 2}) rotate(-90)" text-anchor="middle" font-size="12" fill="{INK2}">batch size B (sequences)</text>')
    s.append(f'<rect x="{ml}" y="{top}" width="{pw}" height="{ph}" fill="none" stroke="{RULE}" stroke-width="1"/>')

    Cs = [8000.0 * (1000000.0 / 8000.0) ** (i / 180) for i in range(181)]
    # Shade region between Bx and Bmax_sh where AR wins with sharing
    poly_pts = " ".join(f"{X(c):.1f},{Y(Bmax_sh(c)):.1f}" for c in Cs) + " " + " ".join(f"{X(c):.1f},{Y(Bx_of(c)):.1f}" for c in reversed(Cs))
    s.append(f'<polygon points="{poly_pts}" fill="{AR}" fill-opacity="0.08"/>')
    s.append(f'<text x="{X(160000):.1f}" y="{Y(145):.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="{AR}">AR wins and fits (with sharing)</text>')

    # Unshared capacity (muted dashed)
    s.append(f'<polyline points="{" ".join(f"{X(c):.1f},{Y(Bmax_unsh(c)):.1f}" for c in Cs)}" fill="none" stroke="{MUT}" stroke-width="1.5" stroke-dasharray="4 3"/>')
    # Shared capacity (AR dashed)
    s.append(f'<polyline points="{" ".join(f"{X(c):.1f},{Y(Bmax_sh(c)):.1f}" for c in Cs)}" fill="none" stroke="{AR}" stroke-width="2" stroke-dasharray="6 4"/>')
    # Parity batch Bx (TD solid: below it TD wins)
    s.append(f'<polyline points="{" ".join(f"{X(c):.1f},{Y(Bx_of(c)):.1f}" for c in Cs)}" fill="none" stroke="{TD}" stroke-width="2.4"/>')

    for cv, lbl, dx, dy in ((32000, "80", 7, -6), (128000, "24", 7, -6), (1000000, "3", -8, -8)):
        bx = Bx_of(cv)
        anc = "end" if dx < 0 else "start"
        s.append(f'<circle cx="{X(cv):.1f}" cy="{Y(bx):.1f}" r="3.6" fill="{TD}"/>'
                 f'<text x="{X(cv) + dx:.1f}" y="{Y(bx) + dy:.1f}" text-anchor="{anc}" font-size="11" font-weight="600" fill="{TD}">{lbl}</text>')
    s.append(f'<circle cx="{X(32000):.1f}" cy="{Y(Bmax_sh(32000)):.1f}" r="3.6" fill="{AR}"/>'
             f'<text x="{X(32000) + 6:.1f}" y="{Y(Bmax_sh(32000)) - 7:.1f}" font-size="11" font-weight="600" fill="{AR}">{sub("B", "max")} = 272 (shared)</text>')
    s.append(f'<text x="{X(32000) + 6:.1f}" y="{Y(Bmax_unsh(32000)) - 22:.1f}" font-size="11" fill="{MUT}">unshared {sub("B", "max")}</text>')
    s.append(f'<text x="{X(16000):.1f}" y="{Y(46):.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="{TD}">TD wins</text>'
             f'<text x="{X(16000):.1f}" y="{Y(26):.1f}" text-anchor="middle" font-size="11" fill="{MUT}">(B &lt; {sub("B", "×")})</text>')
    return svg(Wd, H, "Parity batch B_x and HBM capacity B_max against shared prefix length C_sys for DiffusionGemma with 4k private suffixes", "".join(s))


def fig_parallelism():
    """Exercise 15: DP, TP and EP side by side on P GPUs, comparing weight sharding, batch/KV placement,
    and what crosses NVLink during a decode pass."""
    W, H = 668, 392
    xL, bw, bh = 14, 212, 76
    xR = W - 14 - bw  # 442
    xm = (xL + bw + xR) / 2  # 334
    s = [
        f'<defs>'
        f'<marker id="pa-tp" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        f'<path d="M0,1 L9,5 L0,9 z" fill="{TD}"/></marker>'
        f'<marker id="pa-ep" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        f'<path d="M0,1 L9,5 L0,9 z" fill="{AMBER}"/></marker>'
        f'</defs>',
        f'<text x="{xL + bw / 2:.1f}" y="15" text-anchor="middle" font-size="12" font-weight="600" fill="{MUT}">GPU 1</text>',
        f'<text x="{xm:.1f}" y="15" text-anchor="middle" font-size="12" font-weight="600" fill="{MUT}">NVLink (between GPUs)</text>',
        f'<text x="{xR + bw / 2:.1f}" y="15" text-anchor="middle" font-size="12" font-weight="600" fill="{MUT}">GPU P</text>',
        f'<line x1="{xL}" y1="23" x2="{W - 14}" y2="23" stroke="{RULE}" stroke-width="1"/>',
    ]
    rows = [
        (34, "Data parallelism (DP)", "each GPU is an independent replica", "dp",
         f"all weights ({sub('W', 'tot')})", f"batch {sub('B', 'tot')}/P · local KV", None, "no link traffic", ""),
        (152, "Tensor parallelism (TP)", "every layer sharded across P GPUs", "tp",
         "1/P of every layer", f"all {sub('B', 'tot')}; KV repl. (P &gt; {sub('n', 'kv')})",
         ("pa-tp", TD), "2 all-reduces / layer", f"hidden states ({sub('q', 'comm')} / tok)"),
        (270, "Expert parallelism (EP)", "attention local, experts sharded", "ep",
         f"{sub('W', 'ne')} + E/P experts", f"batch {sub('B', 'tot')}/P · local KV",
         ("pa-ep", AMBER), "all-to-all dispatch &amp; combine", f"routed tokens ({sub('q', 'EP')} / tok)"),
    ]
    for oy, title, note, kind, mid_txt, bot_txt, arr, top_m, bot_m in rows:
        s.append(f'<text x="{xL}" y="{oy + 13}" font-size="12.5" font-weight="600" fill="{INK}">{title}</text>')
        s.append(f'<text x="{W - 14}" y="{oy + 13}" text-anchor="end" font-size="12" fill="{MUT}">{note}</text>')
        by = oy + 25
        for idx, gx in enumerate((xL, xR)):
            s.append(f'<rect x="{gx}" y="{by}" width="{bw}" height="{bh}" rx="6" fill="var(--bdr-surface)" stroke="{RULE}" stroke-width="1.1"/>')
            # Slim schematic weight-shard strip (no text over bar edges)
            wx, wy, ww, wh = gx + 12, by + 11, bw - 24, 10
            if kind == "dp":
                s.append(f'<rect x="{wx}" y="{wy}" width="{ww}" height="{wh}" rx="3" fill="{AR}" fill-opacity="0.72"/>')
            elif kind == "tp":
                sw = ww / 4.0
                sx = wx if idx == 0 else wx + ww - sw
                s.append(f'<rect x="{wx}" y="{wy}" width="{ww}" height="{wh}" rx="3" fill="none" stroke="{RULE}" stroke-dasharray="3 2"/>'
                         f'<rect x="{sx:.1f}" y="{wy}" width="{sw:.1f}" height="{wh}" rx="3" fill="{TD}" fill-opacity="0.82"/>')
            else:
                ne_w = 26
                rem_x, rem_w = wx + ne_w + 3, ww - ne_w - 3
                ex_w = rem_w / 4.0
                ex_x = rem_x if idx == 0 else rem_x + rem_w - ex_w
                s.append(f'<rect x="{wx}" y="{wy}" width="{ne_w}" height="{wh}" rx="3" fill="{INK2}" fill-opacity="0.55"/>'
                         f'<rect x="{rem_x}" y="{wy}" width="{rem_w}" height="{wh}" rx="3" fill="none" stroke="{RULE}" stroke-dasharray="3 2"/>'
                         f'<rect x="{ex_x:.1f}" y="{wy}" width="{ex_w:.1f}" height="{wh}" rx="3" fill="{AMBER}" fill-opacity="0.85"/>')
            s.append(f'<text x="{gx + bw / 2:.1f}" y="{by + 41}" text-anchor="middle" font-size="12" font-weight="500" fill="{INK}">{mid_txt}</text>')
            s.append(f'<text x="{gx + bw / 2:.1f}" y="{by + 61}" text-anchor="middle" font-size="12" fill="{MUT}">{bot_txt}</text>')
        # Middle NVLink lane
        ay = by + bh / 2
        if arr is None:
            s.append(f'<text x="{xm:.1f}" y="{ay + 4:.1f}" text-anchor="middle" font-size="12" fill="{MUT}">{top_m}</text>')
        else:
            mid, col = arr
            tcol = AMBER_INK if col == AMBER else col
            s.append(f'<line x1="{xL + bw + 12}" y1="{ay:.1f}" x2="{xR - 12}" y2="{ay:.1f}" stroke="{col}" stroke-width="1.7" marker-start="url(#{mid})" marker-end="url(#{mid})"/>'
                     f'<text x="{xm:.1f}" y="{ay - 10:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="{tcol}">{top_m}</text>'
                     f'<text x="{xm:.1f}" y="{ay + 20:.1f}" text-anchor="middle" font-size="12" fill="{MUT}">{bot_m}</text>')
    return svg(W, H, "Comparison of data parallelism, tensor parallelism and expert parallelism across P GPUs", "".join(s))


def fig_allreduce():
    """Exercise 15, Question 3: TP ring all-reduce across 3 GPUs. Every GPU starts from the same token x_i,
    computes a column-sharded partial vector y_i^(p), and sums + broadcasts via reduce-scatter and all-gather."""
    W, H = 668, 260
    xs = (18, 238, 458)
    bw = 192
    it = lambda t: f'<tspan font-style="italic">{t}</tspan>'
    sb = lambda t: f'<tspan baseline-shift="sub" font-size="0.75em">{t}</tspan>'
    sp = lambda t: f'<tspan baseline-shift="super" font-size="0.75em">{t}</tspan>'
    s = [
        f'<defs>'
        f'<marker id="pa-ar-tp" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
        f'<path d="M0,1 L9,5 L0,9 z" fill="{TD}"/></marker>'
        f'<marker id="pa-ar-m" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto">'
        f'<path d="M0,1 L9,5 L0,9 z" fill="{MUT}"/></marker>'
        f'</defs>'
    ]
    for p, gx in enumerate(xs, 1):
        cx = gx + bw / 2
        s.append(f'<text x="{cx:.1f}" y="16" text-anchor="middle" font-size="12" font-weight="600" fill="{MUT}">GPU {p}</text>')
        s.append(f'<rect x="{gx}" y="24" width="{bw}" height="50" rx="6" fill="var(--bdr-surface)" stroke="{RULE}" stroke-width="1.1"/>'
                 f'<text x="{cx:.1f}" y="43" text-anchor="middle" font-size="12" fill="{MUT}">same {it("x")}{sb("i")} → shard {p}</text>'
                 f'<text x="{cx:.1f}" y="64" text-anchor="middle" font-size="12" font-weight="600" fill="{TD}">partial {it("y")}{sb("i")}{sp(f"({p})")}</text>')
        s.append(f'<line x1="{cx:.1f}" y1="74" x2="{cx:.1f}" y2="97" stroke="{TD}" stroke-width="1.6" marker-end="url(#pa-ar-tp)"/>')
        s.append(f'<line x1="{cx:.1f}" y1="190" x2="{cx:.1f}" y2="213" stroke="{TD}" stroke-width="1.6" marker-end="url(#pa-ar-tp)"/>')
        s.append(f'<rect x="{gx}" y="217" width="{bw}" height="34" rx="6" fill="var(--bdr-surface)" stroke="{TD}" stroke-width="1.2"/>'
                 f'<text x="{cx:.1f}" y="238" text-anchor="middle" font-size="12" font-weight="600" fill="{INK}">full {it("y")}{sb("i")} (identical)</text>')
    # All-reduce band with two roomy two-line phase pills
    s.append(f'<rect x="18" y="101" width="632" height="89" rx="8" fill="{TD}" fill-opacity="0.06" stroke="{TD}" stroke-width="1.3" stroke-dasharray="5 3"/>')
    sum_lbl = f'{it("y")}{sb("i")} = {it("y")}{sb("i")}{sp("(1)")} + {it("y")}{sb("i")}{sp("(2)")} + {it("y")}{sb("i")}{sp("(3)")}'
    s.append(f'<text x="334" y="122" text-anchor="middle" font-size="12.5" font-weight="600" fill="{INK}">All-reduce across NVLink: {sum_lbl}</text>')
    s.append(f'<rect x="34" y="135" width="278" height="44" rx="5" fill="var(--bdr-bg)" stroke="{RULE}" stroke-width="1"/>'
             f'<text x="173" y="152" text-anchor="middle" font-size="12" font-weight="600" fill="{INK}">1. reduce-scatter</text>'
             f'<text x="173" y="170" text-anchor="middle" font-size="12" fill="{MUT}">sum slices, send ({it("P")}−1)/{it("P")}</text>')
    s.append(f'<line x1="316" y1="157" x2="350" y2="157" stroke="{MUT}" stroke-width="1.4" marker-end="url(#pa-ar-m)"/>')
    s.append(f'<rect x="356" y="135" width="278" height="44" rx="5" fill="var(--bdr-bg)" stroke="{RULE}" stroke-width="1"/>'
             f'<text x="495" y="152" text-anchor="middle" font-size="12" font-weight="600" fill="{INK}">2. all-gather</text>'
             f'<text x="495" y="170" text-anchor="middle" font-size="12" fill="{MUT}">broadcast slices, ({it("P")}−1)/{it("P")}</text>')
    return svg(W, H, "Tensor-parallel ring all-reduce across three GPUs: each GPU computes a partial output y_i^(p) from the same token x_i, sums across GPUs via reduce-scatter and broadcasts via all-gather", "".join(s))


def fig_alltoall():
    """Exercise 15, Question 5: EP all-to-all dispatch and combine across 3 GPUs. Each GPU holds disjoint
    local tokens and disjoint experts, routing tokens to chosen experts and returning outputs to the home GPU."""
    W, H = 668, 298
    xs = (18, 238, 458)
    bw = 192
    it = lambda t: f'<tspan font-style="italic">{t}</tspan>'
    sb = lambda t: f'<tspan baseline-shift="sub" font-size="0.75em">{t}</tspan>'
    s = [
        f'<defs>'
        f'<marker id="pa-a2a-ep" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
        f'<path d="M0,1 L9,5 L0,9 z" fill="{AMBER}"/></marker>'
        f'<marker id="pa-a2a-m" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">'
        f'<path d="M0,1 L9,5 L0,9 z" fill="{MUT}"/></marker>'
        f'</defs>'
    ]
    for p, gx in enumerate(xs, 1):
        cx = gx + bw / 2
        s.append(f'<text x="{cx:.1f}" y="16" text-anchor="middle" font-size="12" font-weight="600" fill="{INK}">'
                 f'GPU {p} <tspan font-weight="400" fill="{MUT}">(experts ℰ{sb(str(p))})</tspan></text>')
    # Row 1: disjoint local tokens
    s.append(f'<rect x="{xs[0]}" y="24" width="{bw}" height="34" rx="6" fill="var(--bdr-surface)" stroke="{AMBER}" stroke-width="1.4"/>'
             f'<text x="{xs[0] + bw / 2:.1f}" y="45" text-anchor="middle" font-size="12" font-weight="600" fill="{AMBER_INK}">'
             f'token {it("x")}{sb("1")} (picks {it("e")}{sb("2")}, {it("e")}{sb("3")})</text>')
    for p, gx in ((2, xs[1]), (3, xs[2])):
        s.append(f'<rect x="{gx}" y="24" width="{bw}" height="34" rx="6" fill="var(--bdr-surface)" stroke="{RULE}" stroke-width="1.1"/>'
                 f'<text x="{gx + bw / 2:.1f}" y="45" text-anchor="middle" font-size="12" fill="{MUT}">local token {it("x")}{sb(str(p))}</text>')
    # Lane 1: dispatch (compact two-line label in clear top-right space)
    s.append(f'<rect x="14" y="64" width="640" height="68" rx="6" fill="{AMBER}" fill-opacity="0.05" stroke="{RULE}" stroke-dasharray="4 3"/>'
             f'<text x="644" y="83" text-anchor="end" font-size="12" font-weight="600" fill="{AMBER_INK}">1. all-to-all dispatch</text>'
             f'<text x="644" y="99" text-anchor="end" font-size="12" fill="{MUT}">send {it("x")}{sb("i")} to chosen experts</text>')
    s.append(f'<line x1="322" y1="58" x2="120" y2="134" stroke="{MUT}" stroke-width="1" stroke-dasharray="3 3" opacity="0.45" marker-end="url(#pa-a2a-m)"/>')
    s.append(f'<line x1="120" y1="58" x2="328" y2="134" stroke="{AMBER}" stroke-width="1.8" marker-end="url(#pa-a2a-ep)"/>'
             f'<line x1="136" y1="58" x2="544" y2="134" stroke="{AMBER}" stroke-width="1.8" marker-end="url(#pa-a2a-ep)"/>')
    # Row 2: local expert compute
    s.append(f'<rect x="{xs[0]}" y="138" width="{bw}" height="36" rx="6" fill="var(--bdr-surface)" stroke="{RULE}" stroke-width="1.1"/>'
             f'<text x="{xs[0] + bw / 2:.1f}" y="160" text-anchor="middle" font-size="12" fill="{MUT}">runs ℰ{sb("1")} on routed tokens</text>')
    for p, gx in ((2, xs[1]), (3, xs[2])):
        s.append(f'<rect x="{gx}" y="138" width="{bw}" height="36" rx="6" fill="var(--bdr-surface)" stroke="{AMBER}" stroke-width="1.3"/>'
                 f'<text x="{gx + bw / 2:.1f}" y="160" text-anchor="middle" font-size="12" font-weight="600" fill="{INK}">'
                 f'{it("e")}{sb(str(p))} ∈ ℰ{sb(str(p))}: {it("e")}{sb(str(p))}({it("x")}{sb("1")})</text>')
    # Lane 2: combine (compact two-line label in clear bottom-right space)
    s.append(f'<rect x="14" y="180" width="640" height="68" rx="6" fill="{AMBER}" fill-opacity="0.05" stroke="{RULE}" stroke-dasharray="4 3"/>'
             f'<text x="644" y="222" text-anchor="end" font-size="12" font-weight="600" fill="{AMBER_INK}">2. all-to-all combine</text>'
             f'<text x="644" y="238" text-anchor="end" font-size="12" fill="{MUT}">return outputs to home GPU</text>')
    s.append(f'<line x1="120" y1="174" x2="322" y2="250" stroke="{MUT}" stroke-width="1" stroke-dasharray="3 3" opacity="0.45" marker-end="url(#pa-a2a-m)"/>')
    s.append(f'<line x1="328" y1="174" x2="120" y2="250" stroke="{AMBER}" stroke-width="1.8" marker-end="url(#pa-a2a-ep)"/>'
             f'<line x1="544" y1="174" x2="136" y2="250" stroke="{AMBER}" stroke-width="1.8" marker-end="url(#pa-a2a-ep)"/>')
    # Row 3: local sum on home GPU
    s.append(f'<rect x="{xs[0]}" y="254" width="{bw}" height="36" rx="6" fill="var(--bdr-surface)" stroke="{AMBER}" stroke-width="1.4"/>'
             f'<text x="{xs[0] + bw / 2:.1f}" y="276" text-anchor="middle" font-size="12" font-weight="600" fill="{INK}">sum locally: {it("y")}{sb("1")}</text>')
    for p, gx in ((2, xs[1]), (3, xs[2])):
        s.append(f'<rect x="{gx}" y="254" width="{bw}" height="36" rx="6" fill="var(--bdr-surface)" stroke="{RULE}" stroke-width="1.1"/>'
                 f'<text x="{gx + bw / 2:.1f}" y="276" text-anchor="middle" font-size="12" fill="{MUT}">sum locally: {it("y")}{sb(str(p))}</text>')
    return svg(W, H, "Expert-parallel all-to-all dispatch and combine across three GPUs: token x_1 is routed to its chosen experts on GPUs 2 and 3, evaluated locally, and returned to GPU 1 to be summed", "".join(s))


def fig_tp_gain():
    """Exercise 15, Question 4: multiplier of TP = 8 NVLink transfer time (without overlap) on the TD/AR gain Gamma
    against total batch B_tot, for DiffusionGemma in BF16 at short context."""
    pi, beta = 989e12, 4.8e12
    Wne, We, L, d, E, k = 1.7e9, 6e6, 30, 2816, 128, 8
    Nact = Wne + L * k * We
    b, P, bNV = 256, 8, 450e9
    U = lambda N: E * (1 - (1 - k / E) ** N)
    W = lambda N: Wne + L * U(N) * We
    t_tok = 8 * L * d / bNV  # Question 4 rounds the ring factor 2(P - 1)/P up to 2

    def mult(B):
        tA0 = max(2 * B * Nact / (P * pi), 2 * W(B) / (P * beta))
        tT0 = max(2 * B * b * Nact / (P * pi), 2 * W(B * b) / (P * beta))
        return ((tA0 + B * t_tok) / tA0) / ((tT0 + B * b * t_tok) / tT0)

    assert 0.76 < mult(1) < 0.79 and 0.35 < mult(64) < 0.39 and all(mult(B) < 1 for B in (1, 4, 16, 64, 128))

    Wd, H = 660, 330
    ml, mr, top, ph = 68, 24, 26, 242
    pw, yb, yMax = Wd - ml - mr, top + ph, 1.0
    X = lambda B: ml + pw * math.log2(B) / 7.0  # B in [1, 128]
    Y = lambda r: yb - ph * r / yMax

    s = []
    s.append(f'<rect x="{ml}" y="{top}" width="{pw}" height="{ph}" fill="{AR}" fill-opacity="0.05"/>')
    for yv in (0.0, 0.25, 0.5, 0.75, 1.0):
        s.append(f'<line x1="{ml}" y1="{Y(yv):.1f}" x2="{ml + pw}" y2="{Y(yv):.1f}" stroke="{MUT if yv == 1.0 else RULE}" stroke-width="{1.2 if yv == 1.0 else .6}" {"stroke-dasharray=\"5 4\"" if yv == 1.0 else ""}/>'
                 f'<text x="{ml - 7}" y="{Y(yv) + 4:.1f}" text-anchor="end" font-size="12" fill="{MUT}">{yv:.2f}×</text>')
    for B in (1, 2, 4, 8, 16, 32, 64, 128):
        s.append(f'<line x1="{X(B):.1f}" y1="{yb}" x2="{X(B):.1f}" y2="{yb + 4}" stroke="{MUT}"/>'
                 f'<text x="{X(B):.1f}" y="{yb + 18}" text-anchor="middle" font-size="12" fill="{MUT}">{B}</text>')
    s.append(f'<text x="{ml + pw / 2:.1f}" y="{yb + 40}" text-anchor="middle" font-size="12" fill="{INK2}">total batch {sub("B", "tot")} (sequences, log scale)</text>')
    s.append(f'<text transform="translate(15 {top + ph / 2}) rotate(-90)" text-anchor="middle" font-size="12" fill="{INK2}">{sub("Γ", "comm")} / {sub("Γ", "ideal")}</text>')
    s.append(f'<rect x="{ml}" y="{top}" width="{pw}" height="{ph}" fill="none" stroke="{RULE}" stroke-width="1"/>')

    Bs = [2 ** (7.0 * i / 200) for i in range(201)]
    pts = " ".join(f"{X(B):.1f},{Y(mult(B)):.1f}" for B in Bs)
    s.append(f'<polyline points="{pts}" fill="none" stroke="{INK}" stroke-width="2.3"/>')

    s.append(f'<circle cx="{X(1):.1f}" cy="{Y(mult(1)):.1f}" r="4" fill="{AR}"/>'
             f'<text x="{X(1) + 12:.1f}" y="{Y(mult(1)) - 10:.1f}" font-size="12" font-weight="600" fill="{AR}">B = 1: {mult(1):.2f}× <tspan font-weight="400" font-size="12" fill="{INK2}">(TD sends 256 tokens per pass, AR 1)</tspan></text>')
    s.append(f'<circle cx="{X(64):.1f}" cy="{Y(mult(64)):.1f}" r="4" fill="{AR}"/>'
             f'<text x="{X(64):.1f}" y="{Y(mult(64)) - 14:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="{AR}">B = 64: {mult(64):.2f}×</text>'
             f'<text x="{ml + pw - 10:.1f}" y="{Y(mult(64)) + 26:.1f}" text-anchor="end" font-size="12" fill="{INK2}">per committed token, TD sends ω times as many bytes as AR over NVLink</text>')
    return svg(Wd, H, "Ratio Gamma_comm/Gamma_ideal: multiplier of TP=8 NVLink transfer time on the TD/AR gain against total batch B_tot: below 1 at every batch, 0.78x at B=1 and 0.37x at B=64", "".join(s))

SDTD = dict(E=128, k=8, Wne=1.7, LWe=0.18, Nact=3.1, Istar=989 / 4.8, r=0.3, Bmax=1000)  # fixed: model, chip, drafter cost
SDTD_P0 = dict(S=14, b=256, bsd=8, nsd=4.8)  # the sliders' defaults: DiffusionGemma and DFlash2
SDTD_B = [16, 32, 64, 128, 256, 512, 1024]  # the canvas sizes of the TD slider


def sdtd_model(p, m=SDTD):
    """Corollary 1's gains over AR at a 1k context on an H200 in BF16, weights only (the hint of Exercise 11, Question 2):
    TD has a canvas of p["b"] tokens and p["S"] denoising passes (omega = S + 1), SD a block of p["bsd"] tokens with
    acceptance length p["nsd"] (omega_SD = (1 + r) b_SD / n_SD). assets/roofline/sdtd.js draws the figure from the same
    model; fig_sd_td checks that the two agree."""
    W = lambda N: m["Wne"] + m["LWe"] * m["E"] * (1 - (1 - m["k"] / m["E"]) ** N)
    I_ar = lambda B: m["Nact"] * B / W(B)
    I_x = lambda B, b: b * m["Nact"] * B / W(b * B)
    gain = lambda B, b, om: min(I_x(B, b), m["Istar"]) / (om * min(I_ar(B), m["Istar"]))
    om_sd = (1 + m["r"]) * p["bsd"] / p["nsd"]
    td, sd = (lambda B: gain(B, p["b"], p["S"] + 1)), (lambda B: gain(B, p["bsd"], om_sd))
    Bmax = m["Bmax"]

    def root(fn, lo, hi):  # fn(lo) > 0 >= fn(hi)
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if fn(mid) > 0 else (lo, mid)
        return (lo + hi) / 2

    def ridge(b):  # the batch from which a pass over b tokens per sequence is compute-bound
        if I_x(1, b) >= m["Istar"]:
            return 1
        return root(lambda B: m["Istar"] - I_x(B, b), 1, Bmax) if I_x(Bmax, b) > m["Istar"] else None
    Bs = [1 + (Bmax - 1) * (i / 800) ** 2 for i in range(801)]
    r_td, r_sd = ridge(p["b"]), ridge(p["bsd"])
    # SD overtakes TD: the batches where TD - SD changes sign from + to -
    cross = []
    for B0, B1 in zip(Bs, Bs[1:]):
        if td(B0) - sd(B0) > 0 >= td(B1) - sd(B1):
            cross.append(root(lambda B: td(B) - sd(B), B0, B1))
    par = lambda fn, lo: root(lambda B: fn(B) - 1, lo, Bmax) if fn(lo) > 1 >= fn(Bmax) else None
    return dict(td=td, sd=sd, Bs=Bs, om=p["S"] + 1, om_sd=om_sd, r_td=r_td, r_sd=r_sd, cross=cross,
                par_td=par(td, r_td or 1), par_sd=par(sd, r_sd or 1))


def sdtd_draw(ps):
    """sdtd.js run under node on each slider setting of ps: the SVG body and numbers of fig_sd_td."""
    js = ROOT / "assets/roofline/sdtd.js"
    code = (f"const {{sdtdDraw}} = require({json.dumps(str(js))}); const m = {json.dumps(SDTD)};"
            f"process.stdout.write(JSON.stringify({json.dumps(ps)}.map((p) => sdtdDraw(p, m))));")
    return json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout)


def fig_sd_td():
    """Exercise 11, Question 2: the gains of TD and SD over AR against the batch at a 1k context, with sliders for TD's
    canvas size and denoising passes and SD's block size and acceptance length. sdtd.js draws it; sdtd_model checks
    its numbers on a grid of settings."""
    grid = [dict(S=S, b=b, bsd=bsd, nsd=nsd) for S in (1, 4, 14, 40, 64) for b in (16, 64, 256, 1024)
            for bsd, nsd in ((2, 1), (4, 2.5), (8, 4.8), (8, 8), (16, 6), (16, 16))]
    close = lambda a, b: (a is None and b is None) or (a is not None and b is not None and abs(a - b) < 1e-6 * max(1, abs(a)))
    for p, d in zip(grid, sdtd_draw(grid)):
        M, st = sdtd_model(p), d["stats"]
        assert close(M["td"](1), st["td1"]) and close(M["sd"](1), st["sd1"]), p
        for k, kj in (("r_td", "rTd"), ("r_sd", "rSd"), ("par_td", "parTd"), ("par_sd", "parSd")):
            assert close(M[k], st[kj]), (p, k, M[k], st[kj])
        assert len(M["cross"]) == len(st["cross"]) and all(close(a, b) for a, b in zip(M["cross"], st["cross"])), p
    p0 = SDTD_P0
    M = sdtd_model(p0)
    assert abs(M["td"](1) - 2.17) < 0.01 and abs(M["sd"](1) - 1.05) < 0.01
    assert len(M["cross"]) == 1 and 29 < M["cross"][0] < 31 and 6 < M["r_td"] < 7
    assert 105 < M["par_td"] < 115 and 740 < M["par_sd"] < 780 and 200 < M["r_sd"] < 210, M
    d = sdtd_draw([p0])[0]

    def rng(key, label, out, lo, hi, step, val, extra=""):
        return (f'<label><span>{label} <output data-sdtd="{key}-out">{out}</output></span>'
                f'<input type="range" min="{lo}" max="{hi}" step="{step}" value="{val}" data-sdtd="{key}"{extra}></label>')
    ctl = ('<div class="fig-controls" style="display:grid;grid-template-columns:1fr 1fr">'
           + rng("b", "TD canvas length <i>b</i>", p0["b"], 0, len(SDTD_B) - 1, 1, SDTD_B.index(p0["b"]),
                 f' data-values="{",".join(map(str, SDTD_B))}" aria-label="TD canvas length b" aria-valuetext="{p0["b"]} tokens"')
           + rng("S", "TD denoising passes <i>S</i>", p0["S"], 1, 64, 1, p0["S"], ' aria-label="TD denoising passes S"')
           + rng("bsd", "SD block size <i>b</i><sub>SD</sub>", p0["bsd"], 2, 16, 1, p0["bsd"], ' aria-label="SD block size"')
           + rng("nsd", "SD acceptance length <i>n</i><sub>SD</sub>", p0["nsd"], 1, p0["bsd"], 0.1, p0["nsd"], ' aria-label="SD acceptance length"')
           + '<div style="grid-column:1/-1"><button type="button" class="fig-btn" data-sdtd="reset">Reset to DiffusionGemma and DFlash2</button></div>'
           + '</div>')
    return (ctl + svg(d["width"], d["height"], "Throughput gains of TD and SD over AR against the batch at a 1k context", d["body"],
                      extra=f' data-sdtd="svg" data-model="{json.dumps(SDTD).replace(chr(34), "&quot;")}"'))



CANVAS_DELTA0 = 0.5  # the exponent the page opens with


def canvas_node(expr):
    """Evaluate a JS expression under node with the book's cost model (the BDModel part of note.js) and canvas.js
    loaded; `cv` is canvas.js, `g` the grid. Returns the parsed JSON."""
    note, cvjs = ROOT / "assets/roofline/note.js", ROOT / "assets/roofline/canvas.js"
    code = (f"const fs = require('fs'), vm = require('vm'); const src = fs.readFileSync({json.dumps(str(note))}, 'utf8');"
            "const end = \"})(typeof window !== 'undefined' ? window : globalThis);\";"
            "vm.runInThisContext(src.slice(0, src.indexOf(end) + end.length));"
            f"const cv = require({json.dumps(str(cvjs))}); const g = cv.canvasGrid(globalThis.BDModel);"
            f"process.stdout.write(JSON.stringify({expr}));")
    return json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout)


def canvas_data():
    """The grid of Exercise 12, both static drawings and the numbers the text quotes, checked."""
    d = canvas_node("{g, ridge: cv.canvasRidgeDraw(g), gain: cv.canvasGainDraw(g, %s), "
                    "pts: g.pts.map((p) => [p[0], p[1], p[2], cv.gainOf(p.slice(2), 0), cv.gainOf(p.slice(2), 0.5)]), "
                    "range: [0, 0.25, 0.5, 0.75].map((x) => cv.canvasGainDraw(g, x).stats)}" % CANVAS_DELTA0)
    pts = {(B, C): (b, g0, g5) for B, C, b, g0, g5 in d["pts"]}
    # the values Exercise 12 quotes (full model of Figure 38, H200, BF16)
    assert 1090 < pts[1, 1024][0] < 1150 and 75 < pts[16, 1024][0] < 80 and 22 < pts[64, 1024][0] < 24.5, pts
    assert 41 < pts[16, 131072][0] < 43 and 37 < pts[8, 524288][0] < 39 and 130 < pts[1, 524288][0] < 140, pts
    assert 4.7 < pts[64, 1024][2] < 4.9 and 1.4 < pts[64, 1024][1] < 1.5, pts
    fits = {(p[0], p[1]): p[6] for p in d["g"]["pts"]}
    assert fits[16, 131072] and fits[8, 524288], "the long-context dots must lie where TD fits in HBM"
    # Question 3: where TD fits, the smallest b° is about 31 at 128k and 39 at 1M; the limit I*/I_attn = 26 lies out of HBM
    cs = d["g"]["cells"]
    lo = lambda cmin: min(c[0] for j in range(44) for c in cs[j * 40:(j + 1) * 40] if c[4] and 2 ** (9 + 11 * (j + 0.5) / 44) >= cmin)
    assert 30 < lo(131072) < 35 and 36 < lo(786432) < 41, (lo(131072), lo(786432))
    assert d["range"][2]["lo"] > 1 and d["range"][1]["lo"] < 1, d["range"]
    return d


def fig_fork(threshold=False):
    """Exercise 14: the two agentic settings on one token axis of length C. Each batch has one shared trunk of
    C_sys tokens (cache read once per batch) and B = 4 private branches of C_priv tokens (read once per sequence);
    the fork sits at the shared fraction chi = C_sys/C, 15% for a shared system prompt, 85% for a fan-out.
    With threshold=True (Question 4), the dashed line marks chi = 1 - 1/Gamma_inf = 42% as C -> infinity."""
    W, H = 600, 392
    x0, x1 = 20, 580
    L = x1 - x0
    SH, PR = GREEN, AMBER
    sig_star = 1 - 1 / 1.72
    xs = x0 + sig_star * L
    rows = ((24, 0.15, "Shared system prompt: B independent trajectories",
             (f'{sub("C", "sys")} ≈ 15% of C', " &lt; 42%: TD wins at every batch as C → ∞"),
             f'{sub("C", "sys")}', f'{sub("C", "priv")} per sequence'),
            (174, 0.85, "Agent fan-out: B branches forked from one trajectory",
             (f'{sub("C", "sys")} ≈ 85% of C', " &gt; 42%: AR reaches parity at some batch"),
             f'{sub("C", "sys")}: system prompt and parent history', f'{sub("C", "priv")}'))
    s = []
    for oy, sg, title, verdict, lsys, lpriv in rows:
        xf = x0 + sg * L                       # the fork point, at chi C
        te, bs = xf - 10, xf + 10              # trunk end, branch start
        s.append(f'<text x="{x0}" y="{oy + 12}" font-size="13" font-weight="600" fill="{INK}">{title}</text>')
        s.append(f'<text x="{x0}" y="{oy + 30}" font-size="12" fill="{MUT}">'
                 f'{verdict[0]}{verdict[1] if threshold else ""}</text>')
        ct = oy + 74                           # centre line of the trunk
        s.append(f'<rect x="{x0}" y="{ct - 6}" width="{te - x0:.1f}" height="12" rx="3" fill="{SH}" fill-opacity="0.85"/>')
        for i in range(4):
            cb = oy + 44 + 20 * i
            s.append(f'<path d="M{te:.1f} {ct} L{bs:.1f} {cb}" fill="none" stroke="{MUT}" stroke-width="1"/>'
                     f'<rect x="{bs:.1f}" y="{cb - 6}" width="{x1 - bs:.1f}" height="12" rx="3" fill="{PR}" fill-opacity="0.85"/>')
        if threshold:
            s.append(f'<line x1="{xs:.1f}" y1="{oy + 38}" x2="{xs:.1f}" y2="{oy + 110}" stroke="{INK}" stroke-width="1.2" stroke-dasharray="4 3"/>')
        s.append(f'<text x="{(x0 + te) / 2:.1f}" y="{oy + 128}" text-anchor="middle" font-size="12" fill="{INK2}">{lsys}</text>'
                 f'<text x="{(bs + x1) / 2:.1f}" y="{oy + 128}" text-anchor="middle" font-size="12" fill="{INK2}">{lpriv}</text>')
    ya = 318
    s.append(f'<line x1="{x0}" y1="{ya}" x2="{x1}" y2="{ya}" stroke="{MUT}" stroke-width="1"/>')
    for x, lab in ((x0, "0"), (x1, "C")):
        s.append(f'<line x1="{x}" y1="{ya - 4}" x2="{x}" y2="{ya + 4}" stroke="{MUT}" stroke-width="1"/>'
                 f'<text x="{x}" y="{ya + 18}" text-anchor="middle" font-size="12" fill="{MUT}">{lab}</text>')
    s.append(f'<text x="440" y="{ya + 18}" text-anchor="middle" font-size="12" fill="{MUT}">token position</text>')
    if threshold:
        s.append(f'<line x1="{xs:.1f}" y1="{ya - 6}" x2="{xs:.1f}" y2="{ya + 4}" stroke="{INK}" stroke-width="1.2"/>'
                 f'<text x="{xs:.1f}" y="{ya + 18}" text-anchor="middle" font-size="12" fill="{INK}">'
                 f'1 − 1/{sub("Γ", "∞")} ≈ 42%</text>')
    yl = 352
    s.append(f'<rect x="{x0}" y="{yl}" width="24" height="12" rx="3" fill="{SH}" fill-opacity="0.85"/>'
             f'<text x="{x0 + 32}" y="{yl + 10}" font-size="12" fill="{INK2}">shared prefix: cache read once per batch</text>'
             f'<rect x="{x0}" y="{yl + 22}" width="24" height="12" rx="3" fill="{PR}" fill-opacity="0.85"/>'
             f'<text x="{x0 + 32}" y="{yl + 32}" font-size="12" fill="{INK2}">private suffix: cache read once per sequence</text>')
    lab = ("Shared system prompt and agent fan-out on one token axis" +
           (", with the shared-fraction threshold of 42%" if threshold else ""))
    return svg(W, H, lab, "".join(s))


def fig_mla():
    """Exercise 13: MLA at decoding time. A new token writes one cache row (c_j, k^R_j) of d_c + d_R values;
    all n_q query heads read the same rows (the up-projections are folded into the query and the output)."""
    W, H = 490, 298
    x0, wc, wr = 120, 200, 25          # cache columns: c (d_c = 512) and k^R (d_R = 64), drawn to scale
    xr = x0 + wc                        # left edge of the k^R column
    s = [arrow_defs(41)]
    # the new token's hidden state and the two projections that write its row
    s.append(f'<rect x="194" y="12" width="52" height="26" rx="4" fill="none" stroke="{INK}" stroke-width="1.2"/>'
             f'<text x="220" y="30" text-anchor="middle" font-size="13" fill="{INK}">{sub("x", "j")}</text>'
             f'<text x="256" y="30" font-size="12" fill="{MUT}">hidden state of the new token</text>')
    s.append(f'<line x1="210" y1="38" x2="210" y2="76" stroke="{INK}" stroke-width="1.2" marker-end="url(#pa41)"/>'
             f'<text x="203" y="63" text-anchor="end" font-size="12" fill="{INK}">{sup("W", "DKV")}</text>')
    s.append(f'<line x1="232" y1="38" x2="{xr + wr / 2}" y2="76" stroke="{INK}" stroke-width="1.2" marker-end="url(#pa41)"/>'
             f'<text x="{xr + wr / 2 + 8}" y="58" font-size="12" fill="{INK}">{sup("W", "KR")} and RoPE</text>')
    # the cache of one layer: the new row t, then older rows
    rows = ((80, 24, "j", 0.85), (110, 20, "j − 1", 0.28), (134, 20, "j − 2", 0.28), (172, 20, "1", 0.28))
    for y, h, lab, op in rows:
        s.append(f'<rect x="{x0}" y="{y}" width="{wc}" height="{h}" fill="{GEMM_C}" fill-opacity="{op}"/>'
                 f'<rect x="{xr}" y="{y}" width="{wr}" height="{h}" fill="{AMBER}" fill-opacity="{op}"/>'
                 f'<text x="{x0 - 8}" y="{y + h / 2 + 4}" text-anchor="end" font-size="12" fill="{INK if op > 0.5 else MUT}">{lab}</text>')
    s.append(f'<text x="{x0 + wc / 2}" y="97" text-anchor="middle" font-size="12.5" style="fill:var(--bdr-bg)">'
             f'{sub("c", "j")}, {sub("d", "c")} = 512 values</text>'
             f'<text x="{xr + wr / 2}" y="97" text-anchor="middle" font-size="12" style="fill:#232228">{sup("k", "R")}</text>')
    s.append(f'<text x="{x0 + (wc + wr) / 2}" y="164" text-anchor="middle" font-size="13" fill="{MUT}">⋮</text>')
    s.append(f'<text x="{xr + wr + 8}" y="97" font-size="12" fill="{INK}">{sub("d", "R")} = 64</text>')
    s.append(f'<rect x="{x0 - 3}" y="76" width="{wc + wr + 6}" height="120" rx="3" fill="none" stroke="{MUT}" stroke-dasharray="3 3"/>')
    for i, line in enumerate(("cache of one", "layer, one row", "per token")):
        s.append(f'<text x="{xr + wr + 8}" y="{132 + 15 * i}" font-size="12" fill="{MUT}">{line}</text>')
    # bracket spanning both columns (c_j and k^R_j) so every head reads the whole row
    bx0, bx1 = x0 - 3, xr + wr + 3
    s.append(f'<path d="M{bx0},201 V207 H{bx1} V201" fill="none" stroke="{INK}" stroke-width="1.2"/>'
             f'<text x="{(bx0 + bx1) / 2:.1f}" y="223" text-anchor="middle" font-size="12" fill="{MUT}">each head reads {sub("c", "j")} and {sup("k", "R")}{sub("", "j")} of every row</text>')
    # the n_q query heads, all pointing to the whole-row bracket
    heads = ((116, "head 1"), (194, "head 2"), (284, None))
    for x, lab in heads:
        s.append(f'<line x1="{x + 32}" y1="262" x2="{x + 32}" y2="230" stroke="{INK}" stroke-width="1.2" marker-end="url(#pa41)"/>'
                 f'<rect x="{x}" y="262" width="64" height="26" rx="4" fill="none" stroke="{INK}" stroke-width="1.2"/>'
                 f'<text x="{x + 32}" y="280" text-anchor="middle" font-size="12" fill="{INK}">{lab or "head " + sub("n", "q")}</text>')
    s.append(f'<text x="271" y="280" text-anchor="middle" font-size="13" fill="{MUT}">⋯</text>')
    s.append(f'<text x="362" y="252" font-size="12" fill="{MUT}">scores and</text>'
             f'<text x="362" y="267" font-size="12" fill="{MUT}">weighted sum</text>')
    return svg(W, H, "MLA at decoding time: every query head reads the same cached row (c_j and k^R_j) per token", "".join(s))


def fig_canvas_ridge(d):
    r = d["ridge"]
    return svg(r["width"], r["height"], "Heat map of the ridge canvas over batch and context", r["body"])


def fig_canvas_gain(d):
    """Exercise 12: Gamma* at the ridge canvas, with a slider for the exponent delta; canvas.js draws it
    from the grid embedded in data-grid (figures.js redraws it when the slider moves)."""
    r = d["gain"]
    v = CANVAS_DELTA0
    ctl = ('<div class="fig-controls">'
           f'<label><span>exponent <i>δ</i> of \\(\\omega(b) = 15\\,(b/256)^\\delta\\) <output data-cv="delta-out">{v:.2f}</output></span>'
           f'<input type="range" min="0" max="0.9" step="0.05" value="{v}" data-cv="delta" aria-label="exponent delta"></label>'
           '<button type="button" class="fig-btn" data-cv="reset">Reset to δ = 0.5</button></div>')
    grid = json.dumps(d["g"], separators=(",", ":")).replace(chr(34), "&quot;")
    return ctl + svg(r["width"], r["height"], "Heat map of the best gain over batch and context", r["body"],
                     extra=f' data-cv="svg" data-grid="{grid}"')

def fig_label_shares():
    """Share of kernel time by attribution path, averaged over all full-batch points of the current campaign
    (AR, and TD with the new kernels; H200, vLLM 0.28, FP8; _roofline/run-stats.json)."""
    paths = NUM.r["traces"]["paths"]
    cats = [(label, col, round(100 * paths["ar"][how], 3), round(100 * paths["td"][how], 3), prec) for label, col, how, prec in (
        ("Full four-part key (name, grid, block, occurrence)", AR, "key", 1),
        ("Own profiler range (lm_head, sampler)", GREEN, "own", 1),
        ("Compiler-fused kernels (triton_, other kernels)", AMBER, "fused", 1),
        ("Fallbacks (router, name, unique key)", GEMM_C, "fallback", 1),
        ("Ambiguous or unmatched kernels", CRIT, "unmatched", 2),
    )]
    W, H = 640, 282
    x0, bw, bh = 48, 574, 34
    s = []

    def draw_bar(y, name, col, idx):
        s.append(f'<text x="{x0 - 10}" y="{y + bh / 2 + 4}" text-anchor="end" font-size="12.5" font-weight="600" fill="{col}">{name}</text>')
        x = x0
        for label, c, ar_v, td_v, prec in cats:
            v = ar_v if idx == 0 else td_v
            w = bw * v / 100.0
            rw = max(w, 1.5) if v > 0 else 0.0
            if rw > 0:
                rx = min(x, x0 + bw - rw)
                s.append(f'<rect x="{rx:.2f}" y="{y}" width="{rw:.2f}" height="{bh}" fill="{c}">'
                         f'<title>{name} · {label}: {v:.2f}%</title></rect>')
            if w >= 38:
                txt = f"{v:.1f}%"
                s.append(f'<text x="{x + w / 2:.2f}" y="{y + bh / 2 + 4}" text-anchor="middle" font-size="12" font-weight="600" style="fill:{"#232228" if c == AMBER else BG}">{txt}</text>')
            x += w
        s.append(f'<rect x="{x0}" y="{y}" width="{bw}" height="{bh}" fill="none" stroke="{RULE}" stroke-width="1"/>')

    draw_bar(16, "AR", INK, 0)
    draw_bar(62, "TD", INK, 1)

    # Shared linear x-axis (0% to 100%)
    ay = 108
    s.append(f'<line x1="{x0}" y1="{ay}" x2="{x0 + bw}" y2="{ay}" stroke="{RULE}" stroke-width="1"/>')
    for pct in (0, 20, 40, 60, 80, 100):
        tx = x0 + bw * pct / 100.0
        s.append(f'<line x1="{tx:.2f}" y1="{ay}" x2="{tx:.2f}" y2="{ay + 4}" stroke="{MUT}" stroke-width="1"/>')
        s.append(f'<text x="{tx:.2f}" y="{ay + 18}" text-anchor="middle" font-size="12" fill="{MUT}">{pct}%</text>')
    s.append(f'<text x="{x0 + bw / 2:.2f}" y="{ay + 35}" text-anchor="middle" font-size="12" fill="{INK2}">share of kernel time (%)</text>')

    # Aligned legend and mean percentages below the axis
    ly = 166
    s.append(f'<text x="{x0}" y="{ly}" font-size="12" font-weight="600" fill="{MUT}">Attribution path</text>')
    s.append(f'<text x="524" y="{ly}" text-anchor="end" font-size="12" font-weight="600" fill="{INK}">AR mean</text>')
    s.append(f'<text x="{x0 + bw}" y="{ly}" text-anchor="end" font-size="12" font-weight="600" fill="{INK}">TD mean</text>')
    s.append(f'<line x1="{x0}" y1="{ly + 6}" x2="{x0 + bw}" y2="{ly + 6}" stroke="{RULE}" stroke-width="1"/>')
    for i, (label, c, ar_v, td_v, prec) in enumerate(cats):
        ry = ly + 24 + i * 20
        s.append(f'<rect x="{x0}" y="{ry - 10}" width="11" height="11" rx="2" fill="{c}"/>')
        s.append(f'<text x="{x0 + 18}" y="{ry}" font-size="12" fill="{INK}">{label}</text>')
        s.append(f'<text x="524" y="{ry}" text-anchor="end" font-size="12" fill="{INK}">{ar_v:.{prec}f}%</text>')
        s.append(f'<text x="{x0 + bw}" y="{ry}" text-anchor="end" font-size="12" fill="{INK}">{td_v:.{prec}f}%</text>')

    return svg(W, H, "Share of GPU kernel time by attribution path averaged across all full-batch AR ([[m:points_ar]] points) and TD ([[m:points]] points, new kernels) runs: "
               + "; ".join(f"{what} {cat[2]:.{cat[4]}f}% {ar}and {cat[3]:.{cat[4]}f}%{td}" for cat, (what, ar, td) in zip(cats, (
                   ("full four-part key accounts for", "in AR ", " in TD"), ("own profiler ranges account for", "in AR ", " in TD"),
                   ("compiler-fused triton kernels", "", ""), ("fallbacks and memcpy", "", ""), ("ambiguous or unmatched", "", "")))), "".join(s))


def fig_decoders():
    W, H, x0, sw, gap = 600, 236, 46, 26, 3
    n = 15
    s = [arrow_defs(0)]
    s.append(f'<text x="{x0}" y="18" font-size="12" fill="{MUT}">forward passes in time order; each reads the weights once</text>')
    for row, (name, col, y) in enumerate((("AR", AR, 32), ("TD", TD, 116))):
        s.append(f'<text x="{x0 - 10}" y="{y + 21}" text-anchor="end" font-size="12" font-weight="600" fill="{col}">{name}</text>')
        for i in range(n):
            x = x0 + i * (sw + gap)
            solid = row == 0 or i == n - 1  # a denoising pass is outlined: it commits nothing
            s.append(f'<rect x="{x + 0.6}" y="{y + 0.6}" width="{sw - 1.2}" height="30.8" rx="3" fill="{col}" fill-opacity="{1 if solid else 0.16}"'
                     f'{"" if solid else f" stroke=\"{col}\" stroke-width=\"1.2\""}/>')
            if row == 0:
                s.append(f'<text x="{x + sw / 2}" y="{y + 20}" text-anchor="middle" font-size="12" style="fill:var(--bdr-bg)">1</text>')
        xr = x0 + n * (sw + gap) + 6
        s.append(f'<text x="{xr}" y="{y + 14}" font-size="12" fill="{INK}">{"15 tokens" if row == 0 else "256 tokens"}</text>')
        s.append(f'<text x="{xr}" y="{y + 29}" font-size="12" fill="{MUT}">{"one per pass" if row == 0 else "one canvas"}</text>')
    s.append(f'<text x="{x0}" y="84" font-size="12" fill="{MUT}">each pass commits one token per sequence</text>')
    s.append(f'<path d="M{x0},154 v6 h{14 * (sw + gap) - gap} v-6" fill="none" stroke="{TD}" stroke-width="1.2"/>')
    s.append(f'<text x="{x0 + 7 * (sw + gap)}" y="176" text-anchor="middle" font-size="12" fill="{INK}">S = 14 denoising passes over the 256 positions</text>')
    xc = x0 + 14 * (sw + gap) + sw / 2
    s.append(f'<line x1="{xc}" y1="200" x2="{xc}" y2="152" stroke="{TD}" marker-end="url(#pa0)"/>')
    s.append(f'<text x="{xc}" y="216" text-anchor="middle" font-size="12" fill="{INK}">commit pass</text>')
    wide = svg(W, H, "In the same 15 passes AR commits 15 tokens and TD commits a canvas of 256", "".join(s))
    return f'<div class="v-wide">{wide}</div><div class="v-narrow">{fig_decoders_narrow()}</div>'


def sup(a, b):
    return f'{a}<tspan baseline-shift="super" font-size="0.75em">{b}</tspan>'


def mask(x, y, cell, causal):
    """Attention mask of a pass over a canvas: rows are the canvas positions (queries), columns the
    keys, cache first then canvas. A filled cell is a pair that attends."""
    n, m = 5, 5
    r = []
    for i in range(n):
        for j in range(m + n):
            cx, cy = x + j * cell + (6 if j >= m else 0), y + i * cell
            on = j < m or not causal or (j - m) <= i
            fill, op = (MUT, 0.45) if j < m else (TD, 0.85)
            r.append(f'<rect x="{cx + 0.5}" y="{cy + 0.5}" width="{cell - 1}" height="{cell - 1}" rx="1.5" '
                     + (f'fill="{fill}" fill-opacity="{op}"/>' if on else f'fill="none" stroke="{RULE}" stroke-width="1"/>'))
    xc, xv = x + m * cell / 2, x + m * cell + 6 + n * cell / 2
    r.append(f'<text x="{xc}" y="{y + n * cell + 15}" text-anchor="middle" font-size="12" fill="{MUT}">cache</text>')
    r.append(f'<text x="{xv}" y="{y + n * cell + 15}" text-anchor="middle" font-size="12" fill="{MUT}">canvas</text>')
    return "".join(r)


def fig_encdec():
    """DiffusionGemma's two modes of the same weights (technical report, Section 3): the causal encoder
    writes the KV cache, the bidirectional decoder refines the canvas against it and writes nothing."""
    W, H, cell = 650, 348, 12
    s = [arrow_defs(40), arrow_defs(41, TD)]
    ex, dx, bw, by, bh = 8, 408, 176, 92, 160
    # the two passes: same weights, two masks
    for x, name, mode, causal, note in ((ex, "Encoder", "causal mask", True, "writes keys, values"),
                                        (dx, "Decoder", "bidirectional mask", False, "writes nothing")):
        s.append(f'<rect x="{x}" y="{by}" width="{bw}" height="{bh}" rx="8" fill="var(--bdr-surface)" stroke="{INK}" stroke-width="1.3"/>')
        s.append(f'<text x="{x + 12}" y="{by + 22}" font-size="13" font-weight="600" fill="{INK}">{name}</text>')
        s.append(f'<text x="{x + 12}" y="{by + 38}" font-size="12" fill="{MUT}">{mode}</text>')
        s.append(mask(x + (bw - 10 * cell - 6) / 2, by + 50, cell, causal))
        s.append(f'<text x="{x + bw / 2}" y="{by + bh - 14}" text-anchor="middle" font-size="12" fill="{INK2}">{note}</text>')
    # the KV cache between them
    kx, ky, kw = 236, 150, 120
    s.append(f'<text x="{kx + kw / 2}" y="{ky - 12}" text-anchor="middle" font-size="13" font-weight="600" fill="{INK}">KV cache</text>')
    for i in range(8):
        appended = i >= 6
        s.append(f'<rect x="{kx + 1 + i * 15}" y="{ky}" width="12" height="22" rx="2" fill="{TD if appended else MUT}" fill-opacity="{0.85 if appended else 0.45}"/>')
    s.append(f'<text x="{kx + kw / 2}" y="{ky + 40}" text-anchor="middle" font-size="12" fill="{MUT}">prompt and</text>')
    s.append(f'<text x="{kx + kw / 2}" y="{ky + 55}" text-anchor="middle" font-size="12" fill="{MUT}">committed canvases</text>')
    s.append(f'<line x1="{ex + bw}" y1="{ky + 11}" x2="{kx - 4}" y2="{ky + 11}" stroke="{INK}" stroke-width="1.3" marker-end="url(#pa40)"/>')
    s.append(f'<text x="{(ex + bw + kx) / 2}" y="{ky + 3}" text-anchor="middle" font-size="12" fill="{INK}">writes</text>')
    s.append(f'<line x1="{kx + kw + 2}" y1="{ky + 11}" x2="{dx - 4}" y2="{ky + 11}" stroke="{INK}" stroke-width="1.3" marker-end="url(#pa40)"/>')
    s.append(f'<text x="{(kx + kw + dx) / 2}" y="{ky + 3}" text-anchor="middle" font-size="12" fill="{INK}">reads</text>')
    # decoder input: the noisy canvas and the self-conditioning signal
    cy, cx0 = 294, dx + 14
    for i in range(8):
        s.append(f'<rect x="{cx0 + i * 17}" y="{cy}" width="14" height="20" rx="2" fill="{TD}" fill-opacity="0.16" stroke="{TD}" stroke-width="1.1"/>')
    s.append(f'<rect x="{cx0 + 146}" y="{cy}" width="32" height="20" rx="3" fill="none" stroke="{INK2}" stroke-width="1.1" stroke-dasharray="3 2"/>')
    s.append(f'<text x="{cx0 + 162}" y="{cy + 14.5}" text-anchor="middle" font-size="12" fill="{INK2}">{sub("s", "t")}</text>')
    # the decoder's input, both parts in one frame: the loop below feeds the frame, so both x and s
    fx0, fx1 = cx0 - 5, cx0 + 183
    s.append(f'<rect x="{fx0}" y="{cy - 5}" width="{fx1 - fx0}" height="30" rx="5" fill="none" stroke="{TD}" stroke-width="1.1"/>')
    s.append(f'<text x="{cx0}" y="{cy + 38}" font-size="12" fill="{INK}">noisy canvas {sub("x", "t")}, b positions</text>')
    s.append(f'<line x1="{dx + bw / 2}" y1="{cy - 6}" x2="{dx + bw / 2}" y2="{by + bh + 4}" stroke="{TD}" stroke-width="1.3" marker-end="url(#pa41)"/>')
    # decoder output and the loop of S denoising passes
    oy = 64
    s.append(f'<line x1="{dx + bw / 2}" y1="{by - 2}" x2="{dx + bw / 2}" y2="{oy + 8}" stroke="{TD}" stroke-width="1.3" marker-end="url(#pa41)"/>')
    s.append(f'<text x="{dx + bw / 2}" y="{oy}" text-anchor="middle" font-size="12" fill="{INK}">next canvas {sub("x", "t−Δt")}, {sub("s", "t−Δt")}</text>')
    lx = 626
    s.append(f'<path d="M{dx + bw / 2 + 88},{oy - 4} H{lx} V{cy + 10} H{fx1 + 1}" fill="none" stroke="{TD}" stroke-width="1.3" marker-end="url(#pa41)"/>')
    s.append(f'<text x="{lx + 8}" y="{(oy + cy) / 2}" font-size="12" fill="{TD}" transform="rotate(90 {lx + 8} {(oy + cy) / 2})" text-anchor="middle">S denoising passes</text>')
    # the commit pass: the finished canvas goes back through the encoder
    ty, cs = 30, dx + bw / 2 - 88
    s.append(f'<path d="M{cs},{oy - 4} V{ty} H{ex + bw / 2} V{by - 4}" fill="none" stroke="{TD}" stroke-width="1.3" marker-end="url(#pa41)"/>')
    s.append(f'<text x="{(ex + bw / 2 + cs) / 2}" y="{ty - 8}" text-anchor="middle" font-size="12" fill="{INK}">after the last pass, the clean canvas {sub("x", "0")}: one commit pass</text>')
    # encoder input: the prompt, once
    py = 294
    for i in range(6):
        s.append(f'<rect x="{ex + 40 + i * 17}" y="{py}" width="14" height="20" rx="2" fill="{MUT}" fill-opacity="0.45"/>')
    s.append(f'<text x="{ex + 40}" y="{py + 38}" font-size="12" fill="{INK}">prompt, once (prefill)</text>')
    s.append(f'<line x1="{ex + bw / 2}" y1="{py - 2}" x2="{ex + bw / 2}" y2="{by + bh + 4}" stroke="{INK}" stroke-width="1.3" marker-end="url(#pa40)"/>')
    return svg(W, H, "DiffusionGemma runs the same weights as a causal encoder, which writes the KV cache, and as a bidirectional decoder, which refines the canvas and only reads the cache", "".join(s))


def fig_decoders_narrow():
    """Figure 1 for a phone: the same two rows of 15 passes, with the counts under each row."""
    W, H, x0, sw, gap, n = 360, 214, 30, 18, 3, 15
    s = [arrow_defs(30)]
    s.append(f'<text x="{x0}" y="13" font-size="12" fill="{MUT}">passes in time order; each reads the weights</text>')
    for row, (name, col, y) in enumerate((("AR", AR, 22), ("TD", TD, 92))):
        s.append(f'<text x="{x0 - 6}" y="{y + 17}" text-anchor="end" font-size="12" font-weight="600" fill="{col}">{name}</text>')
        for i in range(n):
            x = x0 + i * (sw + gap)
            solid = row == 0 or i == n - 1
            s.append(f'<rect x="{x + 0.6}" y="{y + 0.6}" width="{sw - 1.2}" height="24.8" rx="3" fill="{col}" fill-opacity="{0.85 if solid else 0.16}"'
                     f'{"" if solid else f" stroke=\"{col}\" stroke-width=\"1.2\""}/>')
    s.append(f'<text x="{x0}" y="66" font-size="12" fill="{INK}">15 tokens, one per pass</text>')
    s.append(f'<path d="M{x0},124 v5 h{14 * (sw + gap) - gap} v-5" fill="none" stroke="{TD}" stroke-width="1.2"/>')
    s.append(f'<text x="{x0}" y="145" font-size="12" fill="{INK}">S = 14 denoising passes</text>')
    xc = x0 + 14 * (sw + gap) + sw / 2
    s.append(f'<line x1="{xc}" y1="160" x2="{xc}" y2="122" stroke="{TD}" marker-end="url(#pa30)"/>')
    s.append(f'<text x="{xc}" y="174" text-anchor="end" font-size="12" fill="{INK}">commit pass</text>')
    s.append(f'<text x="{x0}" y="200" font-size="12" fill="{INK}">256 tokens, one canvas</text>')
    return svg(W, H, "In the same 15 passes AR commits 15 tokens and TD commits a canvas of 256", "".join(s))


def fig_map_narrow(base=BOOK_URL):
    """Figure 4 for a phone: the parts as a list of links."""
    top = [p for _, _, parts in MAP_TOP for p in parts]
    paper, tools = top[:MAP_TOOLS], top[MAP_TOOLS:]
    li = lambda slug, part, title, lines: (f'<li><a href="{base}{slug}/">'
                                           f'{(f"<span class=\"mn-p\">{part.title()}</span> ") if part else ""}'
                                           f'<b>{title}</b>{(" · " + " ".join(lines)) if lines else ""}</a></li>')
    side = ", ".join(f'<a href="{base}{slug}/">{t}</a>' + (f' ({w})' if w else '') for slug, t, w in MAP_SIDE)
    return ('<div class="map-narrow"><div class="mn-h">On paper · Parts 1–3</div><ol>' + "".join(li(*p) for p in paper) + '</ol>'
            '<div class="mn-h">On an H200 · Parts 4–7</div><ol class="mn-h200">' + "".join(li(*p) for p in MAP_BOT) + '</ol>'
            '<div class="mn-h">Tools · Parts 8–10</div><ol>' + "".join(li(*p) for p in tools) + '</ol>'
            f'<div class="mn-also">Also: {side}</div></div>')


# The book map: one box per part, every box a link to its chapter.
MAP_TOP = [  # (x, width, [(slug, part label, title, lines)]); several entries are stacked in one column
    (10, 112, [("toy-model", "PART 1", "A toy model", ["Dense model,", "three regimes"])]),
    (134, 150, [("setup-and-gain", "PART 2", "Setup and the gain", ["Costs, penalties,", "main result"])]),
    (296, 142, [("weights-and-cache", "PART 3", "Weights and cache", ["Linear part,", "attention part"])]),
    (488, 172, [("calculator", "PART 8", "Throughput calculator", []),
                ("core-exercises", "PART 9", "Core exercises", []),
                ("further-exercises", "PART 10", "Further exercises", [])]),
]
MAP_TOOLS = 3  # MAP_TOP from this entry on: the standalone tools, after the measured half
MAP_BOT = [("measuring-a-step", "PART 4", "Measuring", ["Timing every", "kernel"]),
           ("measured-inputs", "PART 5", "Inputs", ["Rates, routing", "and launches"]),
           ("complete-roofline", "PART 6", "Roofline", ["Launches added,", "gain predicted"]),
           ("optimised-kernels", "PART 7", "Kernels", ["Closing the gap"])]
MAP_SIDE = [("summary", "Summary", ""), ("conclusion", "Conclusion", ""), ("symbols", "Symbols", ""), ("engine-defects", "Engine defects", ""), ("kernel-design", "Kernel design", "")]


def linkbox(x, y, w, h, href, part, title, lines, col, tip):
    """One part of the book: a box that is a link to its chapter."""
    r = [f'<a href="{href}" class="pfig-link" aria-label="{(part.title() + ", ") if part else ""}{title}"><title>{tip}</title>'
         f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="var(--bdr-surface)" stroke="{col}" stroke-width="1.4"/>']
    yy = y + 16
    r.append(f'<text x="{x + 10}" y="{yy}" font-size="10" letter-spacing=".06em" fill="{MUT}">{fits(part, 11, w - 20, "map")}</text>')
    yy += 16
    r.append(f'<text x="{x + 10}" y="{yy}" font-size="11.5" font-weight="600" fill="{INK}">{fits(title, 11.5, w - 20, "map")}</text>')
    for t in lines:
        yy += 15
        r.append(f'<text x="{x + 10}" y="{yy}" font-size="11" fill="var(--bdr-ink-2)">{fits(t, 11, w - 20, "map")}</text>')
    r.append("</a>")
    return "".join(r)


def fig_map(base=BOOK_URL):
    W, H, y1, h1, y2, h2 = 670, 322, 30, 86, 190, 78
    s = [arrow_defs(1)]
    s.append(f'<text x="10" y="18" font-size="11" font-weight="600" letter-spacing=".06em" fill="{MUT}">ON PAPER · PARTS 1–3</text>')
    s.append(f'<text x="{MAP_TOP[MAP_TOOLS][0]}" y="18" font-size="11" font-weight="600" letter-spacing=".06em" fill="{MUT}">TOOLS · PARTS 8–10</text>')
    prev = None
    for i, (x, w, parts) in enumerate(MAP_TOP):
        pad = 0 if len(parts) == 1 else 3  # stacked boxes sit in a frame
        if len(parts) == 1:
            slug, part, title, lines = parts[0]
            s.append(linkbox(x, y1, w, h1, f"{base}{slug}/", part, title, lines, MUT, f"Go to {(part.title() + ": ") if part else "the "}{title}"))
        else:
            hh, sg = 39, 6  # height of a stacked box, gap to the next
            s.append(f'<rect x="{x - pad}" y="{y1 - pad}" width="{w + 2 * pad}" height="{len(parts) * (hh + sg) - sg + 2 * pad}" rx="8" fill="none" stroke="{MUT}" stroke-dasharray="3 3" stroke-opacity="0.7"/>')
            for j, (slug, part, title, lines) in enumerate(parts):
                s.append(linkbox(x, y1 + j * (hh + sg), w, hh, f"{base}{slug}/", part, title, lines, MUT, f"Go to {(part.title() + ": ") if part else "the "}{title}"))
        if prev is not None and i != MAP_TOOLS:
            s.append(f'<line x1="{prev + 1}" y1="{y1 + h1 / 2}" x2="{x - pad - 1}" y2="{y1 + h1 / 2}" stroke="currentColor" marker-end="url(#pa1)"/>')
        prev = x + w + pad
    bw, gap, bx = 124, 8, 4
    s.append(f'<text x="{bx + 4 * bw + 3 * gap}" y="{y2 - 12}" text-anchor="end" font-size="11" font-weight="600" letter-spacing=".06em" fill="{MUT}">ON AN H200 · PARTS 4–7</text>')
    X = lambda i: bx + i * (bw + gap)
    for i, (slug, part, title, lines) in enumerate(MAP_BOT):
        # the measured half in ink, the paper half in grey: no hue, since orange and blue mean TD and AR
        s.append(linkbox(X(i), y2, bw, h2, f"{base}{slug}/", part, title, lines, INK, f"Go to {(part.title() + ": ") if part else "the "}{title}"))
        if i:
            s.append(f'<line x1="{X(i) - gap + 1}" y1="{y2 + h2 / 2}" x2="{X(i) - 1}" y2="{y2 + h2 / 2}" stroke="currentColor" marker-end="url(#pa1)"/>')
    # Parts 4-7 measure what Parts 1-3 model on paper.
    ya, yb = y1 + h1 + 2, y2 - 3
    s.append(f'<line x1="242" y1="{ya}" x2="{bx + bw - 14}" y2="{yb}" stroke="currentColor" marker-end="url(#pa1)"/>')
    s.append(f'<text x="186" y="{(ya + yb) / 2 + 8}" font-size="10.5" fill="{MUT}">measured</text>')
    yc = y2 + h2 + 18
    s.append(f'<text x="10" y="{yc + 17}" font-size="11" font-weight="600" letter-spacing=".06em" fill="{MUT}">ALSO</text>')
    cx = 58
    for slug, title, what in MAP_SIDE:
        label = f"{title}: {what}" if what else title
        w = round(tw(label, 11) + 22)
        s.append(f'<a href="{base}{slug}/" class="pfig-link" aria-label="{title}"><title>Go to the {title}</title><rect x="{cx}" y="{yc}" width="{w}" height="26" rx="13" fill="var(--bdr-surface)" stroke="{MUT}" stroke-width="1.2"/>'
                 f'<text x="{cx + 11}" y="{yc + 17}" font-size="11" fill="{INK}">{label}</text></a>')
        cx += w + 12
    if cx > W:
        FIT.append(f"map: the chips need {cx} px, have {W}")
    wide = svg(W, H, "Map of the blogpost, each box a link to its chapter: Parts 1 to 3 model the gain on paper; Parts 4 to 7 measure it on an H200 and compare; Parts 8 to 10 are a calculator, core exercises and extensions", "".join(s), role="group")
    return f'<div class="v-wide">{wide}</div><div class="v-narrow">{fig_map_narrow(base)}</div>'


def fig_stack():
    W, H = 708, 422
    s = [arrow_defs(30, INK), arrow_defs(31, MEAS), arrow_defs(32, MUT)]
    it = lambda t: f'<tspan font-style="italic">{t}</tspan>'

    def hat(ch, fs=12):
        """A circumflex drawn over `ch` by a raised, smaller caret (no combining characters)."""
        a, ca, k = 0.61 * fs, 0.61 * 0.8 * fs, 0.36 * fs
        return (f'<tspan font-size="{0.8 * fs:.1f}" dy="{-k:.1f}">^</tspan>'
                f'<tspan font-size="{fs}" dx="{-(a + ca) / 2:.1f}" dy="{k:.1f}">{ch}</tspan>')

    def box(x, y, w, h, title, lines, col, sw=1.3, dash=""):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        r = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="var(--bdr-surface)" stroke="{col}" stroke-width="{sw}"{da}/>']
        yy = y + 19
        r.append(f'<text x="{x + 10}" y="{yy}" font-size="12" font-weight="600" fill="{INK}">{fits(title, 12, w - 20, "stack")}</text>')
        for line, fs, fw, fc in lines:
            yy += 21
            fits(line.replace("^", ""), fs, w - 20, "stack")
            fw_a = f' font-weight="{fw}"' if fw != 400 else ""
            r.append(f'<text x="{x + 10}" y="{yy}" font-size="{fs}"{fw_a} fill="{fc}">{line}</text>')
        return "".join(r)

    # Column headings
    s.append(f'<text x="10" y="15" font-size="12" font-weight="600" letter-spacing=".04em" fill="{MUT}">SOURCES (ONE GPU)</text>')
    s.append(f'<text x="278" y="15" font-size="12" font-weight="600" letter-spacing=".04em" fill="{MUT}">ROOFLINE TIME &amp; EFFICIENCIES</text>')

    # 1. Offline hardware calibration (Part 5, once per GPU)
    s.append(box(10, 28, 218, 52, "GPU microbenchmarks",
                 [("Part 5, once per GPU", 12, 400, INK2)], MUT, 1.3, "4 3"))

    # 2. Point workload (B, C)
    s.append(box(10, 98, 218, 52, "Workload",
                 [(f'{it("B")} prompts of {it("C")} tokens', 12, 400, INK2)], INK, 1.3))

    # 3. Per-point serving run container
    s.append(f'<rect x="2" y="178" width="234" height="234" rx="7" fill="none" stroke="{HI}" stroke-width="1.2" stroke-dasharray="5 3"/>')
    s.append(f'<text x="12" y="196" font-size="12" font-weight="600" letter-spacing=".03em" fill="{HI}">{fits("SERVING RUN · vLLM / SGLang", 12, 214, "stack")}</text>')
    s.append(box(10, 208, 218, 56, "Model · MoE counters",
                 [("experts touched, 2 windows", 12, 400, INK2)], HI))
    s.append(box(10, 276, 218, 56, "Kernels · profiler trace",
                 [("profiled + eager labels", 12, 400, INK2)], HI))
    s.append(box(10, 344, 218, 56, "Engine · wall clock",
                 [("timed window, profiler off", 12, 400, INK2)], HI))

    # 4. Cost model (Parts 2, 3 and 6)
    Fc, Qc = sub(it("F"), "c"), sub(it("Q"), "c")
    s.append(box(270, 96, 148, 70, "Cost model",
                 [("Parts 2, 3 and 6", 12, 400, INK2),
                  (f'{Fc}, {Qc} at {it("B")}, {it("C")}, {it("U")}', 12, 400, INK)], INK, 1.3))

    # 5. Roofline time (Part 6)
    tau_c, eta_c, tc = sub("τ", "c"), sub("η", "c"), sub(it("t"), "c")
    pic, bet = sub(hat("π", 12), "c"), hat("β", 12)
    s.append(f'<rect x="482" y="28" width="222" height="138" rx="5" fill="var(--bdr-surface)" stroke="{INK}" stroke-width="1.4"/>')
    s.append(f'<text x="492" y="54" font-size="12" font-weight="600" fill="{INK}">{fits("Roofline time (Part 5)", 12, 202, "stack")}</text>')
    rt_lines = [
        (f'{tau_c} = max({Fc}/{pic}, {Qc}/{bet})', 12, INK),
        (f'τ = Σ{sub("", "c")} {tau_c}', 12, INK),
        ("evaluated per window", 12, MUT),
    ]
    for j, (line, fs, fc) in enumerate(rt_lines):
        fits(line.replace("^", ""), fs, 202, "stack")
        s.append(f'<text x="492" y="{78 + j * 22}" font-size="{fs}" fill="{fc}">{line}</text>')

    # 6. Definition 7 outputs: Component efficiency and Step efficiency
    s.append(box(270, 268, 194, 76, "Component efficiency",
                 [(f'{eta_c} = {tau_c} / {tc}', 12, 600, INK),
                  ("5 model components", 12, 400, MUT)], INK, 1.6))
    s.append(box(482, 336, 222, 76, "Step efficiency",
                 [(f'η = τ / {it("t")}', 12, 600, INK),
                  ("whole step, idle included", 12, 400, MUT)], INK, 1.6))

    # --- Arrows (planar, zero crossings; magenta = measured on H200, ink = analytical/derived) ---
    # H200 microbenchmarks -> Roofline time (ceilings)
    s.append(f'<line x1="229" y1="54" x2="480" y2="54" stroke="{MEAS}" stroke-width="1.3" marker-end="url(#pa31)"/>')
    s.append(f'<text x="354" y="46" text-anchor="middle" font-size="12" fill="{MEAS}">ceilings {pic}, {bet}</text>')

    # Workload -> Cost model (B, C)
    s.append(f'<line x1="229" y1="116" x2="268" y2="116" stroke="{INK}" stroke-width="1.3" marker-end="url(#pa30)"/>')
    s.append(f'<text x="249" y="108" text-anchor="middle" font-size="12" fill="{INK}">{it("B")}, {it("C")}</text>')

    # Workload -> Serving run container
    s.append(f'<line x1="48" y1="151" x2="48" y2="176" stroke="{MUT}" stroke-width="1.3" marker-end="url(#pa32)"/>')
    s.append(f'<text x="56" y="169" font-size="12" fill="{MUT}">served by</text>')

    # Model (MoE counters) -> Cost model (U)
    s.append(f'<path d="M229,236 H252 V144 H268" fill="none" stroke="{MEAS}" stroke-width="1.3" marker-end="url(#pa31)"/>')
    s.append(f'<text x="259" y="196" font-size="12" fill="{MEAS}">{it("U")}</text>')

    # Cost model -> Roofline time (F_c, Q_c)
    s.append(f'<line x1="419" y1="131" x2="480" y2="131" stroke="{INK}" stroke-width="1.3" marker-end="url(#pa30)"/>')
    s.append(f'<text x="450" y="123" text-anchor="middle" font-size="12" fill="{INK}">{Fc}, {Qc}</text>')

    # Roofline time -> Component efficiency (tau_c, profiled U)
    s.append(f'<path d="M534,167 V218 H367 V266" fill="none" stroke="{INK}" stroke-width="1.3" marker-end="url(#pa30)"/>')
    s.append(f'<text x="451" y="210" text-anchor="middle" font-size="12" fill="{INK}">{tau_c} (profiled {it("U")})</text>')

    # Roofline time -> Step efficiency (tau, timed U)
    s.append(f'<line x1="586" y1="167" x2="586" y2="334" stroke="{INK}" stroke-width="1.3" marker-end="url(#pa30)"/>')
    s.append(f'<text x="594" y="256" font-size="12" fill="{INK}">τ (timed {it("U")})</text>')

    # Kernels -> Component efficiency (t_c)
    s.append(f'<line x1="229" y1="304" x2="268" y2="304" stroke="{MEAS}" stroke-width="1.3" marker-end="url(#pa31)"/>')
    s.append(f'<text x="249" y="296" text-anchor="middle" font-size="12" fill="{MEAS}">{tc}</text>')

    # Engine -> Step efficiency (t)
    s.append(f'<line x1="229" y1="372" x2="480" y2="372" stroke="{MEAS}" stroke-width="1.3" marker-end="url(#pa31)"/>')
    s.append(f'<text x="354" y="364" text-anchor="middle" font-size="12" fill="{MEAS}">step time {it("t")}</text>')

    return svg(W, H, "How roofscope combines offline H200 microbenchmarks, workload parameters, and three serving-run records into the roofline numerators and measured denominators of Definition 7", "".join(s))


def fig_attrib():
    W, H, x0, bw, gap = 660, 262, 106, 84, 8
    ks = ["rms_norm", "gemm_fp8", "attn_fwd", "gemm_fp8", "moe_gemm1", "moe_gemm2"]   # eager names
    kg = ["triton_red", "gemm_fp8", "attn_fwd", "gemm_fp8", "moe_gemm1", "moe_gemm2"]  # graph names
    mods = ["norm", "qkv proj.", "attention", "out proj.", "experts", "experts"]
    comps = ["outside", "dense", "attention", "dense", "experts", "experts"]
    X = lambda i: x0 + i * (bw + gap)
    s = [arrow_defs(11)]
    left = [(62, "eager run", 12, 600, INK), (77, "name, module", 12, 400, MUT),
            (110, "matched by", 12, 400, MUT), (125, "name, shape", 12, 400, MUT), (140, "and order", 12, 400, MUT),
            (184, "graph run", 12, 600, INK), (199, "name only", 12, 400, MUT), (238, "component", 12, 400, MUT)]
    for y, t, fs, fw, col in left:
        s.append(f'<text x="4" y="{y}" font-size="{fs}" font-weight="{fw}" fill="{col}">{fits(t, fs, x0 - 10, "attrib")}</text>')
    for i, (k, m, c) in enumerate(zip(ks, mods, comps)):
        x = X(i)
        s.append(f'<text x="{x + bw / 2}" y="26" text-anchor="middle" font-size="12" fill="{MUT}">{fits(m, 12, bw + gap - 4, "attrib")}</text>')
        s.append(f'<path d="M{x + 2},38 v-5 h{bw - 4} v5" fill="none" stroke="{MUT}"/>')
        s.append(f'<rect x="{x}" y="46" width="{bw}" height="34" rx="4" fill="var(--bdr-surface)" stroke="{MUT}"/>'
                 f'<text x="{x + bw / 2}" y="67" text-anchor="middle" font-size="12" fill="{INK}">{fits(k, 12, bw - 8, "attrib")}</text>')
        if kg[i] == k:
            s.append(f'<line x1="{x + bw / 2}" y1="82" x2="{x + bw / 2}" y2="164" stroke="{MUT}" stroke-dasharray="3 3" marker-end="url(#pa11)"/>')
        else:  # a compiler-fused kernel: no eager kernel of that name, so no module
            s.append(f'<text x="{x + bw / 2}" y="128" text-anchor="middle" font-size="12" fill="{MUT}">{fits("no match", 12, bw, "attrib")}</text>')
        s.append(f'<rect x="{x}" y="168" width="{bw}" height="34" rx="4" fill="var(--bdr-surface)" stroke="{MUT}"/>'
                 f'<text x="{x + bw / 2}" y="189" text-anchor="middle" font-size="12" fill="{INK}">{fits(kg[i], 12, bw - 8, "attrib")}</text>')
        s.append(f'<text x="{x + bw / 2}" y="238" text-anchor="middle" font-size="12" font-weight="600" fill="{INK}">{c}</text>')
    return svg(W, H, "Graph-run kernels carry their names but not their modules; each takes the module of the eager kernel with the same name and launch shape, in order", "".join(s))


def fig_defects_waterfall(d):
    """Figure 58: one TD step (B = 16, C = 16k) before and after the window and sampler fixes, split into the two
    parts they change and the rest. The last row is measured; the rows above it add back the savings of each fix."""
    W, H = 660, 230
    x0, px, bh = 158, 2.36, 34  # left edge of the bars, pixels per ms, bar height
    t_end = d["time2"]["td"]["16,16384"]["t"] * 1e3  # 110.56 ms, with all the fixes
    rest = t_end - 7.0 - 5.1
    rows = [("before the fixes", 21.0, 52.2), ("window fix", 21.0, 5.1), ("both fixes", 7.0, 5.1)]
    t0 = rest + 21.0 + 52.2
    s = []
    for i, (lab, smp, win) in enumerate(rows):
        y, x = 42 + i * 68, x0
        s.append(f'<text x="{x0 - 14}" y="{y + bh / 2 + 4}" text-anchor="end" font-size="13" font-weight="600" fill="{INK}">{fits(lab, 13, x0 - 16, "defects")}</text>')
        for name, v, col, op, tcol in (("everything else", rest, MUT, 0.28, INK2), ("sampler", smp, AMBER, 0.85, AMBER_INK), ("window attention", win, GREEN, 1, GREEN)):
            w = v * px
            s.append(f'<rect x="{x:.1f}" y="{y}" width="{w - 1.5:.1f}" height="{bh}" rx="2" fill="{col}" fill-opacity="{op}"/>')
            if i == 0:  # the first bar names the three parts
                s.append(f'<text x="{x + w / 2 + (7 if name == "window attention" else 0):.1f}" y="{y - 10}" text-anchor="middle" font-size="12" font-weight="600" fill="{tcol}">{name}</text>')
            num = f"{v:.0f}" if name == "sampler" else f"{v:.1f}"
            # a number that does not fit in its part goes under it
            if w > 40:
                s.append(f'<text x="{x + w / 2:.1f}" y="{y + bh / 2 + 4}" text-anchor="middle" font-size="12" font-weight="600" style="fill:{INK if col == MUT else "#232228" if col == AMBER else "var(--bdr-bg)"}">{num}</text>')
            else:
                s.append(f'<text x="{x + (0 if name == "window attention" else w / 2):.1f}" y="{y + bh + 15}" text-anchor="{"start" if name == "window attention" else "middle"}" font-size="12" font-weight="600" fill="{tcol}">{num}</text>')
            x += w
        t = rest + smp + win
        s.append(f'<text x="{x + 10:.1f}" y="{y + bh / 2 + 5}" font-size="14" font-weight="600" fill="{INK}">{t:.1f} ms'
                 + (f'<tspan font-weight="400" fill="{MUT}" dx="8">−{100 * (1 - t / t0):.0f}%</tspan>' if i else "") + '</text>')
    return svg(W, H, f"One TD step at batch 16 and context 16k: {t0:.0f} ms before the fixes, {rest + 26.1:.0f} ms once window attention falls from 52 to 5.1 ms, and {t_end:.0f} ms once the sampler falls from 21 to 7 ms; the other {rest:.0f} ms do not change", "".join(s))


def fig_flags():
    W, H = 660, 220
    s = [arrow_defs(4), arrow_defs(5, INK)]
    def cell(x, y, w, t, col, dash=""):
        return (f'<rect x="{x}" y="{y}" width="{w}" height="30" rx="4" fill="none" stroke="{col}" stroke-dasharray="{dash}"/>'
                f'<text x="{x + w / 2}" y="{y + 19}" text-anchor="middle" font-size="12" fill="{INK}">{fits(t, 12, w - 10, "flags")}</text>')
    s.append(f'<text x="6" y="16" font-size="12" font-weight="600" fill="{INK}">vLLM 0.28: flags copied with .to(int32) at every step</text>')
    s.append(cell(6, 54, 150, "bool buffer", MUT))
    s.append(cell(250, 30, 180, "int32 copy, capture", MUT))
    s.append(cell(250, 80, 180, "int32 copy, step n", CRIT, "5 3"))
    s.append(cell(510, 30, 144, "graph replay", INK))
    s.append(f'<line x1="156" y1="62" x2="248" y2="47" stroke="currentColor" marker-end="url(#pa4)"/>')
    s.append(f'<text x="202" y="42" text-anchor="middle" font-size="12" fill="{MUT}">at capture</text>')
    s.append(f'<line x1="156" y1="76" x2="248" y2="94" stroke="currentColor" marker-end="url(#pa4)"/>')
    s.append(f'<text x="202" y="106" text-anchor="middle" font-size="12" fill="{MUT}">every step</text>')
    s.append(f'<line x1="430" y1="45" x2="508" y2="45" stroke="{INK}" stroke-width="2" marker-end="url(#pa5)"/>')
    s.append(f'<text x="469" y="38" text-anchor="middle" font-size="12" fill="{INK}">reads</text>')
    s.append(f'<text x="440" y="99" font-size="12" fill="{CRIT}">never read</text>')
    s.append(f'<text x="6" y="152" font-size="12" font-weight="600" fill="{INK}">fix: one persistent int32 buffer</text>')
    s.append(cell(6, 170, 250, "int32 buffer, written in place", MUT))
    s.append(cell(510, 170, 144, "graph replay", INK))
    s.append(f'<line x1="256" y1="185" x2="508" y2="185" stroke="{INK}" stroke-width="2" marker-end="url(#pa5)"/>')
    s.append(f'<text x="382" y="178" text-anchor="middle" font-size="12" fill="{INK}">reads this step\'s flags</text>')
    return svg(W, H, "A replayed CUDA graph reads the address recorded at capture, so a flag tensor recreated at every step is never read", "".join(s))



HW_CHIPS = [  # (label, memory bandwidth that holds the weights in B/s, peak FLOP/s at the quoted precision, HBM?, label dx, dy, anchor)
    ("H200", 4.8e12, 1.979e15, True, 9, 4, "start"),
    ("B200", 8e12, 4.5e15, True, 9, 4, "start"),
    ("Groq 3 LPU", 150e12, 1.2e15, False, 9, 12, "start"),
    ("Corsair", 150e12, 2.4e15, False, 9, -2, "start"),
    ("WSE-3", 21e15, 125e15, False, 0, 20, "middle"),  # "|" breaks the label in two lines
]


def fig_toy(b=32, omega=10, s_w=2, ridge=206):
    """Part 1: the gain of the toy model (dense, no KV cache) against the batch, min(I_TD, I*) / (omega min(I_AR, I*))
    with I_AR = 2B/s_w and I_TD = b I_AR; its three regimes, and where it crosses 1."""
    b_td, b_ar, even = s_w * ridge / (2 * b), s_w * ridge / 2, s_w * ridge / (2 * omega)
    gain = lambda B: min(2 * B * b / s_w, ridge) / min(2 * B / s_w, ridge) / omega
    W, H, ml, mr, mt, mb, u1, vmax = 640, 350, 52, 14, 62, 48, 3, 3.6
    X = lambda B: ml + math.log10(B) / u1 * (W - ml - mr)
    Y = lambda g: mt + (1 - g / vmax) * (H - mt - mb)
    top, bot, s = Y(vmax), Y(0), []
    for x0, x1, col, lab in ((X(1), X(even), TD, "TD faster"), (X(even), X(10 ** u1), AR, "AR faster")):
        s.append(f'<rect x="{x0:.1f}" y="{top:.1f}" width="{x1 - x0:.1f}" height="{bot - top:.1f}" fill="{col}" fill-opacity="0.09"/>'
                 f'<text x="{x0 + 8 if col == TD else x1 - 8:.1f}" y="{bot - 10 if col == TD else top + 18:.1f}" text-anchor="{"start" if col == TD else "end"}" font-size="12" font-weight="600" fill="{col}">{lab}</text>')
    for v in range(4):
        s.append(f'<line x1="{ml - 5}" x2="{ml}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{MUT}"/><text x="{ml - 9}" y="{Y(v) + 4:.1f}" text-anchor="end" font-size="12" fill="{MUT}">{v}</text>')
    for v in (1, 10, 100, 1000):
        s.append(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{bot:.1f}" y2="{bot + 5:.1f}" stroke="{MUT}"/><text x="{X(v):.1f}" y="{bot + 18:.1f}" text-anchor="{"end" if v == 1000 else "middle"}" font-size="12" fill="{MUT}">{v:,}</text>')
    s.append(f'<path d="M{ml},{top:.1f}V{bot:.1f}H{W - mr}" fill="none" stroke="{MUT}"/>')
    s.append(f'<text x="{(ml + W - mr) / 2:.1f}" y="{H - 8}" text-anchor="middle" font-size="12" fill="{INK}">batch size B (log scale)</text>')
    yc = (top + bot) / 2
    s.append(f'<text x="14" y="{yc:.1f}" text-anchor="middle" font-size="12" fill="{INK}" transform="rotate(-90 14 {yc:.1f})">throughput gain Γ</text>')
    for v, k in ((b_td, "TD"), (b_ar, "AR")):  # the batch from which each decoder is compute-bound
        s.append(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{top - 40:.1f}" y2="{bot:.1f}" stroke="{MUT}" stroke-dasharray="4 4"/>')
    for x0, x1, l1, l2 in ((X(1), X(b_td), "AR and TD", "memory-bound"), (X(b_td), X(b_ar), "AR memory-bound,", "TD compute-bound"), (X(b_ar), X(10 ** u1), "AR and TD", "compute-bound")):
        for k, l in enumerate((l1, l2)):
            fits(l, 12, x1 - x0 - 6, "fig_toy")
            s.append(f'<text x="{(x0 + x1) / 2:.1f}" y="{top - 28 + 15 * k:.1f}" text-anchor="middle" font-size="12" fill="{INK}">{l}</text>')
    s.append(f'<line x1="{ml}" x2="{W - mr}" y1="{Y(1):.1f}" y2="{Y(1):.1f}" stroke="{MUT}" stroke-dasharray="1.5 3"/>')
    pts = [1, b_td] + [b_td * (b_ar / b_td) ** (k / 60) for k in range(1, 61)] + [10 ** u1]
    s.append('<path d="M' + "L".join(f"{X(B):.1f},{Y(gain(B)):.1f}" for B in pts) + f'" fill="none" stroke="{INK}" stroke-width="2.2"/>')
    bs = lambda k: f'B<tspan baseline-shift="super" font-size="0.75em">{k}</tspan><tspan baseline-shift="sub" font-size="1.2em">⋆</tspan>'
    s.append(f'<text x="{(X(1) + X(b_td)) / 2:.1f}" y="{Y(b / omega) + 20:.1f}" text-anchor="middle" font-size="13" fill="{INK}">Γ = b/ω = {b / omega:g}</text>')
    s.append(f'<text x="{X(11.5):.1f}" y="{Y(gain(11.5)) - 10:.1f}" font-size="13" fill="{INK}">Γ = {even:g}/B</text>')
    s.append(f'<text x="{(X(b_ar) + X(10 ** u1)) / 2:.1f}" y="{Y(1 / omega) - 10:.1f}" text-anchor="middle" font-size="13" fill="{INK}">Γ = 1/ω = {1 / omega:g}</text>')
    s.append(f'<circle cx="{X(even):.1f}" cy="{Y(1):.1f}" r="5" fill="{INK}"/><text x="{X(even) + 10:.1f}" y="{Y(1) - 9:.1f}" font-size="13" font-weight="600" fill="{INK}">Γ = 1 at B = {even:g}</text>')
    s.append(f'<text x="{X(b_td) + 6:.1f}" y="{bot - 10:.1f}" font-size="12" fill="{MUT}">{bs("TD")} = {b_td:.1f}</text>')
    s.append(f'<text x="{X(b_ar) - 6:.1f}" y="{bot - 24:.1f}" text-anchor="end" font-size="12" fill="{MUT}">{bs("AR")} = {b_ar:g}</text>')
    return svg(W, H, f"Throughput gain of the toy model against the batch size: {b / omega:g} up to batch {b_td:.1f}, then decreasing as 1/B, equal to 1 at batch {even:g}, and {1 / omega:g} from batch {b_ar:g}", "".join(s))


def fig_hw_bound(omega=15, s_w=1):
    """Conclusion: accelerators by memory bandwidth and peak rate on log-log axes. A chip's ridge point is its peak
    rate over its bandwidth, so chips with the same ridge point lie on one 45-degree diagonal; below the break-even
    diagonal 2 omega / s_w, Proposition 1 bounds TD's gain by 1 at every batch."""
    import math
    lg = math.log10
    u0, u1, v0, v1, pxd = 12.5, 16.5, 14.7, 17.5, 130  # log10 of B/s and FLOP/s; one decade = pxd on both axes
    ml, mr, mt, mb = 72, 48, 34, 50
    W, H = ml + (u1 - u0) * pxd + mr, mt + (v1 - v0) * pxd + mb
    X = lambda u: ml + (u - u0) * pxd
    Y = lambda v: mt + (v1 - v) * pxd

    def diag(i):  # the segment of v = u + log10(i) inside the box
        c = lg(i)
        ua, ub = max(u0, v0 - c), min(u1, v1 - c)
        return (ua, ua + c), (ub, ub + c)

    s = [arrow_defs(43, INK)]
    (pa, pb), even = diag(2 * omega / s_w), 2 * omega / s_w
    # the region below the break-even diagonal: Gamma <= 1 at every batch
    corner = f" {X(u1):.1f},{Y(v1):.1f}" if pb[1] >= v1 - 1e-9 else ""  # the diagonal leaves through the top edge
    s.append(f'<polygon points="{X(pa[0]):.1f},{Y(pa[1]):.1f} {X(pb[0]):.1f},{Y(pb[1]):.1f}{corner} {X(u1):.1f},{Y(v0):.1f}" fill="{AR}" fill-opacity="0.08" data-hw="shade"/>')
    for e, lab in ((13, "10"), (14, "100"), (15, "1,000"), (16, "10,000")):
        s.append(f'<line x1="{X(e):.1f}" x2="{X(e):.1f}" y1="{Y(v0):.1f}" y2="{Y(v0) + 5:.1f}" stroke="{MUT}"/>'
                 f'<text x="{X(e):.1f}" y="{Y(v0) + 18:.1f}" text-anchor="middle" font-size="12" fill="{MUT}">{lab}</text>')
    for e, lab in ((15, "1"), (16, "10"), (17, "100")):
        s.append(f'<line x1="{X(u0) - 5:.1f}" x2="{X(u0):.1f}" y1="{Y(e):.1f}" y2="{Y(e):.1f}" stroke="{MUT}"/>'
                 f'<text x="{X(u0) - 8:.1f}" y="{Y(e) + 4:.1f}" text-anchor="end" font-size="12" fill="{MUT}">{lab}</text>')
    s.append(f'<rect x="{X(u0):.1f}" y="{Y(v1):.1f}" width="{X(u1) - X(u0):.1f}" height="{Y(v0) - Y(v1):.1f}" fill="none" stroke="{MUT}" stroke-opacity="0.6"/>')
    s.append(f'<text x="{(X(u0) + X(u1)) / 2:.1f}" y="{H - 8:.1f}" text-anchor="middle" font-size="12" fill="{INK}">bandwidth of the memory that holds the weights (TB/s, log scale)</text>')
    yc = (Y(v0) + Y(v1)) / 2
    s.append(f'<text x="16" y="{yc:.1f}" text-anchor="middle" font-size="12" fill="{INK}" transform="rotate(-90 16 {yc:.1f})">peak rate (PFLOP/s, log scale)</text>')
    for i, lab in ((10, "ℐ⋆ = 10"), (100, "100"), (1000, "1,000 FLOP/byte")):
        (a_, b_) = diag(i)
        s.append(f'<line x1="{X(a_[0]):.1f}" y1="{Y(a_[1]):.1f}" x2="{X(b_[0]):.1f}" y2="{Y(b_[1]):.1f}" stroke="{MUT}" stroke-dasharray="1.5 3"/>')
        top = b_[1] >= v1 - 1e-9
        s.append(f'<text x="{X(b_[0]) - (4 if top else 6):.1f}" y="{Y(b_[1]) + (13 if top else -5):.1f}" text-anchor="end" font-size="12" fill="{MUT}">{lab}</text>')
    s.append(f'<line x1="{X(pa[0]):.1f}" y1="{Y(pa[1]):.1f}" x2="{X(pb[0]):.1f}" y2="{Y(pb[1]):.1f}" stroke="{INK}" stroke-width="1.5" stroke-dasharray="6 4" data-hw="even"/>')
    s.append(f'<text x="{X(u1) - 8:.1f}" y="{Y(v0) - 10:.1f}" text-anchor="end" font-size="12" fill="{AR}">Γ ≤ 1 at every batch</text>')
    for lab, bw, fl, hbm, dx, dy, anc in HW_CHIPS:
        u, v = lg(bw), lg(fl)
        ridge = fl / bw
        fill = INK if hbm else "var(--bdr-bg)"
        lines = lab.split("|")
        lines[-1] += f": {ridge:,.0f}"
        s.append(f'<circle cx="{X(u):.1f}" cy="{Y(v):.1f}" r="5" fill="{fill}" stroke="{INK}" stroke-width="1.6"><title>{" ".join(lab.split("|"))}: ℐ⋆ = {ridge:,.0f} FLOP/byte</title></circle>')
        for k, ln in enumerate(lines):
            s.append(f'<text x="{X(u) + dx:.1f}" y="{Y(v) + dy + 14 * k:.1f}" text-anchor="{anc}" font-size="12" fill="{INK}">{ln}</text>')
    ty = Y(15.9)
    s.append(f'<line x1="{X(u1) - 70:.1f}" x2="{X(u1) + 30:.1f}" y1="{ty:.1f}" y2="{ty:.1f}" stroke="{INK}" stroke-width="1.4" marker-end="url(#pa43)"/>'
             f'<text x="{X(u1) - 74:.1f}" y="{ty + 4:.1f}" text-anchor="end" font-size="12" fill="{INK}">Taalas HC1: no weight reads</text>')
    ly = Y(v1) - 16  # the key, above the plot
    s.append(f'<circle cx="{X(u0) + 6:.1f}" cy="{ly:.1f}" r="5" fill="{INK}" stroke="{INK}" stroke-width="1.6"/><text x="{X(u0) + 16:.1f}" y="{ly + 4:.1f}" font-size="12" fill="{INK}">weights in HBM</text>'
             f'<circle cx="{X(u0) + 146:.1f}" cy="{ly:.1f}" r="5" fill="var(--bdr-bg)" stroke="{INK}" stroke-width="1.6"/><text x="{X(u0) + 156:.1f}" y="{ly + 4:.1f}" font-size="12" fill="{INK}">weights in SRAM</text>'
             f'<line x1="{X(u0) + 292:.1f}" x2="{X(u0) + 320:.1f}" y1="{ly:.1f}" y2="{ly:.1f}" stroke="{INK}" stroke-width="1.5" stroke-dasharray="6 4"/>'
             f'<text x="{X(u0) + 326:.1f}" y="{ly + 4:.1f}" font-size="12" fill="{INK}">break-even ℐ⋆ = 2ω/{sub("s", "w")} = <tspan data-hw="even-val">{even:g}</tspan></text>')
    # geometry for figures.js (figHwBound), which moves the break-even line when the slider changes omega
    s.append(f'<g data-hw="geom" data-u0="{u0}" data-u1="{u1}" data-v0="{v0}" data-v1="{v1}" data-pxd="{pxd}" data-ml="{ml}" data-mt="{mt}"></g>')
    S0 = omega - 1  # r = 1: a canvas costs S + 1 passes
    chips = ";".join(f"{l.replace('|', ' ')}|{fl / bw:.6g}|{2 if '16-bit' in l else 1}|{fl / bw:,.0f}" for l, bw, fl, *_ in HW_CHIPS)  # name|ridge|bytes per weight|ridge as labelled
    ctl = (f'<div class="fig-controls"><label><span>denoising passes <i>S</i> <output data-hw="S-out">{S0}  (ω = {omega})</output></span>'
           f'<input type="range" min="1" max="32" step="1" value="{S0}" data-hw="S" aria-label="denoising passes S"></label></div>')
    below = [f"{l.replace('|', ' ')} ({fl / bw:,.0f}{', against ' + str(omega) if '16-bit' in l else ''})" for l, bw, fl, *_ in HW_CHIPS if fl / bw < 2 * omega / (2 if '16-bit' in l else 1)]
    out = (f'<p class="readout" aria-live="polite" data-hw="out" data-chips="{chips}">ω = {omega}: the break-even ridge is {2 * omega} FLOP/byte '
           f'with 1-byte weights. Below it, TD loses at every batch: {", ".join(below)}.</p>')
    return ctl + svg(round(W), round(H), "Accelerators by memory bandwidth and peak FP8 rate on log-log axes; the diagonals are constant ridge points; the three SRAM chips lie below the break-even ridge of 30 FLOP/byte and the H200 and B200 above it", "".join(s)) + out


REL_TOP = [("Measured gains", "rel-measured"), ("Rooflines and cost models", "rel-roofline"), ("Speculative decoding", "rel-spec")]
REL_COLS = [  # (factor, what it is, [(topic, anchor)]); anchors are the ids of the Related work items
    ("ω", "passes per canvas", [("Block diffusion models", "rel-block"), ("Tokens per forward pass", "rel-tokens"),
                                 ("Caching and long context", "rel-cache")]),
    ("Π", "penalty", [("Experts touched by a pass", "rel-experts"), ("Sparse attention", "rel-sparse")]),
    ("ℐ★", "ridge point", [("Measurement and power", "rel-power"),
                            ("The role of hardware (Conclusion)", "conc-hardware")]),
    ("η", "efficiency", [("Kernels", "rel-kernels"), ("Serving", "rel-serving")]),
]


def fig_related_map():
    """Related work: each line of work under the factor of Proposition 1 it moves, or the efficiency it leaves out."""
    W, cw, gap, x0 = 660, 153, 9, 6
    top_h, head_y, head_h, bgap = 78, 124, 46, 8

    def wrap(t, width=cw):
        lines, cur = [], ""
        for w_ in t.split():
            if cur and tw(cur + " " + w_, 12) > width - 16:
                lines.append(cur); cur = w_
            else:
                cur = (cur + " " + w_).strip()
        return lines + [cur]

    cols = [[(wrap(t), a) for t, a in topics] for _, _, topics in REL_COLS]
    bh = lambda n: 12 + 15 * n
    H = head_y + head_h + 18 + max(sum(bh(len(l)) + bgap for l, _ in c) for c in cols) + 4
    s = [f'<rect x="{x0}" y="6" width="{W - 2 * x0}" height="{top_h}" rx="6" fill="none" stroke="{MEAS}" stroke-width="1.4"/>'
         f'<text x="{W / 2}" y="26" text-anchor="middle" font-size="12.5" font-weight="600" fill="{INK}">the gain Γ of TD over AR, as a whole</text>']
    tw_ = (W - 2 * x0 - 4 * 10) / 3
    for j, (lab, a) in enumerate(REL_TOP):
        xx = x0 + 10 + j * (tw_ + 10)
        s.append(f'<a href="#{a}" class="pfig-link"><rect x="{xx}" y="38" width="{tw_}" height="38" rx="5" fill="var(--bdr-surface)" stroke="{MUT}" stroke-width="1.1"/>')
        for k, ln in enumerate(wrap(lab) if tw(lab, 12) > tw_ - 16 else [lab]):
            s.append(f'<text x="{xx + tw_ / 2}" y="{52 + 14 * k if tw(lab, 12) > tw_ - 16 else 61}" text-anchor="middle" font-size="12" fill="{INK}">{ln}</text>')
        s.append('</a>')
    for i, ((sym, what, _), col) in enumerate(zip(REL_COLS, cols)):
        x = x0 + i * (cw + gap)
        dash = "4 3" if sym == "η" else ""
        s.append(f'<line x1="{x + cw / 2}" x2="{x + cw / 2}" y1="{6 + top_h}" y2="{head_y}" stroke="{MUT}" stroke-dasharray="{dash}"/>'
                 f'<rect x="{x}" y="{head_y}" width="{cw}" height="{head_h}" rx="6" fill="none" stroke="{INK}" stroke-width="1.2" stroke-dasharray="{dash}"/>'
                 f'<text x="{x + cw / 2}" y="{head_y + 20}" text-anchor="middle" font-size="15" font-weight="600" fill="{INK}">{sym}</text>'
                 f'<text x="{x + cw / 2}" y="{head_y + 37}" text-anchor="middle" font-size="11.5" fill="{MUT}">{fits(what, 11.5, cw - 8, "related")}</text>'
                 f'<line x1="{x + cw / 2}" x2="{x + cw / 2}" y1="{head_y + head_h}" y2="{head_y + head_h + 18}" stroke="{MUT}"/>')
        y = head_y + head_h + 18
        for lines, a in col:
            h = bh(len(lines))
            s.append(f'<a href="#{a}" class="pfig-link"><rect x="{x}" y="{y}" width="{cw}" height="{h}" rx="5" fill="var(--bdr-surface)" stroke="{MUT}" stroke-width="1.1"/>')
            for k, ln in enumerate(lines):
                s.append(f'<text x="{x + cw / 2}" y="{y + 6 + 15 * (k + 1) - 3}" text-anchor="middle" font-size="12" fill="{INK}">{ln}</text>')
            s.append('</a>')
            y += h + bgap
    return svg(W, H, "Related work grouped by the factor of Proposition 1 that each line of work moves", "".join(s), role="group")


def fig_window():
    """Appendix B: in a bidirectional pass, stock FA4 loaded every key block and masked those outside the window."""
    W, H, lx, x0, x1 = 660, 196, 6, 176, 532
    nb, nwin = 22, 4  # key blocks drawn: the cache, then the canvas; the window covers the last nwin blocks
    bw = (x1 - x0) / nb
    s = [f'<defs><pattern id="hatch-win" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
         f'<rect width="6" height="6" fill="{TD}" fill-opacity="0.18"/><line x1="0" y1="0" x2="0" y2="6" stroke="{TD}" stroke-width="2"/></pattern></defs>']
    rows = [("stock FA4", "whole cache", "52.2 ms"), ("with the fix", "window only", "5.1 ms")]
    for r, (lab, what, ms) in enumerate(rows):
        y = 34 + r * 58
        s.append(f'<text x="{lx}" y="{y + 15}" font-size="12" font-weight="600" fill="{INK}">{lab}</text>'
                 f'<text x="{lx}" y="{y + 31}" font-size="12" fill="{MUT}">reads the {what}</text>')
        for i in range(nb):
            inwin = i >= nb - nwin
            fill = TD if inwin else ("url(#hatch-win)" if r == 0 else "none")
            op = ' fill-opacity="0.85"' if inwin else ""
            s.append(f'<rect x="{x0 + i * bw + 1}" y="{y}" width="{bw - 2}" height="36" rx="2" fill="{fill}"{op} stroke="{TD if (inwin or r == 0) else RULE}"/>')
        s.append(f'<text x="{x1 + 12}" y="{y + 23}" font-size="12.5" font-weight="600" fill="{INK}">{ms} / pass</text>')
    yb = 34 + 2 * 58 + 4
    xc = x0 + (nb - 1) * bw
    s.append(f'<line x1="{x0}" x2="{xc - 2}" y1="{yb}" y2="{yb}" stroke="{MUT}"/><text x="{(x0 + xc) / 2}" y="{yb + 16}" text-anchor="middle" font-size="12" fill="{MUT}">cached keys</text>')
    s.append(f'<line x1="{xc + 1}" x2="{x1}" y1="{yb}" y2="{yb}" stroke="{MUT}"/><text x="{(xc + x1) / 2}" y="{yb + 16}" text-anchor="middle" font-size="12" fill="{MUT}">canvas</text>')
    xw = x0 + (nb - nwin) * bw
    s.append(f'<line x1="{xw}" x2="{x1}" y1="22" y2="22" stroke="{TD}"/><text x="{x1}" y="16" text-anchor="end" font-size="12" fill="{TD}">window of 1,024 tokens</text>')
    s.append(f'<rect x="{x0}" y="{H - 14}" width="12" height="10" fill="url(#hatch-win)" stroke="{TD}"/>'
             f'<text x="{x0 + 18}" y="{H - 5}" font-size="12" fill="{MUT}">loaded, then masked</text>'
             f'<rect x="{x0 + 170}" y="{H - 14}" width="12" height="10" fill="none" stroke="{RULE}"/>'
             f'<text x="{x0 + 188}" y="{H - 5}" font-size="12" fill="{MUT}">skipped</text>')
    return svg(W, H, "In a bidirectional pass, stock FlashAttention 4 loaded every block of the cache and masked those outside the window", "".join(s))


def fig_sampler():
    """Appendix B: bytes of logits read per canvas position, stock sampler against the fused one, to scale.
    One segment per read of a row; the stock reads are grouped by what they compute."""
    W, H, x0, px, bh = 660, 232, 4, 74, 34  # left edge, pixels per MB, bar height
    row = 262144 * 2 / 1e6  # one row of BF16 logits, in MB; an FP32 row is twice that
    groups = [(1, ("soft", "cap"), "BF16"), (1, ("divide by", "temperature"), "FP32"), (2, ("sample", "noise, argmax"), "FP32"),
              (1, ("argmax", ""), "FP32"), (3, ("probabilities, entropy", "log-softmax, exp, sum"), "FP32")]
    s = []

    def seg(x, y, w, fmt, op, col):
        s.append(f'<rect x="{x:.1f}" y="{y}" width="{w - 1.5:.1f}" height="{bh}" rx="2" fill="{GREEN}" fill-opacity="{op}"/>'
                 f'<text x="{x + (w - 1.5) / 2:.1f}" y="{y + bh / 2 + 4}" text-anchor="middle" font-size="12" style="fill:{col}">{fits(fmt, 12, w, "sampler")}</text>')

    s.append(f'<text x="{x0}" y="16" font-size="13" font-weight="600" fill="{INK}">stock sampler</text>')
    x, y = x0, 26
    for n, (name, ops), fmt in groups:
        w = row * px * (2 if fmt == "FP32" else 1)
        for k in range(n):
            seg(x + k * w, y, w, fmt, 0.25, INK)
        xa, xb, yb = x + 3, x + n * w - 4.5, y + bh + 7
        s.append(f'<path d="M{xa:.1f},{yb - 3} V{yb} H{xb:.1f} V{yb - 3}" fill="none" stroke="{MUT}"/>')
        dx = 7 if ops == "temperature" else 0  # keeps it clear of "cap"
        for r, t in enumerate((name, ops)):
            if t:
                s.append(f'<text x="{(xa + xb) / 2 + dx:.1f}" y="{yb + 15 + 15 * r}" text-anchor="middle" font-size="12" fill="{MUT if r and n > 1 else INK}">{t}</text>')
        x += n * w
    s.append(f'<text x="{x + 8:.1f}" y="{y + 14}" font-size="13" font-weight="600" fill="{INK}">7.9 MB</text>'
             f'<text x="{x + 8:.1f}" y="{y + 30}" font-size="13" fill="{MUT}">21 ms</text>')
    y = 142
    w = row * px
    s.append(f'<text x="{x0}" y="{y - 10}" font-size="13" font-weight="600" fill="{INK}">fused sampler</text>')
    for k in range(2):
        seg(x0 + k * w, y, w, "BF16", 1, "var(--bdr-bg)")
    xe = x0 + 2 * w + 8
    s.append(f'<text x="{xe:.1f}" y="{y + 14}" font-size="13" font-weight="600" fill="{INK}">1.1 MB</text>'
             f'<text x="{xe:.1f}" y="{y + 30}" font-size="13" fill="{MUT}">7 ms</text>')
    for k, dy, t in ((1, 18, "second sweep: probabilities"), (0, 38, "first sweep: argmax, entropy, block sums for the sample")):
        xc = x0 + (k + 0.5) * w - 0.75
        s.append(f'<path d="M{xc:.1f},{y + bh + 4} V{y + bh + dy} H{xe - 6:.1f}" fill="none" stroke="{MUT}"/>'
                 f'<text x="{xe:.1f}" y="{y + bh + dy + 4}" font-size="12" fill="{INK}">{t}</text>')
    return svg(W, H, "Logits read per canvas position: the stock sampler reads them about eight times, 7.9 MB in all, and the fused one twice, 1.1 MB in all", "".join(s))


def fig_memory():
    """Figure 62: the memory levels of the H200, from HBM to the tensor cores, and the level each kernel of Part 7 acts on."""
    W, H, y, h = 660, 236, 66, 62
    s = [arrow_defs(62, INK)]

    def level(x, w, name, size, hot=None):
        s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="{hot or "var(--bdr-surface)"}" fill-opacity="{0.22 if hot else 1}" stroke="{hot or MUT}" stroke-width="{2 if hot else 1}"/>'
                 f'<text x="{x + w / 2}" y="{y + 27}" text-anchor="middle" font-size="13" font-weight="600" fill="{INK}">{fits(name, 13, w - 6, "memory")}</text>'
                 f'<text x="{x + w / 2}" y="{y + 46}" text-anchor="middle" font-size="12" fill="{INK2}">{fits(size, 12, w - 6, "memory")}</text>')

    s.append(f'<rect x="146" y="8" width="508" height="136" rx="8" fill="none" stroke="{MUT}"/>'
             f'<text x="158" y="27" font-size="12" fill="{INK2}">H200 chip</text>'
             f'<rect x="268" y="34" width="376" height="102" rx="6" fill="none" stroke="{MUT}" stroke-dasharray="4 3"/>'
             f'<text x="280" y="53" font-size="12" fill="{INK2}">one SM (132 per chip)</text>')
    level(6, 108, "HBM", "141 GB", TD)
    level(158, 86, "L2 cache", "60 MiB")
    level(280, 116, "shared memory", "227 KB", AR)
    level(418, 86, "registers", "256 KB")
    level(526, 108, "tensor cores", "compute")
    for a, b in ((114, 158), (244, 280), (396, 418), (504, 526)):
        s.append(f'<line x1="{a + 1}" x2="{b - 1}" y1="{y + h / 2}" y2="{y + h / 2}" stroke="{INK}" stroke-width="1.5" marker-end="url(#pa62)"/>')
    for x, tx, col, name, what in ((60, 6, TD, "expert kernel", "fewer tensors go through HBM"),
                                   (338, 280, AR, "global attention kernel", "more room for tiles of keys and values")):
        s.append(f'<line x1="{x}" x2="{x}" y1="{y + h + 2}" y2="180" stroke="{col}" stroke-width="2"/>'
                 f'<text x="{tx}" y="198" font-size="13" font-weight="600" fill="{INK}">{name}</text>'
                 f'<text x="{tx}" y="216" font-size="12" fill="{INK2}">{what}</text>')
    return svg(W, H, "Data goes from HBM through the L2 cache, shared memory and registers to the tensor cores. The expert kernel sends fewer tensors through HBM; the global attention kernel frees shared memory", "".join(s))


def fig_moe():
    """Figure 63: one row per step of the expert equations, one box per kernel; the arrows between boxes go through HBM."""
    W, w, bh, gap, top = 660, 300, 34, 34, 76
    pitch, e = bh + gap, "e"
    T = '<tspan baseline-shift="super" font-size="0.75em">T</tspan>'
    x_, g, u, a, r, p, y_ = "x", sub("g", e), sub("u", e), sub("a", e), sub("r", e), sub("p", e), "y"
    # the step, its name, and the tensor it passes on with its size in vLLM's path and in ours (None: stays in registers)
    steps = [("quantise x", None, f"{x_} in FP8", "23 MB", "23 MB"),
             (f'{g} = x {sub("W", "g,e")}{T}, {u} = x {sub("W", "u,e")}{T}', "GEMM 1", f"{g}, {u}", "185 MB", None),
             (f"{a} = gelu({g}) ⊙ {u}", "activation", a, "92 MB", "101 MB"),
             (f"quantise {a}", None, f"{a} in FP8", "46 MB", "50 MB"),
             (f'{r} = {a} {sub("W", "d,e")}{T}', "GEMM 2", r, "369 MB", None),
             (f'{y_} = {sub("Σ", e)} {p} {r}', "sum", y_, "46 MB", "46 MB")]
    H = top + len(steps) * pitch + 22
    s = [arrow_defs(63, TD), arrow_defs(6, MUT)]
    for col, (x0, name) in enumerate(((6, "vLLM's kernels"), (354, "our kernels (moe_ws)"))):
        cx = x0 + w / 2
        s.append(f'<text x="{cx}" y="18" text-anchor="middle" font-size="13" font-weight="600" fill="{INK}">{name}</text>'
                 f'<text x="{cx}" y="42" text-anchor="middle" font-size="13" font-weight="600" fill="{INK}">{x_}</text>'
                 f'<line x1="{cx}" y1="49" x2="{cx}" y2="{top - 2}" stroke="{TD}" stroke-width="2" marker-end="url(#pa63)"/>')
        start = 0
        for i, (step, what, out, *size) in enumerate(steps):
            y = top + i * pitch
            if size[col]:  # the kernel ends here: draw its box, from the step where it started
                y0 = top + start * pitch
                s.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{y + bh - y0}" rx="6" fill="{GREEN if i > start else "none"}" fill-opacity="0.12" stroke="{GREEN if i > start else MUT}" stroke-width="{2 if i > start else 1}"/>')
                start = i + 1
            what = what or ("2 kernels" if col == 0 else "")
            s.append(f'<text x="{x0 + 14}" y="{y + 22}" font-size="13" fill="{INK}">{fits(step, 13, w - 34 - tw(what, 12), "moe")}</text>'
                     f'<text x="{x0 + w - 12}" y="{y + 22}" text-anchor="end" font-size="12" fill="{INK2}">{what}</text>')
            last = i == len(steps) - 1
            hbm = size[col]
            s.append(f'<line x1="{cx}" y1="{y + bh + 2}" x2="{cx}" y2="{y + pitch - 2}" stroke="{TD if hbm else MUT}" stroke-width="{2 if hbm else 1.2}" marker-end="url(#pa{63 if hbm else 6})"/>')
            label = f'<tspan font-weight="600">{size[col]}</tspan>'
            if last:
                s.append(f'<text x="{cx}" y="{y + pitch + 14}" text-anchor="middle" font-size="13" font-weight="600" fill="{INK}">{out}</text>'
                         f'<text x="{cx + 12}" y="{y + bh + 21}" font-size="12" fill="{INK}">{label}</text>')
            else:
                s.append(f'<text x="{cx + 12}" y="{y + bh + 21}" font-size="12" fill="{INK if hbm else INK2}">{fits(f"{out}: {label}" if hbm else "kept in registers", 12, w / 2 - 16, "moe")}</text>')
    return svg(W, H, "The steps of an expert layer, from the input x to the output y, grouped by kernel. vLLM runs each step in its own kernels and writes every intermediate tensor to HBM. We run the first GEMM and the activation in one kernel, and the second GEMM and the sum in another", "".join(s))


def fig_interleave():
    """Figure 64: the output columns of the first expert GEMM in blocks of 128, stacked and interleaved, cut into the tiles of six CTAs."""
    W, H, bw, bh, x0, step = 660, 232, 49, 40, 6, 110
    blk = lambda ch, j: f'{ch}{sub("", "e")}<tspan baseline-shift="super" font-size="0.75em">({j})</tspan>'
    s = []
    rows = (("stacked: the two blocks are in different tiles", [("g", j) for j in range(1, 7)] + [("u", j) for j in range(1, 7)]),
            ("interleaved: the two blocks are in the same tile", [(c, j) for j in range(1, 7) for c in "gu"]))
    for i, (title, cols) in enumerate(rows):
        y = 30 + i * 118
        s.append(f'<text x="{x0}" y="{y - 14}" font-size="13" font-weight="600" fill="{INK}">{title}</text>')
        for k, (c, j) in enumerate(cols):
            x = x0 + (k // 2) * step + (k % 2) * bw
            hot = j == 1
            col = (TD if c == "g" else GREEN) if hot else MUT
            s.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" fill="{col}" fill-opacity="{0.25 if hot else 0.06}" stroke="{col}" stroke-width="{2 if hot else 1}"/>'
                     f'<text x="{x + bw / 2}" y="{y + 25}" text-anchor="middle" font-size="13" font-weight="{600 if hot else 400}" fill="{INK if hot else INK2}">{fits(blk(c, j), 11, bw - 2, "interleave")}</text>')
        for t in range(6):
            s.append(f'<text x="{x0 + t * step + bw}" y="{y + bh + 18}" text-anchor="middle" font-size="12" fill="{INK2}">CTA {t + 1}</text>')
    return svg(W, H - 16, "The 1,536 output columns of the first expert GEMM in blocks of 128. Stacked, the first gate block is in the tile of CTA 1 and the first up block in the tile of CTA 4. Interleaved, both are in the tile of CTA 1", "".join(s))


def fig_pair():
    W, H, bw, x1, bh, ys = 660, 326, 260, 396, 50, (70, 158, 246)
    b = lambda ch: f'<tspan font-weight="700">{ch}</tspan>'
    bsub = lambda ch, idx: f'{b(ch)}<tspan baseline-shift="sub" font-size="0.75em">{idx}</tspan>'
    mq, mk = sub("M", "q"), sub("M", "k")
    s = [arrow_defs(7), arrow_defs(8, INK)]
    for r, x0 in ((0, 6), (1, x1)):
        cx = x0 + bw / 2
        s += [f'<rect x="{x0}" y="10" width="{bw}" height="302" rx="8" fill="none" stroke="{MUT}"/>',
              f'<text x="{cx}" y="32" text-anchor="middle" font-weight="600" font-size="12" fill="{INK}">{fits(f"CTA {r} on SM {chr(97 + r)}: columns {256 * r}–{256 * r + 255}", 12, bw - 12, "pair")}</text>',
              f'<text x="{cx}" y="52" text-anchor="middle" font-size="12" fill="var(--bdr-ink-2)">{bsub("Q", r)} [{sub("M", "q")}, 256], {bsub("K", r)}, {bsub("V", r)} [{sub("M", "k")}, 256]</text>']
        # each step with the shapes of its factors and of its result
        steps = ((f'{bsub("Z", r)} = {bsub("Q", r)} {bsub("K", r)}<tspan baseline-shift="super" font-size="0.75em">T</tspan>', f'[{mq}, 256] [256, {mk}] → [{mq}, {mk}]'),
                 (f'{b("Z")} = {bsub("Z", 0)} + {bsub("Z", 1)}, P = softmax({b("Z")})', f'[{mq}, {mk}]'),
                 (f'{bsub("O", r)} += P {bsub("V", r)}', f'[{mq}, {mk}] [{mk}, 256] → [{mq}, 256]'))
        for j, (y, (lab, dims)) in enumerate(zip(ys, steps)):
            s += [f'<rect x="{x0 + 12}" y="{y}" width="{bw - 24}" height="{bh}" rx="4" fill="none" stroke="{MUT}"/>',
                  f'<text x="{cx}" y="{y + 20}" text-anchor="middle" font-size="12" fill="{INK}">{fits(lab, 12, bw - 32, "pair")}</text>',
                  f'<text x="{cx}" y="{y + 39}" text-anchor="middle" font-size="12" fill="{INK2}">{fits(dims, 12, bw - 32, "pair")}</text>']
            if j:
                s.append(f'<line x1="{cx}" y1="{y - 36}" x2="{cx}" y2="{y - 2}" stroke="currentColor" marker-end="url(#pa7)"/>')
    ya, yb = ys[0] + bh / 2, ys[1] + bh / 2
    s += [f'<line x1="{6 + bw - 12}" y1="{ya}" x2="{x1 + 12}" y2="{yb}" stroke="{INK}" stroke-width="2" marker-end="url(#pa8)"/>',
          f'<line x1="{x1 + 12}" y1="{ya}" x2="{6 + bw - 12}" y2="{yb}" stroke="{INK}" stroke-width="2" marker-end="url(#pa8)"/>']
    for k, t in enumerate(("partial scores", f'[{sub("M", "q")}, {sub("M", "k")}], FP16,', "to partner")):
        s.append(f'<text x="{(6 + bw + x1) / 2}" y="{226 + 19 * k}" text-anchor="middle" font-size="12" fill="{INK}">{fits(t, 12, x1 - 6 - bw - 6, "pair")}</text>')
    return svg(W, H, "Two CTAs on two SMs each hold half of the head dimension and exchange their partial scores, with the shape of each matrix", "".join(s))


def fig_smem():
    """Figure 67: registers and shared memory of one SM at head dimension 512, without and with the exchange of partial scores."""
    W, sc, xr, xs, bh, pitch = 660, 0.92, 6, 266, 48, 130
    cap_r, cap_s = 256, 227
    b = lambda ch, idx="": f'<tspan font-weight="700">{ch}</tspan>' + (f'<tspan baseline-shift="sub" font-size="0.75em">{idx}</tspan>' if idx else "")
    mq, mkn = sub("M", "q"), sub("M", "k")

    def case(mq_, h, mk, exch):
        """Sizes in KB: (name, size, colour, group) of each matrix that one CTA holds, with tiles of mk keys."""
        i, kb = "i" if exch else "", lambda *n: math.prod(n) // 1024
        reg = [(b("O", i), kb(4, mq_, h), GEMM_C, None)]
        sh = [(b("Q", i), kb(2, mq_, h), INK2, None)]
        sh += [(b("K", i), kb(2, mk, h), GREEN, f"{mk} keys"), (b("V", i), kb(2, mk, h), AMBER, f"{mk} keys")]
        sh.append((b("Z"), 2 * kb(2, mq_, mk), MUT, "exchange") if exch else (b("P"), kb(2, mq_, mk), MUT, None))
        return reg, sh

    # (title, matrices, note, TFLOP/s timed alone, both in one run: roofscope-campaign2, results/k/attn/pair_v9.log)
    rows = [(f"No exchange, {mq} = 64, {mkn} = 64 (FlashAttention 4)", case(64, 512, 64, False), "64 queries per load", 350),
            (f"No exchange, {mq} = 128, {mkn} = 64", case(128, 512, 64, False), "", None),
            (f"Exchange, {mq} = 128, {mkn} = 80 (our pair kernel)", case(128, 256, 80, True), "128 queries per load", 469)]
    s = []
    for r, (title, mems, note, rate) in enumerate(rows):
        y0 = 18 + r * pitch
        y = y0 + 30
        fit = all(sum(k for _, k, _, _ in m) <= c for m, c in zip(mems, (cap_r - 1, cap_s)))
        s += [f'<text x="{xr}" y="{y0}" font-size="13" font-weight="600" fill="{INK}">{fits(title, 13, 500, "smem")}</text>',
              f'<text x="{W - 8}" y="{y0}" text-anchor="end" font-size="13" font-weight="600" fill="{INK if fit else CRIT}">{f"{rate} TFLOP/s" if fit else "does not fit"}</text>',
              f'<text x="{W - 8}" y="{y - 9}" text-anchor="end" font-size="12" fill="{INK2}">{note}</text>']
        for x0, cap, name, segs in ((xr, cap_r, "registers", mems[0]), (xs, cap_s, "shared memory", mems[1])):
            tot, x, groups = sum(k for _, k, _, _ in segs), x0, {}
            over = tot >= cap if name == "registers" else tot > cap
            s.append(f'<text x="{x0}" y="{y - 9}" font-size="12" fill="{CRIT if over else INK2}">{name}: {tot} of {cap} KB</text>')
            for lab, kb, col, grp in segs:
                w = kb * sc
                ink = "#232228" if col == AMBER else "var(--bdr-bg)"
                s.append(f'<rect x="{x + 0.75:.1f}" y="{y + 3}" width="{w - 1.5:.1f}" height="{bh - 6}" rx="2" fill="{col}"/>')
                if w > 24:
                    lim = x0 + cap * sc
                    xt = (x + lim) / 2 if x < lim < x + w - 1 else x + w / 2  # keep the label clear of the frame
                    s += [f'<text x="{xt:.1f}" y="{y + 19}" text-anchor="middle" font-size="12" style="fill:{ink}">{lab}</text>',
                          f'<text x="{xt:.1f}" y="{y + 39}" text-anchor="middle" font-size="12" style="fill:{ink}">{kb}</text>']
                else:  # too narrow for its name: below the bar
                    s.append(f'<text x="{x + 3:.1f}" y="{y + bh + 21}" font-size="12" fill="{INK}">{lab} {kb}</text>')
                if grp:
                    groups.setdefault(grp, [x, x])[1] = x + w
                x += w
            for grp, (a, z) in groups.items():
                yb = y + bh + 5
                s.append(f'<path d="M{a + 2:.1f},{yb - 1} v4 H{z - 2:.1f} v-4" fill="none" stroke="{MUT}"/>')
                s.append(f'<text x="{a + 2:.1f}" y="{yb + 16}" font-size="12" fill="{INK2}">{grp}</text>' if grp == "exchange" else
                         f'<text x="{(a + z) / 2:.1f}" y="{yb + 16}" text-anchor="middle" font-size="12" fill="{INK2}">{grp}</text>')
            # the capacity, drawn over the matrices, so that what goes past it is visible
            s.append(f'<rect x="{x0}" y="{y}" width="{cap * sc:.1f}" height="{bh}" rx="3" fill="none" stroke="{CRIT if over else INK}" stroke-width="2"/>')
    return svg(W, 18 + 2 * pitch + 30 + bh + 28, "Registers and shared memory of one SM at head dimension 512. Without the exchange, 64 queries fit (128 KB of registers, 200 KB of shared memory), but 128 queries do not (256 KB and 272 KB). With the exchange, 128 queries fit with tiles of 80 keys (128 KB and 184 KB). Timed alone, FlashAttention 4 reaches 350 TFLOP/s and the pair kernel 469", "".join(s))


# ---------------------------------------------------------------- tables
def t_ceilings(d):
    ce = d["ceil"]
    rows = [["FP8 GEMM (TFLOP/s)", "1,979", f"{ce['pi_fp8'] / 1e12:,.0f}", f"{ce['pi_fp8'] / 1979e12:.2f}", "4096 × 4096 × 32768, cuBLAS FP8 fast, CUDA-graph burst (5.8 ms)"],
            ["BF16 GEMM (TFLOP/s)", "989", f"{ce['pi_bf16'] / 1e12:,.0f}", f"{ce['pi_bf16'] / 989e12:.2f}", "4096 × 4096 × 32768, cuBLAS BF16, CUDA-graph burst (4.5 ms)"],
            ["attention (TFLOP/s)", "989", f"{ce['pi_attn'] / 1e12:,.0f}", f"{ce['pi_attn'] / 989e12:.2f}", "FlashAttention 3, head dim. 128, 2 × 16k tokens, burst (6.6 ms)"],
            ["HBM bandwidth (TB/s)", "4.80", f"{ce['beta'] / 1e12:.2f}", f"{ce['beta'] / 4.8e12:.2f}", "read of a 4 GB buffer, burst (5.1 ms)"]]
    return table("Table 3. Datasheet and empirical burst ceilings of one H200 SXM. Each ceiling is the highest burst rate (window ≤ 10 ms) measured on random normal inputs on one H200; the ridge point for FP8 linear layers moves from 412 to "
                 f"{ce['pi_fp8'] / ce['beta']:.0f} FLOP/byte.", ["rate", "datasheet", "empirical", "ratio", "measured on"], rows, fold="Figure 20")


def t_neff(d):
    R, Bs, Cs = d["routing"], d["Bs"], d["Cs"]
    rows = []
    for B in Bs:
        r = [f"B = {B}"]
        for m in ("td", "ar"):
            for C in (1024, 65536):
                v = R[m].get(f"{B},{C}")
                neff = v and (v.get("neff") or (v.get("meas") and math.log(1 - v["meas"] / 128) / math.log(1 - 8 / 128)))  # U_{E,k}(N) = meas, E = 128, k = 8
                r.append(f"{neff:.1f}" if neff else "–")
        rows.append(r)
    return table("Table 3. Effective number of independent tokens per pass, \\(N_{\\mathrm{eff}}\\), the number of uniformly routed independent tokens that would touch the measured \\(U\\) (Definition 5). A TD pass holds \\(256B\\) positions, an AR step \\(B\\).",
                 ["", "TD, 1k", "TD, 64k", "AR, 1k", "AR, 64k"], rows, fold="Figure 26")


def t_prop1(d):
    p = d["prop1"]["fp8_empirical"]["pts"]
    g = d["gains"]
    rows = []
    for B in d["Bs"]:
        k = f"{B},1024"
        if k not in p:
            continue
        x = p[k]
        rows.append([f"B = {B}", f"{x['Pi_ind']:.2f}", f"{x['Pi_meas']:.2f}", f"{x['gain_ind']:.2f}", f"{x['gain_meas']:.2f}", f"{g[k]['measured']:.2f}"])
    return table("Table 3. Proposition 1 at independent and at measured routing, against the measured gain; DiffusionGemma against Gemma 4 26B-A4B on one H200, FP8 weights, empirical ceilings, context 1k. Proposition 1 leaves out the vocabulary head, activations and kernel efficiency, and charges attention at the FP8 ceiling.",
                 ["", "\\(\\Pi_\\lin\\), independent", "\\(\\Pi_\\lin\\), measured", "\\(\\Gamma\\), Prop. 1, independent", "\\(\\Gamma\\), Prop. 1, measured routing", "\\(\\Gamma\\), measured"], rows, fold="Figure 17")


COMP = [("experts", "experts"), ("dense", "dense GEMMs and router"), ("attnW", "window attention"), ("attnG", "global attention"), ("head", "vocabulary head, sampler and self-conditioning")]


def t_eta(d, comp):
    rows = []
    e2, e3 = comp["eta2c"], comp["eta3c"]
    # the points with batch 8 and above that both TD configurations measured
    common = set(e3["td"]) & set(e2["td"])
    big = lambda k: int(k.split(",")[0]) >= 8 and k in common
    for c, name in COMP + [("step", "whole step")]:
        nb = lambda x: f'<span class="nobr">{x}</span>'
        rows.append([name] + [nb(rng([v.get(c) for k, v in e["td"].items() if big(k)])) for e in (e2, e3)]
                    + [nb(rng([v.get(c) for k, v in e3["ar"].items() if int(k.split(",")[0]) >= 8]))])
    return table(f"Table 3. Complete efficiency (Definition 7) over the {sum(1 for k in e3['td'] if big(k))} points with batch 8 and above that both runs of TD measured: [[m:median_stock]] with vLLM's kernels, [[m:median_td]] with the new kernels. AR runs vLLM's kernels throughout.",
                 ["component", "TD, vLLM's kernels", "TD, new kernels", "AR"], rows)


def fig_eta_change(comp):
    """Complete efficiency of each component from batch 8 on: TD with vLLM's kernels, TD with the new ones, AR (ranges and medians)."""
    import statistics
    e2, e3 = comp["eta2c"], comp["eta3c"]
    common = set(e3["td"]) & set(e2["td"])
    big = lambda k: int(k.split(",")[0]) >= 8
    rows = COMP + [("step", "whole step")]
    series = [("TD, vLLM's kernels", MUT, lambda c: [v.get(c) for k, v in e2["td"].items() if big(k) and k in common]),
              ("TD, new kernels", TD, lambda c: [v.get(c) for k, v in e3["td"].items() if big(k) and k in common]),
              ("AR", AR, lambda c: [v.get(c) for k, v in e3["ar"].items() if big(k)])]
    W, label_w, mr, mt, rh, mb = 718, 246, 24, 44, 50, 40
    H = mt + rh * len(rows) + mb
    lo, hi = 0, 1.2
    X = lambda v: label_w + (v - lo) / (hi - lo) * (W - label_w - mr)
    s = []
    for i, (name, col, _) in enumerate(series):
        x0 = 24 + i * 205
        s.append(f'<line x1="{x0}" x2="{x0 + 22}" y1="14" y2="14" stroke="{col}" stroke-width="6" stroke-linecap="round" stroke-opacity="0.45"/>'
                 f'<circle cx="{x0 + 11}" cy="14" r="4.5" fill="{col}"/><text x="{x0 + 30}" y="18" font-size="12" fill="{INK}">{name}</text>')
    for v in (0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2):
        s.append(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{mt - 6}" y2="{H - mb}" stroke="{RULE}"/>'
                 f'<text x="{X(v):.1f}" y="{H - mb + 15}" text-anchor="middle" font-size="12" fill="{MUT}">{v:g}</text>')
    s.append(f'<line x1="{X(1):.1f}" x2="{X(1):.1f}" y1="{mt - 10}" y2="{H - mb}" stroke="{INK}" stroke-dasharray="4 3"/>'
             f'<text x="{X(1) - 6:.1f}" y="{mt - 4}" text-anchor="end" font-size="12" fill="{INK}">at the roofline</text>')
    s.append(f'<text x="{(label_w + W - mr) / 2}" y="{H - 8}" text-anchor="middle" font-size="12" fill="{INK}">complete efficiency, batch 8+: range (bar) and median (dot)</text>')
    for i, (c, name) in enumerate(rows):
        y = mt + i * rh + rh / 2
        words = name.split(", ") if len(name) > 24 else [name]
        lines = [words[0] + ("," if len(words) > 1 else "")] + ([", ".join(words[1:])] if len(words) > 1 else [])
        for j, ln in enumerate(lines):
            s.append(f'<text x="{label_w - 12}" y="{y + 4 + (j - (len(lines) - 1) / 2) * 15:.1f}" text-anchor="end" font-size="12" fill="{INK}">{ln}</text>')
        for k, (sname, col, get) in enumerate(series):
            xs = [x for x in get(c) if x is not None]
            yy = y + (k - 1) * 12
            a, b, med = min(xs), max(xs), statistics.median(xs)
            s.append(f'<line x1="{X(a):.1f}" x2="{X(b):.1f}" y1="{yy}" y2="{yy}" stroke="{col}" stroke-width="6" stroke-linecap="round" stroke-opacity="0.45"/>'
                     f'<circle cx="{X(med):.1f}" cy="{yy}" r="4.5" fill="{col}"><title>{name}, {sname}: {a:.2f}–{b:.2f}, median {med:.2f}</title></circle>')
        if i:
            s.append(f'<line x1="12" x2="{W - mr}" y1="{mt + i * rh}" y2="{mt + i * rh}" stroke="{RULE}" stroke-opacity="0.5"/>')
    return svg(W, H, "Complete efficiency of each component of TD with vLLM's kernels and with the new ones, and of AR, from batch 8 on", "".join(s))


def t_stock(d):
    rows = []
    for c, name in COMP:
        rows.append([name] + [rng([v.get(c) for k, v in d["eta2"]["td"].items() if int(k.split(",")[0]) in Bset]) for Bset in ((1, 2, 4), (8, 16, 32, 64))])
    return table("Table 3. TD with the three engine fixes of Appendix B and vLLM's own kernels: efficiency of each component against its empirical roofline, at batch 1–4 and at batch 8–64, over all contexts: the 27 points of this run, which also fitted \\((32, 64\\text{k})\\) and \\((64, 16\\text{k})\\); Table 3 keeps the points measured with both sets of kernels.",
                 ["component", "B = 1–4", "B = 8–64"], rows, fold="Figure 32")


def t_vs2(d):
    v = d["vs2"]
    def r(m, Bp, C):
        xs = [x["ratio"] for k, x in v[m].items() if Bp(int(k.split(",")[0])) and int(k.split(",")[1]) == C]
        return rng(xs)
    rows = [[kc(C), r("td", lambda b: b == 1, C), r("td", lambda b: b >= 2, C)] for C in d["Cs"]]
    return table("Table 4. TD's throughput with the new kernels over its throughput with vLLM's kernels, at the same batch and context: [[m:median_td]], each on its own prompts, over [[m:median_stock_prompts]].",
                 ["context", "B = 1", "B = 2–64"], rows)


def dumbbell(rows, lo, hi, ticks, fmtx, refs, xlabel, label_w=150):
    """Before -> after per row: rows = [(label, before, after, note)]; refs = [(x, text)] vertical guides."""
    W, rh, mt, mb, mr = 664, 34, 30, 40, 92
    H = mt + rh * len(rows) + mb
    X = lambda v: label_w + (v - lo) / (hi - lo) * (W - label_w - mr)
    s = []
    for t in ticks:
        s.append(f'<line x1="{X(t)}" x2="{X(t)}" y1="{mt - 8}" y2="{H - mb}" stroke="{RULE}"/>'
                 f'<text x="{X(t)}" y="{H - mb + 15}" text-anchor="middle" font-size="12" fill="{MUT}">{fmtx(t)}</text>')
    s.append(f'<text x="{(label_w + W - mr) / 2}" y="{H - 8}" text-anchor="middle" font-size="12" fill="{INK}">{xlabel}</text>')
    for x, text in refs:
        s.append(f'<line x1="{X(x)}" x2="{X(x)}" y1="{mt - 14}" y2="{H - mb}" stroke="{INK}" stroke-dasharray="4 3"/>'
                 f'<text x="{X(x) + 4}" y="{mt - 16}" font-size="12" fill="{INK}">{text}</text>')
    for i, (lab, a, b, note) in enumerate(rows):
        y = mt + i * rh + rh / 2
        s.append(f'<text x="{label_w - 10}" y="{y + 4}" text-anchor="end" font-size="12" fill="{INK}">{lab}</text>')
        s.append(f'<line x1="{X(a)}" x2="{X(b)}" y1="{y}" y2="{y}" stroke="{TD}" stroke-width="2.4" stroke-opacity="0.55"/>')
        s.append(f'<circle cx="{X(a)}" cy="{y}" r="5" fill="var(--bdr-surface)" stroke="{MUT}" stroke-width="2"><title>{lab}: before {fmtx(a)}</title></circle>')
        s.append(f'<circle cx="{X(b)}" cy="{y}" r="5.5" fill="{TD}"><title>{lab}: after {fmtx(b)}</title></circle>')
        s.append(f'<text x="{X(b) + 10}" y="{y + 4}" font-size="12" fill="{MUT}">{note}</text>')
    return svg(W, H, xlabel, "".join(s))


# Activation traffic of one block under the kernel rule of Remark 2 (Exercise 9). The kernels run left to right
# above an HBM band; each tensor is a bar in the band between the kernel that writes it (arrow down) and the
# kernel that reads it (arrow up), and its length is the elements it moves per token on a window layer of
# DiffusionGemma, on one scale for the three blocks.
def _m(*segs):
    """A math label: segments (text, kind), kind "" upright, "i" italic, "_" / "_i" subscript (upright / italic),
    "^i" italic superscript. Offsets are absolute, so the baseline comes back after each script."""
    out, shift = [], 0
    for text, kind in segs:
        target = 3.5 if kind.startswith("_") else (-5 if kind.startswith("^") else 0)
        attrs = (f' dy="{target - shift}"' if target != shift else "") + (' font-size="9.5"' if target else "") \
            + (' font-style="italic"' if kind.endswith("i") else "")
        out.append(f"<tspan{attrs}>{text}</tspan>")
        shift = target
    return "".join(out)


_D, _FD, _FE, _K, _H, _NQ, _NKV = 2816, 2112, 704, 8, 256, 16, 8  # window layer: h = 256, n_q = 16, n_kv = 8
_2D = _m(("2", ""), ("d", "i"))
_2HNQ = _m(("2", ""), ("h", "i"), ("n", "i"), ("q", "_i"))
# (kernels, tensors); a tensor is (label of its count, elements moved, writer, reader, lane), kernels indexed
# left to right; reader None: read by the cache store, drawn under the band.
TRAFFIC = {
    "attn": (["sum, norms", "QKV", "norms, RoPE", "attention", "out proj.", "add, norms"],
             [(_2D, 2 * _D, 0, 1, 1),
              (_m(("2", ""), ("h", "i"), ("(", ""), ("n", "i"), ("q", "_i"), (" + ", ""), ("κ", "i"), ("p", "^i"),
                  ("n", "i"), ("kv", "_"), (")", "")), 2 * _H * (_NQ + 2 * _NKV), 1, 2, 1),
              (_m(("2", ""), ("κ", "i"), ("c", "^i"), ("h", "i"), ("n", "i"), ("kv", "_")), 2 * 2 * _H * _NKV, 2, None, 2),
              (_2HNQ, 2 * _H * _NQ, 2, 3, 1),
              (_2HNQ, 2 * _H * _NQ, 3, 4, 1),
              (_2D, 2 * _D, 4, 5, 1)]),
    "dense": (["add, norms", "gate/up", "GELU·mul", "down", "sum, norms"],
              [(_2D, 2 * _D, 0, 1, 1), (_m(("4", ""), ("f", "i"), ("D", "_")), 4 * _FD, 1, 2, 1),
               (_m(("2", ""), ("f", "i"), ("D", "_")), 2 * _FD, 2, 3, 1), (_2D, 2 * _D, 3, 4, 1)]),
    "exp": (["add, norms", "mm1", "GELU·mul", "mm2", "sum, norms"],
            [(_m(("(1 + ", ""), ("k", "i"), (")", ""), ("d", "i")), (1 + _K) * _D, 0, 1, 1),
             (_m(("4", ""), ("k", "i"), ("f", "i"), ("E", "_")), 4 * _K * _FE, 1, 2, 1),
             (_m(("2", ""), ("k", "i"), ("f", "i"), ("E", "_")), 2 * _K * _FE, 2, 3, 1),
             (_m(("2", ""), ("k", "i"), ("d", "i")), 2 * _K * _D, 3, 4, 1)]),
}
TRAFFIC_LABEL = {
    "attn": "Attention: six kernels in order above HBM; each of six tensors is written by one kernel and read by the next; the keys and values are read by the cache store, and attention reads them back through the KV cache",
    "dense": "Dense MLP: five kernels in order above HBM; each of four tensors is written by one kernel and read by the next",
    "exp": "Routed experts: five kernels in order above HBM; mm1 reads the input once per selected expert",
}
_TMAX = max(t[1] for _, ts in TRAFFIC.values() for t in ts)


def fig_traffic(block):
    """Each tensor is a round trip through HBM: a line leaves the kernel that writes it, runs along the tensor's
    bar in the HBM band and rises into the kernel that reads it."""
    kernels, tensors = TRAFFIC[block]
    W, P, KW, KH, ky = 640, 100, 88, 34, 22       # the same width and pitch for the three blocks
    KB = ky + KH
    BT, BY, BY2, BH = KB + 18, KB + 36, KB + 80, 8  # band top, bar centre in lanes 1 and 2, bar height
    lane2 = any(t[4] == 2 for t in tensors)
    BB = BY2 + 16 if lane2 else BY + 32
    H = BB + (58 if lane2 else 6)
    cx = lambda j: 10 + P / 2 + P * j          # kernel centres
    bx = lambda j: 10 + P * (j + 1)            # boundary between kernel j and kernel j + 1
    scale = (P - 12) / _TMAX
    serif = 'style="font-family:var(--bdr-font-body)"'
    flow = f'fill="none" stroke="{INK2}" stroke-width="1.3" stroke-linecap="round"'
    s = [arrow_defs(11, INK2, block), arrow_defs(12, MUT, block),
         f'<text x="10" y="13" font-size="12" fill="{MUT}">kernels, in execution order</text>',
         f'<rect x="10" y="{BT}" width="{P * len(kernels)}" height="{BB - BT}" rx="8" fill="{GREEN}" fill-opacity="0.07"/>',
         f'<text x="18" y="{BT + 15}" font-size="12" fill="{INK2}">HBM</text>']

    def kernel(x, y, name):
        return (f'<rect x="{x - KW / 2}" y="{y}" width="{KW}" height="{KH}" rx="6" fill="var(--bdr-surface)" stroke="{INK2}" stroke-width="1"/>'
                f'<text x="{x}" y="{y + 21}" text-anchor="middle" font-size="12" fill="{INK}">{fits(name, 12, KW - 6, "traffic " + block)}</text>')

    def bar(x, y, L):
        L = max(L, 6)
        return f'<rect x="{x - L / 2:.1f}" y="{y - BH / 2}" width="{L:.1f}" height="{BH}" rx="{BH / 2}" fill="{GREEN}"/>'

    for j, name in enumerate(kernels):
        s.append(kernel(cx(j), ky, name))
    r = 7  # corner radius of the round trip
    for label, moved, w, rd, lane in tensors:
        L = scale * moved
        if lane == 1:
            x = bx(w)
            a, b = x - 16, x + 16
            s.append(f'<path d="M{a},{KB} V{BY - r} Q{a},{BY} {a + r},{BY} H{b - r} Q{b},{BY} {b},{BY - r} V{KB + 3}" {flow} marker-end="url(#pa11-{block})"/>')
            s.append(bar(x, BY, L))
            s.append(f'<text x="{x}" y="{BY + 22}" text-anchor="middle" font-size="13" fill="{INK}" {serif}>{label}</text>')
            if block == "exp" and w == 0:  # mm1 gathers the input once per selected expert
                s.append(f'<text x="{b + 6}" y="{BY - 10}" font-size="13" fill="{INK}" {serif}>{_m(("×", ""), ("k", "i"))}</text>')
        else:  # the keys and values: written by norms and RoPE, read by the cache store under the band
            x = cx(w) + 12
            cy = BB + 14
            s.append(f'<path d="M{x},{KB} V{cy - 3}" {flow} marker-end="url(#pa11-{block})"/>')
            s.append(bar(x, BY2, L))
            s.append(f'<text x="{x - max(L, 6) / 2 - 8:.1f}" y="{BY2 + 5}" text-anchor="end" font-size="13" fill="{INK}" {serif}>{label}</text>')
            s.append(kernel(x, cy, "cache store"))
            # the cache store writes the KV cache, which attention (the next kernel) reads: dashed, outside the count
            xa = cx(w + 1) + 12
            ym = cy + KH / 2
            s.append(f'<path d="M{x + KW / 2},{ym} H{xa - 8} Q{xa},{ym} {xa},{ym - 8} V{KB + 3}" fill="none" stroke="{MUT}" '
                     f'stroke-dasharray="4 3" stroke-width="1.1" marker-end="url(#pa12-{block})"/>')
            s.append(f'<text x="{xa + 8}" y="{ym + 4}" font-size="12" fill="{MUT}">KV cache</text>')
    return svg(W, H, TRAFFIC_LABEL[block], "".join(s))


def fig_moe_eff():
    # complete efficiencies (Definition 7): complete roofline time of the experts per step (bin/roofline_complete.py,
    # routing law, launch counts of each kernel) over the expert path per pass of the dedicated runs (Table 4)
    rows = [("B = 8, C = 1k", 0.37, 0.43, "time −19%"), ("B = 32, C = 1k", 0.40, 0.54, "time −26%"),
            ("B = 32, C = 16k", 0.41, 0.55, "time −27%"), ("B = 64, C = 1k", 0.42, 0.58, "time −28%")]
    return dumbbell(rows, 0, 1, [0, 0.2, 0.4, 0.6, 0.8, 1], lambda v: f"{v:.2f}".rstrip("0").rstrip(".") if v in (0, 0.2, 0.4, 0.6, 0.8, 1) else f"{v:.2f}", [(0.90, "target 0.90")],
                    "experts: complete efficiency, vLLM's kernel (open) → moe_ws (filled)")


def fig_attn_eff():
    rows = [("B = 8, C = 16k", 335, 455, "step −8.2%"), ("B = 32, C = 16k", 320, 436, "step −6.4%"), ("B = 8, C = 64k", 330, 453, "step −18.0%")]
    return dumbbell(rows, 0, 800, [0, 100, 200, 300, 400, 500, 600, 700, 800], lambda v: f"{v:.0f}", [(650, "sustained ceiling 650")],
                    "global attention, TFLOP/s: FlashAttention 4 (open) → pair kernel (filled)")


def t_moe():
    return table("Table 4. The expert path with vLLM's kernel and with ours. These runs (three per kernel) are separate from those of Parts 4–7, so the efficiencies differ slightly from those of Part 7.",
                 ["TD point (B, C)", "expert path per pass (ms)", "complete efficiency", "TD step (ms)"],
                 [["(8, 1k)", "15.03 → 12.23 (−19%)", "0.37 → 0.43", "43.56 → 40.07 (−8.0%)"],
                  ["(32, 1k)", "46.60 → 34.26 (−26%)", "0.40 → 0.54", "158.75 → 147.81 (−6.9%)"],
                  ["(32, 16k)", "45.59 → 33.37 (−27%)", "0.41 → 0.55", "227.44 → 217.54 (−4.4%)"],
                  ["(64, 1k)", "85.78 → 61.61 (−28%)", "0.42 → 0.58", "326.30 → 299.23 (−8.3%)"]], fold="Figure 65")


def t_attn():
    return table("Table 4. Global attention with FlashAttention 4 and with the pair kernel, where the sustained ceiling is 650 TFLOP/s. At (32, 16k), the step of the pair kernel is 12 ms longer than the sum of its kernel times, probably because of noise on the host.",
                 ["TD point (B, C)", "FA4, page 64: TFLOP/s (fraction of ceiling)", "pair kernel, page 80: TFLOP/s (fraction of ceiling)", "TD step (ms)"],
                 [["(8, 16k)", "335 (0.52)", "455 (0.70)", "58.05 → 53.27 (−8.2%)"],
                  ["(32, 16k)", "320 (0.49)", "436 (0.67)", "222.37 → 208.24 (−6.4%)"],
                  ["(8, 64k)", "330 (0.51)", "453 (0.70)", "107.92 → 88.47 (−18.0%)"]], fold="Figure 68")


def t_recover(d):
    rec = d["recoverable"]["td"]
    names = dict(COMP + [("outside", "other kernels"), ("idle", "idle")])
    rows = []
    for B in d["Bs"]:
        r = [f"B = {B}"]
        for C in (1024, 65536):
            x = rec.get(f"{B},{C}")
            if not x:
                r.append("–")
                continue
            top = sorted(x.items(), key=lambda kv: -kv[1])[:2]
            r.append("; ".join(f"{names[c]} {100 * v:.1f}%" for c, v in top))
        rows.append(r)
    return table("Table 5. The two largest recoverable shares of TD's step after the rewrites: the recoverable time of Definition 7 as a share of the step.",
                 ["", "context 1k", "context 64k"], rows, fold="Figure 35")


# ---------------------------------------------------------------- figures that show what the tables list
def fig_prop1(d, C=1024):
    """Proposition 1 at independent and at measured routing against the measured gain, by batch (Table 3)."""
    p, g, Bs = d["prop1"]["fp8_empirical"]["pts"], d["gains"], [B for B in d["Bs"] if f"{B},{C}" in d["prop1"]["fp8_empirical"]["pts"]]
    W, H, ml, mr, mt, mb = 600, 300, 46, 182, 16, 44
    X = lambda i: ml + i * (W - ml - mr) / (len(Bs) - 1)
    ymax = 8
    Y = lambda v: H - mb - v / ymax * (H - mb - mt)
    s = []
    for v in range(0, ymax + 1, 2):
        s.append(f'<line x1="{ml}" y1="{Y(v):.1f}" x2="{W - mr}" y2="{Y(v):.1f}" stroke="{RULE}"/><text x="{ml - 7}" y="{Y(v) + 4:.1f}" text-anchor="end" font-size="12" fill="{MUT}">{v}</text>')
    s.append(f'<line x1="{ml}" y1="{Y(1):.1f}" x2="{W - mr}" y2="{Y(1):.1f}" stroke="{MUT}" stroke-dasharray="3 4"/><text x="{ml + 4}" y="{Y(1) + 14:.1f}" font-size="12" fill="{MUT}">parity, Γ = 1</text>')
    for i, B in enumerate(Bs):
        s.append(f'<text x="{X(i):.1f}" y="{H - mb + 16}" text-anchor="middle" font-size="12" fill="{MUT}">{B}</text>')
    s.append(f'<text x="{(ml + W - mr) / 2}" y="{H - 8}" text-anchor="middle" font-size="12" fill="{INK}">batch B, at context {kc(C)}</text>')
    s.append(f'<text x="13" y="{(mt + H - mb) / 2}" text-anchor="middle" font-size="12" fill="{INK}" transform="rotate(-90 13 {(mt + H - mb) / 2})">gain Γ</text>')
    series = [("Prop. 1, independent", [p[f"{B},{C}"]["gain_ind"] for B in Bs], MUT, ' stroke-dasharray="6 4"', 1.8),
              ("Prop. 1, measured routing", [p[f"{B},{C}"]["gain_meas"] for B in Bs], INK2, ' stroke-dasharray="2 3"', 2),
              ("measured gain", [g[f"{B},{C}"]["measured"] for B in Bs], MEAS, "", 2.6)]
    ends = spread([Y(vals[-1]) for _, vals, _, _, _ in series])
    for (name, vals, col, dash, sw), ye in zip(series, ends):
        pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(vals))
        s.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{sw}" stroke-linejoin="round"{dash}/>')
        for i, v in enumerate(vals):
            s.append(f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="3.2" fill="{col}"><title>{name}, B = {Bs[i]}: {v:.2f}</title></circle>')
        lab_col, bold = ("var(--bdr-ink-2)" if col == MUT else col), (' font-weight="600"' if col == MEAS else "")
        s.append(f'<text x="{W - mr + 10}" y="{ye + 4:.1f}" font-size="12" fill="{lab_col}"{bold}>{fits(name, 12, mr - 12, "prop1")}</text>')
    return svg(W, H, "Gain against batch at context 1k: Proposition 1 under independent routing, Proposition 1 at the measured routing, and the measured gain", "".join(s))


def cell_grid(rows, cols, val, fmtv, scale, col=TD, label_w=176, cw=52, ch=28, head=""):
    """A grid of values with one row per (key, name) of `rows` and one column per (key, name) of `cols`."""
    ml, mt = label_w, 30
    W, H = ml + cw * len(cols) + 6, mt + ch * len(rows) + 6
    s = [f'<text x="{ml - 8}" y="{mt - 10}" text-anchor="end" font-size="12" fill="{MUT}">{head}</text>']
    for j, (_, cn) in enumerate(cols):
        s.append(f'<text x="{ml + j * cw + cw / 2}" y="{mt - 10}" text-anchor="middle" font-size="12" fill="{MUT}">{cn}</text>')
    for i, (rk, rn) in enumerate(rows):
        y = mt + i * ch
        s.append(f'<text x="{ml - 8}" y="{y + ch / 2 + 4}" text-anchor="end" font-size="12" fill="{INK}">{fits(rn, 12, ml - 12, "grid")}</text>')
        for j, (ck, cn) in enumerate(cols):
            v, x = val(rk, ck), ml + j * cw
            if v is None:
                s.append(f'<rect x="{x + 1}" y="{y + 1}" width="{cw - 2}" height="{ch - 2}" rx="2" fill="{RULE}" fill-opacity="0.5"/><text x="{x + cw / 2}" y="{y + ch / 2 + 4}" text-anchor="middle" font-size="12" fill="{MUT}">–</text>')
                continue
            a = max(0.05, min(1, v / scale))
            txt = "var(--bdr-bg)" if a > 0.55 else INK
            s.append(f'<rect x="{x + 1}" y="{y + 1}" width="{cw - 2}" height="{ch - 2}" rx="2" fill="{col}" fill-opacity="{a:.2f}"><title>{rn}, {cn}: {fmtv(v)}</title></rect>'
                     f'<text x="{x + cw / 2}" y="{y + ch / 2 + 4}" text-anchor="middle" font-size="12" style="fill:{txt};font-weight:{600 if a > 0.55 else 400}">{fmtv(v)}</text>')
    return svg(W, H, head or "grid of values", "".join(s))


RECOVER_ROWS = [("experts", "experts"), ("dense", "dense GEMMs and router"), ("attnG", "global attention"), ("attnW", "window attention"),
                ("head", "head, sampler, self-cond."), ("outside", "other kernels"), ("idle", "idle")]


def fig_recover(d, C):
    """Recoverable share of TD's step by component and batch, at one context (Table 5 lists the two largest)."""
    rec = d["recoverable"]["td"]
    cols = [(B, f"B = {B}" if B == d["Bs"][0] else str(B)) for B in d["Bs"]]
    return cell_grid(RECOVER_ROWS, cols, lambda c, B: (rec.get(f"{B},{C}") or {}).get(c), lambda v: f"{100 * v:.0f}%", 0.2, label_w=190,
                     head=f"context {kc(C)}")


def fig_vs2(d):
    """TD's throughput with the new kernels over its throughput with vLLM's kernels (Table 4 gives the ranges)."""
    v = d["vs2"]["td"]
    g = {k: {"v": x["ratio"]} for k, x in v.items()}
    return heat({"gains": g, "Bs": d["Bs"], "Cs": d["Cs"]}, lambda r: r["v"], "new kernels / vLLM's kernels", 1,
                color=lambda x: (TD, min(1, max(0, x - 1) / 0.25)))


# ---------------------------------------------------------------- assembly
def blocks():
    d = json.loads(DATA.read_text())
    comp = json.loads((ROOT / "_roofline/complete-data.json").read_text())  # bin/roofline_complete.py
    d["recoverable"] = comp["recoverable"]  # Definition 7 under the complete roofline
    for k, r in d["gains"].items():
        r.update(comp["gains"].get(k, {}))
    sc_pred = gain_scale(d, ["pred", "measured"])
    cvd = canvas_data()  # Exercise 12
    sc_ratio = max(abs(math.log(r["pred_ratio"])) for r in d["gains"].values() if "pred_ratio" in r)
    sc4 = gain_scale(d, ["roof_ind_ds", "roof_ind", "roof", "measured"])
    m4 = lambda specs: '<div class="pfig-grid">' + "".join(f"<div>{heat(d, k, t, sc4)}</div>" for k, t in specs) + "</div>"
    out = {
        "decoders": fig("fig-decoders", "Figure 1", "In the same 15 passes, AR commits 15 tokens and TD commits a canvas of 256.",
                        "", fig_decoders(),
                        "A canvas of \\(b = 256\\) positions, \\(S = 14\\) denoising passes and one commit pass, so \\(15\\) passes per canvas and \\(\\TPF = b/(S+1) = 17.1\\) tokens per forward pass. "),
        "encdec": fig("fig-encdec", "Figure 2", "The causal encoder writes the KV cache, which the bidirectional decoder only reads.", "", fig_encdec(),
                      "An illustration of the inference in DiffusionGemma. The noise level \\(t\\) goes from 1 to 0 over the \\(S\\) denoising passes, in steps of \\(\\Delta t = 1/S\\), and \\(x_0\\) is the clean canvas. We briefly highlight the dependency of each step on the self-conditioning signal \\(s_t\\). We will discuss the role of self-conditioning in more detail when deriving rooflines. "),
        "map": fig("fig-map", "Figure 4 · interactive", "Parts 1–3 model the gain on paper, and Parts 4–7 measure it on one H200.", "", fig_map(),
                   "Each box links to its chapter."),
        "toy": fig("fig-toy", "Figure 5", "The gain is constant while TD is memory-bound, then falls as \\(1/B\\) and crosses 1 long before AR is compute-bound.", "", fig_toy(),
                   "The toy model with \\(b = 32\\), \\(\\omega = 10\\), \\(s_w = 2\\) and \\(\\calI^\\star = 206\\)."),
        "ladder": fig("fig-ladder", "Figure 3 · interactive", "The complete gain lies within a factor [[m:complete_within]] of the measured gain, against [[m:exact_within]] for the exact roofline gain.", "Choose a context; hover over or tap a batch to read the exact roofline gain, the complete gain and the two measured gains.",
                      '<div data-mfig="ladder" data-series="a,b,c,d"></div>',
                      "DiffusionGemma (TD) against Gemma 4 26B-A4B (AR) on one H200 with FP8 weights and BF16 KV cache. (a) is the exact roofline gain, with datasheet rates and independent routing (A3); (b) is the complete gain of Definition 6 (Part 6), with the launch counts of vLLM's kernels; (c) and (d), in magenta, are the gains measured in vLLM with its own kernels and with the new kernels of Part 7. Over the [[m:points]] measured points, (a) lies between 1/[[m:exact_lo_inv]] and [[m:exact_hi]] times (c), and (b) between [[m:complete_lo]] and [[m:complete_hi]] times (c). Logarithmic batch axis."),
        "roofline": fig("fig-eff-roofline", "Figure 20", "Empirical and datasheet rooflines.", "", fig_eff_roofline(d),
                        ""),
        "runs": fig("fig-eff-runs", "Figure 23", "Burst and sustained runs.", "", fig_run_protocol(),
                    ""),
        "clock": fig("fig-eff-clock", "Figure 24", "The lower clock explains only part of the gap between sustained GEMMs and the datasheet.", "", fig_gemm_clock(d),
                     ""),
        "launchfloor": fig("fig-eff-launch", "Figure 29", "The launch floor is most of AR's step at batch 1 and a small share of TD's.", "", fig_launch_floor(),
                           ""),
        "attnrate": fig("fig-eff-attnrate", "Figure 25", "The FlashAttention 4 letdown.", "", fig_attn_rate(d),
                        ""),
        "power": fig("fig-eff-power", "Figure 21", "Memory-bound runs keep the highest clock, while most GEMMs do not.", "", fig_power_clock(d),
                     ""),
        "engine": fig("fig-eff-engine", "Figure 22", "TD reaches the power cap at large batch, while AR stays below it.", "", fig_engine_power(d),
                      ""),
        "routing": fig("fig-eff-routing", "Figure 26 · interactive", "Both decoders touch fewer experts than independent, uniform routing predicts.", "",
                       '<div data-mfig="routing"></div>',
                       ""),
        "lorenz": fig("fig-eff-lorenz", "Figure 27 · interactive", "Selections concentrate on a few experts, far from uniform routing.", "Choose the batch and context.",
                      '<div data-mfig="lorenz"></div>',
                      ""),
        "ulaw": fig("fig-eff-ulaw", "Figure 28", "The law fitted on 16 AR points follows the other [[m:ar_points_other]] AR points and lies [[m:law_above]]% above TD's canvases.", "", fig_ulaw(),
                    ""),
        "terms": fig("fig-terms", "Figure 30 · interactive", "Overhead predominates for AR at low batch size.", "",
                     '<div data-mfig="terms"></div>',
                     ""),
        "gain_ladder": fig("fig-gain-ladder", "Figure 31 · interactive", "From Proposition 1 to measured gains.", "",
                           '<div data-mfig="gaingrid"></div>',
                           ""),
        "eager": fig("fig-eager", "Figure 16", "Difference between eager and CUDA graph modes.", "", fig_eager(),
                     ""),
        "stack": fig("fig-stack", "Figure 15", "roofscope overview.", "", fig_stack(),
                     'roofscope runs on the H100, H200 and B200, with vLLM 0.28 or SGLang 0.5.23 (<a href="https://arxiv.org/abs/2312.07104">Zheng et al., 2024</a>). TD runs with vLLM only, on the H100 and H200. The measurements of this blogpost use the H200 and vLLM 0.28.'),
        "labels": fig("fig-labels", "Figure 18", "Each graph-mode kernel takes the module of the eager kernel with the same key.", "", fig_labels(),
                      ""),
        "label_shares": fig("fig-label-shares", "Figure 19", "The labelling rule leaves almost no kernel time unmatched.", "", fig_label_shares(),
                            "Averages over the [[m:points_ar]] full-batch AR points and the [[m:points]] full-batch TD points with the new kernels (Part 7)."),
        "run": fig("fig-run", "Figure 17", "From prefill to timed window.", "", fig_run(),
                   ""),
        "sum_one": fig("fig-sum-one", "Exercise 8, Question 2", "\\(T_{\\mathrm{sum}}\\) exceeds \\(T_{\\mathrm{one}}\\) most, by about 1.5×, at \\(B \\approx 6\\), and equals it from \\(B \\approx 13\\).", "", fig_sum_one(),
                       "Ratio \\(T^\\TD_{\\mathrm{sum}}/T^\\TD_{\\mathrm{one}}\\) against the batch \\(B\\), from the four times of Question 2."),
        "sd_td": fig("fig-sd-td", "Exercise 11, Question 2 · interactive", "Comparing DiffusionGemma and DFlash2.", "", fig_sd_td(),
                     "Corollary 1 at a 1k context on an H200 in BF16, with the weights only, as in the hint of Question 2: \\(W(N)\\) for every pass, \\(\\calI^\\AR \\approx B/8\\) at large batch. TD wins at small batch (2.2 against 1.1 at \\(B = 1\\)); SD overtakes TD at \\(B \\approx 30\\) and reaches parity much later (760 against 110)."),
        "canvas_ridge": fig("fig-canvas-ridge", "Exercise 12", "The best canvas shrinks as the batch grows, and depends less on the batch at long context.", "", fig_canvas_ridge(cvd),
                            "Ridge canvas \\(b^\\circ\\), at which a denoising pass of DiffusionGemma reaches the H200's ridge point in BF16. The canvas does not depend on \\(\\delta\\). In hatched cells, TD does not fit in memory. Note that the ridge canvas \\(b^\\circ\\) might not be the only optimal canvas length, see the solution of Question 5."),
        "canvas_gain": fig("fig-canvas-gain", "Exercise 12 · interactive", "A larger \\(\\delta\\) raises the gain where \\(b^\\circ \\lt 256\\) and lowers it where \\(b^\\circ \\gt 256\\).", "", fig_canvas_gain(cvd),
                           "Roofline gain \\(\\Gamma^\\star\\) at the ridge canvas of Figure 49, with \\(\\omega(b^\\circ) = 15\\,(b^\\circ/256)^\\delta\\), at least 1, in the accounting of Figure 38."),
        "mla": fig("fig-mla", "Exercise 13", "Every query head reads the same cached row.", "", f'<div class="pfig-scroll">{fig_mla()}</div>',
                   ""),
        "fork": fig("fig-fork", "Exercise 14", "A shared system prompt forks early, spawning sub-agents can fork late.", "", fig_fork(),
                    ""),
        "parallelism": fig("fig-parallelism", "Exercise 15", "Sharding weights at a communication cost.", "", fig_parallelism(),
                           "We show two of the \\(P\\) GPUs under each scheme. The strip gives the share of the weights that a GPU holds (\\(1/P\\) of every matrix for TP, the non-expert weights and \\(E/P\\) experts for EP), and the middle shows what crosses NVLink in a decode pass."),
        "allreduce": fig("fig-allreduce", "Exercise 15, Question 3", "TP all-reduce sums partial outputs of the same token across all GPUs.", "", fig_allreduce(),
                         ""),
        "alltoall": fig("fig-alltoall", "Exercise 15, Question 5", "EP all-to-all routes each token to its chosen experts and returns the outputs.", "", fig_alltoall(),
                        ""),
        "tp_gain": fig("fig-tp-gain", "Exercise 15, Question 4", "TP communication lowers TD's gain.", "", fig_tp_gain(),
                       "Ratio \\(\\Gamma_\\comm/\\Gamma_\\ideal\\) against the total batch \\(B_\\tot\\), with the times of the solution of Question 4; it is below 1 at every batch."),
        "hw_bound": fig("fig-hw-bound", "Figure 57 · interactive", "Below the break-even ridge, TD's roofline gain is at most 1 at every batch (short context).", "", fig_hw_bound(),
                        "Short context, FP8 weights. A chip's ridge is its peak FP8 rate over the bandwidth of the memory that holds the weights."),
        "defects_waterfall": fig("fig-defects-waterfall", "Figure 58", "Step time of TD with each fix.", "", fig_defects_waterfall(d),
                                 "Only the last bar is measured. We obtain the other two by adding the time saved by each fix (Figures 60 and 61)."),
        "flags": fig("fig-flags", "Figure 59", "A CUDA graph replays the addresses it captured.", "", fig_flags(),
                     ""),
        "window": fig("fig-window", "Figure 60", "Window layers read the whole cache.", "", fig_window(),
                      ""),
        "sampler": fig("fig-sampler", "Figure 61", "The fused sampler sweeps each row of logits twice.", "", fig_sampler(),
                       "Logits read per canvas position in one denoising pass, and time of the sampler per pass at batch 16."),
        "chip": fig("fig-chip", "Figure 62", "The two kernels act on different levels of the memory.", "", fig_memory(), ""),
        "moe": fig("fig-moe", "Figure 63", "We fuse the activation and the sum with the two GEMMs.", "", fig_moe(),
                   ""),
        "interleave": fig("fig-interleave", "Figure 64", "Interleaving puts the gate and up values of a column in the same CTA.", "", fig_interleave(),
                   "Output columns of the first GEMM for one expert \\(e\\), where \\(g_e^{(j)}\\) and \\(u_e^{(j)}\\) denote the \\(j\\)-th blocks of 128 columns of \\(g_e\\) and \\(u_e\\) (Figure 63). Permuting the rows of the weights only permutes the output columns, so the activation is unchanged."),
        "pair": fig("fig-pair", "Figure 66", "The two CTAs of a pair only exchange their partial scores.", "", fig_pair(),
                    "Each CTA holds its tiles of \\(\\mathbf Q\\), \\(\\mathbf K\\) and \\(\\mathbf V\\) in shared memory, with \\(M_q = 128\\) queries and \\(M_k = 80\\) keys. The shapes are given in brackets. We omit the rescaling of \\(\\mathbf O_i\\) from one tile of keys to the next."),
        "smem": fig("fig-smem", "Figure 67", "With the exchange, 128 queries fit in an SM.", "", fig_smem(),
                    "Left: memory that a CTA needs on its SM at head dimension 512, in KB. The frames are the capacities of the SM. The elements of \\(\\mathbf O\\) take 4 bytes, the others 2 bytes. With the exchange, a CTA holds half of the columns of each matrix, and two buffers for the partial scores \\(\\mathbf Z\\). Right: rate of each kernel timed alone (batch 8, context 16k)."),
        "stock_breakdown": fig("fig-stock-breakdown", "Figure 33 · interactive", "Experts and vocabulary at short context, global attention at long context.", "Choose a view and a batch; hover over or tap a bar to read its components.",
                               '<div data-mfig="breakdown"></div>',
                               ""),
        "eta_stock": fig("fig-eta-stock", "Figure 32 · interactive", "Experts and global attention are below the complete roofline for TD.", "",
                         '<div data-mfig="etagrid" data-src="eta2c" data-roof="complete"></div>',
                         "Values above 1 mean the component beats its complete roofline, e.g., when a kernel runs above the sustained ceiling or below the uniform launch floor (see Figure 34)."),
        "eta_change": fig("fig-eta-change", "Figure 34", "The rewrites raise the efficiency of experts and global attention.", "", fig_eta_change(comp),
                          ""),
        "gain_kernels": fig("fig-gain-kernels", "Figure 35 · interactive", "With the new kernels, the complete gain is closer to the measured gain.", "",
                            '<div data-mfig="gaingrid" data-panels="kernels"></div>',
                            ""),
        "recover": fig("fig-recover", "Figure 36 · interactive", "Experts are still the main culprit.", "Choose a context and a batch.",
                       '<div data-mfig="recover"></div>',
                       ""),
        "traffic_attn": fig("fig-traffic-attn", "Attention",
                            "Attention moves \\(4d + h_\\ell(6n_q + 2\\kappa^{\\mathrm{p}}_\\ell n_{\\kv,\\ell} + 2\\kappa^{\\mathrm{c}}_\\ell n_{\\kv,\\ell})\\) elements per token.",
                            "", fig_traffic("attn"),
                            ""),
        "traffic_dense": fig("fig-traffic-dense", "Dense MLP",
                             "The dense MLP moves \\(4d + 6f_\\rmD\\) elements per token.",
                             "", fig_traffic("dense"), ""),
        "traffic_exp": fig("fig-traffic-exp", "Routed experts",
                           "The routed experts move \\((1 + 3k)d + 6kf_\\rmE\\) elements per token.",
                           "", fig_traffic("exp"),
                           ""),
        "moe_eff": fig("fig-moe-eff", "Figure 65", "Our expert kernel is closer to its roofline than vLLM's.", "",
                       fig_moe_eff(),
                       ""),
        "attn_eff": fig("fig-attn-eff", "Figure 68", "Global attention goes from 0.5 to 0.7 of its ceiling with the pair kernel.", "",
                        fig_attn_eff(),
                        "One run per point, with 64-token pages for FlashAttention 4 and 80-token pages for the pair kernel. The labels give the change in the step time of TD."),
        "t_stock": t_stock(d), "t_eta": t_eta(d, comp), "t_vs2": t_vs2(d),
        "t_moe": t_moe(), "t_attn": t_attn(), "t_recover": t_recover(d),
    }
    if FIT:
        raise SystemExit("labels do not fit:\n  " + "\n  ".join(FIT))
    return out


def numbers():
    """Values quoted in the text, for the checks in bin/build-roofline.py."""
    return json.loads(DATA.read_text())


if __name__ == "__main__":
    b = blocks()
    print({k: len(v) for k, v in b.items()})
