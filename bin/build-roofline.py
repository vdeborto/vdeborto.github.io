#!/usr/bin/env python3
"""Build the website version of the Decoding at the Ridge note (formerly Block Diffusion Rooflines).

Source of truth for the text, the cost model and the calculator: the private repo
~/code/diffusion-roofline (site/block-diffusion-rooflines.html). This script turns that standalone
page into a page of this Jekyll site, in the site's own layout and palette, and adds the
interactive figures kept in this repo:

  _roofline/figures.html        markup of the interactive figures, one <!-- fig:NAME --> block each
                                (main() below places each one at an anchor of the note's text)
  _roofline/cards.html          "more" panels of the TL;DR cards, one <!-- card:TITLE PREFIX --> block each
  _roofline/intros.html         opening paragraph of each chapter page
  bin/roofline_practice.py      figures and tables of the practice chapters (Parts 0, 4-7 and the appendices), from
                                _roofline/practice-data.json (exported by campaigns/book/export.py of roofscope-lab)
  assets/roofline/reading.js    contents rail, reading progress, the
                                steppers, the symbol key, the citation's copy button and the comment thread
  _roofline/symbols.txt         every symbol of the book, once: bin/roofline_symbols.py makes the Symbols
                                page (the last one) and the list of the symbol key from it
Every AR quantity in the math (I^{\\mathrm{AR}}, W^{\\mathrm{AR}}, F^{\\mathrm{AR}}_{...}, B^{\\mathrm{AR}}_\\star, ...) is wrapped in
\\class{mj-ar}{...} and every TD quantity in \\class{mj-td}{...}, so that it takes the figures' colours.
  assets/roofline/theme.css     the note's colour and font tokens mapped to the site's palette,
                                layout overrides, and the figures' styles (hand-written)
  assets/roofline/figures.js    the interactive figures (hand-written; reads window.BDModel / BDR)
  assets/roofline/mathjax.js    restricts the site's MathJax to \\( \\) and \\[ \\] on this page

Generated (do not edit by hand; rerun this script):
  assets/roofline/note.css      the note's own CSS, scoped under .bdr, tokens renamed --bdr-*
  assets/roofline/note.js       the note's cost model, figures and calculator
  assets/roofline/symbols.js    the symbol key's list, from _roofline/symbols.txt
  notes/block-diffusion-rooflines/index.html          the book's first page: introduction
                                                               and contents
  notes/block-diffusion-rooflines/<chapter>/index.html one page per section of the note

No measured number is typed: the text files hold marks, [[m:NAME]], which bin/roofline_numbers.py fills from the
data of the current campaign. The build stops on an unknown mark, and when the data contradict a statement of the text
(roofline_numbers.claims); ROOFLINE_PREVIEW=1 builds anyway, to look at the pages of a new campaign before the text is
corrected. bin/update-roofline-numbers recomputes the data and reports what changes.

The note is published as a short book: CHAPTERS below maps each section of the source to a page,
with "Part N of" and previous / next links, a contents rail listing every chapter, and links
between chapters rewritten to the right page. Old single-page links (#prop1, ?B=64) are
forwarded by the first page to the chapter that now holds the anchor.

The first page ends with its BibTeX citation (cite_block) and every chapter with a comment thread
(comments_block): giscus, one GitHub Discussion per chapter in the repository named by GISCUS. It
needs Discussions enabled there and the giscus app installed on it (https://github.com/apps/giscus).

The book is public since 31 December 2026: linked from the main page (_news/) and in the sitemap. Its
address before that, notes/<OLD_SLUG>/, holds one page per chapter that forwards here, and so do the
short addresses /ridge/<chapter>/, /ridge/pdf/ and /ridge/roofscope/ (short_page). Usage:
    python3 -I bin/build-roofline.py      (exit 1 if an anchor is missing)
then preview, commit and push.
"""
import hashlib
import html
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mdlite  # Markdown on top of the HTML of the text files (bin/mdlite.py)  # noqa: E402
import roofline_numbers  # the measured numbers, [[m:NAME]] in the text files  # noqa: E402

SRC = Path.home() / "code/diffusion-roofline/site/block-diffusion-rooflines.html"
ROOT = Path(__file__).resolve().parent.parent
SLUG = "block-diffusion-rooflines"
OLD_SLUG = "block-diffusion-rooflines-6f924020"  # the address until 31 December 2026: its pages forward here
SHORT = "/ridge/"  # short addresses for posts: /ridge/<chapter>/ forwards to the chapter
BOOK = ROOT / "notes" / SLUG
BASE = f"/notes/{SLUG}/"
TITLE = "Decoding at the Ridge"
DESCRIPTION = "when block text diffusion beats autoregressive decoding · a blogpost on its inference cost"
# Short addresses that lead outside the chapters: name -> (target, title, description, preview image, its height).
SHORT_EXTRA = {
    "pdf": ("/assets/pdf/decoding-at-the-ridge.pdf", f"{TITLE} (PDF)", f"The PDF of {TITLE}: {DESCRIPTION}", "/assets/roofline/og.png", 630),
    "roofscope": ("https://github.com/vdeborto/roofscope", "roofscope", "Roofline-based time accounting of LLM inference",
                  "https://opengraph.githubassets.com/1/vdeborto/roofscope", 600),
}
# (page slug, part number, title, source element id, one-line description); "" is the first page.
CHAPTERS = [
    ("", "0", "Introduction", "intro", "why the question matters, the mental model, rooflines and gains, the measurement setting and how the blogpost is organised."),
    ("summary", "", "Summary", "tldr", "the main formula, four takeaways, the three possible regimes, and the hyperparameters that move the gain."),
    ("toy-model", "1", "A toy model", "toy", "the throughput gain of a dense model at short context, and its three regimes."),
    ("setup-and-gain", "2", "Setup and the gain", "setup", "notation, costs, intensities and penalties; Proposition 1, the neglected effects, which side wins and the best batch, and the split of each intensity into a linear part and an attention part."),
    ("weights-and-cache", "3", "Weights and cache", "linear", "the expert and linear penalties and the gain when the linear layers dominate; dense, windowed and sparse attention, the selection penalty as the twin of the expert penalty, and the gain when attention dominates; the batch that saturates compute at any context."),
    ("measuring-a-step", "4", "Measuring a step", "stack", "the roofscope harness, and how every kernel of a CUDA-graphed step is timed and attributed to a component."),
    ("measured-inputs", "5", "Measured inputs", "effective", "the rates one H200 sustains, the experts each decoder touches, an exponential–effective-canvas law for them, and the launch floor and launches of a step."),
    ("complete-roofline", "6", "The complete roofline", "gainbound", "the complete roofline of a step, its gain, and how each effect missing from Proposition 1 changes the error."),
    ("optimised-kernels", "7", "Optimised kernels", "kernelwork", "two kernel rewrites for TD, chosen and assessed against the rooflines."),
    ("calculator", "8", "Throughput calculator", "whole", "a calculator of the complete roofline for any accelerator, model and generation."),
    ("core-exercises", "9", "Core exercises", "examples", "nine exercises with folded solutions on the gain along the batch, memory, the canvas length and long context (Parts 2 and 3)."),
    ("further-exercises", "10", "Further exercises", "extensions", "eight exercises on serving (shared prefixes, speculative decoding, the Pareto frontier, several GPUs) and on the cost model (vocabulary matrix, components, activations, routing law)."),
    ("conclusion", "", "Conclusion", "conclusion", "where TD wins, how sparsity and serving engineering change the roofline gain, what inference hardware changes, a cheat sheet and further reading."),
    ("symbols", "A", "Symbols", "symbols", "the main symbols, their meaning and where they are defined."),  # made by add_symbols
    ("engine-defects", "B", "Engine defects", "defects", "three defects of the stock engine, fixed in every measurement."),
    ("kernel-design", "C", "Kernel design", "kerneldesign", "how the two kernels of Part 7 work, and how fast they are."),
]
# Pages renamed on 2026-12-23 to match their titles: the old address forwards to the new one, query and anchor kept.
RENAMED = {
    "setup": "setup-and-gain",
    "linear": "weights-and-cache",
    "stack": "measuring-a-step",
    "effective": "measured-inputs",
    "bound": "complete-roofline",
    "kernels": "optimised-kernels",
    "examples": "core-exercises",
    "extensions": "further-exercises",
    "defects": "engine-defects",
}
# Citation, and the comment threads (ids from https://giscus.app for the repository and category).
CITATION = True  # the BibTeX citation at the end of the first page
AUTHOR = ("De Bortoli", "Valentin")
YEAR = "2026"
SITE = "https://vdeborto.github.io"
GISCUS = {"repo": "vdeborto/vdeborto.github.io", "repo-id": "MDEwOlJlcG9zaXRvcnkxMTY1OTk1ODA=",
          "category": "Announcements", "category-id": "DIC_kwDOBvMrHM4DLMnm"}
ASSETS = ROOT / "assets/roofline"
FIGS = ROOT / "_roofline/figures.html"
CARDS = ROOT / "_roofline/cards.html"
INTROS = ROOT / "_roofline/intros.html"

# Note tokens that do not exist on the site; --ink, --rule and --accent are the site's own.
TOKENS = ["ink-2", "bg", "surface", "muted", "accent-soft", "ar", "td", "critical", "div-neg", "div-mid",
          "div-pos", "int-mem", "int-comp", "font-body", "font-ui", "font-mono", "s3", "s4"]
TOKEN_RE = re.compile(r"--(" + "|".join(re.escape(t) for t in sorted(TOKENS, key=len, reverse=True)) + r")(?![\w-])")
# Class names that the site's CSS (Tailwind, al-folio) also defines.
CLASSES = {"card": "bdr-card", "col": "bdr-col", "outline": "bdr-outline", "title": "bdr-title", "toc": "bdr-toc"}

problems = []


def need(text, old, what):
    n = text.count(old)
    if n != 1:
        problems.append(f"{what}: expected 1 occurrence, found {n}: {old[:90]!r}")
    return n == 1


def sub_once(text, old, new, what):
    return text.replace(old, new) if need(text, old, what) else text


def place_figures(body, figs):
    """Replace each <!-- figure:NAME --> line of the text by figure NAME of _roofline/figures.html;
    every figure is placed exactly once. A figure whose numbers are in a folded table goes before
    the fold, so that it is shown."""
    used = []
    def put(m):
        name = m.group(1)
        if name not in figs:
            problems.append(f"figure {name!r}: no such block in _roofline/figures.html")
            return m.group(0)
        used.append(name)
        return figs[name]
    body = re.sub(r"[ \t]*<!-- figure:([\w-]+) -->\n?", put, body)
    for name in sorted(set(figs) - set(used)):  # taken out of the text: kept, not shown
        print(f"note: figure {name!r} of _roofline/figures.html is not placed; it is not shown (add <!-- figure:{name} --> to put it back)",
              file=sys.stderr)
    for name in sorted({n for n in used if used.count(n) > 1}):
        problems.append(f"figure {name!r} is placed {used.count(name)} times")
    return body


def rename_tokens(s):
    return TOKEN_RE.sub(lambda m: "--bdr-" + m.group(1), s)


def rename_class_attr(s):
    def fix(m):
        return m.group(1) + " ".join(CLASSES.get(c, c) for c in m.group(2).split(" ")) + m.group(3)
    return re.sub(r'(class=\\?")([^"$\\]*)(\\?")', fix, s)


# ---------------------------------------------------------------- CSS
DROP_SEL = re.compile(r"^(html|body|\*|h1|h2|h3|p|a|:root.*|html.*)$|\.rail|\.topnav|\.layout\b|\.progress|\.theme-btn"
                      r"|\.to-top|\.main\b|\.page\b|\.eyebrow|\.hero h1")


def css_blocks(css):
    """Split CSS into (prelude, body) pairs at the top level."""
    out, i = [], 0
    while True:
        j = css.find("{", i)
        if j < 0:
            break
        depth, k = 1, j + 1
        while depth:
            depth += {"{": 1, "}": -1}.get(css[k], 0)
            k += 1
        out.append((css[i:j].strip(), css[j + 1:k - 1]))
        i = k
    return out


def scope_css(css):
    res = []
    for pre, body in css_blocks(css):
        if pre.startswith("@media print"):
            continue
        if pre.startswith("@media"):
            inner = scope_css(body)
            if inner.strip():
                res.append(f"{pre} {{\n{inner}}}")
            continue
        keep = []
        for sel in (s.strip() for s in pre.split(",")):
            if DROP_SEL.search(sel):
                continue
            for old, new in CLASSES.items():
                sel = re.sub(r"\." + old + r"(?![\w-])", "." + new, sel)
            keep.append(".bdr " + sel)
        if keep:
            res.append(", ".join(keep) + " {" + rename_tokens(body) + "}")
    return "\n".join(res) + "\n"


# ---------------------------------------------------------------- measured numbers
def read_text(path):
    """A text file with its measured numbers filled in."""
    return fill(path.read_text(), path.name)


def fill(text, where):
    unknown = []
    text = roofline_numbers.fill(text, unknown=unknown)
    problems.extend(f"{where}: unknown number {m}" for m in dict.fromkeys(unknown))
    return text


def check_claims():
    """The statements of the text that depend on the data hold for the current campaign."""
    for place, statement, holds, seen in roofline_numbers.claims():
        if not holds:
            note = f"the data contradict {place}: \u201c{statement}\u201d ({seen}); rewrite the passage"
            if os.environ.get("ROOFLINE_PREVIEW"):
                print("note:", note, file=sys.stderr)
            else:
                problems.append(note)


# ---------------------------------------------------------------- figures markup
def figures():
    text = read_text(FIGS)
    blocks = re.split(r"<!-- fig:([\w-]+) -->\n", text)
    return {blocks[i]: mdlite.render(blocks[i + 1].rstrip()) + "\n" for i in range(1, len(blocks), 2)}


def add_cards(body):
    """Insert each card's "more" panel just before the card's closing tag."""
    blocks = re.split(r"<!-- card:(.+?) -->\n", read_text(CARDS))
    for i in range(1, len(blocks), 2):
        prefix, more = blocks[i], mdlite.render(blocks[i + 1].rstrip())
        pat = re.compile(r'(<div class="card[^"]*"><div class="card-k">' + re.escape(prefix) + r'.*?</p>)(</div>)', re.S)
        body, n = pat.subn(lambda m: m.group(1) + "\n" + more + "\n" + m.group(2), body, count=1)
        if n != 1:
            problems.append(f"card {prefix!r} not found")
    return body


# An AR or TD quantity in TeX: a letter or macro, optional ^\star, then _{\mathrm{AR}} or ^{\mathrm{AR}}
# (or the \AR/\TD macros, or the older _{AR}) with an optional subscript (same for TD).
_TOK = r"(?:\\bar\\[a-zA-Z]+|\\mathcal\{[A-Za-z]\}|\\[a-zA-Z]+|[A-Za-z])(?:\^\\star)?"  # \bar\tau^{TD} is coloured whole
_SUB = r"(?:_\{(?:[^{}]|\{[^{}]*\})*\}|_\\[A-Za-z]+|_[A-Za-z0-9])"
_SIDE_SUB = r"(?:_\{(?:\\mathrm\{(AR|TD)\}|\\?(AR|TD))\}|_\\(AR|TD)(?![A-Za-z]))"
_SIDE_SUP = r"(?:\^\{(?:\\mathrm\{(AR|TD)\}|\\?(AR|TD))\}|\^\\(AR|TD)(?![A-Za-z]))"
_SUP = r"(?:\^\{(?:[^{}]|\{[^{}]*\})*\}|\^\\[A-Za-z]+|\^[A-Za-z0-9])"
QTY = re.compile(_TOK + r"(?:" + _SUP + r"?" + _SIDE_SUB + _SUP + r"?|" + _SUB + r"?" + _SIDE_SUP + _SUB + r"?)")
MATH = re.compile(r"\\\((.*?)\\\)|\\\[(.*?)\\\]", re.S)


def color_math(body):
    def qty(m):
        side = next(g for g in m.groups() if g).lower()
        return f"\\class{{mj-{side}}}{{{m.group(0)}}}"
    def seg(m):
        return QTY.sub(qty, m.group(0))
    return MATH.sub(seg, body)


def link_takeaways(body):
    """Each of the four takeaways ends with a link to the figure that shows it, written in the text
    as [Try it in Figure N](#fig-ID); the build only styles it (class tk-fig). A takeaway may have none;
    the numbers are checked against the figures after numbering."""
    m = re.search(r'<div class="takeaways">.*?</ol>', body, re.S)
    if not m:
        problems.append("takeaways block not found")
        return body
    blk = re.sub(r'<a href="(#fig-[\w-]+)">(Try it in )', r'<a class="tk-fig" href="\1">\2', m.group(0))
    return body.replace(m.group(0), blk)


def repeat_data_table(body):
    """Part 10 repeats Part 9's "Numbers and rules" table where the note writes <!-- table:ex-data -->. The copy is
    generated from the one source table, keeps no ids and is captioned "Table 3 (from Part 9)", so the numbering check
    and the figure and table anchors only see the original."""
    m = re.search(r'<h3 id="ex-data">Numbers and rules</h3>\s*(<div class="table-wrap"><table>.*?</table></div>)', body, re.S)
    if not m:
        if "<!-- table:ex-data -->" in body:
            problems.append("table:ex-data placeholder without the Part 9 table")
        return body
    table = re.sub(r'\s+id="[^"]*"', "", m.group(1))
    table, k = re.subn(r"<caption>Table (\d+)\.", r"<caption>Table \1 (from Part 9).", table, count=1)
    if not k:
        problems.append("Part 9 table has no 'Table N.' caption")
        return body
    return re.sub(r"[ \t]*<!-- table:ex-data -->\n?",
                  lambda _: '  <h3 id="ex-data-ext">Numbers and rules</h3>\n  ' + table + "\n", body)


LEVELS = {"easy": 1, "medium": 2, "hard": 3}
CHILLI = ('<path class="sp-b" d="M4.6 9.2C4.4 16 10.4 21.6 20.9 20.6C21.9 20.5 22 19.4 21.1 19.1C16 17.3 14.6 13.4 13.7 9.3C12.9 5.9 4.8 5.6 4.6 9.2Z"/>'
          '<path class="sp-h" d="M7.3 11.4C7.8 14 9.4 16 11.6 17.3"/>'
          '<path class="sp-c" d="M4.2 9.3C4 5.2 13.6 4.6 14.2 9.2C12.8 8.2 11.9 8.4 11 9.4C10 8.2 8.6 8.2 7.6 9.5C6.7 8.5 5.5 8.4 4.2 9.3Z"/>'
          '<path class="sp-s" d="M9 6C8.8 4 9.6 2.7 11.4 2.2"/>')


def spice(level):
    """The difficulty of an exercise: one to three chillies out of three, then the word."""
    n = LEVELS[level]
    pods = "".join(f'<g transform="translate({23 * i} 0)"{"" if i < n else " class=" + chr(34) + "sp-off" + chr(34)}>{CHILLI}</g>' for i in range(3))
    return (f'<span class="spice" data-n="{n}" title="Difficulty: {level}"><svg viewBox="0 0 70 24" aria-hidden="true">{pods}</svg>'
            f'<span class="sr-only">Difficulty: </span>{level}</span>')


def add_spice(body):
    """Each exercise states its difficulty on its "Part N" line, <p class="ex-part" data-level="easy|medium|hard">: the
    chillies go before that line, outside the paragraph, so that the site editor still finds the line in the note."""
    for m in re.finditer(r'<h4 class="ex-title"[^>]*>([^<]*)</h4>\s*(<p class="ex-part"[^>]*>)?', body):
        lv = re.search(r'data-level="([^"]*)"', m.group(2) or "")
        if not lv or lv.group(1) not in LEVELS:
            problems.append(f'{m.group(1)}: no difficulty; its next line should start <p class="ex-part" data-level="easy|medium|hard">')
    return re.sub(r'<p class="ex-part" data-level="(easy|medium|hard)">(.*?)</p>',
                  lambda m: f'<div class="ex-meta">{spice(m.group(1))}<p class="ex-part">{m.group(2)}</p></div>', body, flags=re.S)


def add_practice(body):
    """Figures and tables of the practice chapters (Parts 0, 4-7 and the appendices): each <!-- pfig:NAME --> in the
    note is replaced by bin/roofline_practice.py's block NAME."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import roofline_practice
    blocks = {name: fill(text, f"roofline_practice.py, {name}") for name, text in roofline_practice.blocks().items()}
    used = set()
    def put(m):
        name = m.group(1)
        if name not in blocks:
            problems.append(f"practice figure {name!r} unknown")
            return m.group(0)
        used.add(name)
        return blocks[name]
    body = re.sub(r"[ \t]*<!-- pfig:([\w-]+) -->\n?", put, body)
    for name in sorted(set(blocks) - used):  # taken out of the text (the editor's "Remove from the book"): kept, not shown
        print(f"note: practice figure or table {name!r} is not placed; it is not shown (write <!-- pfig:{name} --> to put it back)",
              file=sys.stderr)
    return body


def add_code(body):
    """Code cards (Parts 4-7 and the appendices): each <!-- code:NAME --> in the note is replaced by
    bin/roofline_code.py's card NAME, an excerpt of the roofscope library."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import roofline_code
    blocks = roofline_code.blocks()
    used = set()
    def put(m):
        name = m.group(1)
        if name not in blocks:
            problems.append(f"code card {name!r} unknown")
            return m.group(0)
        used.add(name)
        return blocks[name]
    body = re.sub(r"[ \t]*<!-- code:([\w-]+) -->\n?", put, body)
    for name in sorted(set(blocks) - used):  # taken out of the text (the editor's "Remove from the book"): kept, not shown
        print(f"note: code card {name!r} is not placed; it is not shown (write <!-- code:{name} --> to put it back, "
              f"or delete its entry in bin/roofline_code.py when convenient)", file=sys.stderr)
    return body



def add_symbols(body):
    """The Symbols chapter and the symbol key's list, both from _roofline/symbols.txt
    (bin/roofline_symbols.py). The chapter goes after the last section of the note. Each symbol
    names where it is defined; a formula of that part, or of that statement and the text up to the
    next statement, has to use it. When it no longer does (a formula was deleted or moved), the page
    lists the symbol where a formula first uses it, in reading order, and the build prints a note to
    update symbols.txt: an edit never fails because of the symbol list."""
    import roofline_symbols
    intro, groups, entries, bad = roofline_symbols.load()
    problems.extend(bad)
    if bad:
        return body
    outputs[ASSETS / "symbols.js"] = roofline_symbols.key_js(entries, color_math)
    sections = {m.group(1): m.group(0) for m in re.finditer(r'<section class="[^"]*" id="([\w-]+)">.*?\n</section>', body, re.S)}
    parts = {c[1]: sections.get(c[3], "") for c in CHAPTERS}
    unnumbered = {c[2]: c[3] for c in CHAPTERS if not c[1]}  # "in: Conclusion"
    tags = [(m.start(), m.group(1)) for m in re.finditer(r'<span class="tag">((?:Proposition|Definition|Corollary|Remark|Lemma) \d+)</span>', body)]
    spans = {m.group(1): (m.start(), m.end()) for m in re.finditer(r'<section class="[^"]*" id="([\w-]+)">.*?\n</section>', body, re.S)}

    def region(k):  # the statement tags[k] and the text up to the next statement or the section's end
        start = tags[k][0]
        return body[start:min([p for p, _ in tags if p > start] + [body.find("\n</section>", start)])]

    def first_use(e):  # the first statement, else the first Part, whose formulas use the symbol
        for c in CHAPTERS:
            if not c[1].isdigit() or c[3] not in spans:
                continue
            a, b = spans[c[3]]
            for k, (p, t) in enumerate(tags):
                if a <= p < b and roofline_symbols.uses(e, region(k)):
                    return t
            if roofline_symbols.uses(e, body[a:b]):
                return f"Part {c[1]}"
        return None

    for e in entries:
        ref = e.get("in")
        if not ref:
            continue
        m = re.fullmatch(r"(?:Part|Appendix) (\w+)", ref)
        if m:
            where = parts.get(m.group(1))
        elif ref in unnumbered:
            where = sections.get(unnumbered[ref])
        else:
            at = [k for k, (_, t) in enumerate(tags) if t == ref]
            where = None
            if len(at) == 1:
                start = tags[at[0]][0]
                stop = min([p for p, _ in tags if p > start] + [body.find("\n</section>", start)])
                where = body[start:stop]
        if where is None or not roofline_symbols.uses(e, where):
            new = first_use(e)
            why = "no such place" if where is None else "no formula there uses it"
            if new:
                e["in"] = new
                print(f"note: symbols.txt line {e['line']} ({e['sym']}): {ref}: {why}; listed under {new} instead (update symbols.txt)", file=sys.stderr)
            else:
                print(f"note: symbols.txt line {e['line']} ({e['sym']}): {ref}: {why}, and no formula uses it any more (remove the entry?)", file=sys.stderr)
    for e in entries:  # the Introduction is not numbered
        if e.get("in") == "Part 0":
            e["in"] = '<a class="xref" href="#intro">Introduction</a>'
        elif e.get("in") in unnumbered:
            e["in"] = f'<a class="xref" href="#{unnumbered[e["in"]]}">{e["in"]}</a>'
    return body.rstrip() + "\n\n" + roofline_symbols.section(intro, groups, entries) + "\n"


# Every output, written at the end and only where it changed: Jekyll then regenerates the site once
# per build, not once for the first files and again for the rest.
outputs = {}


ASSET = re.compile(r'((?:src|href)="/assets/roofline/([\w.-]+\.(?:js|css)))"')


def asset_versions():
    """Tag every /assets/roofline/ link of the pages with a hash of the file (?v=...), so that a browser
    loads the new file after a change instead of its cached copy (GitHub Pages lets it keep one 10 min)."""
    def ver(m):
        path = ROOT / "assets" / "roofline" / m.group(2)
        text = outputs.get(path)
        if text is None:
            text = path.read_text()
        return f'{m.group(1)}?v={hashlib.sha1(text.encode()).hexdigest()[:10]}"'
    for path, text in outputs.items():
        if path.suffix == ".html" and BOOK in path.parents:
            outputs[path] = ASSET.sub(ver, text)


def write_outputs():
    asset_versions()
    changed = 0
    for path, text in outputs.items():
        try:
            if path.read_text() == text:
                continue
        except OSError:
            pass
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        changed += 1
    return changed


def main():
    src = read_text(SRC)
    check_claims()
    figs = figures()

    # CSS
    css = src[src.index("<style>") + 7: src.index("</style>")]
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    outputs[ASSETS / "note.css"] = "/* Generated by bin/build-roofline.py from the diffusion-roofline note. Do not edit. */\n" + scope_css(css)

    # HTML body of the note
    body = src[src.index('<main class="main">') + len('<main class="main">'): src.index("</main>")]
    body = re.sub(r'\s*<div class="eyebrow">.*?</div>', "", body, count=1)
    body = re.sub(r"\s*<h1>.*?</h1>", "", body, count=1)
    body = mdlite.render(body)
    # Interactive figures, in reading order. Figure numbers follow the page.
    # Each figure of _roofline/figures.html goes where the text has its <!-- figure:NAME --> line.
    body = place_figures(body, figs)
    body = link_takeaways(body)
    body = sub_once(body, "<figcaption>Figure 3.", "<figcaption>Figure 14.", "Figure 14 caption")
    body = card_legacy_figures(body)
    body = repeat_data_table(body)
    body = add_spice(body)
    body = add_practice(body)
    body = add_code(body)
    body = add_cards(body)
    body = add_symbols(body)
    body = sub_once(body, '  <div class="takeaways">', '  <p class="math-key">In the equations, <span class="q-ar">AR quantities are in blue</span> and <span class="q-td">TD quantities in orange</span>, as in the figures.</p>\n  <div class="takeaways">', "math key anchor")
    body = color_math(body)
    body = rename_class_attr(rename_tokens(body))

    # JS: the cost model, the note's figures and the calculator
    tail = src[src.index("</main>"):]
    scripts = re.findall(r"<script>(.*?)</script>", tail, re.S)
    if len(scripts) != 2:
        problems.append(f"expected 2 scripts after </main>, found {len(scripts)}")
    js = "\n".join(scripts)
    js = sub_once(js, "    initTheme();\n", "", "initTheme call")
    js = sub_once(js, "    initRail();\n", "", "initRail call")
    js = sub_once(js, ".box[id] > .title, section.wide[id] > .col > h2", ".box[id] > .bdr-title, section.wide[id] > .bdr-col > h2", "anchor selector")
    js = sub_once(js, "  init();\n})();", "  window.BDR = { HW, HWBYID, REF, LAW, omega, fmt, comma, kTok, css, model };\n  init();\n})();", "expose internals")
    # Each page holds one chapter: a missing element is a detached stand-in, the maps and charts
    # skip elements that are not on the page, and the calculator is wired only where it is.
    js = sub_once(js, "  const $ = (id) => document.getElementById(id);\n",
                  "  const GHOST = {}; // stand-ins for elements that live on another page of the book\n"
                  "  const $ = (id) => document.getElementById(id) || GHOST[id] || (GHOST[id] = document.createElement('div'));\n", "$ helper")
    for fn in ("lineChart", "regimeMap", "bstarChart"):
        js, n = re.subn(r"(  function " + fn + r"\(el\b[^)]*\) \{\n)", r"\1    if (!el.isConnected) return;\n", js)
        if n != 1:
            problems.append(f"chart function {fn}: found {n}")
    js = sub_once(js, "  function init() {\n", """  function init() {
    if (!document.getElementById('calc')) {
      initTabs(); initAnchors(); staticFigures(); initPrint();
      matchMedia('(prefers-color-scheme: dark)').addEventListener('change', staticFigures);
      new MutationObserver(staticFigures).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
      const land = () => { const t = location.hash && document.getElementById(decodeURIComponent(location.hash.slice(1))); if (t) t.scrollIntoView({ behavior: 'instant' }); };
      // MathJax loads after this script: wait for it, and leave the page alone once the reader has moved it
      let moved = false;
      ['wheel', 'touchmove', 'keydown', 'pointerdown'].forEach((e) => addEventListener(e, () => { moved = true; }, { once: true, passive: true }));
      addEventListener('load', () => { if (window.MathJax && MathJax.startup && MathJax.startup.promise) MathJax.startup.promise.then(() => setTimeout(() => { if (!moved) land(); }, 50)); });
      return;
    }
""", "init guard")
    js = rename_class_attr(rename_tokens(js))
    outputs[ASSETS / "note.js"] = "// Generated by bin/build-roofline.py from the diffusion-roofline note. Do not edit.\n" + js
    # A syntax error would only show up in the site's minifier (Jekyll keeps serving the old script): check it here.
    import shutil, subprocess, tempfile
    if shutil.which("node"):
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tmp:
            tmp.write(js)
        chk = subprocess.run(["node", "--check", tmp.name], capture_output=True, text=True)
        Path(tmp.name).unlink()
        if chk.returncode:
            problems.append("note.js does not parse: " + chk.stderr.strip().splitlines()[-1] if chk.stderr.strip() else "note.js does not parse")

    for leak in ("diffusion-roofline", "vendor/", 'href="index.html"'):
        if leak in body:
            problems.append(f"page still contains {leak!r}")

    if problems:
        for p in problems:
            print("PROBLEM:", p)
        return 1
    pages = split_book(body)
    # An exercise figure of bin/roofline_practice.py is labelled by its question: it takes the number
    # after the figure before it (bin/renumber-figures.py makes room).
    last = [0]
    def kick(m):
        f = re.match(r"Figure (\d+)", m.group(2))
        last[0] = int(f.group(1)) if f else last[0] + 1
        return m.group(0) if f else f"{m.group(1)}Figure {last[0]}{' · interactive' if 'interactive' in m.group(2) else ''}</div>"
    for ch in CHAPTERS:
        if ch[0] in pages:
            pages[ch[0]] = re.sub(r'(<div class="fig-k">)([^<]*)</div>', kick, pages[ch[0]])
    # Figures and tables are numbered in reading order: 1, 2, 3, ... across the chapters.
    for kind, rx in (("Figure", r'(?:<div class="fig-k">|<figcaption>)Figure (\d+)'), ("Table", r"<caption>Table (\d+)\.")):
        seen = [int(n) for ch in CHAPTERS for n in re.findall(rx, pages.get(ch[0], ""))]
        if seen != list(range(1, len(seen) + 1)):
            problems.append(f"{kind} numbers not in reading order: {seen}")
    # The takeaways name their figures by number: check the names against the numbering.
    alltext = "".join(pages.values())
    for fid, name in re.findall(r'<a class="tk-fig" href="[^"]*#(fig-[\w-]+)">Try it in (Figure \d+)</a>', alltext):
        m = re.search(rf'id="{fid}".*?<div class="fig-k">(Figure \d+)', alltext, re.S)
        if not m or m.group(1) != name:
            problems.append(f"takeaway link {fid} says {name}, the figure is {m.group(1) if m else 'missing'}")
    pages = {k: name_headings(v) for k, v in pages.items()}
    pages = link_references(pages)
    pages = link_appendices(pages)
    # Part 10 carries its own copy of Table 3 (repeat_data_table): its "Table 3" links go to that copy, not to Part 9.
    if 'id="ex-data-ext"' in pages.get("further-exercises", ""):
        pages["further-exercises"] = pages["further-exercises"].replace(f'href="{BASE}core-exercises/#table-3"', 'href="#ex-data-ext"')
    import roofline_code
    pages = {k: roofline_code.mark_mentions(v, k or 'intro') for k, v in pages.items()}
    if problems:
        for p in problems:
            print("PROBLEM:", p)
        return 1
    total = 0
    for slug, text in pages.items():
        # The front matter is YAML: undo any cross-reference link that landed in its description.
        if text.startswith("---\n"):
            end = text.index("\n---\n", 4)
            front = re.sub(r'<a class="xref" href="[^"]*">(.*?)</a>', r"\1", text[:end])
            if '<' in front or front.count('"') % 2:
                problems.append(f"front matter of {slug or 'first page'} is not plain text")
            text = front + text[end:]
        path = BOOK / slug / "index.html" if slug else BOOK / "index.html"
        outputs[path] = text
        total += len(text.encode())
        old, to = f"/notes/{OLD_SLUG}/{slug + '/' if slug else ''}", url_of(slug)
        outputs[ROOT / "notes" / OLD_SLUG / slug / "index.html"] = f"""---
layout: null
permalink: {old}
sitemap: false
---
<!doctype html><html><head><meta charset="utf-8"><link rel="canonical" href="{SITE}{to}"><script>location.replace('{to}'+location.search+location.hash)</script><noscript><meta http-equiv="refresh" content="0; url={to}"></noscript></head><body><a href="{to}">{TITLE}</a></body></html>
"""
    for ch in CHAPTERS:
        outputs[ROOT / SHORT.strip("/") / ch[0] / "index.html"] = short_page(ch[0], *short_chapter(ch))
    for name, target in SHORT_EXTRA.items():
        if name in {c[0] for c in CHAPTERS}:
            problems.append(f"short address {name} is also a chapter")
        if target[0].startswith("/") and not (ROOT / target[0].lstrip("/")).is_file():
            problems.append(f"short address {name}: {target[0]} does not exist")
        outputs[ROOT / SHORT.strip("/") / name / "index.html"] = short_page(name, *target)
    if problems:  # nothing is written when the book has a problem
        for p in problems:
            print("PROBLEM:", p)
        return 1
    changed = write_outputs()
    print(f"wrote {len(pages)} pages under {BOOK.relative_to(ROOT)}/ ({total:,} bytes), assets/roofline/note.css, note.js, symbols.js; {changed} file(s) changed")
    return 0


def url_of(slug):
    return BASE + (slug + "/" if slug else "")


# The note's own static figures (the maps and the batch chart) get the same card as the figures
# of figures.js: a kicker with the number, a title that states the figure's claim, and the
# original caption as a subtitle.
LEGACY_CLAIMS = {
    14: "Smallest compute-bound batch as a function of context.",
    38: "Exact roofline gain with a canvas of 32.",
    39: "Exact roofline gain for a dense model.",
}


def card_legacy_figures(body):
    def one(m):
        n, rest = int(m.group(3)), m.group(4)
        if n not in LEGACY_CLAIMS:
            problems.append(f"no claim for legacy Figure {n}")
            return m.group(0)
        sub = f'\n    <p class="fig-sub">{rest}</p>' if rest.strip() else ''
        return (f'{m.group(1)}<div class="bdr-card">\n    <div class="fig-k">Figure {n}</div>\n    <p class="fig-title">{LEGACY_CLAIMS[n]}</p>\n'
                f'  {m.group(2)}{sub}')
    body, k = re.subn(r'( *)(<figure class="mapfig">)\n\s*<figcaption>Figure (\d+)\.\s*(.*?)</figcaption>', one, body)
    # close the card after each converted figure
    out, pos = [], 0
    for mm in re.finditer(r'<div class="bdr-card">.*?</figure>', body, re.S):
        out.append(body[pos:mm.end()] + "\n  </div>"); pos = mm.end()
    body = "".join(out) + body[pos:]
    if k != 3:
        problems.append(f"legacy figures carded: {k}, expected 3")
    return body


def name_headings(html):
    """Give every h2 without an id one made from its text, so that the rail lists it and it can be linked."""
    used = set(re.findall(r'id="([^"]+)"', html))
    def one(m):
        text = re.sub(r"<[^>]+>|\\\(.*?\\\)", "", m.group(2))
        base = "s-" + (re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "section")
        k, i = base, 2
        while k in used:
            k, i = f"{base}-{i}", i + 1
        used.add(k)
        return f'<h2{m.group(1)} id="{k}">{m.group(2)}</h2>'
    return re.sub(r'<h2((?:\s+(?!id=)[\w-]+="[^"]*")*)>(.*?)</h2>', one, html)


ASSUME = re.compile(r'\((\s*)A([123])\)')


def link_appendices(pages):
    """Link each "Appendix A" or "Appendix B" in the prose to its page, outside links, headings,
    scripts, SVG, code and the "Appendix B of" line at the top of a page."""
    urls = {ch[1]: url_of(ch[0]) for ch in CHAPTERS if ch[1].isalpha()}
    skip = re.compile(r'<(a|script|svg|style|h1|h2|h3|nav|pre|title|summary|button)\b|<p class="book-part"', re.I)
    for slug, html in pages.items():
        out, depth = [], []
        for part in re.split(r'(<[^>]+>)', html):
            if part.startswith('<'):
                m = re.match(r'<(/?)([a-zA-Z][\w-]*)', part)
                if m:
                    name = m.group(2).lower()
                    if m.group(1) and depth and depth[-1] == name:
                        depth.pop()
                    elif not m.group(1) and skip.match(part) and not part.endswith('/>'):
                        depth.append(name)
                out.append(part)
            elif depth:
                out.append(part)
            else:
                out.append(re.sub(r'\bAppendix ([A-Z])\b', lambda mm: f'<a class="xref" href="{urls[mm.group(1)]}">{mm.group(0)}</a>' if mm.group(1) in urls else mm.group(0), part))
        pages[slug] = "".join(out)
    return pages


def link_references(pages):
    """Anchor every figure and table label (#figure-N, #table-N) and link each "Figure N" or
    "Table N" in the prose to it, on its own page or across pages. Text inside links, scripts,
    SVG, captions of the target itself and figure labels is left alone."""
    where = {}
    lab = {"Figure": re.compile(r'(<div class="fig-k")(>Figure (\d+))'), "Table": re.compile(r'(<caption)(>Table (\d+)\.)')}
    for slug in pages:
        for kind, rx in lab.items():
            def put(m, kind=kind, slug=slug):
                n = int(m.group(3)); where[(kind, n)] = slug
                return f'{m.group(1)} id="{kind.lower()}-{n}"{m.group(2)}'
            pages[slug] = rx.sub(put, pages[slug])
    # numbered statements: the box that carries the tag, wherever it is
    for slug in pages:
        for m in re.finditer(r'id="([\w-]+)"[^>]*>\s*<(?:summary|div class="bdr-title"|div class="title")>\s*<span class="tag">(Proposition|Definition|Corollary|Remark|Lemma) (\d+)</span>', pages[slug]):
            where[(m.group(2), int(m.group(3)))] = (slug, m.group(1))
    for slug in pages:
        for m in re.finditer(r'id="(assume-a(\d))"', pages[slug]):
            where[("Assumption", int(m.group(2)))] = (slug, m.group(1))
    for slug in pages:
        for m in re.finditer(r'<h[23][^>]*id="([\w-]+)"[^>]*>Exercise (\d+):', pages[slug]):
            where[("Exercise", int(m.group(2)))] = (slug, m.group(1))
    for ch in CHAPTERS:
        if ch[1].isdigit():
            where[("Part", int(ch[1]))] = (ch[0], None)
    ref = re.compile(r'\b(Figures?|Tables?|Propositions?|Definitions?|Corollary|Remarks?|Lemmas?|Parts?|Exercises?)((?:\s|&nbsp;)\d+(?:(?:\s*(?:–|,|and|or)\s*)\d+)*)')
    num = re.compile(r'\d+')
    skip_open = re.compile(r'<(a|script|svg|style|button|title|h1|h2|h3|nav|pre)\b', re.I)
    # a table caption or a folded card's header starts with its own label ("Table 4." or "Table 4:"),
    # which stays plain; the references after it are linked
    own_label = re.compile(r'^(\s*Table \d+[.:])')
    for slug, html in pages.items():
        parts = re.split(r'(<[^>]+>)', html)
        stack, out = [], []
        label_next = False
        for part in parts:
            if part.startswith('<'):
                label_next = bool(re.match(r'<(caption|summary)\b', part, re.I))
                m = re.match(r'<(/?)([a-zA-Z][\w-]*)', part)
                if m:
                    name = m.group(2).lower()
                    if m.group(1) and stack and stack[-1] == name:
                        stack.pop()
                    elif not m.group(1) and skip_open.match(part) and not part.endswith('/>'):
                        stack.append(name)
                    elif not m.group(1) and name == 'div' and ('class="fig-k"' in part or 'class="mn-h"' in part):
                        stack.append('div')
                    elif not m.group(1) and name == 'span' and 'class="tag"' in part:
                        stack.append('span')
                    elif m.group(1) and name in ('div', 'span') and stack and stack[-1] == name:
                        stack.pop()
                out.append(part)
                continue
            head = ""
            if label_next and part.strip():
                lm = own_label.match(part)
                if lm:
                    head, part = lm.group(1), part[lm.end():]
                label_next = False
            if stack or not (ref.search(part) or ASSUME.search(part)):
                out.append(head + part); continue
            out.append(head)
            def href_of(kind, n):
                tgt = where.get((kind, n))
                if tgt is None:
                    return None
                if isinstance(tgt, tuple):  # (page, element id) or a chapter (page, None)
                    page, anchor = tgt
                    if anchor is None:
                        return None if page == slug else url_of(page)
                    return f"#{anchor}" if page == slug else f"{url_of(page)}#{anchor}"
                return f"#{kind.lower()}-{n}" if tgt == slug else f"{url_of(tgt)}#{kind.lower()}-{n}"
            def link(m):
                word = m.group(1)
                kind = next(k for k in ("Figure", "Table", "Proposition", "Definition", "Corollary", "Remark", "Lemma", "Part", "Exercise") if word.startswith(k))
                nums = num.findall(m.group(2))
                if len(nums) == 1:  # "Figure 17": the whole reference is the link
                    h = href_of(kind, int(nums[0]))
                    return f'<a class="xref" href="{h}">{m.group(0)}</a>' if h else m.group(0)
                def one(mm):
                    h = href_of(kind, int(mm.group(0)))
                    return f'<a class="xref" href="{h}">{mm.group(0)}</a>' if h else mm.group(0)
                # "Parts 3 and 4": the word goes with the first number, so that each target is wide enough
                first = num.search(m.group(2))
                h0 = href_of(kind, int(first.group(0)))
                head = m.group(1) + m.group(2)[:first.end()]
                head = f'<a class="xref" href="{h0}">{head}</a>' if h0 else head
                return head + num.sub(one, m.group(2)[first.end():])
            def alink(m):
                tgt = where.get(("Assumption", int(m.group(2))))
                if tgt is None:
                    return m.group(0)
                h = f"#{tgt[1]}" if tgt[0] == slug else f"{url_of(tgt[0])}#{tgt[1]}"
                return f'({m.group(1)}<a class="xref" href="{h}">A{m.group(2)}</a>)'
            out.append(ASSUME.sub(alink, ref.sub(link, part)))
        pages[slug] = "".join(out)
    return pages


def practice_tags(slug):
    if slug not in PRACTICE_SLUGS:
        return ""
    return f'<script type="application/json" id="bdr-practice">{practice_json(slug)}</script>\n<script defer src="/assets/roofline/measured.js"></script>'


def label_of(ch):
    slug, num, title = ch[:3]
    return f"{num} · {title}" if num and slug else title


PRACTICE_SLUGS = {"", "measured-inputs", "measuring-a-step", "optimised-kernels", "complete-roofline", "conclusion", "engine-defects", "kernel-design"}


def practice_json(slug=None):
    """The measurements that assets/roofline/measured.js charts, rounded to 4 digits."""
    d = json.loads((ROOT / "_roofline" / "practice-data.json").read_text())
    r4 = lambda v: round(v, 4) if isinstance(v, float) else v
    clean = lambda x: ({k: clean(v) for k, v in x.items()} if isinstance(x, dict)
                       else [r4(v) for v in x] if isinstance(x, list) else r4(x))
    keep = {"gains": ("roof_ind_ds", "roof_ind", "roof", "measured", "measured2", "eta_td", "eta_ar")}
    # the complete roofline of Part 6 (bin/roofline_complete.py): ladder rungs e-h and the prediction, the efficiency maps, the exponential-law counts
    comp = json.loads((ROOT / "_roofline" / "complete-data.json").read_text())
    # Proposition 1 at the measured points, the first panel of the gain ladder of Part 6 (node bin/roofline_prop1.js)
    p1 = json.loads((ROOT / "_roofline" / "prop1-data.json").read_text())
    out = {"Bs": d["Bs"], "Cs": d["Cs"],
           "gains": {k: {**{kk: v.get(kk) for kk in keep["gains"]}, **comp["gains"].get(k, {}), "p1": p1.get(k)} for k, v in d["gains"].items()},
           "eta2": d["eta2"], "eta3": d["eta3"], "eta2c": comp["eta2c"], "share": d["share"], "recoverable": comp["recoverable"],
           "vs2": {"td": {k: {"ratio": v["ratio"]} for k, v in d["vs2"]["td"].items()}},
           "prop1": {k: {kk: v[kk] for kk in ("gain_ind", "gain_meas", "Pi_ind", "Pi_meas")} for k, v in d["prop1"]["fp8_empirical"]["pts"].items()},
           "routing": {m: {k: {kk: v[kk] for kk in ("N", "uni", "pop", "meas", "meas_lo", "meas_hi", "neff")} | {"exp": comp["routing"][m][k.split(",")[0]]} for k, v in d["routing"][m].items()} for m in d["routing"]}}
    if slug in (None, "complete-roofline"):  # the complete roofline of a step, term by term (Part 6)
        out["terms"] = comp["breakdown"]
    if slug in (None, "optimised-kernels"):  # complete efficiencies with the new kernels, kept for the Part 7 figures
        out["eta3c"] = comp["eta3c"]
        out["recoverable2"] = comp["recoverable2"]  # recoverable time with vLLM's kernels (Figure 33)
    if slug == "measured-inputs":
        out["lorenz"] = {m: {k: {"mean": v["mean"][:65], "sd": v["sd"][:65]} for k, v in d["lorenz"][m].items()} for m in d["lorenz"]}
    cleaned = clean(out)
    if slug in (None, "optimised-kernels") and "time2" in d:
        cleaned["time2"] = {m: {k: {c: round(v, 6) for c, v in row.items()} for k, row in d["time2"][m].items()} for m in d["time2"]}
    return json.dumps(cleaned, separators=(",", ":"))


def bibtex(url):
    return ("@misc{debortoli2026decoding,\n"
            f"  title = {{{{{TITLE}}}}},\n"
            f"  author = {{{AUTHOR[0]}, {AUTHOR[1]}}},\n"
            f"  howpublished = {{\\url{{{url}}}}},\n"
            f"  year = {{{YEAR}}}\n"
            "}")


def cite_block():
    """How to cite the book, at the end of its first page: the BibTeX entry, with a Copy button.
    (A plain-text citation above it was removed on 2026-11-16 at his request.)"""
    return (f'<section class="book-cite" id="cite">\n  <h2>Citation</h2>\n'
            f'  <div class="cite-entry"><button type="button" class="cite-copy">Copy</button><pre class="cite-bib">{html.escape(bibtex(SITE + BASE))}</pre></div>\n'
            f'</section>\n')


def short_chapter(ch):
    """What short_page needs for a chapter: target, title, description, preview image and its height."""
    slug, num, title, what = ch[0], ch[1], ch[2], ch[4]
    og_title = f"{title} · {TITLE}" if slug else TITLE
    desc = f"{f'Part {num} of' if num.isdigit() else f'{title} of'} {TITLE}: {what}" if slug else DESCRIPTION
    return url_of(slug), og_title, desc, "/assets/roofline/og.png", 630


def short_page(slug, to, og_title, desc, image, height):
    """The page at a short address: it forwards to its target, and it carries the target's preview tags,
    because the sites that draw link previews read this page and do not run its script."""
    full = lambda u: SITE + u if u.startswith("/") else u
    e = lambda s: html.escape(s, quote=True)
    tags = "".join(f'<meta property="og:{k}" content="{e(v)}">' for k, v in (
        ("type", "article"), ("site_name", "Valentin De Bortoli"), ("title", og_title), ("description", desc), ("url", full(to)),
        ("image", full(image)), ("image:width", "1200"), ("image:height", str(height)), ("image:alt", og_title)))
    tags += "".join(f'<meta name="twitter:{k}" content="{e(v)}">' for k, v in (
        ("card", "summary_large_image"), ("title", og_title), ("description", desc), ("image", full(image))))
    return f"""---
layout: null
permalink: {SHORT}{slug + '/' if slug else ''}
sitemap: false
---
<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{e(og_title)}</title><meta name="description" content="{e(desc)}"><link rel="canonical" href="{full(to)}">{tags}<script>location.replace('{to}'+location.search+location.hash)</script><noscript><meta http-equiv="refresh" content="0; url={to}"></noscript></head><body><a href="{to}">{e(og_title)}</a></body></html>
"""


def comments_block(ch):
    """The comment thread of a chapter: a GitHub Discussion found by its title (reading.js loads giscus)."""
    slug, num, title = ch[:3]
    term = f"{TITLE} · " + (f"Part {num} · {title}" if num.isdigit() and num != "0" else title)
    g = GISCUS
    return (f'<section class="book-comments" id="bdr-comments" data-repo="{g["repo"]}" data-repo-id="{g["repo-id"]}" data-category="{g["category"]}" '
            f'data-category-id="{g["category-id"]}" data-term="{html.escape(term, quote=True)}">\n'
            f'  <h2>Comments</h2>\n'
            f'  <div class="comments-frame"></div>\n'
            f'  <noscript><p class="small">The comment thread needs JavaScript.</p></noscript>\n'
            f'</section>\n')


def split_book(body):
    """Cut the note at its header and top-level sections, one page per entry of CHAPTERS."""
    chunks = {}
    m = re.search(r'<header class="bdr-col hero">.*?</header>', body, re.S)
    if m:
        chunks["top"] = m.group(0)
    for m in re.finditer(r'<section class="[^"]*" id="([\w-]+)">.*?\n</section>', body, re.S):
        chunks[m.group(1)] = m.group(0)
    want = [c[3] for c in CHAPTERS] + ["top"]
    if sorted(chunks) != sorted(want):
        problems.append(f"sections {sorted(chunks)} do not match CHAPTERS {sorted(want)}")
        return {}

    # The book opens on the Introduction; the note's header (formula, headline numbers,
    # takeaways) leads the Summary, which states the results first.
    top = chunks.pop("top")
    top, n = re.subn(r'\s*<h2 class="outline-title" id="outline">.*?</ol>\n', "\n", top, count=1, flags=re.S)
    if n != 1:
        problems.append("outline not found")
    top = re.sub(r'\s*<div class="jump">.*?</div>', "", top, count=1, flags=re.S)
    top = re.sub(r'\s*<p class="lede">.*?</p>', "", top, count=1, flags=re.S)
    inner = re.sub(r'^<header[^>]*>|</header>$', "", top.strip()).strip("\n")
    chunks["tldr"] = sub_once(chunks["tldr"], "</h2>", "</h2>\n" + inner + "\n", "summary heading")

    # Which page holds each id; links to another page go there.
    home = {}
    for ch in CHAPTERS:
        for i in re.findall(r'\bid="([\w-]+)"', chunks[ch[3]]):
            home.setdefault(i, ch)
        home[ch[3]] = ch
    home["outline"] = CHAPTERS[0]
    for ch in CHAPTERS:
        src = ch[3]
        def relink(m, ch=ch):
            i = m.group(1)
            t = home.get(i)
            if t is None:
                problems.append(f"link to #{i} from {ch[0] or 'first page'}: no such id")
                return m.group(0)
            if t is ch:
                return m.group(0)
            return f'href="{url_of(t[0])}' + ("" if i == t[3] else f"#{i}") + '"'
        chunks[src] = re.sub(r'href="#([\w-]+)"', relink, chunks[src])
        if ch[0] != "calculator":
            chunks[src] = re.sub(r'href="\?([^"]*#calc)"', rf'href="{url_of("calculator")}?\1"', chunks[src])

    def intro_html(t):
        """The intro in Markdown or HTML (bin/mdlite.py): one paragraph is <p class="chapter-intro">,
        several blocks (paragraphs, a list) are a <div class="chapter-intro">."""
        h = mdlite.render(t).strip()
        one = re.fullmatch(r"<p>(.*)</p>", h, re.S)
        if one and "<p" not in one.group(1) and "</p>" not in one.group(1):
            return f'<p class="chapter-intro">{one.group(1)}</p>'
        return f'<div class="chapter-intro">{h}</div>'

    blocks = re.split(r"<!-- intro:([\w-]+) -->\n", read_text(INTROS))
    intros = {blocks[i]: blocks[i + 1].strip() for i in range(1, len(blocks), 2)}
    intros[""] = intros.pop("introduction", "")  # the Introduction is the first page
    for slug in intros:
        if slug not in [c[0] for c in CHAPTERS]:
            problems.append(f"intro for unknown chapter {slug!r}")

    book_defs = mdlite.collect(body)
    def_labels = [m.group(1) for m in mdlite.DEFDIV.finditer(body)]
    for t in intros.values():
        r = mdlite.render(t)
        book_defs.update(mdlite.collect(r))
        def_labels += [m.group(1) for m in mdlite.DEFDIV.finditer(r)]
    for lab in sorted({l for l in def_labels if def_labels.count(l) > 1}):
        problems.append(f"footnote [^{lab}] is defined {def_labels.count(lab)} times: give each note its own label")
    used, missing = set(), []
    book = {"title": TITLE, "home": BASE, "chapters": [{"slug": c[0], "num": c[1], "title": c[2], "url": url_of(c[0])} for c in CHAPTERS]}
    pages = {}
    for k, ch in enumerate(CHAPTERS):
        slug, num, title, src, what = ch
        prev, nxt = (CHAPTERS[k - 1] if k else None), (CHAPTERS[k + 1] if k + 1 < len(CHAPTERS) else None)
        text = chunks[src]
        # The page title replaces the section heading.
        text = re.sub(r"\s*<h2>.*?</h2>", "", text, count=1, flags=re.S)
        if intros.get(slug):
            text = re.sub(r"(<section[^>]*>(?:\s*<div class=\"bdr-col\">)?)", lambda m: m.group(1) + "\n  " + intro_html(color_math(intros[slug])), text, count=1)
        elif not re.search(r"<section[^>]*>\s*<p>", text):
            problems.append(f"chapter {slug!r} has no intro and does not open with a paragraph")
        else:
            text = re.sub(r"(<section[^>]*>\s*)<p>", r'\1<p class="chapter-intro">', text, count=1)
        # one line for the book, one for the previous chapter, one for the next
        links = "".join(f'<span class="bl-row">{w}: <a href="{url_of(c[0])}" rel="{r}">{label_of(c)}</a></span>' for c, r, w in ((prev, "prev", "Previous"), (nxt, "next", "Next")) if c)
        if slug:
            part = f"Part {num} of" if num.isdigit() else {"A": "Appendix A of", "B": "Appendix B of", "C": "Appendix C of"}.get(num, {"conclusion": "The conclusion of"}.get(slug, "The summary of"))
            head = f'<p class="book-part">{part} <a href="{BASE}">{TITLE}</a><span class="book-links">{links}</span></p>\n'
            desc = ""
        else:
            head = f'<p class="book-part">Introduction<span class="book-links">{links}</span></p>\n'
            desc = DESCRIPTION
        foot = '<nav class="book-nav" aria-label="Chapters">' + "".join(
            f'<a class="{r}" href="{url_of(c[0])}"><span>{w}</span>{label_of(c)}</a>' for c, r, w in ((prev, "prev", "Previous"), (nxt, "next", "Next")) if c) + "</nav>\n"
        # A chapter opens with its introduction, so the layout's subtitle would repeat it.
        # Chapters get a description for link previews; the layout's subtitle is hidden with _styles.
        desc_line = (f'description: "{f'Part {num} of' if num.isdigit() else f'{title} of'} {TITLE}: {what}"\n_styles: ".post-header .post-description {{ display: none; }}"\n'
                     if slug else f'description: "{desc}"\n')
        meta = dict(book, current=slug)
        if not slug:  # forwards old single-page anchors and calculator links
            meta["ids"] = {i: c[0] for i, c in home.items() if c[0]}
            meta["ids"]["attention"] = "weights-and-cache#attn-layers"
        og_title = f"{title} · {TITLE}" if slug else TITLE
        front = f"""---
layout: page
title: {json.dumps(title if slug else TITLE, ensure_ascii=False)}
{desc_line}og_title: {json.dumps(og_title, ensure_ascii=False)}
og_image: /assets/roofline/og.png
og_image_width: 1200
og_image_height: 630
permalink: {url_of(slug)}
sitemap: true
---
<!-- Generated by bin/build-roofline.py. Do not edit by hand. -->
<link rel="stylesheet" href="/assets/roofline/note.css">
<link rel="stylesheet" href="/assets/roofline/theme.css">
<script type="application/json" id="bdr-book">{json.dumps(meta, separators=(",", ":"))}</script>
{practice_tags(slug)}
<script defer src="/assets/roofline/mathjax.js"></script>
<script defer src="/assets/roofline/note.js"></script>
<script defer src="/assets/roofline/sdtd.js"></script>
<script defer src="/assets/roofline/canvas.js"></script>
<script defer src="/assets/roofline/figures.js"></script>
<script defer src="/assets/roofline/symbols.js"></script>
<script defer src="/assets/roofline/reading.js"></script>
{{% raw %}}
<div class="bdr book-chapter" id="top">
<noscript><p>This page needs JavaScript for its equations, figures and calculator.</p></noscript>
"""
        # Footnotes: numbered per page; a note may be defined anywhere in the book.
        used.update(re.findall(r'<sup class="fn-ref" data-fn="([\w-]+)">', text))
        text = mdlite.footnotes(text, book_defs, missing)
        # Promote section headings h3 -> h2 and subsections h4 -> h3 so each chapter is h1 -> h2 -> h3.
        text = re.sub(r"<(/?)h3(\b[^>]*)>", r"<\1h2\2>", text)
        text = re.sub(r"<(/?)h4(\b[^>]*)>", r"<\1h3\2>", text)
        cite = cite_block() if CITATION and not slug else ""
        pages[slug] = front + head + text.strip() + "\n" + cite + foot + comments_block(ch) + "</div>\n{% endraw %}\n"
    for lab in sorted(set(missing)):
        problems.append(f"footnote [^{lab}] is used but not defined: write its note on a line of its own, \"[^{lab}]: the note\"")
    for lab in sorted(set(book_defs) - used):  # its marker was deleted: the note is simply not shown
        print(f"note: footnote [^{lab}] is no longer used; its note is not shown (delete the line \"[^{lab}]: ...\" when convenient)", file=sys.stderr)
    pages["introduction"] = f"""---
layout: null
permalink: {url_of("introduction")}
sitemap: false
---
<!doctype html><html><head><meta charset="utf-8"><meta name="robots" content="noindex, nofollow"><link rel="canonical" href="{BASE}"><script>if(location.hash||location.search)location.replace('{BASE}'+location.search+location.hash)</script><meta http-equiv="refresh" content="0; url={BASE}"></head><body><a href="{BASE}">{TITLE}</a></body></html>
"""
    for old, to in (("gain", url_of("setup-and-gain") + "#gain"), ("whole", url_of("calculator")), ("appendix", url_of("conclusion")), ("attention", url_of("weights-and-cache") + "#attn-layers"), ("related", url_of("conclusion") + "#conc-reading")):  # pages merged into others
        pages[old] = f"""---
layout: null
permalink: {url_of(old)}
sitemap: false
---
<!doctype html><html><head><meta charset="utf-8"><meta name="robots" content="noindex, nofollow"><link rel="canonical" href="{to}"><script>if(location.hash)location.replace('{BASE}'+location.search+location.hash);else if(location.search)location.replace('{to.partition("#")[0]}'+location.search+'{"".join(to.partition("#")[1:])}')</script><meta http-equiv="refresh" content="0; url={to}"></head><body><a href="{to}">{TITLE}</a></body></html>
"""
    for old, new in RENAMED.items():
        to = url_of(new)
        pages[old] = f"""---
layout: null
permalink: {url_of(old)}
sitemap: false
---
<!doctype html><html><head><meta charset="utf-8"><meta name="robots" content="noindex, nofollow"><link rel="canonical" href="{to}"><script>location.replace('{to}'+location.search+location.hash)</script><noscript><meta http-equiv="refresh" content="0; url={to}"></noscript></head><body><a href="{to}">{TITLE}</a></body></html>
"""
    return pages


if __name__ == "__main__":
    sys.exit(main())
