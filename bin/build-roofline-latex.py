#!/usr/bin/env python3
"""Build the paper (LaTeX / PDF) version of "Decoding at the Ridge" from the published website.

The book's pages (notes/block-diffusion-rooflines-6f924020/, made by bin/build-roofline.py) become one
LaTeX document, one file per chapter, for the Overleaf project
https://www.overleaf.com/project/6b0d68fa5cb1cf1cf598934d (cloned at ~/research/drafts/decoding-at-the-ridge).

  wording   _roofline/latex/rewrites.txt: regular-expression rules applied to each page's HTML first
            ("blogpost" -> "paper", sentences that only make sense with JavaScript). The website is unchanged.
  abstract  _roofline/latex/abstract.tex, copied as is (the website has none).
  text      every chapter's HTML is walked element by element: headings (numbered N.M in Parts 2-9 and
            the appendices), paragraphs, lists, the definition / proposition statements, tables,
            footnotes, code listings, cross-references (labels "<chapter slug>:<html id>"), MathJax math
            (\\class{mj-ar}{..} -> \\arq{..}, \\class{mj-td}{..} -> \\tdq{..}, the AR / TD colours).
  figures   every figure (static SVG or JavaScript-drawn) is printed by headless Chrome from the live page
            as a vector PDF cropped to the plot, with its controls, hover readouts and captions hidden and
            its labels set in Latin Modern, the body font. An interactive figure whose controls change
            what it shows is printed in several states (STATES below) as small multiples, drawn at
            NARROW px so that their text keeps its size; the caption lists the settings shared by all
            panels, and each panel's label the settings that differ. Number, title and caption are
            LaTeX. Heat maps (PDF > 1 MB) become 300-dpi PNG.
  calculator  its three charts at the default settings, with the settings in the caption.

Usage (needs beautifulsoup4, playwright and pypdf; Chrome is used through playwright's channel="chrome"):
    uv run --no-project --with beautifulsoup4 --with playwright --with pypdf python bin/build-roofline-latex.py \\
        --out ~/research/drafts/decoding-at-the-ridge [--local] [--no-figures] [--only SLUG ...]
  --local       read the chapters from this repo's working tree instead of the live website
                (figures are still printed from the live website)
  --no-figures  reuse the figures already in OUT/figures
  --only        print the figures of these chapters only ("" is the Introduction)
Exit 1 when the page and the browser disagree on the figures, or another problem needs a look.
~/bin/roofline-overleaf runs this, compiles, and pushes to Overleaf (nightly).
"""
import argparse
import asyncio
import datetime as dt
import html as htmlmod
import json
import math
import re
import subprocess
import sys
import unicodedata
import urllib.request
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Comment, Tag

ROOT = Path(__file__).resolve().parent.parent
CFG = ROOT / "_roofline" / "latex"
SLUG = "block-diffusion-rooflines-6f924020"
SITE = "https://vdeborto.github.io"
BASE = f"/notes/{SLUG}/"
COL = 674  # px width of the site's text column; a picture this wide spans \linewidth
NARROW = 440  # px width at which the panels of a multi-state figure are drawn
PAGE_W = 1100

# A figure is a unit that the browser prints. Units nested in a unit, and the narrow-screen copies
# (.v-narrow), are not units.
UNIT_SEL = "[data-fig],[data-mfig],.mapfig,.calc,.pfig-svg"
CTX = ["1k", "4k", "16k", "64k"]
# Interactive figures printed in several states. Key: the id of the figure's box (stable when figures
# are renumbered) or its data-fig / data-mfig name. Value: the states, each a list of button labels
# clicked in order inside the figure (exact text, else prefix), or {"clicks": [...], "label": "..."}.
STATES = {
    "ladder": [[c] for c in CTX],
    "terms": [["1", "1k"], ["64", "1k"], ["16", "64k"]],
    "prop1": [[c] for c in CTX],
    "eff": [[r, c] for r in ("empirical (Part 5)", "complete (Definition 6)") for c in ("1k", "64k")],
    "recover": [[c] for c in CTX],
    "routing": [[d, c] for d in ("TD:", "AR:") for c in CTX],
    "fig-eta-stock": [["TD"], ["AR"]],
    "fig-eta-maps": [["TD, new kernels", c] for c in CTX] + [["TD, vLLM kernels", "1k"], ["AR", "1k"]],
    "attnread": [["dense"], ["sliding window"], ["sparse (DSA)"]],
    "logits": [["AR"], ["TD"]],
    "weights": [["8"], ["32"], ["256"]],
    "reuse": [{"clicks": ["Reset"] + ["Step"] * 5, "label": "after 5 of the 15 passes"},
              {"clicks": ["Reset"] + ["Step"] * 15, "label": "after all 15 passes"}],
    "chip": [["experts (MoE)", "vLLM's kernels"], ["experts (MoE)", "the rewrite"],
             ["global attention", "vLLM's kernels"], ["global attention", "the rewrite"]],
}
KEEP_WIDTH = {"chip"}  # multi-state figures whose layout needs the full column

UNICODE = {
    "\u00a0": "~", "²": "\\textsuperscript{2}", "µ": "\\textmu{}", "·": "\\textperiodcentered{}",
    "×": "\\texttimes{}", "Γ": "$\\Gamma$", "–": "--", "—": "---", "†": "\\textdagger{}", "→": "$\\to$",
    "↩": "", "−": "$-$", "≈": "$\\approx$", "⋮": "$\\vdots$", "▶": "$\\blacktriangleright$",
    "◀": "$\\blacktriangleleft$", "★": "\\ding{72}", "☆": "\\ding{73}", "…": "\\dots{}", "’": "'",
    "‘": "`", "“": "``", "”": "''", "≤": "$\\le$", "≥": "$\\ge$", "η": "$\\eta$", "≠": "$\\neq$",
    "ω": "$\\omega$", "ν": "$\\nu$", "Π": "$\\Pi$", "⋆": "$\\star$", "∞": "$\\infty$", "ℓ": "$\\ell$",
}
LETTERS = "abcdefghijklmnopqrstuvwxyz"


def label_of(chap, ident):
    return f"{chap or 'intro'}:{ident}"


def tex_escape(s):
    out = []
    for ch in s:
        if ch == "\\":
            out.append("\\textbackslash{}")
        elif ch in "{}$&%#_":
            out.append("\\" + ch)
        elif ch == "^":
            out.append("\\^{}")
        elif ch == "~":
            out.append("\\textasciitilde{}")
        elif ch == "\u0304" and out and out[-1].startswith("$\\"):  # a combining macron: Γ̄ is $\bar\Gamma$
            out[-1] = "$\\bar" + out[-1][1:]
        elif ch in UNICODE:
            out.append(UNICODE[ch])
        elif ord(ch) > 127 and unicodedata.name(ch, "").startswith("GREEK"):
            g = unicodedata.name(ch).split()[-1].lower()
            g = {"lamda": "lambda", "epsilon": "varepsilon"}.get(g, g)
            out.append(f"$\\{g.capitalize() if 'CAPITAL' in unicodedata.name(ch) else g}$")
        else:
            out.append(ch)
    return "".join(out)


def url_escape(u):
    return u.replace("\\", "\\\\").replace("%", "\\%").replace("#", "\\#").replace("{", "\\{").replace("}", "\\}")


def balanced(s, i):
    """Index just past the group that opens at s[i] == '{'."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{" and (j == 0 or s[j - 1] != "\\"):
            depth += 1
        elif s[j] == "}" and s[j - 1] != "\\":
            depth -= 1
            if depth == 0:
                return j + 1
    raise ValueError("unbalanced math: " + s[:80])


def tex_math(m):
    """MathJax TeX -> LaTeX: the \\class colours, and nothing else to change."""
    out, i = [], 0
    while True:
        j = m.find("\\class{", i)
        if j < 0:
            out.append(m[i:])
            break
        out.append(m[i:j])
        k = balanced(m, j + 6)
        cls = m[j + 7:k - 1]
        out.append({"mj-ar": "\\arq", "mj-td": "\\tdq"}.get(cls, ""))
        i = k  # the argument group follows and is kept as is
    m = "".join(out).replace("\\mathbb{1}", "\\mathds{1}")  # \mathbb has no digits
    return re.sub(r"(?<!\\)%", r"\\%", m)


MATH_RX = re.compile(r"\\\((.*?)\\\)|\\\[(.*?)\\\]", re.S)


def load_rewrites():
    rules = []
    path = CFG / "rewrites.txt"
    if not path.exists():
        return rules
    for ln in path.read_text().splitlines():
        if not ln.strip() or ln.lstrip().startswith("#") or "=>" not in ln:
            continue
        pat, _, rep = ln.partition("=>")
        pat = re.sub(r"\s+", r"\\s+", pat.strip())
        rules.append([re.compile(pat, re.S), rep.strip(), 0, ln.strip()])
    return rules


def apply_rewrites(rules, html):
    for r in rules:
        html, n = r[0].subn(r[1], html)
        r[2] += n
    return html


def desc_tex(d):
    """One control's setting, as LaTeX: 'batch $B$ = 1', 'accelerator: H200 SXM'."""
    name, val = d["name"].strip(), d["val"].strip()
    m = re.fullmatch(r"(?:(.*\S)\s+)?([A-Za-z\u0370-\u03ff])", name)
    val_t = tex_escape(val)
    if "_{" in name or "^{" in name:  # a symbol with indices: $\nu_{S}/\nu$ = 32/33
        return "$" + tex_escape(name).replace("$", "").replace("\\_", "_").replace("\\{", "{").replace("\\}", "}").replace("\\^{}", "^") + "$ = " + val_t
    if m:  # 'batch B' -> batch $B$ = 1
        v = tex_escape(m.group(2)).strip("$")
        return (tex_escape(m.group(1)) + " " if m.group(1) else "") + f"${v}$ = {val_t}"
    return f"{tex_escape(name)}: {val_t}" if name else val_t


# ---------------------------------------------------------------- references
ARXIV_RX = re.compile(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})(?:v\d+)?")
DOI_RX = re.compile(r"doi\.org/(10\.[^?#]+)")


def ref_key(url):
    m = ARXIV_RX.search(url)
    return ("arxiv:" + m.group(1)) if m else url.split("#")[0].rstrip("/")


def fetch_references(urls, cache, warn):
    """Complete the cache with metadata for new links: arXiv API (else the arXiv abstract page's citation_*
    meta tags), Crossref, else the page title. An arXiv entry left blank by an earlier failed fetch is retried."""
    import time
    import xml.etree.ElementTree as ET
    todo = [u for u in urls if ref_key(u) not in cache
            or (ARXIV_RX.search(u) and not cache[ref_key(u)].get("title"))]
    for u in todo:
        cache.pop(ref_key(u), None)
    ids = sorted({ARXIV_RX.search(u).group(1) for u in todo if ARXIV_RX.search(u)})
    ns = {"a": "http://www.w3.org/2005/Atom"}
    for k in range(0, len(ids), 80):
        chunk = ids[k:k + 80]
        try:
            xml = fetch("https://export.arxiv.org/api/query?max_results=100&id_list=" + ",".join(chunk))
        except Exception as e:  # noqa: BLE001
            # The export API has answered 403 since 2026-12-02; the abstract pages still carry citation_* tags.
            print(f"note: arXiv API: {e}; reading abstract pages instead", file=sys.stderr)
            for aid in ids:
                try:
                    page = fetch(f"https://arxiv.org/abs/{aid}")
                except Exception as e2:  # noqa: BLE001
                    warn(f"arXiv abstract page {aid}: {e2}")
                    continue
                meta = lambda n: [htmlmod.unescape(v) for v in re.findall(  # noqa: E731
                    rf'<meta name="citation_{n}" content="([^"]*)"', page)]
                title = " ".join((meta("title") or [""])[0].split())
                if not title:
                    warn(f"arXiv abstract page {aid}: no citation_title")
                    continue
                cache["arxiv:" + aid] = {
                    "authors": [" ".join(reversed([p.strip() for p in a.split(",", 1)])) for a in meta("author")],
                    "title": title, "year": (meta("date") or [""])[0][:4],
                    "venue": f"arXiv:{aid}", "url": f"https://arxiv.org/abs/{aid}"}
                time.sleep(3)
            break
        for ent in ET.fromstring(xml).findall("a:entry", ns):
            aid = re.search(r"abs/(\d{4}\.\d{4,5})", ent.findtext("a:id", "", ns) or "")
            title = " ".join((ent.findtext("a:title", "", ns) or "").split())
            if not aid or not title or title == "Error":
                continue
            cache["arxiv:" + aid.group(1)] = {
                "authors": [a.findtext("a:name", "", ns) for a in ent.findall("a:author", ns)],
                "title": title, "year": (ent.findtext("a:published", "", ns) or "")[:4],
                "venue": f"arXiv:{aid.group(1)}", "url": f"https://arxiv.org/abs/{aid.group(1)}"}
        if k + 80 < len(ids):
            time.sleep(3)  # the arXiv API asks for 3 s between calls
    for u in todo:
        key = ref_key(u)
        if key in cache:
            continue
        entry = {"authors": [], "title": "", "year": "", "venue": "", "url": u.split("#")[0]}
        m = DOI_RX.search(u)
        try:
            if m:
                w = json.loads(fetch("https://api.crossref.org/works/" + m.group(1)))["message"]
                entry["authors"] = [" ".join(x for x in (a.get("given"), a.get("family")) if x) for a in w.get("author", [])]
                entry["title"] = (w.get("title") or [""])[0]
                entry["year"] = str((w.get("issued", {}).get("date-parts") or [[""]])[0][0])
                entry["venue"] = (w.get("container-title") or [""])[0]
            elif not ARXIV_RX.search(u):
                t = re.search(r"<title[^>]*>(.*?)</title>", fetch(u), re.S | re.I)
                entry["title"] = " ".join(htmlmod.unescape(t.group(1)).split()) if t else ""
        except Exception:  # noqa: BLE001
            pass
        entry["auto"] = True  # check by hand
        cache[key] = entry
    return cache


def surname(name):
    parts = name.replace(",", " ").split()
    return parts[-1] if parts else ""


def ref_sort_key(e):
    a = e.get("authors") or []
    return ((surname(a[0]) if a else e.get("title") or e.get("label", "")).lower(), e.get("year", ""))


def title_tex(t):
    """A title with its inline TeX ($^2$) kept as math and everything else escaped."""
    out, i = [], 0
    for m in re.finditer(r"\$([^$]*[\\^_][^$]*)\$", t):
        out += [tex_escape(t[i:m.start()]), "$" + m.group(1) + "$"]
        i = m.end()
    return "".join(out) + tex_escape(t[i:])


def ref_tex(e):
    a = e.get("authors") or []
    if len(a) > 8:
        auth = ", ".join(a[:8]) + ", et al."
    elif len(a) > 1:
        auth = ", ".join(a[:-1]) + " and " + a[-1]
    else:
        auth = a[0] if a else ""
    title = e.get("title") or e.get("label", "")
    parts = [tex_escape(auth) + (f" ({e['year']})" if e.get("year") else "") if auth else "",
             "\\emph{" + title_tex(title) + "}" if title else "",
             tex_escape(e.get("venue", "")) if e.get("venue") and not e.get("venue", "").startswith("arXiv") else "",
             f"\\href{{{url_escape(e['url'])}}}{{{tex_escape(e['venue'])}}}" if e.get("venue", "").startswith("arXiv")
             else f"\\url{{{e['url']}}}"]
    if not auth and e.get("year"):
        parts[1] += f" ({e['year']})"
    return ". ".join(p for p in parts if p) + "."


class Converter:
    def __init__(self, chapters, manifest, warn):
        self.chapters = chapters  # slug -> (num, title)
        self.manifest = manifest
        self.warn = warn
        self.labels = set()
        self.refs = set()
        self.refkeys = {}  # reference key -> hypertarget name
        self.cited = set()

    # ---------- chapter ----------
    def chapter(self, slug, soup, numbered):
        self.slug = slug
        self.numbered = numbered
        self.solutions, self.in_solution = [], False  # of the current exercise
        self.fn_text = {}
        self.fn_done = set()
        self.defer = 0
        self.fn_queue = []
        self.env = 0  # depth of environments where longtable is not allowed
        self.consumed = set()
        self.units = units_of(soup)
        self.unit_ids = {id(u): n for n, u in enumerate(self.units)}
        self.root = soup.select_one("div.book-chapter")
        fns = soup.select_one("section.footnotes")
        if fns:
            for li in fns.select("li[id]"):
                for b in li.select("a.fn-back"):
                    b.decompose()
                self.fn_text[li["id"]] = li
        col = soup.select_one("div.book-chapter section.bdr-col")
        body = self.children(col) + self.flush_solutions()
        cite = soup.select_one("section.book-cite")
        if cite:
            body += self.node(cite)
        return body

    # ---------- helpers ----------
    def children(self, el):
        return "".join(self.node(c) for c in el.children)

    def text(self, s):
        s = re.sub(r"\s+", " ", s)
        parts, i = [], 0
        for m in MATH_RX.finditer(s):
            parts.append(self.plain(s[i:m.start()]))
            if m.group(1) is not None:
                parts.append("$" + tex_math(m.group(1)).strip() + "$")
            else:
                parts.append("\\[" + tex_math(m.group(2)) + "\\]")
            i = m.end()
        parts.append(self.plain(s[i:]))
        return "".join(parts)

    def plain(self, s):
        if "\\(" in s or "\\)" in s:
            self.warn(f"{self.slug}: unmatched inline math in text node: {s[:80]!r}")
        s = tex_escape(s)
        s = re.sub(r'(^|[\s(\[])"', r"\1``", s)
        return s.replace('"', "''")

    def anchor(self, el):
        if el.get("id"):
            lbl = label_of(self.slug, el["id"])
            self.labels.add(lbl)
            return f"\\phantomsection\\label{{{lbl}}}"
        return ""

    def deferred(self, fn):
        """Run fn with footnotes deferred (marks now, texts after the outermost such element)."""
        self.defer += 1
        try:
            s = fn()
        finally:
            self.defer -= 1
        if self.defer == 0 and self.fn_queue:
            s += "".join(f"\\footnotetext[{n}]{{{t}}}" for n, t in self.fn_queue)
            self.fn_queue = []
        return s

    def in_env(self, fn):
        self.env += 1
        try:
            return fn()
        finally:
            self.env -= 1

    def tab_button(self, tid):
        return self.root.find("button", attrs={"data-tab": tid}) if tid and self.root else None

    # ---------- links ----------
    def link(self, a):
        href = a.get("href", "")
        inner = self.children(a)
        if href.startswith("#fn-"):
            return inner
        lbl = None
        if href.startswith("#"):
            lbl = label_of(self.slug, href[1:])
        elif href.startswith(BASE):
            page, _, frag = href[len(BASE):].partition("#")
            page = page.strip("/").split("?")[0]
            if page in self.chapters:
                lbl = label_of(page, frag) if frag else f"ch:{page or 'intro'}"
            else:
                return f"\\href{{{url_escape(SITE + href)}}}{{{inner}}}"
        if lbl:
            self.refs.add(lbl)
            return f"\\hyperref[{lbl}]{{{inner}}}"
        if href.startswith("/"):
            href = SITE + href
        if not href:
            return inner
        key = ref_key(href)
        if key in self.refkeys:
            self.cited.add(key)
            return f"\\hyperlink{{{self.refkeys[key]}}}{{{inner}}}"
        return f"\\href{{{url_escape(href)}}}{{{inner}}}"

    def footnote(self, sup):
        a = sup.find("a")
        if not a or not a.get("href", "").startswith("#fn-"):
            return f"\\textsuperscript{{{self.children(sup)}}}"
        fid = a["href"][1:]
        num = a.get_text(strip=True)
        if fid in self.fn_done or fid not in self.fn_text:
            if fid not in self.fn_text:
                self.warn(f"{self.slug}: footnote {fid} has no text")
            return f"\\textsuperscript{{{num}}}"
        self.fn_done.add(fid)
        saved = self.defer
        self.defer = 1  # no nested footnotes
        body = self.children(self.fn_text[fid]).strip()
        self.defer = saved
        if self.defer:
            self.fn_queue.append((num, body))
            return f"\\footnotemark[{num}]"
        return f"\\footnote[{num}]{{{body}}}"

    # ---------- the walker ----------
    SKIP_TAGS = ("script", "style", "noscript", "link", "button", "input", "select", "label", "nav", "svg")
    SKIP_CLS = ("v-narrow", "eq-narrow", "fn-back", "tabs", "book-part", "book-links", "book-comments",
                "footnotes", "cite-copy", "fig-lede", "book-nav", "scroll-hint")

    def node(self, el):
        if isinstance(el, Comment):
            return ""
        if isinstance(el, NavigableString):
            return self.text(str(el))
        if not isinstance(el, Tag) or id(el) in self.consumed:
            return ""
        cls = el.get("class", [])
        name = el.name
        if name in self.SKIP_TAGS or any(c in cls for c in self.SKIP_CLS):
            return ""
        if "bdr-fig" in cls or ("bdr-card" in cls and el.find(class_="fig-k", recursive=False)):
            answers = el.get("id") in ("fig-canvas-ridge", "fig-canvas-gain")  # of Exercise 12
            return (self.flush_solutions() if answers else "") + self.figure(el)
        if "fig-k" in cls:  # a figure whose parts are siblings in the text (tabbed maps)
            return self.loose_figure(el)
        if id(el) in self.unit_ids:
            return self.figure(None, [el])
        if name == "section":
            return self.anchor(el) + self.children(el)
        if name == "h2" and self.solutions:
            return self.flush_solutions() + self.node(el)
        if name in ("h2", "h3"):
            t = self.deferred(lambda: self.children(el)).strip()
            if self.env:
                return f"\n\n\\boxhead{{{t}}}{self.anchor(el)}\n\n"
            keep = self.keep_with_next(el)
            # A link in a heading overflows TeX's input stack once moved to the TOC and running heads:
            # those get the heading's text without links.
            plain = re.sub(r"\\hyperlink\{[^{}]*\}|\\hyperref\[[^\]]*\]", "", t)
            if self.numbered:
                short = f"[{plain}]" if plain != t else ""
                return f"\n\n{keep}\\section{short}{{{t}}}{self.anchor(el)}\n\n"
            return f"\n\n{keep}\\section*{{{t}}}\\addcontentsline{{toc}}{{section}}{{{plain}}}{self.anchor(el)}\n\n"
        if name == "h4":
            t = self.deferred(lambda: self.children(el)).strip()
            if self.env:
                return f"\n\n\\boxhead{{{t}}}{self.anchor(el)}\n\n"
            return f"\n\n\\subsection*{{{t}}}{self.anchor(el)}\n\n"
        if name == "p":
            body = self.children(el).strip()
            if not body:
                return self.anchor(el)
            if "small" in cls:
                body = f"{{\\small {body}\\par}}"
            return f"\n\n{self.anchor(el)}{body}\n\n"
        if name == "div":
            if "box" in cls:
                return self.statement(el)
            if "bdr-card" in cls:
                return self.card(el)
            if "takeaways" in cls:
                return self.headed(el, "takeaways-title")
            if "repo-card" in cls:
                return self.headed(el, "repo-name", inline=True)
            if "formula-card" in cls:
                return f"\n\n{self.anchor(el)}" + self.children(el) + "\n\n"
            if "eq" in cls:
                return self.display(el)
            if "card-v" in cls:
                return self.display(el)
            return self.anchor(el) + self.children(el)
        if name == "span":
            if el.get("data-tab-title"):
                return ""  # handled by the figure's caption
            return self.anchor(el) + self.children(el)
        if name == "figure":
            return f"\n\n{self.anchor(el)}" + self.children(el) + "\n\n"
        if name in ("strong", "b"):
            return f"\\textbf{{{self.children(el)}}}"
        if name in ("em", "i"):
            return f"\\emph{{{self.children(el)}}}"
        if name == "code":
            return f"\\texttt{{{self.children(el)}}}"
        if name == "br":
            return "\\newline{}" if self.env else "\\\\"
        if name == "sup":
            if "fn-ref" in cls:
                return self.footnote(el)
            return f"\\textsuperscript{{{self.children(el)}}}"
        if name == "sub":
            return f"\\textsubscript{{{self.children(el)}}}"
        if name == "a":
            return self.link(el)
        if name in ("ul", "ol"):
            return self.listing(el)
        if name == "li":
            body = re.sub(r"\s+(?=\\solutionlink\{)", " ", self.children(el).strip())
            return f"\\item {self.anchor(el)}{body}\n"
        if name == "dl":
            return self.in_env(lambda: "\n\n\\begin{description}[leftmargin=1.2em,style=nextline]\n" + self.children(el) + "\\end{description}\n\n")
        if name == "dt":
            return f"\\item[{{{self.children(el).strip()}}}]"
        if name == "dd":
            return self.children(el).strip() + "\n"
        if name == "details":
            return self.details(el)
        if name == "summary":
            return ""
        if name == "table":
            return self.table(el)
        if name == "pre":
            return self.pre(el)
        return self.anchor(el) + self.children(el)

    def keep_with_next(self, el):
        """A heading directly followed by a figure without a number (which stays in place) moves with it."""
        nxt = el.find_next_sibling(lambda t: isinstance(t, Tag))
        if nxt is None or nxt.find(class_="fig-k") is not None or "fig-k" in nxt.get("class", []):
            return ""
        if id(nxt) in self.unit_ids or any(nxt in u.parents for u in self.units):
            return "\\FloatBarrier\\Needspace{0.6\\textheight}"
        return ""

    def listing(self, el):
        kind = "enumerate" if el.name == "ol" else "itemize"
        opts = []
        if el.name == "ol":
            t = el.get("type")
            if t == "a":
                opts.append("label=(\\alph*)")
            elif t == "i":
                opts.append("label=(\\roman*)")
            if el.get("start"):
                opts.append(f"start={el['start']}")
        o = f"[{','.join(opts)}]" if opts else ""
        items = self.in_env(lambda: "".join(self.node(c) for c in el.children if isinstance(c, Tag)))
        if "\\item" not in items:
            return items
        return f"\n\n\\begin{{{kind}}}{o}\n{items}\\end{{{kind}}}\n\n"

    def display(self, el):
        s = el.get_text()
        m = re.search(r"\\\[(.*)\\\]", s, re.S) or re.fullmatch(r"\s*\\\((.*)\\\)\s*", s, re.S)
        if not m:
            return self.children(el)
        return f"\n\\[{tex_math(m.group(1))}\\]\n"

    def statement(self, el):
        """Definition, Lemma, Proposition, Corollary, Remark: a theorem-style block."""
        title = el.select_one(".bdr-title")
        tag = title.select_one(".tag") if title else None
        tag_t = self.text(tag.get_text()).strip() if tag else ""
        if tag:
            tag.extract()
        head = self.deferred(lambda: self.children(title)).strip() if title else ""
        if title:
            title.extract()
        proofs = [d.extract() for d in el.find_all("details", class_="proof", recursive=False)]
        body = self.deferred(lambda: self.in_env(lambda: self.children(el)))
        after = "".join(self.node(d) for d in proofs)
        name = f"{tag_t} ({head})" if tag_t and head else (tag_t or head)
        h = f"\\textbf{{{name}:}}" if tag_t else f"\\textbf{{{name}.}}"
        italic = re.match(r"(Definition|Proposition|Lemma|Corollary|Theorem|Assumption)\b", tag_t)
        first = next((c for c in el.children if isinstance(c, Tag)), None)
        if first is not None and (first.name in ("h3", "h4", "table", "ul", "ol", "dl") or
                                  any(x in first.get("class", []) for x in ("table-wrap", "eq"))):
            h += "\\par"
        kind = "remark" if "remark" in el.get("class", []) else "stmt"
        opt = "" if kind == "remark" or italic else "[\\upshape]"
        return (f"\n\n\\begin{{{kind}}}{opt}{{{h}}}{self.anchor(el)}\n{body.strip()}\n\\end{{{kind}}}\n\n"
                + after)

    def card(self, el):
        """A card of the Summary: a run-in heading, its formula, its text (the 'more' part included)."""
        k = el.select_one(".card-k")
        head = ""
        if k:
            head = self.children(k).strip()
            k.extract()
        body = self.deferred(lambda: self.children(el))
        return f"\n\n{self.anchor(el)}\\cardhead{{{head}}}\n{body.strip()}\n\n"

    def headed(self, el, title_cls, inline=False):
        head = ""
        t = el.select_one("." + title_cls)
        if t:
            head = self.children(t).strip()
            t.extract()
        body = self.children(el).strip()
        if inline:
            return f"\n\n{self.anchor(el)}\\noindent\\textbf{{{head}.}} {body}\n\n"
        return f"\n\n{self.anchor(el)}\\cardhead{{{head}}}\n{body}\n\n"

    def flush_solutions(self):
        """The solutions of the exercise that ends here, after its last question."""
        sols, self.solutions = self.solutions, []
        out = "\n\n\\FloatBarrier\\solutionshead\n\n" if sols else ""
        for n, lbl, body in sols:
            out += f"\n\n\\solution{{{n}}}{{{lbl}}}\n\n{body}\n\n"
        return out

    def details(self, el):
        cls = el.get("class", [])
        if "answer" in cls and el.parent.name == "li" and el.parent.parent.name == "ol":
            li = el.parent
            n = len(li.find_previous_siblings("li")) + 1
            lbl = f"{self.slug}:{li.parent.find_previous('h2').get('id', '')}-q{n}"
            env, self.env, self.in_solution = self.env, 0, True
            self.solutions.append((n, lbl, self.children(el).strip()))
            self.env, self.in_solution = env, False
            return f"\\solutionlink{{{lbl}}}"
        if "code-card" in cls:
            return self.code_card(el)
        s = el.find("summary")
        st = self.children(s).strip() if s else ""
        tag = s.find("span", class_="tag") if s else None
        if tag:  # "Remark 2" then its title, as the boxes of the page show them
            t0 = tag.get_text(" ", strip=True)
            st = t0 + ". " + st[len(t0):].strip() if st.startswith(t0) else st
        body = self.children(el)
        cap = el.find("caption")
        if s and cap and re.match(r"Table\s+\d+", s.get_text(" ", strip=True)):
            return f"\n\n{self.anchor(el)}" + body + "\n\n"  # the table's caption says it
        if "proof" in cls:
            body = re.sub(r"\s*\$\\blacksquare\$(?=(\s*\\end\{(?:enumerate|itemize)\})*\s*$)", "", body.strip())
            return f"\n\n{self.anchor(el)}\\begin{{proof}}[{st or 'Proof'}]\n" + body + "\n\\end{proof}\n\n"
        return f"\n\n{self.anchor(el)}\\detailshead{{{st}}}\n\n" + body + "\n\n"

    # ---------- figures ----------
    def loose_figure(self, key):
        """Figure N whose title, tabs and panels follow it as siblings."""
        members = [key]
        for sib in key.find_next_siblings():
            if not isinstance(sib, Tag):
                continue
            c = sib.get("class", [])
            if any(x in c for x in ("fig-title", "fig-cap", "tabs", "fig-lede")) or \
                    any(u is sib or sib in u.parents for u in self.units):
                members.append(sib)
                continue
            break
        for m in members:
            self.consumed.add(id(m))
        return self.figure(None, members)

    def figure(self, host, members=None):
        kids = members if members is not None else [c for c in host.children if isinstance(c, Tag)]
        key = title = None
        caps, after, units = [], [], []
        for c in kids:
            cls = c.get("class", [])
            if "fig-k" in cls:
                key = c
            elif "fig-title" in cls:
                title = c
            elif "fig-cap" in cls:
                caps.append(c)
            elif any(x in cls for x in ("fig-lede", "tabs", "scroll-hint")):
                pass
            else:
                inner = [u for u in self.units if u is c or c in u.parents]
                if inner:
                    units += inner
                    # text inside the unit's wrapper (a map's caption) belongs to the panels
                else:
                    after.append(c)
        return self.deferred(lambda: self.render_figure(host, key, title, caps, units)) + \
            "".join(self.node(a) for a in after)

    def render_figure(self, host, key, title, caps, units):
        panels = []
        for u in units:
            e = self.manifest.get(f"{self.slug or 'intro'}-{self.unit_ids[id(u)]:02d}")
            if not e:
                self.warn(f"{self.slug}: figure unit {self.unit_ids[id(u)]} has no picture")
                continue
            for p in e["panels"]:
                tab = self.tab_button(p.get("panel_id") or u.get("id"))
                src = u.find(id=p["panel_id"]) if p.get("panel_id") else u
                fc = src.find(["figcaption"]) if src is not None else None
                sub = src.select_one("p.fig-sub") if src is not None else None
                text = "" if p.get("nocap") else " ".join(self.children(x).strip() for x in (fc, sub) if x is not None)
                panels.append({**p, "tab": self.plain(tab.get_text(" ", strip=True)) if tab else "",
                               "tab_id": (p.get("panel_id") or u.get("id", "")) if tab else "", "text": text})
        if not panels:
            return ""
        descs = [[desc_tex(d) for d in p.get("desc", [])] for p in panels]
        common = [d for d in descs[0] if all(d in ds for ds in descs)] if len(panels) > 1 else descs[0]
        # caption
        num, url = "", ""
        if key is not None:
            t = key.get_text(" ", strip=True)
            num = re.sub(r"^Figure\s*", "", t.split("·")[0].strip())
            if "interactive" in t:
                url = f"{SITE}{BASE}{self.slug + '/' if self.slug else ''}#{key.get('id', '')}"
        cap = []
        if title is not None:
            spans = title.find_all(attrs={"data-tab-title": True})
            if spans:
                for sp in spans:
                    i = next((j for j, p in enumerate(panels) if p["tab_id"] == sp["data-tab-title"]), None)
                    if i is not None:
                        cap.append(f"({LETTERS[i]}) " + self.children(sp).strip())
            else:
                cap.append(self.children(title).strip())
        if len(panels) == 1 and panels[0]["text"]:
            cap.append(panels[0]["text"])
        cap += [self.children(c).strip() for c in caps]
        if common:
            cap.append("Settings: " + ", ".join(common) + ".")
        cap = [c if re.search(r"[.!?)]\}*$|\\\]$", c) else c + "." for c in cap if c]
        if not num and units and "calc" in (units[0].get("class") or []):
            cap.insert(0, "The throughput calculator, interactive online, at its default settings.")
            url = f"{SITE}{BASE}{self.slug}/#calc"
        # panels
        body = []
        if len(panels) == 1:
            p = panels[0]
            frac = min(1.0, p["w"] / COL)
            body.append(f"\\figpanel{{{frac:.3f}}}{{figures/{p['file']}}}")
            height = 162 * frac * p["h"] / p["w"]
        else:
            height = 0
            for i, (p, ds) in enumerate(zip(panels, descs)):
                own = [p["tab"]] + [d for d in ds if d not in common] + [tex_escape(p.get("label", ""))]
                lab = ", ".join(x for x in own if x)
                if p["text"]:
                    lab = (lab + ". " if lab else "") + p["text"]
                body.append(f"\\subpanel{{{LETTERS[i]}}}{{figures/{p['file']}}}{{{lab}}}")
                body.append("\\hfill" if i % 2 == 0 and i + 1 < len(panels) else "\\par\\medskip")
                if i % 2 == 0:
                    height += 79 * p["h"] / p["w"] + 10
        lbls = "".join(self.anchor(x) for x in (key, host) if x is not None)
        for u in units:
            lbls += self.anchor(u)
        caption = f"\\figcap{{{tex_escape(num)}}}{{{' '.join(cap)}}}{{{url_escape(url) if url else ''}}}{lbls}"
        inner = "\n".join(body) + "\n" + caption
        if num and height + 25 < 205 and not self.in_solution:
            return f"\n\n\\begin{{figure}}[!htbp]\\centering\n{inner}\n\\end{{figure}}\n\n"
        return f"\n\n\\Needspace{{{min(height, 120) + 20:.0f}mm}}\\begin{{bigfigure}}\n{inner}\n\\end{{bigfigure}}\n\n"

    # ---------- tables ----------
    def table(self, el):
        in_box = self.env > 0
        return self.deferred(lambda: self._table(el, in_box))

    def _table(self, el, in_box):
        rows = []
        cap = el.find("caption")
        cap_t = self.anchor(cap) + self.children(cap).strip() if cap else ""
        for tr in el.find_all("tr"):
            if tr.find_parent("table") is not el:
                continue
            head_row = tr.find_parent("thead") is not None
            cells = [(c, int(c.get("colspan", 1)), head_row or c.name == "th") for c in tr.find_all(["td", "th"], recursive=False)]
            rows.append((tr, cells, head_row))
        ncol = max((sum(s for _, s, _ in cells) for _, cells, _ in rows), default=1)
        # Column widths in proportion to the length of what they hold (math counts a third).
        need = [4.0] * ncol
        for _, cells, _ in rows:
            j = 0
            for c, span, _ in cells:
                if span == 1:
                    t = re.sub(r"<[^>]+>", "", str(c))
                    mth = sum(len(m.group(0)) for m in MATH_RX.finditer(t))
                    need[j] = max(need[j], min(len(t) - mth + mth / 3.2, 70))
                j += span
        avail = 1.0 - 0.025 * ncol
        widths = [max(avail * x / sum(need), 0.07) for x in need]
        widths = [w * avail / sum(widths) for w in widths]
        spec = "".join(f">{{\\raggedright\\arraybackslash}}p{{{w:.3f}\\linewidth}}" for w in widths)
        lines, last_head = [], False
        for tr, cells, head_row in rows:
            parts, j, first = [], 0, True
            for c, span, is_head in cells:
                body = self.in_env(lambda: self.children(c)).strip()
                if first and span > 1:
                    body = "{}" + self.anchor(tr) + body
                first = False
                body = re.sub(r"\n\s*\n", " \\newline ", body).strip()
                if is_head:
                    body = f"\\textbf{{{body}}}" if body else ""
                if span > 1:
                    w = sum(widths[j:j + span]) + 0.025 * (span - 1)
                    body = f"\\multicolumn{{{span}}}{{>{{\\raggedright\\arraybackslash}}p{{{w:.3f}\\linewidth}}}}{{{body}}}"
                parts.append(body)
                j += span
            line = " & ".join(parts) + " \\\\"
            if not line.startswith("\\multicolumn"):
                line = "{}" + self.anchor(tr) + line
            if last_head and not head_row:
                lines.append("\\midrule")
            lines.append(line)
            last_head = head_row
        size = "\\footnotesize" if ncol >= 5 else "\\small"
        body = "\n".join(lines)
        captex = f"\\tabcap{{{cap_t}}}\n" if cap_t else ""
        if in_box:
            return f"\n\n{captex}{{{size}\\upshape\\noindent\\begin{{tabular}}{{@{{}}{spec}@{{}}}}\n\\toprule\n{body}\n\\bottomrule\n\\end{{tabular}}\\par}}\n\n"
        return f"\n\n{captex}{{{size}\\begin{{longtable}}{{@{{}}{spec}@{{}}}}\n\\toprule\n{body}\n\\bottomrule\n\\end{{longtable}}}}\n\n"

    # ---------- code ----------
    def pre(self, el):
        return "\n\n\\begin{Verbatim}[breaklines,fontsize=\\footnotesize]\n" + el.get_text().rstrip("\n") + "\n\\end{Verbatim}\n\n"

    TOK = {"k": "Tkw", "kn": "Tkw", "kd": "Tkw", "kc": "Tkw", "kr": "Tkw", "ow": "Tkw",
           "s": "Tst", "s1": "Tst", "s2": "Tst", "sd": "Tst", "sa": "Tst", "se": "Tst", "si": "Tst", "sh": "Tst",
           "m": "Tnum", "mi": "Tnum", "mf": "Tnum", "mh": "Tnum", "il": "Tnum",
           "c": "Tcom", "c1": "Tcom", "cm": "Tcom", "ch": "Tcom", "nf": "Tfn", "fm": "Tfn", "nc": "Tfn",
           "nb": "Tbi", "bp": "Tbi", "nd": "Tcom"}

    @staticmethod
    def vb(s):
        return s.translate({92: "\\PYZbs{}", 123: "\\PYZob{}", 125: "\\PYZcb{}", ord("⋮"): "\\PYvdots{}"})

    def code_card(self, el):
        s = el.find("summary")
        f = s.select_one(".code-file")
        n = s.select_one(".code-n")
        cap = s.select_one(".code-cap")
        head = f"\\texttt{{{tex_escape(f.get_text()) if f else ''}}}" + (f" \\textperiodcentered{{}} {tex_escape(n.get_text())}" if n else "")
        cap_t = self.deferred(lambda: self.children(cap)).strip() if cap else ""
        lines = []
        for cl in el.select(".code-body .cl"):
            ln = cl.select_one(".ln")
            num = ln.get_text() if ln else ""
            if ln:
                ln.extract()
            parts = []
            for t in cl.children:
                txt = t.get_text() if isinstance(t, Tag) else str(t)
                mac = self.TOK.get((t.get("class") or [""])[0]) if isinstance(t, Tag) else None
                if mac:
                    parts.append(re.sub(r"[^ ]+", lambda m: f"\\{mac}{{{self.vb(m.group(0))}}}", txt))
                else:
                    parts.append(self.vb(txt))
            lines.append((f"\\PYln{{{self.vb(num)}}}" if num else "") + "".join(parts).rstrip())
        foot = el.select_one(".code-foot")
        foot_t = self.children(foot).strip() if foot else ""
        code = "\n".join(lines)
        return (f"\n\n\\begin{{codecard}}{{{head}}}{self.anchor(el)}\n{{\\small {cap_t}\\par}}\n"
                f"\\begin{{Verbatim}}[commandchars=\\\\\\{{\\}},breaklines,breakindent=3.2em,fontsize=\\scriptsize]\n{code}\n\\end{{Verbatim}}\n"
                f"{{\\footnotesize\\color{{muted}} {foot_t}\\par}}\n\\end{{codecard}}\n\n")


def units_of(soup):
    col = soup.select_one("div.book-chapter") or soup
    found = [u for u in col.select(UNIT_SEL) if not u.find_parent(class_="v-narrow")]
    ids = {id(u) for u in found}
    return [u for u in found if not any(id(p) in ids for p in u.parents)]


# ---------------------------------------------------------------- figures
CAPTURE_JS = r"""
(sel) => {
  const els = [...document.querySelectorAll('div.book-chapter ' + sel.split(',').join(',div.book-chapter '))]
     .filter(e => !e.closest('.v-narrow'));
  const set = new Set(els);
  const units = els.filter(e => { for (let p = e.parentElement; p; p = p.parentElement) if (set.has(p)) return false; return true; });
  units.forEach((u, i) => u.setAttribute('data-unit', i));
  return units.map(u => { const h = u.closest('.bdr-fig, .bdr-card');
    return {id: u.id || '', fig: u.dataset.fig || u.dataset.mfig || '', cls: (u.className.baseVal ?? u.className) || '',
      host: h ? h.id || '' : '', figk: (h && h.querySelector('.fig-k') || {}).id || '',
      hidden: u.hidden, svg: u.tagName.toLowerCase() === 'svg', calc: u.classList.contains('calc')}; });
}
"""

# The settings that the figure's controls show, read before they are hidden.
DESCRIBE_JS = r"""
(i) => {
  const u = document.querySelector(`[data-unit="${i}"]`);
  const root = u.closest('.bdr-fig') || u.closest('.breakout') || u;
  const t = e => e ? e.textContent.replace(/\s+/g, ' ').trim() : '';
  // a label's text, with sub- and superscripts kept as _{..} and ^{..}
  const tx = e => { let s = ''; e.childNodes.forEach(n => {
      if (n.nodeType === 3) s += n.textContent;
      else if (n.tagName === 'SUB') s += '_{' + n.textContent + '}';
      else if (n.tagName === 'SUP') s += '^{' + n.textContent + '}';
      else if (n.nodeType === 1) s += tx(n); });
    return s.replace(/\s+/g, ' ').trim(); };
  const out = [];
  root.querySelectorAll('.fig-controls label, .calc-controls label').forEach(l => {
    const sel = l.querySelector('select'), inp = l.querySelector('input'), o = l.querySelector('output');
    const c = l.cloneNode(true); c.querySelectorAll('select, input, output').forEach(x => x.remove());
    const iv = c.querySelector('i');
    let val;
    if (sel) val = sel.selectedOptions[0] ? t(sel.selectedOptions[0]) : '';
    else if (o) val = t(o);
    else if (inp && inp.type === 'checkbox') val = inp.checked ? 'on' : 'off';
    else if (inp && inp.type !== 'range') val = inp.value;
    else return;
    out.push({name: tx(c), val, v: iv ? t(iv) : ''});
  });
  root.querySelectorAll('.fig-controls .ctl').forEach(c => {
    const lab = c.querySelector('[id]'), on = c.querySelector('button[aria-pressed="true"]');
    if (!lab || !on) return;
    const iv = lab.querySelector('i');
    out.push({name: tx(lab), val: t(on), v: iv ? t(iv) : ''});
  });
  return out;
}
"""

HIDE = (".fig-controls,.hw-note,.readout,.scroll-hint,figcaption,.fig-sub,.calc-sticky,.tabs,.legend .muted.copy,"
        ".hov,.cross,.bdr-tooltip,.tip,.tooltip")

ISOLATE_JS = r"""
([i, pad, hide]) => {
  const e = document.querySelector(`[data-unit="${i}"]`);
  const r = e.getBoundingClientRect();
  e.classList.add('pdf-target');
  const st = document.createElement('style'); st.id = 'pdfst';
  const h = hide.split(',').map(s => '.pdf-target ' + s).join(',');
  st.textContent = `html,body{margin:0!important;background:#fff!important}
   body *{visibility:hidden!important}
   .pdf-target,.pdf-target *{visibility:visible!important}
   ${h}{display:none!important}
   .pdf-target, .pdf-target *, .pdf-target text, .pdf-target tspan{font-family:'LMRoman',serif!important}
   .pdf-target{position:fixed!important;left:${pad}px!important;top:${pad}px!important;margin:0!important;width:${r.width}px!important;
     max-width:none!important;background:#fff!important;z-index:2147483647!important;transform:none!important}`;
  document.head.appendChild(st);
  const r2 = e.getBoundingClientRect();
  return {w: r2.width, h: r2.height};
}
"""

UNISOLATE_JS = r"""
(i) => { const e = document.querySelector(`[data-unit="${i}"]`); e.classList.remove('pdf-target');
  const s = document.getElementById('pdfst'); if (s) s.remove(); }
"""

CLICK_JS = r"""
([i, label]) => {
  const u = document.querySelector(`[data-unit="${i}"]`);
  const root = u.closest('.bdr-fig') || u.closest('.breakout') || u.parentElement;
  const bs = [...root.querySelectorAll('button')];
  const t = b => b.textContent.trim();
  const b = bs.find(b => t(b) === label) || bs.find(b => t(b).startsWith(label));
  if (!b) return false;
  b.click(); return true;
}
"""

FONTS = {"regular": "lmroman10-regular.otf", "italic": "lmroman10-italic.otf",
         "bold": "lmroman10-bold.otf", "bolditalic": "lmroman10-bolditalic.otf"}
FONT_CSS = "".join(
    f"@font-face{{font-family:'LMRoman';src:url('https://latex-fonts.invalid/{f}');"
    f"font-style:{'italic' if 'italic' in k else 'normal'};font-weight:{700 if 'bold' in k else 400}}}"
    for k, f in FONTS.items())


async def capture(chapters, outdir, warn, only=None):
    from playwright.async_api import async_playwright
    figdir = outdir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    pad = 3
    fontfiles = {f: Path(subprocess.run(["kpsewhich", f], capture_output=True, text=True).stdout.strip()) for f in FONTS.values()}

    async def serve_font(route):
        name = route.request.url.rsplit("/", 1)[-1]
        await route.fulfill(body=fontfiles[name].read_bytes(), content_type="font/otf",
                            headers={"Access-Control-Allow-Origin": "*"})

    async with async_playwright() as p:
        # On a loaded laptop (swapping, Low Power Mode) Chrome can take minutes to start: wait for it.
        browser = await p.chromium.launch(channel="chrome", timeout=600000)
        ctx = await browser.new_context(viewport={"width": PAGE_W, "height": 1000}, color_scheme="light")
        ctx.set_default_timeout(120000)  # every locator action (scroll, click, screenshot), not 30 s
        await ctx.route("https://latex-fonts.invalid/**", serve_font)
        await ctx.add_init_script("try{localStorage.setItem('theme','light')}catch(e){}")

        async def fresh_page():
            pg = await ctx.new_page()
            await pg.emulate_media(media="screen", color_scheme="light")
            return pg

        page = await fresh_page()
        for slug in chapters:
            if only is not None and slug not in only:
                continue
            # A third-party request (comments, CDN) can keep the network busy: retry, then settle for "load"
            # followed by a longer wait.
            url = SITE + BASE + (slug + "/" if slug else "")
            for attempt, until in enumerate(("networkidle", "networkidle", "load", "load")):
                try:
                    await page.goto(url, wait_until=until, timeout=120000)
                    break
                except Exception as e:  # noqa: BLE001
                    if attempt == 3:
                        raise
                    print(f"note: {url}: {str(e).splitlines()[0]}; retrying in a new tab", file=sys.stderr)
                    # Navigating the same tab again while its timed-out load still runs gives net::ERR_ABORTED.
                    try:
                        await page.close()
                    except Exception:  # noqa: BLE001
                        pass
                    page = await fresh_page()
            if until == "load":
                await page.wait_for_timeout(8000)
            await page.add_style_tag(content=FONT_CSS)
            await page.wait_for_timeout(2000)
            # Folded parts (solutions, proofs, number tables) are printed open, so their figures too.
            await page.evaluate("document.querySelectorAll('details').forEach(d => d.open = true)")
            await page.evaluate("document.fonts.load(\"16px LMRoman\")")
            await page.wait_for_timeout(1200)
            units = await page.evaluate(CAPTURE_JS, UNIT_SEL)
            for i, u in enumerate(units):
                key = f"{slug or 'intro'}-{i:02d}"
                panels = []
                if u["hidden"] and u["id"]:
                    await click_tab(page, u["id"])
                if u["calc"]:
                    # The calculator: each chart alone, at the default settings.
                    # Panels are read from the calculator's tab buttons (the site renames them); charts are
                    # drawn narrow, the gain map keeps its width.
                    calc_panels = await page.evaluate(
                        "(i)=>[...document.querySelectorAll(`[data-unit=\"${i}\"] button[data-tab]`)]"
                        ".map(b=>b.dataset.tab).filter(id=>document.getElementById(id))"
                        ".map(id=>({id, map: document.getElementById(id).classList.contains('mapfig')}))", i)
                    if not calc_panels:
                        raise SystemExit(f"{url}: calculator has no tab panels")
                    for cp in calc_panels:
                        pid = cp["id"]
                        await click_tab(page, pid)
                        if not cp["map"]:
                            await page.evaluate("([id, w])=>{const e=document.getElementById(id); e.style.width=w+'px'; e.style.maxWidth=w+'px'; window.dispatchEvent(new Event('resize'))}", [pid, NARROW])
                        await page.wait_for_timeout(700)
                        await page.evaluate("(id)=>document.getElementById(id).setAttribute('data-unit', 'p-' + id)", pid)
                        # Each panel keeps its own legend (AR / TD, the map's key) and the slider row, which
                        # states the context C; the caption is left out.
                        sh = await shoot(page, "p-" + pid, figdir, f"{key}-{pid}", pad)
                        sh["desc"] = await page.evaluate(DESCRIBE_JS, i)
                        sh["panel_id"], sh["nocap"] = pid, True
                        panels.append(sh)
                    manifest[key] = {"panels": panels, "fig": "calc", "host": u["host"]}
                    print(f"  {key} calculator: {len(panels)} chart(s)", flush=True)
                    continue
                states = STATES.get(u["host"]) or STATES.get(u["fig"]) or [[]]
                # Panels of a multi-state figure, and tabs shown side by side, are drawn narrow.
                narrow = (len(states) > 1 or "tabpanel" in u["cls"]) and not u["svg"] and u["fig"] not in KEEP_WIDTH
                if narrow:
                    await page.evaluate("([i, w])=>{const e=document.querySelector(`[data-unit=\"${i}\"]`); e.style.width=w+'px'; e.style.maxWidth=w+'px'; window.dispatchEvent(new Event('resize'))}", [i, NARROW])
                    await page.wait_for_timeout(700)
                for si, st in enumerate(states):
                    plabel = ""
                    if isinstance(st, dict):
                        plabel, st = st["label"], st["clicks"]
                    ok = True
                    for lab in st:
                        ok = ok and await page.evaluate(CLICK_JS, [i, lab])
                        await page.wait_for_timeout(250 if lab == "Step" else 500)
                    if not ok:
                        warn(f"{key}: could not click {st}")
                    desc = await page.evaluate(DESCRIBE_JS, i)
                    sh = await shoot(page, i, figdir, f"{key}{'-' + str(si) if len(states) > 1 else ''}", pad)
                    sh["desc"], sh["label"] = desc, plabel
                    panels.append(sh)
                if narrow:
                    await page.evaluate("(i)=>{const e=document.querySelector(`[data-unit=\"${i}\"]`); e.style.width=''; e.style.maxWidth=''; window.dispatchEvent(new Event('resize'))}", i)
                    await page.wait_for_timeout(400)
                manifest[key] = {"panels": panels, "fig": u["fig"], "host": u["host"]}
                print(f"  {key} {u['figk'] or u['fig'] or u['cls']}: {len(panels)} panel(s)", flush=True)
        await browser.close()
    return manifest


async def click_tab(page, tid):
    await page.evaluate("(id)=>{const b=document.querySelector(`button[data-tab=\"${id}\"]`); if(b) b.click()}", tid)
    await page.wait_for_timeout(900)


async def shoot(page, i, figdir, name, pad, extra_hide=""):
    from pypdf import PdfReader, PdfWriter
    await page.mouse.move(1, 1)
    await page.locator(f'[data-unit="{i}"]').scroll_into_view_if_needed()
    await page.wait_for_timeout(300)
    size = await page.evaluate(ISOLATE_JS, [i, pad, HIDE + extra_hide])
    await page.wait_for_timeout(400)
    path = figdir / f"{name}.pdf"
    # The page keeps the screen's width, so that the print layout matches the screen layout (a page as
    # narrow as the figure would trigger the site's phone styles); the PDF is then cropped to the figure.
    W, H = max(PAGE_W, size["w"] + 2 * pad + 4), size["h"] + 2 * pad
    await page.pdf(path=str(path), width=f"{W:.0f}px", height=f"{H:.0f}px",
                   print_background=True, page_ranges="1", margin={"top": "0", "left": "0", "right": "0", "bottom": "0"})
    await page.evaluate(UNISOLATE_JS, i)
    r = PdfReader(str(path))
    pg = r.pages[0]
    top = float(pg.mediabox.top)
    box = (0, top - (size["h"] + 2 * pad) * 0.75, (size["w"] + 2 * pad) * 0.75, top)
    pg.mediabox.lower_left, pg.mediabox.upper_right = box[:2], box[2:]
    pg.cropbox.lower_left, pg.cropbox.upper_right = box[:2], box[2:]
    w = PdfWriter()
    w.add_page(pg)
    with open(path, "wb") as f:
        w.write(f)
    if path.stat().st_size > 1_000_000:
        # Heat maps print as one rectangle per cell: a 300-dpi picture is lighter and faster to display.
        png = path.with_suffix(".png")
        # Ghostscript occasionally fails mid-page ("Page drawing error", exit 0) and leaves a blank white
        # picture (2026-12-22, examples-01): retry, and stop the build rather than ship a blank figure.
        for attempt in range(3):
            subprocess.run(["magick", "-density", "300", str(path), "-background", "white", "-alpha", "remove",
                            "-define", "png:compression-level=9", str(png)], check=True)
            sd = subprocess.run(["magick", "identify", "-format", "%[fx:standard_deviation]", str(png)],
                                capture_output=True, text=True, check=True).stdout.strip()
            if float(sd) > 0:
                break
            print(f"note: {png.name} rasterised blank (attempt {attempt + 1}), retrying", file=sys.stderr)
        else:
            raise RuntimeError(f"{png.name}: rasterised blank three times from {path.name}")
        path.unlink()
        path = png
    return {"file": path.name, "w": size["w"], "h": size["h"]}


# ---------------------------------------------------------------- document
PREAMBLE = r"""\documentclass[11pt,a4paper,oneside,openany]{book}
%% Generated by bin/build-roofline-latex.py in vdeborto.github.io from the published website.
%% Do not edit by hand: the nightly sync overwrites main.tex, abstract.tex, chapters/ and figures/.
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage[varqu,varl]{inconsolata}
\usepackage[a4paper,margin=2.5cm,headheight=14pt]{geometry}
\usepackage{amsmath,amssymb,amsthm}
\usepackage{dsfont}
\usepackage{microtype}
\usepackage{graphicx}
\usepackage[table]{xcolor}
\usepackage{booktabs,longtable,array}
\usepackage[shortlabels]{enumitem}
\usepackage{fvextra}
\usepackage[most]{tcolorbox}
\usepackage{needspace}
\usepackage{placeins}
\usepackage{pifont}
\usepackage{titlesec}
\usepackage{fancyhdr}
\usepackage{xurl}
\usepackage[hyperfootnotes=false,colorlinks=true,linkcolor=linkblue,urlcolor=linkblue,citecolor=linkblue,bookmarksnumbered]{hyperref}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0.5em}
\setlength{\LTpre}{0.5em}
\setlength{\LTpost}{0.8em}
\setcounter{tocdepth}{1}
\setcounter{secnumdepth}{1}
\renewcommand{\topfraction}{0.9}
\renewcommand{\bottomfraction}{0.8}
\renewcommand{\textfraction}{0.07}
\renewcommand{\floatpagefraction}{0.8}
\setcounter{totalnumber}{4}
\setlength{\textfloatsep}{14pt plus 3pt minus 3pt}
\setlength{\floatsep}{12pt plus 3pt minus 3pt}
\definecolor{arcolor}{HTML}{3C6480}
\definecolor{tdcolor}{HTML}{B8582E}
\definecolor{meascolor}{HTML}{C453C8}
\definecolor{muted}{HTML}{6E6F77}
\definecolor{ink2}{HTML}{3A3A40}
\definecolor{linkblue}{HTML}{2A5D8F}
\definecolor{rule}{HTML}{C9C6BC}
\definecolor{intmem}{HTML}{2F7D63}
\definecolor{intcomp}{HTML}{5A4FA0}
\newcommand{\arq}[1]{{\color{arcolor}#1}}
\newcommand{\tdq}[1]{{\color{tdcolor}#1}}
\newcommand{\lt}{<}
\newcommand{\gt}{>}
% page style
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\small\color{muted}\leftmark}
\fancyhead[R]{\small\color{muted}\thepage}
\renewcommand{\headrulewidth}{0pt}
\fancypagestyle{plain}{\fancyhf{}\fancyfoot[C]{\small\color{muted}\thepage}\renewcommand{\headrulewidth}{0pt}}
% headings
\titleformat{\chapter}[display]{\normalfont\bfseries\LARGE}{}{0pt}{}
\titlespacing*{\chapter}{0pt}{-10pt}{22pt}
\titleformat{\section}{\normalfont\Large\bfseries}{\thesection}{0.8em}{}
\titleformat{\subsection}{\normalfont\normalsize\bfseries}{}{0pt}{}
\titlespacing*{\section}{0pt}{1.6em}{0.6em}
\titlespacing*{\subsection}{0pt}{1.1em}{0.3em}
\newcommand{\bookchapter}[6]{% number line, title, label, contents line, counter, appendix letter?
  \chapter*{{\normalsize\mdseries\color{muted}#1\strut}\\[0.25em]#2}\phantomsection\label{#3}%
  \addcontentsline{toc}{chapter}{#4}\markboth{#2}{#2}\setcounter{chapter}{#5}\setcounter{section}{0}}
% statements, cards, figures
\definecolor{thmbg}{HTML}{F0F5F8}
\newtcolorbox{stmt}[2][\itshape]{enhanced,breakable,frame hidden,colback=thmbg,arc=0pt,boxrule=0pt,
  left=10pt,right=10pt,top=8pt,bottom=8pt,before skip=1em,after skip=1em,fontupper=#1,
  before upper={\let\boxhead\stmthead{\upshape#2}\ }}
\newcommand{\stmthead}[1]{\par\smallskip\noindent\textbf{\upshape#1}\par\nopagebreak}
\newtcolorbox{remark}[1]{enhanced,breakable,frame hidden,colback=thmbg,arc=0pt,boxrule=0pt,
  left=10pt,right=10pt,top=8pt,bottom=8pt,before skip=1em,after skip=1em,before upper={#1\ }}
\newcommand{\boxhead}[1]{\par\smallskip\noindent\textit{#1}\par\nopagebreak}
\newcommand{\detailshead}[1]{\par\smallskip\noindent\textbf{#1}\par\nopagebreak}
\newcommand{\cardhead}[1]{\par\medskip\noindent\textbf{#1}\par\nopagebreak}
\newcommand{\solutionlink}[1]{\unskip\ \mbox{\small(\hyperref[sol:#1]{solution, p.~\pageref*{sol:#1}})}\phantomsection\label{#1}}
\newcommand{\solutionshead}{\Needspace{9\baselineskip}\subsection*{Solutions}}
\newcommand{\solution}[2]{\par\Needspace{4\baselineskip}\medskip\noindent\phantomsection\label{sol:#2}\textbf{\hyperref[#2]{Question #1}.}\par\nopagebreak}
\newcommand{\tabcap}[1]{\par\Needspace{6\baselineskip}\noindent{\small #1}\par\nopagebreak}
\newenvironment{reflist}{\small\setlength{\parskip}{0.35em}\raggedright}{\par}
\newcommand{\refentry}[2]{\par\hangindent=1.5em\hangafter=1\hypertarget{#1}{}#2\par}
\newcommand{\figpanel}[2]{\includegraphics[width=#1\linewidth,height=0.72\textheight,keepaspectratio]{#2}\par}
\newcommand{\subpanel}[3]{\begin{minipage}[t]{0.485\linewidth}\centering
  \includegraphics[width=\linewidth,height=0.4\textheight,keepaspectratio]{#2}\par\smallskip
  {\footnotesize (#1) #3\par}\end{minipage}}
\newcommand{\figcap}[3]{\par\smallskip{\small\raggedright\ifx&#1&\else\textbf{Figure~#1.}\ \fi#2%
  \ifx&#3&\else\ {\color{muted}\href{#3}{Interactive version.}}\fi\par}}
\newenvironment{bigfigure}{\par\medskip\centering}{\par\medskip}
\newtcolorbox{codecard}[1]{enhanced,breakable,colback=white,colframe=rule,boxrule=0.4pt,arc=1pt,
  left=6pt,right=6pt,top=4pt,bottom=4pt,before skip=0.8em,after skip=0.8em,
  title={\small #1},fonttitle=\normalfont,coltitle=black,colbacktitle=black!4,parbox=false}
\def\PYZbs{\char`\\}\def\PYZob{\char`\{}\def\PYZcb{\char`\}}
\newcommand{\PYvdots}{\ensuremath{\vdots}}
\newcommand{\PYln}[1]{\makebox[2.4em][r]{\color{muted}#1}\hspace{0.8em}}
\newcommand{\Tkw}[1]{\textcolor{intcomp}{#1}}
\newcommand{\Tst}[1]{\textcolor{intmem}{#1}}
\newcommand{\Tnum}[1]{\textcolor{tdcolor}{#1}}
\newcommand{\Tcom}[1]{\textcolor{muted}{#1}}
\newcommand{\Tfn}[1]{\textcolor{arcolor}{\bfseries #1}}
\newcommand{\Tbi}[1]{\textcolor{arcolor}{#1}}
\usepackage{newunicodechar}
\newunicodechar{⋮}{\ensuremath{\vdots}}
\newunicodechar{→}{\ensuremath{\to}}
\newunicodechar{≈}{\ensuremath{\approx}}
\newunicodechar{−}{\ensuremath{-}}
\newunicodechar{★}{\ding{72}}
\newunicodechar{☆}{\ding{73}}
\newunicodechar{▶}{\ensuremath{\blacktriangleright}}
\newunicodechar{◀}{\ensuremath{\blacktriangleleft}}
\newunicodechar{↩}{}
\newunicodechar{Γ}{\ensuremath{\Gamma}}
\newunicodechar{η}{\ensuremath{\eta}}
\hypersetup{pdftitle={%TITLE%},pdfauthor={Valentin De Bortoli}}
\begin{document}
\frontmatter
\thispagestyle{empty}
\begin{center}
\vspace*{2.5cm}
{\LARGE\bfseries %TITLE%\par}
\vspace{0.7em}
{\large %SUBTITLE%\par}
\vspace{1.6em}
{\large Valentin De Bortoli\par}
\vspace{0.4em}
{\small %DATE%\par}
\end{center}
\vspace{2.2em}
\begin{center}\begin{minipage}{0.84\linewidth}
\small\textbf{Abstract.}\enspace\input{abstract}
\end{minipage}\end{center}
\vfill
{\small\color{muted} This paper is also published as an interactive web page, \url{%URL%}, whose figures can be explored and whose calculator evaluates the gain for other accelerators and models. This version was generated from the web page on %DATE%.\par}
\newpage
\tableofcontents
\mainmatter
"""


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (book-latex-build)"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    out = Path(a.out).expanduser().resolve()
    (out / "chapters").mkdir(parents=True, exist_ok=True)
    problems = []

    def warn(msg):
        problems.append(msg)
        print("WARNING:", msg, file=sys.stderr)

    def get(slug):
        if a.local:
            t = (ROOT / "notes" / SLUG / slug / "index.html").read_text()
            return re.sub(r"\A---.*?---", "", t, flags=re.S).replace("{% raw %}", "").replace("{% endraw %}", "")
        return fetch(SITE + BASE + (slug + "/" if slug else ""))

    rules = load_rewrites()
    first = get("")
    book = json.loads(BeautifulSoup(first, "html.parser").select_one("#bdr-book").string)
    chapters = {c["slug"]: (c["num"], c["title"]) for c in book["chapters"]}
    order = [c["slug"] for c in book["chapters"]]
    title = book["title"]
    m = re.search(r'<meta name="description" content="([^"]*)"', first) if not a.local else \
        re.search(r'^description: "(.*)"$', (ROOT / "notes" / SLUG / "index.html").read_text(), re.M)
    subtitle = htmlmod.unescape(m.group(1)).split("·")[0].strip() if m else ""
    subtitle = subtitle[:1].upper() + subtitle[1:]

    mpath = out / "figures" / "manifest.json"
    if a.no_figures:
        manifest = json.loads(mpath.read_text())
    else:
        print("printing figures from", SITE + BASE)
        manifest = asyncio.run(capture(order, out, warn, a.only))
        if a.only is not None and mpath.exists():
            old = json.loads(mpath.read_text())
            old.update(manifest)
            manifest = old
        mpath.write_text(json.dumps(manifest, indent=1))
        keep = {p["file"] for e in manifest.values() for p in e["panels"]} | {"manifest.json"}
        for f in (out / "figures").iterdir():
            if f.name not in keep:
                f.unlink()

    pages = {slug: apply_rewrites(rules, first if slug == "" else get(slug)) for slug in order}
    # References: every external link of the text, with metadata cached in _roofline/latex/references.json.
    links = {}
    for slug in order:
        root = BeautifulSoup(pages[slug], "html.parser").select_one("div.book-chapter")
        for el in root.select("a[href^='http']"):
            if el.find_parent(class_=["book-comments", "book-nav", "book-part"]) is None and not el["href"].startswith(SITE):
                links.setdefault(el["href"], el.get_text(" ", strip=True))
    rpath = CFG / "references.json"
    cache = json.loads(rpath.read_text()) if rpath.exists() else {}
    cache = fetch_references(list(links), cache, warn)
    rpath.write_text(json.dumps(cache, indent=1, ensure_ascii=False, sort_keys=True) + "\n")
    entries = {}
    for u, text in links.items():
        k = ref_key(u)
        e = dict(cache.get(k, {"url": u}))
        e.setdefault("label", text)
        if not e.get("title") and not e.get("authors"):
            e["title"] = text
        entries[k] = e
    order_refs = sorted(entries, key=lambda k: ref_sort_key(entries[k]))

    conv = Converter(chapters, manifest, warn)
    conv.refkeys = {k: f"ref{i}" for i, k in enumerate(order_refs)}
    files = []
    appendix_seen = False
    for slug in order:
        num, ctitle = chapters[slug]
        src = pages[slug]
        soup = BeautifulSoup(src, "html.parser")
        n_units = len(units_of(soup))
        n_pics = len([k for k in manifest if k.startswith(f"{slug or 'intro'}-")])
        if n_units != n_pics:
            warn(f"{slug or 'intro'}: {n_units} figures in the page, {n_pics} printed")
        numbered = (num.isdigit() and num != "0") or num.isalpha()
        body = conv.chapter(slug, soup, numbered)
        line = f"Part {num}" if num.isdigit() else (f"Appendix {num}" if num else "")
        lbl = f"ch:{slug or 'intro'}"
        conv.labels.add(lbl)
        prefix = ""
        if num.isalpha() and not appendix_seen:
            prefix, appendix_seen = "\\appendix\n", True
            files.append("references.tex")
        counter = int(num) if num.isdigit() else (ord(num.upper()) - 64 if num.isalpha() else 0)
        toc = (line + "\\quad " if line else "") + tex_escape(ctitle)
        tex = f"{prefix}\\bookchapter{{{line}}}{{{tex_escape(ctitle)}}}{{{lbl}}}{{{toc}}}{{{counter}}}{{}}\n\n{body}\n"
        tex = re.sub(r"\n{3,}", "\n\n", tex)
        name = f"{order.index(slug):02d}-{slug or 'introduction'}.tex"
        (out / "chapters" / name).write_text(tex)
        files.append(name)
    refs = "".join(f"\\refentry{{{conv.refkeys[k]}}}{{{ref_tex(entries[k])}}}\n" for k in order_refs if k in conv.cited)
    (out / "chapters" / "references.tex").write_text(
        "\\bookchapter{}{References}{ch:references}{References}{0}{}\n\\begin{reflist}\n" + refs + "\\end{reflist}\n")
    for r in rules:
        if r[2] == 0:
            print("note: rewrite rule matched nothing:", r[3], file=sys.stderr)
    # Links to anchors the PDF does not have become plain text.
    missing = conv.refs - conv.labels
    for name in files:
        p = out / "chapters" / name
        t = p.read_text()
        for lbl in missing:
            t = t.replace(f"\\hyperref[{lbl}]{{", "{")
        p.write_text(t)
    for lbl in sorted(missing):
        print("note: no anchor in the PDF for", lbl, file=sys.stderr)
    abstract = (CFG / "abstract.tex").read_text() if (CFG / "abstract.tex").exists() else ""
    (out / "abstract.tex").write_text(abstract)
    date = dt.date.today().strftime("%-d %B %Y")
    pre = (PREAMBLE.replace("%TITLE%", tex_escape(title)).replace("%SUBTITLE%", tex_escape(subtitle))
           .replace("%URL%", SITE + BASE).replace("%DATE%", date))
    # The site's TeX macros (assets/tex/macros.tex, also read by MathJax on every page) go in the preamble.
    macros = ROOT / "assets" / "tex" / "macros.tex"
    # MathJax lets \newcommand replace a command TeX already has (\ne, ≠); LaTeX refuses. Each definition is
    # written as \providecommand then \renewcommand, so that the PDF draws what the web page draws.
    mtext = macros.read_text() if macros.exists() else ""
    mtext = re.sub(r"^(\s*)\\newcommand\*?\s*(\{\s*\\[A-Za-z]+\s*\}|\\[A-Za-z]+)", r"\1\\providecommand\2{}\\renewcommand\2", mtext, flags=re.M)
    (out / "macros.tex").write_text(mtext)
    pre = pre.replace("\\begin{document}", "\\input{macros}\n\\begin{document}", 1)
    (out / "main.tex").write_text(pre + "".join(f"\\input{{chapters/{n}}}\n" for n in files) + "\\end{document}\n")
    for f in (out / "chapters").iterdir():
        if f.name not in files:
            f.unlink()
    print(f"wrote {out}/main.tex and {len(files)} chapters; {sum(len(e['panels']) for e in manifest.values())} figure panels")
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
