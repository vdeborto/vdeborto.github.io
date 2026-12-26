"""The symbols of the Block Diffusion Rooflines book, from one file: _roofline/symbols.txt.

That file is read by bin/build-roofline.py, which makes two things from it:

  the Symbols page          section(): one table per group (symbol, meaning, where it is defined); reading.js
                             adds the search box and the letter strip, from each row's data-q and data-l;
  assets/roofline/symbols.js key_js(): the list behind the symbol key of assets/roofline/reading.js
                             (a click on a formula lists the symbols it uses, and so does the margin).

Format of _roofline/symbols.txt. Lines starting with "#" are comments. "intro:" is the page's opening
paragraph. "== Title" starts a group (a heading and a table on the page). An entry is the symbol in
TeX on a line of its own, followed by indented "field: value" lines:

  what:   the meaning, in HTML with \\( \\) math (required)
  in:     where the symbol is introduced: "Part 3", "Definition 2", "Proposition 8", "Conclusion" (required for the
          page; the build checks that a formula there uses the symbol, and links it)
  match:  JavaScript regular expression on a formula's TeX; with it, the symbol is in the symbol key.
          It sees the TeX as normalize() gives it: the macros of assets/tex/macros.tex expanded,
          \\text{..} removed, a script that is one \\mathrm{..} braced (^{\\mathrm{AR}}), and adjacent
          letters split (LkW is L k W, Bb is B b). It is also compiled by Python's re for the build's
          check, so a lookbehind must have a fixed width.
  rank:   order in the symbol key, which lists at most 14 symbols of a formula (12 in the margin),
          lowest rank first
  scope:  P = only in Parts 4-7, the Conclusion and Appendices B-C (chapters stack, effective,
          gainbound, kernelwork, conclusion, kerneldesign, defects; footnotes take their chapter's);
          T = only in the other chapters (a letter that means two things)
  key:    the symbol as the key shows it, when it differs from the page's (TeX)
  page:   "no" keeps the entry out of the page (key only)

A symbol that is not math is written "plain A1–A3" (page only). The key gets TeX, which reading.js
has MathJax typeset when it shows an entry, so a symbol looks the same there as in the formulas.
"""
import html as _html
import json
import re
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "_roofline" / "symbols.txt"
FIELDS = {"what", "in", "match", "rank", "scope", "key", "page"}


def parse(text):
    """-> (intro, groups, entries, problems); an entry is a dict with its group and source line."""
    intro, groups, entries, problems = "", [], [], []
    cur = None
    for n, line in enumerate(text.split("\n"), 1):
        if not line.strip() or line.startswith("#"):
            continue
        if line.startswith("intro:"):
            intro = line[6:].strip()
        elif line.startswith("=="):
            groups.append(line[2:].strip())
        elif line[0] in " \t":
            m = re.match(r"\s+([a-z]+):\s*(.*)$", line)
            if not m or m.group(1) not in FIELDS or cur is None:
                problems.append(f"symbols.txt line {n}: not a field of an entry: {line.strip()[:60]!r}")
            elif m.group(1) in cur:
                problems.append(f"symbols.txt line {n}: {m.group(1)!r} given twice for {cur['sym']}")
            else:
                cur[m.group(1)] = m.group(2).strip()
        else:
            if not groups:
                problems.append(f"symbols.txt line {n}: entry before the first group")
                groups.append("Symbols")
            sym = line.strip()
            cur = {"sym": sym[6:].strip() if sym.startswith("plain ") else sym, "plain": sym.startswith("plain "),
                   "group": groups[-1], "line": n}
            entries.append(cur)
    ranks = {}
    for e in entries:
        where = f"symbols.txt line {e['line']} ({e['sym']})"
        if not e.get("what"):
            problems.append(f"{where}: no meaning (what:)")
        if e.get("page", "yes") not in ("yes", "no"):
            problems.append(f"{where}: page is {e['page']!r}, expected no")
        if e.get("page") != "no" and not e.get("in"):
            problems.append(f"{where}: no place of definition (in:)")
        if e.get("scope", "") not in ("", "T", "P"):
            problems.append(f"{where}: scope is {e['scope']!r}, expected T or P")
        if ("match" in e) != ("rank" in e):
            problems.append(f"{where}: match and rank go together")
        if e["plain"] and "match" in e:
            problems.append(f"{where}: a plain symbol cannot be in the symbol key")
        if e.get("page") == "no" and "match" not in e:
            problems.append(f"{where}: neither on the page nor in the key")
        if "rank" in e:
            if not e["rank"].isdigit():
                problems.append(f"{where}: rank is not a number")
            elif e["rank"] in ranks:
                problems.append(f"{where}: rank {e['rank']} is also that of {ranks[e['rank']]}")
            ranks[e["rank"]] = e["sym"]
            try:
                re.compile(e["match"])
            except re.error as err:
                problems.append(f"{where}: match is not a regular expression ({err})")
    return intro, groups, entries, problems


def load():
    import roofline_numbers  # the measured numbers, [[m:NAME]]
    return parse(roofline_numbers.fill(SRC.read_text()))


# ---------------------------------------------------------------- line breaks
# A browser may break a line between an inline formula and the bracket or punctuation beside it,
# which leaves "(" or ")" alone at a line end; glue() keeps each formula with its neighbours.
_GLUE = re.compile(r"[(\[]?\\\(.*?\\\)[)\],.;:]*")


def glue(html):
    return _GLUE.sub(lambda m: f'<span class="nobr">{m.group(0)}</span>', html)


# ---------------------------------------------------------------- the symbol key
def key_rows(entries, color=None):
    """[pattern, symbol in TeX, meaning, scope] for each entry of the symbol key, in rank order.
    color() wraps AR and TD quantities as the build does in the text, so the key shows them alike."""
    color = color or (lambda t: t)
    rows = []
    for e in sorted((e for e in entries if "match" in e), key=lambda e: int(e["rank"])):
        sym = color(f"\\({e.get('key', e['sym'])}\\)")
        rows.append([e["match"], sym[2:-2], glue(color(e["what"])), e.get("scope", "")])
    return rows


def key_js(entries, color=None):
    rows = ",\n".join("  " + json.dumps(r, ensure_ascii=False) for r in key_rows(entries, color))
    return ("// Generated by bin/build-roofline.py from _roofline/symbols.txt. Do not edit.\n"
            "// [pattern on a formula's TeX, symbol in TeX, meaning, scope]: the symbol key of reading.js.\n"
            f"window.BDR_SYMBOLS = [\n{rows}\n];\n")


# ---------------------------------------------------------------- the page
_GREEK = dict(zip("alpha beta gamma delta zeta eta theta kappa lambda mu nu xi pi rho sigma tau phi chi psi omega".split(),
                  "αβγδζηθκλμνξπρστφχψω"))
_WORDS = {"star": "star", "infty": "infinity", "times": "times", "circ": "circle", "calI": "I intensity", "calL": "L", "rmexp": "exp"}
_SKIP = {"mathrm", "mathbf", "mathcal", "hat", "bar", "max", "min"}


def letters(e):
    """The letters under which the page's letter strip lists a symbol: that of each symbol of the entry
    (\\hat\\pi is under π, \\calI^\\AR under I), and for a \\Delta also that of what follows it."""
    if e["plain"]:
        return [e["sym"][0].lower()]
    out = []
    for part in re.split(r",\\ ", e["sym"].split(" = ")[0]):
        part = re.sub(r"\\(?:hat|bar|mathbf|mathcal|mathrm|cal)(?![a-z])", "", part)
        for m in re.finditer(r"\\cal([A-Z])|\\(TPF|TPS)|\\([A-Za-z]+)|([A-Za-z])", part):
            g = m.group(1) or (m.group(2) or "")[:1] or _GREEK.get((m.group(3) or "").lower()) or m.group(4)
            if g and g.lower() not in out:
                out.append(g.lower())
            if g != "δ":
                break
    return out


def search_text(e):
    """What the page's search box looks in: the names in the symbol, the meaning without its math, the place."""
    names = [e["sym"]] if e["plain"] else []
    for w in [] if e["plain"] else re.findall(r"\\?[A-Za-z]+", e["sym"].split(" = ")[0]):
        w = re.sub(r"^\\?(?:rm(?=[A-Z]))?", "", w)
        if w in _SKIP:
            continue
        names.append(_WORDS.get(w, w))
        if w.lower() in _GREEK:
            names.append(_GREEK[w.lower()])
    what = _html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"\\\(.*?\\\)", " ", e["what"])))
    where = re.sub(r"<[^>]+>", " ", e["in"]).replace("Part 0", "Introduction")
    return " ".join(re.findall(r"[^\W_]+", " ".join(names + [what, where]).lower()))


def section(intro, groups, entries):
    """The Symbols chapter, as a section of the note (class names as in the note's source)."""
    s = ['<section class="col" id="symbols">', "  <h2>Symbols</h2>", f"  <p>{intro}</p>"]
    for g in groups:  # one box per group, laid out as the notation tables of Definition 1
        rows = [e for e in entries if e["group"] == g and e.get("page") != "no"]
        if not rows:
            continue
        s.append('  <div class="box def widebox sym-box">')
        slug = re.sub(r"[^a-z0-9]+", "-", g.lower()).strip("-")
        s.append(f'    <h3 class="title" id="sym-{slug}">{g}</h3>')
        s.append('    <div class="table-wrap"><table class="defs sym-defs">')
        s.append("      <tbody>")
        for e in rows:
            sym = _html.escape(e["sym"]) if e["plain"] else f"\\({e['sym']}\\)"
            s.append(f'        <tr data-l="{" ".join(letters(e))}" data-q="{_html.escape(search_text(e))}"><td>{sym}</td><td class="l">{glue(e["what"])}</td><td class="l sym-in">{e["in"]}</td></tr>')
        s.append("      </tbody>")
        s.append("    </table></div>")
        s.append("  </div>")
    s.append("</section>")
    return "\n".join(s)


# ---------------------------------------------------------------- one form of a formula's TeX
# The symbol key matches its patterns on a canonical form of a formula's TeX, so that a formula keys
# the same symbols however it is written; assets/roofline/reading.js's normalize() does the same in
# the browser. The macros of assets/tex/macros.tex are expanded (\calI^\AR is \mathcal{I}^{\mathrm{AR}}),
# a script that is one \mathrm{..}, \mathcal{..}, \mathbf{..}, \bar{..} or \hat{..} group is braced, a
# script that is one command (\star, \times, \ell, \circ, \top, \prime) is not, and \mathcal I is \mathcal{I}.
MACROS_TEX = Path(__file__).resolve().parent.parent / "assets" / "tex" / "macros.tex"


def macro_defs(text=None):
    text = MACROS_TEX.read_text() if text is None else text
    defs = []
    for line in text.split("\n"):
        line = re.sub(r"(^|[^\\])%.*$", r"\1", line).strip()
        m = re.match(r"\\(?:re)?newcommand\*?\{(\\[A-Za-z]+)\}(?:\[(\d)\])?\{(.*)\}$", line)
        if m:
            defs.append((m.group(1), int(m.group(2) or 0), m.group(3)))
    return defs


def _arg(t, i):
    while i < len(t) and t[i] == " ":
        i += 1
    if i >= len(t):
        return "", i
    if t[i] != "{":
        m = re.match(r"\\[A-Za-z]+|.", t[i:], re.S)
        return m.group(0), i + len(m.group(0))
    d = 0
    j = i
    while j < len(t):
        if t[j] == "\\":
            j += 2
            continue
        if t[j] == "{":
            d += 1
        elif t[j] == "}":
            d -= 1
            if d == 0:
                return t[i + 1:j], j + 1
        j += 1
    return t[i + 1:], len(t)


def normalize(tex, defs=None):
    defs = macro_defs() if defs is None else defs
    for _ in range(6):
        changed = False
        for name, n, body in defs:
            rx = re.compile(re.escape(name) + r"(?![A-Za-z])")
            out, last, pos = [], 0, 0
            while True:
                m = rx.search(tex, pos)
                if not m:
                    break
                j, b = m.end(), body
                for a in range(1, n + 1):
                    arg, j = _arg(tex, j)
                    b = b.replace(f"#{a}", arg)
                out.append(tex[last:m.start()] + b)
                last = pos = j
                changed = True
            tex = "".join(out) + tex[last:]
        if not changed:
            break
    tex = re.sub(r"\\(mathcal|mathrm|mathbf)\s+([A-Za-z])", r"\\\1{\2}", tex)
    tex = re.sub(r"([_^])\s*(\\(?:mathrm|mathcal|mathbf|bar|hat)\{[^{}]*\})", r"\1{\2}", tex)
    tex = re.sub(r"([_^])\{\s*(\\(?:star|times|ell|circ|top|prime))\s*\}", r"\1\2", tex)
    # a product written without spaces is its factors (LkW is L k W): see reading.js
    return _LETTERS.sub(lambda m: m.group(1) + " " if m.group(1) else m.group(0), tex)


_LETTERS = re.compile(r"\\\\\[[^\]]*\]|[_^]\{[a-z]{2,}\}|\\(?:mathrm|mathcal|mathbf|mathbb|mathit|mathsf|operatorname"
                      r"|class|begin|end|text|hspace|vspace)\{[^{}]*\}|\\[A-Za-z]+|\d+(?:pt|em|ex|mu)\b|([A-Za-z])(?=[A-Za-z])")


# ---------------------------------------------------------------- the check of "in:"
_MATH = re.compile(r"\\\((.*?)\\\)|\\\[(.*?)\\\]", re.S)


def uses(e, text):
    """Does a formula of this HTML use the entry's symbol (its pattern, or the symbol itself)?"""
    if e["plain"]:  # "R1–R8": the first of them is named in the text
        return re.split(r"[–-]", e["sym"])[0] in re.sub(r"<[^>]+>", " ", text)
    rx = re.compile(e["match"]) if "match" in e else None
    defs = macro_defs()
    for a, b in _MATH.findall(text):
        tex = normalize(re.sub(r"\\text\{[^}]*\}", "", a or b), defs)
        if rx is None:
            if all(normalize(part.strip(), defs) in tex for part in re.split(r",\\ |,\s", e["sym"])):
                return True
        elif rx.search(tex if "hat" in e["match"] else re.sub(r"\\hat\{?\\(pi|beta)\}?", "HAT", tex)):
            return True
    return False
