#!/usr/bin/env python3
r"""Rewrite the math of the book's sources with the macros of assets/tex/macros.tex.

Every macro without arguments whose body is one \mathrm{..} or \mathcal{..} group (\AR is
\mathrm{AR}, \calI is \mathcal{I}) replaces that group in the formulas, \( .. \) and \[ .. \], of the
files given: \mathcal{I}^{\mathrm{AR}}_{\mathrm{attn}} becomes \calI^\AR_\attn. Text outside math and
<script> blocks are left alone, and so is any formula whose rewrite would not expand back to the same
TeX (bin/roofline_symbols.py's normalize(), spaces aside). \\mathrm{e} becomes \\expert as a
script and \\eul (Euler's number) otherwise. In _roofline/symbols.txt only the symbols
and the "what:" and "key:" fields are rewritten, never the patterns.

    python3 -I bin/use-tex-macros.py [--write] FILE ...      (a dry run without --write)

For the book: ~/code/diffusion-roofline/site/block-diffusion-rooflines.html, _roofline/cards.html,
_roofline/figures.html and _roofline/symbols.txt; then rebuild with python3 -I bin/build-roofline.py.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import roofline_symbols as R  # noqa: E402

MATH = re.compile(r"(\\\()(.*?)(\\\))|(\\\[)(.*?)(\\\])", re.S)
GROUP = re.compile(r"\\(mathrm|mathcal)\{([A-Za-z0-9]+)\}")


EULER = "\\eul"
EULER_DEFINED = []


def table(defs):
    """{('mathrm', 'AR'): '\\AR', ...} from the macros without arguments. Two macros have the body
    \\mathrm{e}: \\expert, a script (W^\\expert), and \\eul, Euler's number (\\eul^{-x})."""
    out = {}
    EULER_DEFINED[:] = [name for name, n, body in defs if name == EULER and n == 0]
    for name, n, body in defs:
        m = re.fullmatch(r"\\(mathrm|mathcal)\{([A-Za-z0-9]+)\}", body.strip())
        if n == 0 and m:
            out.setdefault((m.group(1), m.group(2)), name)
    return out


def rewrite(tex, tab):
    names = set(tab.values()) | set(EULER_DEFINED)

    def one(m):
        mac = tab.get((m.group(1), m.group(2)))
        if not mac:
            return m.group(0)
        if (m.group(1), m.group(2)) == ("mathrm", "e") and EULER in names \
                and not re.search(r"[_^]\{?$", tex[:m.start()]):
            mac = EULER  # e as a base is Euler's number; as a script, the experts
        nxt = tex[m.end():m.end() + 1]
        return mac + (" " if nxt.isalpha() else "")
    t = GROUP.sub(one, tex)
    for _ in range(2):  # ^{\AR} -> ^\AR
        src = t
        t = re.sub(r"([_^])\{(\\[A-Za-z]+)\}",
                   lambda m: m.group(1) + m.group(2) + (" " if src[m.end():m.end() + 1].isalpha() else "")
                   if m.group(2) in names else m.group(0), src)
    return t


def canon(tex, defs):
    n = R.normalize(tex, defs)
    return "".join(p if p.startswith("\\text{") else re.sub(r"\s+", "", p) for p in re.split(r"(\\text\{[^}]*\})", n))


def convert(text, defs, tab):
    parts = re.split(r"(<script\b.*?</script>)", text, flags=re.S)
    out, changed, refused = [], 0, []
    for k, part in enumerate(parts):
        if k % 2:
            out.append(part)
            continue

        def one(m):
            nonlocal changed
            o, body, c = (m.group(1), m.group(2), m.group(3)) if m.group(1) else (m.group(4), m.group(5), m.group(6))
            new = rewrite(body, tab)
            if new == body:
                return m.group(0)
            if canon(new, defs) != canon(body, defs):
                refused.append(body)
                return m.group(0)
            changed += 1
            return o + new + c
        out.append(MATH.sub(one, part))
    return "".join(out), changed, refused


def convert_symbols(text, defs, tab):
    lines, changed, refused = text.split("\n"), 0, []
    for k, line in enumerate(lines):
        if not line.strip() or line.startswith(("#", "intro:", "==", "plain ")):
            continue
        if re.match(r"\s+(what|key):", line):
            new, c, r = convert(line, defs, tab)
        elif line[0] in " \t":
            continue
        else:  # a symbol: all of it is TeX
            new, c, r = convert("\\(" + line + "\\)", defs, tab)
            new = new[2:-2]
        lines[k], changed, refused = new, changed + c, refused + r
    return "\n".join(lines), changed, refused


def main():
    write = "--write" in sys.argv
    defs = R.macro_defs()
    tab = table(defs)
    for f in [a for a in sys.argv[1:] if not a.startswith("--")]:
        p = Path(f).expanduser()
        text = p.read_text()
        new, changed, refused = (convert_symbols if p.name == "symbols.txt" else convert)(text, defs, tab)
        print(f"{p}: {changed} formulas {'rewritten' if write else 'to rewrite'}, {len(refused)} left alone")
        for r in refused[:10]:
            print("   left alone:", r[:120])
        if write and new != text:
            p.write_text(new)


if __name__ == "__main__":
    main()
