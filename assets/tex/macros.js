// TeX macros for every page of the site. The definitions are in /assets/tex/macros.tex (the site
// editor's "TeX macros" button edits it), written as in a LaTeX preamble; the book's PDF inputs the
// same file. This script runs after the site's mathjax-setup.js and before MathJax (deferred scripts
// run in document order). Before MathJax typesets the page, it reads the file and passes each
// definition to MathJax's TeX input, where \newcommand definitions hold for every later formula.
(function () {
  const mj = window.MathJax;
  if (!mj || mj.version) return;  // no MathJax on this page, or loaded already
  const src = (document.currentScript && document.currentScript.dataset.src) || '/assets/tex/macros.tex';
  const text = fetch(src).then((r) => (r.ok ? r.text() : '')).catch(() => '');
  // One definition per chunk: a line starting with a backslash starts a new one, so that an error in
  // one definition leaves the others defined.
  const chunks = (t) => t.split('\n').map((l) => l.replace(/(^|[^\\])%.*$/, '$1')).join('\n')
    .split(/\n(?=\s*\\)/).map((c) => c.trim()).filter(Boolean);
  // known(name): whether TeX itself defines the command, before any macro of the file (the editor warns
  // when a macro replaces one, as \ne for ≠ would).
  const own = new Map();
  const known = (name) => {
    if (!own.has(name)) { let k = false; try { const m = MathJax.tex2mml(name); k = !(m.includes('mathcolor="red"') && m.includes('>' + name + '<')) && !/Undefined control sequence/.test(m); } catch (e) { /* not known */ } own.set(name, k); }
    return own.get(name);
  };
  const nameOf = (c) => (c.match(/^\\(?:re|provide)?newcommand\*?\s*\{?\s*(\\[A-Za-z]+)/) || [])[1];
  window.texMacros = {
    chunks, known,
    define: (t) => chunks(t).forEach((c) => { const n = nameOf(c); if (n) known(n); try { MathJax.tex2mml(c); } catch (e) { console.warn('TeX macro', c, e.message); } }),
  };
  mj.startup = Object.assign({}, mj.startup, {
    pageReady() {
      return text.then((t) => { window.texMacros.source = t; window.texMacros.define(t); return MathJax.startup.defaultPageReady(); });
    },
  });
})();
