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
  window.texMacros = { chunks, define: (t) => chunks(t).forEach((c) => { try { MathJax.tex2mml(c); } catch (e) { console.warn('TeX macro', c, e.message); } }) };
  mj.startup = Object.assign({}, mj.startup, {
    pageReady() {
      return text.then((t) => { window.texMacros.source = t; window.texMacros.define(t); return MathJax.startup.defaultPageReady(); });
    },
  });
})();
