// Runs after the site's mathjax-setup.js and before MathJax itself (both deferred scripts run in
// document order): on this page only \( \) and \[ \] delimit math, since the note's prose and the
// calculator use "$" for other things, and MathJax leaves the figures' SVG alone.
(function () {
  const mj = window.MathJax;
  if (!mj || mj.version) return; // MathJax already loaded: too late to configure
  mj.tex = Object.assign({}, mj.tex, { inlineMath: [['\\(', '\\)']], displayMath: [['\\[', '\\]']], tags: 'none' });
  mj.options = Object.assign({}, mj.options, { skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code', 'svg'] });
  // Keep the punctuation next to an inline formula on the formula's line: "(", then the formula, then ")." or ",".
  function glue(item) {
    const el = item.typesetRoot;
    if (!el || item.display || !el.parentNode || el.parentNode.localName === 'mj-glue') return;
    const text = (n) => (n && n.nodeType === 3 ? n.data : '');
    const before = text(el.previousSibling).match(/[(\[“‘]+$/), after = text(el.nextSibling).match(/^[.,;:!?)\]’”]+/);
    if (!before && !after) return;
    const span = document.createElement('mj-glue'); // not a span: the book styles the spans of captions and labels
    span.style.whiteSpace = 'nowrap';
    if (before) { el.previousSibling.data = el.previousSibling.data.slice(0, -before[0].length); span.append(before[0]); }
    if (after) el.nextSibling.data = el.nextSibling.data.slice(after[0].length);
    el.replaceWith(span);
    span.append(el);
    if (after) span.append(after[0]);
  }
  mj.options.renderActions = Object.assign({}, mj.options.renderActions, { glue: [250, (doc) => { for (const item of doc.math) glue(item); }, glue] });
})();
