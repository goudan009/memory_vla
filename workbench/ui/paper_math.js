/* Native MathML from a pinned local KaTeX build. Manuscript TeX is untrusted. */
(() => {
  'use strict';
  const maxSourceLength = 4096;
  const maxRenderedPerDraft = 800;
  const MathML = 'http://www.w3.org/1998/Math/MathML';

  function createRenderer() {
    let remaining = maxRenderedPerDraft;
    return function render(source, display = false) {
      const text = String(source);
      const node = document.createElement(display ? 'div' : 'span');
      node.className = display ? 'paper-formula-block' : 'paper-formula';
      if (remaining > 0 && text.length <= maxSourceLength && typeof window.katex?.render === 'function') {
        remaining--;
        try {
          window.katex.render(text, node, {
            displayMode: display,
            output: 'mathml',
            throwOnError: true,
            trust: false,
            strict: 'ignore',
            maxExpand: 256,
            maxSize: 24,
            macros: Object.create(null),
          });
          if (node.getElementsByTagNameNS(MathML, 'math').length === 1) {
            // The hidden TeX copy otherwise duplicates formula text in textContent
            // and in paragraph quote/offset anchors. MathML remains accessible.
            node.querySelectorAll('annotation').forEach(annotation => annotation.remove());
            return node;
          }
        } catch (_) {
          // Never expose the exception text or trust fallback TeX as markup.
        }
      }
      node.classList.add('paper-formula-fallback');
      node.textContent = text;
      return node;
    };
  }

  window.paperMath = Object.freeze({createRenderer});
})();
