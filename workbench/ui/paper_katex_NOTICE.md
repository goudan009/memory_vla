# Paper reader math dependency

The reader vendors only the browser UMD build from
[KaTeX 0.19.1](https://github.com/KaTeX/KaTeX/releases/tag/v0.19.1) under
the [MIT license](paper_katex_LICENSE.txt). The license notice is prepended to
the executable copy so it accompanies browser delivery. The underlying UMD
payload is unmodified. No runtime dependency, CDN, stylesheet, or font file
is loaded; the wrapper requests native MathML.

- npm source: https://registry.npmjs.org/katex/-/katex-0.19.1.tgz
- npm archive integrity: `sha512-jG8uKntjSEcm2EpQOh0XturpPuuC9r3Sq5HLHdsFdWZT27E672SF19QEi+of0/YeOy15lDgRhKvr5614uRrEfA==`
- original `package/dist/katex.min.js` SHA-256:
  `fa140498b8cfc8302cbe5e7cb1bdbc1f952bc38b3fa258ede09e73edbf9a74bc`
- original JS also verified against the
  [upstream browser SRI](https://katex.org/docs/browser):
  `sha384-a1WQdjRj162i159OYq041X6I4K8NenkrI09LlPmiHg0YOb7CR+wJOraXwK9abpnE`

To update, verify the exact versioned upstream npm tarball and the JS payload,
extract only that file and `package/LICENSE`, refresh both notices, and rerun
the paper reader browser smoke. Do not install the npm package in production.
