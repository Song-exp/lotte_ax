# vendor

- `katex.min.js` — KaTeX 0.16.22 (MIT License, https://katex.org). Copied from the
  locally installed `panel` package (`panel/dist/bundled/katex/katex@0.16.22/dist/`).
  `build.py` inlines it into `선행연구_스터디.html` so formulas render even when the CDN
  cannot be reached. The stylesheet/fonts still come from jsDelivr; when they are not
  available, the page renders formulas as MathML, which browsers draw on their own.
