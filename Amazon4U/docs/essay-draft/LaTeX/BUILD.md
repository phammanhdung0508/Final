# Final essay

`main.pdf` is the final application-focused essay (65 PDF pages). `main.tex` and the referenced PNGs in `figures/` are its complete LaTeX source. The older research paper under `docs/paper/` is a separate document.

From this directory, rebuild with either command:

```sh
tectonic -X compile --untrusted main.tex
```

```sh
latexmk -xelatex main.tex
```

For Overleaf, select XeLaTeX and set `main.tex` as the main document. The PDF build does not need the application, review archive, model checkpoints, or supplementary manuscript.
