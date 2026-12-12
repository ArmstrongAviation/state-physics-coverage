IEEE Access manuscript source
December 2026 revision

State and Physics Coverage for LeWorldModel on OGBench Cube: A Fixed-Budget Empirical Study

Build from this directory with pdfLaTeX, BibTeX and latexmk.

  latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

The entry file main.tex includes paper_body.tex, the tables and biographies.
The clean build produces main.pdf. The published copy is ieee_access_2.pdf.
The source ZIP contains all 75 submitted build inputs. An additional main.bbl
beside the ZIP was generated from references.bib with template/IEEEtran.bst.

Keep the included latexmkrc enabled. It adds template/ to the TeX,
BibTeX, font-metric, Type 1 font and font-map search paths. The TeX
installation should include the standard packages used by main.tex,
including cite, microtype, placeins, needspace, soul and the Courier fonts.
On Overleaf, upload ieee_access_2.zip, select main.tex and choose pdfLaTeX.
