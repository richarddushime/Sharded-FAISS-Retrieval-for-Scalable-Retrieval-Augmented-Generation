# Paper build. Figures and tables are regenerated from measured results before
# typesetting, so the PDF cannot disagree with the numbers in results/.
PAPER  = main
PYTHON ?= python3

.PHONY: all figures clean distclean

all: figures $(PAPER).pdf

figures:
	$(PYTHON) gen_assets.py

# bibtex is allowed to fail on the first pass: the .aux it needs does not exist
# until pdflatex has run once, and a missing-citation warning is not fatal here.
# The generated figures and tables are prerequisites too, otherwise new measurements
# would leave a stale PDF whenever main.tex itself is unchanged.
$(PAPER).pdf: $(PAPER).tex references.bib $(wildcard figures/*.pdf) $(wildcard tables/*.tex)
	pdflatex -interaction=nonstopmode $(PAPER).tex
	bibtex $(PAPER) || true
	pdflatex -interaction=nonstopmode $(PAPER).tex
	pdflatex -interaction=nonstopmode $(PAPER).tex

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc *.lof *.lot *.fls *.fdb_latexmk

distclean: clean
	rm -f $(PAPER).pdf
