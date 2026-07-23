paper=ipdps_paper

all:
\tpdflatex $(paper).tex
\tbibtex $(paper) || true
\tpdflatex $(paper).tex
\tpdflatex $(paper).tex

clean:
\trm -f *.aux *.bbl *.blg *.log *.out *.toc *.lof *.lot *.fls *.fdb_latexmk
\trm -f $(paper).pdf

