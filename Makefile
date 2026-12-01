.PHONY: all pdf clean

all: pdf

pdf: main.pdf

main.pdf: main.tex refs.bib usenix2019_v3.sty body/*.tex
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	bibtex main
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	pdflatex -interaction=nonstopmode -halt-on-error main.tex

clean:
	rm -f main.aux main.bbl main.blg main.log main.out main.pdf main.toc body/*.aux
