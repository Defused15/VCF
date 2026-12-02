# Runs all the notebooks and converts them to PDF (make), or lists them
# (make info). Needs the packages of requirements-notebooks.txt, pandoc
# and xelatex (see requirements-notebooks.txt).

NOTEBOOKS := $(wildcard *.ipynb)
OUTPUTS := $(NOTEBOOKS:.ipynb=.pdf)

all: $(OUTPUTS)

%.pdf: %.ipynb
	jupyter nbconvert --to pdf --execute $<
info:
	@echo "Notebooks:" $(NOTEBOOKS)
	@echo "Outputs:" $(OUTPUTS)

# Clean output markers
clean:
	rm -f *.pdf
