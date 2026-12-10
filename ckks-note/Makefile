# Build the CKKS tutorial notes (macOS / TeX Live).
#   make          regenerate toy numbers, then build main.pdf (+ main.synctex.gz)
#   make toy      only rerun code/toy_ckks.py
#   make test     compile and run the CUDA kernels on the CPU (code/test_kernels.cpp)
#   make overleaf push the sources to the Overleaf project (clone kept in .overleaf/)
#   make clean    remove intermediates (kept in tmp/)
PAPER  = main
TMPF   = tmp
TEX    = $(wildcard tex/*.tex *.tex *.sty)
GENTEX = gen/toy-macros.tex gen/lwe-macros.tex gen/crt-macros.tex
SDK    = $(shell xcrun --show-sdk-path)

.PHONY: all toy test overleaf clean distclean

all: $(PAPER).pdf

gen/toy-macros.tex: code/toy_ckks.py
	@mkdir -p $(TMPF)
	python3 code/toy_ckks.py > $(TMPF)/toy.log

gen/lwe-macros.tex: code/toy_lwe.py
	@mkdir -p $(TMPF)
	python3 code/toy_lwe.py > $(TMPF)/lwe.log

gen/crt-macros.tex: code/toy_crt.py
	@mkdir -p $(TMPF)
	python3 code/toy_crt.py > $(TMPF)/crt.log

toy:
	@mkdir -p $(TMPF)
	python3 code/toy_ckks.py
	python3 code/toy_lwe.py
	python3 code/toy_crt.py

$(PAPER).pdf: $(TEX) $(GENTEX) ref.bib $(wildcard code/kernels/*.cuh) $(wildcard fig/*)
	@mkdir -p $(TMPF)
	@# -synctex=1: latexmk moves main.synctex.gz next to main.pdf (editor <-> PDF sync)
	BIBINPUTS="$(CURDIR):" latexmk -pdf -synctex=1 -auxdir=$(TMPF) -outdir=. -shell-escape \
	        -usepretex='\def\mintedoutdir{$(TMPF)}' \
	        -interaction=nonstopmode -halt-on-error -file-line-error $(PAPER).tex

test: $(GENTEX)
	clang++ -std=c++17 -O1 -Wall -Wextra -isysroot $(SDK) -I$(SDK)/usr/include/c++/v1 -o $(TMPF)/test_kernels code/test_kernels.cpp
	./$(TMPF)/test_kernels gen/toy.json

clean:
	rm -rf $(TMPF)/* _minted-$(PAPER)

distclean: clean
	rm -f $(PAPER).pdf $(PAPER).synctex.gz

# ---- Overleaf sync ----------------------------------------------------------
# Copies the LaTeX sources, generated tables, figures and code listings into a
# clone of the Overleaf project, then commits and pushes. It pulls first and
# stops if Overleaf has edits this directory does not have, so they are never
# overwritten; files that exist only on Overleaf are not deleted.
# First sync: make overleaf OVERLEAF_URL=https://git@git.overleaf.com/<project-id>
OVERLEAF_DIR  ?= .overleaf
OVERLEAF_URL  ?= $(shell git -C $(OVERLEAF_DIR) remote get-url origin 2>/dev/null)
OVERLEAF_SYNC  = main.tex crypto.sty macro.tex ref.bib Makefile tex gen fig code

overleaf: $(GENTEX)
	@if [ ! -d $(OVERLEAF_DIR)/.git ]; then \
	  [ -n "$(OVERLEAF_URL)" ] || { echo "set OVERLEAF_URL=https://git@git.overleaf.com/<project-id>"; exit 1; }; \
	  git clone $(OVERLEAF_URL) $(OVERLEAF_DIR); fi
	@cd $(OVERLEAF_DIR) && before=$$(git rev-parse HEAD) && git pull -q --ff-only && \
	  if [ "$$before" != "$$(git rev-parse HEAD)" ]; then \
	    echo "Overleaf has new edits (not synced back to this directory):"; \
	    git diff --stat $$before HEAD; \
	    echo "Copy them into the local sources first (see $(OVERLEAF_DIR)/), then rerun make overleaf."; \
	    exit 1; fi
	rsync -a --exclude '__pycache__' $(OVERLEAF_SYNC) $(OVERLEAF_DIR)/
	cd $(OVERLEAF_DIR) && git add -A && \
	  (git diff --cached --quiet && echo "Overleaf: nothing to sync" || \
	   (git commit -q -m "Sync from local ckks-note ($$(date '+%Y-%m-%d %H:%M'))" \
	      -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && git push))
