# Build the CKKS tutorial notes (macOS / TeX Live).
#   make          regenerate toy numbers, then build main.pdf (+ main.synctex.gz)
#   make toy      regenerate all examples and kernel fixtures
#   make test     run Python checks and CUDA examples on the CPU
#   make overleaf push the sources to the Overleaf project (clone kept in .overleaf/)
#   make clean    remove intermediates (kept in tmp/)
PAPER  = main
TMPF   = tmp
TEX    = $(wildcard tex/*.tex *.tex *.sty)
GENTEX = gen/toy-macros.tex gen/lwe-macros.tex gen/crt-macros.tex
ifeq ($(shell uname -s),Darwin)
SDK := $(shell xcrun --show-sdk-path)
CPPFLAGS += -isysroot $(SDK) -I$(SDK)/usr/include/c++/v1
endif

.PHONY: all toy test overleaf clean distclean

all: $(PAPER).pdf

gen/toy-macros.tex: code/toy_ckks.py code/ckks.py code/export_toy.py
	@mkdir -p $(TMPF)
	python3 code/toy_ckks.py > $(TMPF)/toy.log

gen/lwe-macros.tex: code/toy_lwe.py code/ckks.py
	@mkdir -p $(TMPF)
	python3 code/toy_lwe.py > $(TMPF)/lwe.log

gen/crt-macros.tex: code/toy_crt.py code/ckks.py
	@mkdir -p $(TMPF)
	python3 code/toy_crt.py > $(TMPF)/crt.log

toy:
	@mkdir -p $(TMPF)
	python3 code/toy_ckks.py
	python3 code/toy_lwe.py
	python3 code/toy_crt.py

$(PAPER).pdf: $(TEX) $(GENTEX) ref.bib code/cuda_shim.h $(wildcard code/kernels/*.cuh) $(wildcard fig/*)
	@mkdir -p $(TMPF)
	@# -synctex=1: latexmk moves main.synctex.gz next to main.pdf (editor <-> PDF sync)
	BIBINPUTS="$(CURDIR):" latexmk -pdf -synctex=1 -auxdir=$(TMPF) -outdir=. -shell-escape \
	        -usepretex='\def\mintedoutdir{$(TMPF)}' \
	        -interaction=nonstopmode -halt-on-error -file-line-error $(PAPER).tex

test:
	@# Regenerate even when the checked-in fixtures are up to date.
	$(MAKE) -B $(GENTEX)
	python3 code/test_ckks.py
	$(CXX) $(CPPFLAGS) -std=c++17 -O1 -Wall -Wextra -o $(TMPF)/test_kernels code/test_kernels.cpp
	./$(TMPF)/test_kernels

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
