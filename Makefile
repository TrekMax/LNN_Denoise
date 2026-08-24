PYTHON ?= python3
DATA ?= data/training.f32
THINKER_ROOT ?=

.PHONY: import-data test train qat train-all evaluate export pack validate pipeline

import-data:
	$(PYTHON) tools/import_data.py

test:
	$(PYTHON) -m unittest discover -s tests -v

train:
	$(PYTHON) train.py --stage float --data $(DATA)

qat:
	$(PYTHON) train.py --stage qat --data $(DATA)

train-all:
	$(PYTHON) train.py --stage all --data $(DATA)

evaluate:
	$(PYTHON) tools/evaluate.py --data $(DATA)

export:
	$(PYTHON) tools/export_onnx.py --data $(DATA)

pack:
	$(PYTHON) tools/pack_thinker.py

validate:
	@test -n "$(THINKER_ROOT)" || (echo "THINKER_ROOT is required"; exit 2)
	$(PYTHON) tools/thinker_infer.py --data $(DATA) --thinker-root $(THINKER_ROOT)

pipeline: import-data test train-all evaluate export pack validate
