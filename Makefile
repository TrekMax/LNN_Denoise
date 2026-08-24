PYTHON ?= python3
DATA ?= data/training.f32
THINKER_ROOT ?=
DSP_ROOT ?=
AUDIO_INPUT ?=
AUDIO_REFERENCE ?=
AUDIO_REFERENCE_ARG = $(if $(AUDIO_REFERENCE),--reference-output "$(AUDIO_REFERENCE)",)

.PHONY: import-data test train qat train-all evaluate export pack validate audio-e2e pipeline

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

audio-e2e:
	@test -n "$(THINKER_ROOT)" || (echo "THINKER_ROOT is required"; exit 2)
	@test -n "$(DSP_ROOT)" || (echo "DSP_ROOT is required"; exit 2)
	@test -n "$(AUDIO_INPUT)" || (echo "AUDIO_INPUT is required"; exit 2)
	$(PYTHON) tools/audio_e2e.py --input "$(AUDIO_INPUT)" --dsp-root "$(DSP_ROOT)" --thinker-root "$(THINKER_ROOT)" $(AUDIO_REFERENCE_ARG)

pipeline: import-data test train-all evaluate export pack validate
