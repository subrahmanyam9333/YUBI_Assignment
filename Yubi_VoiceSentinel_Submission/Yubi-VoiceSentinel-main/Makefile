PYTHON ?= python

.PHONY: test run serve docker-build docker-run

test:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -v

run: test
	PYTHONPATH=src $(PYTHON) -m voice_audit run

serve:
	PYTHONPATH=src $(PYTHON) -m voice_audit serve --host 0.0.0.0 --port 8000

docker-build:
	docker build -t yubi-voice-audit .

docker-run: docker-build
	docker run --rm yubi-voice-audit
