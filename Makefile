.PHONY: update standalone help setup models build run test integration icon

help:
	@echo "make update       Rebuild, install in /Applications and restart quietly"
	@echo "make standalone   Bundle Python, engine and both cached models"
	@echo "make setup        Install locked runtime dependencies"
	@echo "make models       Download Nano and 2B to the Hugging Face cache"
	@echo "make build        Build and sign the macOS app"
	@echo "make run          Set up, build and launch (requires cached models)"
	@echo "make test         Run offline unit tests after dependency setup"
	@echo "make integration  Exercise model swaps with a local speech WAV"
	@echo "make icon         Refresh the T3 icon from the app artwork"

setup:
	uv sync --locked --inexact

models: setup
	.venv/bin/hf download CohereLabs/cohere-transcribe-2.0-nano
	.venv/bin/hf download CohereLabs/cohere-transcribe-2.0

build:
	./app/build.sh

update: setup build
	@if test -d "/Applications/Second Listen.app/Contents/Resources/Runtime"; then \
		./app/standalone.sh && swift app/update.swift "app/build/standalone/Second Listen.app"; \
	else \
		swift app/update.swift "app/build/Second Listen.app"; \
	fi

run: setup build
	open "app/build/Second Listen.app"

test: setup
	.venv/bin/python engine/test_unit.py
	./app/test.sh

integration: setup
	.venv/bin/python engine/test_config.py

icon:
	mkdir -p app/build/SecondListen.iconset
	swift app/Resources/Icon.swift app/build/SecondListen.iconset
	cp app/build/SecondListen.iconset/icon_128x128.png icon.png

standalone: setup build
	./app/standalone.sh
