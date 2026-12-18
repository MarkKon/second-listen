#!/bin/bash
# Standalone runners work with Command Line Tools alone (no XCTest).
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
src="$PWD/Sources/SecondListen"

run_test() {
    local suite=$1
    shift
    swiftc "$@" "$PWD/Tests/${suite}Tests.swift" -o "$tmp/$suite"
    "$tmp/$suite"
}

run_test ClipboardTranscript "$src/ClipboardTranscript.swift"
run_test Review "$src/Review.swift"
run_test Settings "$src"/{Settings,History,Inputs,EngineConfiguration,SettingsWindow,EngineManager,EngineClient,HotKey}.swift
run_test Overlay "$src"/{Overlay,Review,ClipboardTranscript,EngineClient,EngineConfiguration}.swift
