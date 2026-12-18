#!/bin/zsh
# Read-aloud recorder on http://127.0.0.1:8765 (recordings go to ~/data/second-listen/read-aloud)
cd "$(dirname "$0")/.."
(for i in {1..30}; do curl -s -o /dev/null http://127.0.0.1:8765/ && break; sleep 0.5; done; open http://127.0.0.1:8765) &
exec .venv/bin/python recorder/server.py
