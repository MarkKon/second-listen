# Working on Second Listen

Run commands from the repository root. Start with `make test` and use `make build`
for Swift or bundle changes. The standalone Swift suites in `app/Tests/` run via
`app/test.sh` with Command Line Tools. Register new suites there.

- The app owns the engine on 8766. For manual development use a separate port
  and data directory, e.g. `SECOND_LISTEN_DATA="$(mktemp -d)" uv run engine/server.py --port 8767`.
  `make integration` allocates its own port and temporary save directory.
- Keep audio, transcripts, recovery files and generated experiment reports out
  of Git. App audio tests overwrite the clipboard and can save real sessions.
- For API changes, check `engine/server.py`, `engine/index.html`, Swift
  `EngineClient` and the [API reference](engine/README.md#api) together.
  Preserve user edits when revising phrases. Clipboard cleanup must leave labels intact.
- Keep training dependencies in the experiments extra. Update `uv.lock` with
  `uv lock` after dependency changes.
- Edit `app/Resources/Icon.swift` for artwork and run `make icon` to refresh
  the tracked T3 project icon.
