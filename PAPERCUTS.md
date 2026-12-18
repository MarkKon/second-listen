# Papercuts

- 2026-12-18T19:25:07+01:00 — Second Listen scratch checkout has no Git root for git status.
- 2026-12-18T19:29:52+01:00 — SwiftPM builds here with Command Line Tools alone but XCTest is missing, so use a standalone Swift test runner.
- 2026-12-18T20:29:48+01:00 — EngineManager starts on a separate port still replace the shared engine.log, so test launches need a separate log location.
- 2026-12-18T20:37:27+01:00 — Launch Services resolved Second Listen to an old T3 scratch bundle even though Spotlight found the current build, so verify the registered app URL after installation.
- 2026-12-18T21:50:52+01:00 — macOS sed needs a literal newline after a backslash for an append command, so inline GNU-style appends fail.
- 2026-12-18T23:03:22+01:00 — uv lock --offline lacks registry metadata for the pinned Hugging Face Hub even with the runtime installed.
- 2026-12-18T23:55:30+01:00 — Launch Services hid kLSIncompatibleSystemVersionErr behind a generic launch error for a swiftc test app, so set the deployment target explicitly.
