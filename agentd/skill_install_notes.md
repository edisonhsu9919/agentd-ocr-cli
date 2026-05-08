# OCR Skill Install Notes

`agentd-ocr-cli` provides the underlying OCR capability. The orchestration skill that wires AgentD agents to call this CLI lives separately (currently named `ocr-to-markdown`); when that skill is extracted into its own repo, this note will be replaced by a link.

## Minimal AgentD wiring

1. Install the CLI service (see `README_DEPLOY.md`).
2. Add the entry from `agentd/cli_registry.example.json` to the host AgentD `agentd/cli_registry.json`. Confirm the `entrypoint` path matches the actual symlink on disk.
3. Restart `agentd-api` and `agentd-worker`.
4. From an AgentD agent, run a smoke call:

```text
ocr-cli health
ocr-cli to-markdown --input /path/to/page.pdf --output-markdown /path/to/page.md --mode hybrid
```

The agent should see deterministic JSON on stdout and progress lines on stderr (consumed by AgentD Task Output).

## Skill expectations

A skill consuming `ocr-cli` should:

- Resolve workspace-local paths against `session_dir` (the registry's `cwd_policy=session_dir` ensures the CLI's cwd is the session workspace).
- Pass `--mode` explicitly when the user provides input type signals (e.g. user uploads a scan → `ocr-only`; user uploads a digital report → `hybrid`).
- Stream stderr to Task Output without filtering — each line is informational.
- Treat stdout's final JSON as the canonical result and persist it as the run artifact.
