# agentd-ocr-cli

Managed OCR CLI service for [AgentD](https://github.com/edisonhsu9919/AgentD).

This service packages a shared OCR capability center:

- scanned PDF / image → Markdown
- digital or mixed PDF → hybrid text-layer + OCR Markdown
- layout-only document analysis
- QR code detection / decoding
- PDF page rendering

The first intended orchestration skill is `ocr-to-markdown`, but this service is designed to be reused by future OCR/document skills.

> **Status**: `v0.2.0` — hybrid PDF extraction + PaddleOCR-VL profile (2026-05-08)
> **Pairs with**: AgentD `>= v0.4.6`

For deployment instructions see [`README_DEPLOY.md`](README_DEPLOY.md).

---

## Commands

- `ocr-cli health`
- `ocr-cli to-markdown --input doc.pdf --output-markdown doc.md [--mode hybrid]`
- `ocr-cli layout --input doc.pdf --output-dir doc_layout`
- `ocr-cli qr-detect --input page.png --output-dir qr_scan`
- `ocr-cli pdf2img --input doc.pdf --output-dir doc_pages`

## Behavior contract

- `stdout` emits exactly one final JSON payload on success
- `stderr` emits progress / diagnostic lines for AgentD Task Output
- Input/output paths should be passed as workspace-local absolute paths, or paths already resolved within the current session workspace

## PDF extraction modes

| mode | when to use | engines |
|------|-------------|---------|
| `ocr-only` | scans, photo-of-page, image PDFs | full OCR/VLM on every block |
| `text-first` | digital PDF where you only want body text | PDF text layer; visual blocks not processed |
| `hybrid` *(default in v0.2.0)* | mixed digital PDFs | text layer for body; VLM for tables / images / formulas / unknown / uncovered blocks |

## VLM profiles

- `paddleocr_vl` (recommended) — short Paddle-native directives (`OCR:` / `Table Recognition:` / `Formula Recognition:`), deterministic sampling (`temperature=0.0`), table middle-token cleanup
- `generic_qwen_vl` — generic OpenAI-compatible Qwen-VL prompt

## Runtime config

Defaults come from environment variables or a local `.env` file (see [`config/service.env.example`](config/service.env.example)):

- `OCR_VLM_API_BASE`
- `OCR_VLM_MODEL`
- `OCR_VLM_API_KEY`
- `OCR_VLM_CONCURRENT`
- `OCR_VLM_PROFILE` (`paddleocr_vl` or `generic_qwen_vl`)
- `OCR_VLM_TEMPERATURE`
- `OCR_VLM_TIMEOUT`
- `OCR_VLM_MAX_RETRIES`
- `OCR_VLM_MAX_TOKENS_TABLE`
- `OCR_TABLE_SPLIT_POLICY` (`legacy_strip`, `whole_table`, `adaptive`)
- `OCR_DEFAULT_MODE` (`ocr-only`, `text-first`, `hybrid`)
- `OCR_DPI` / `OCR_CONF` / `OCR_IMGSZ` / `OCR_DEVICE`
- `OCR_WORK_DIR` / `OCR_CACHE_DIR`

Layout model resolution order:

1. `OCR_LAYOUT_MODEL_PATH` explicit local file
2. service-local `models/doclayout_yolo_docstructbench_imgsz1024.pt`
3. Hugging Face download fallback

For restricted servers, prefer setting `OCR_LAYOUT_MODEL_PATH` so the service never needs outbound Hugging Face access.

## Output conventions

### `to-markdown`

Writes:

- Final Markdown to the exact `--output-markdown` path
- OCR artifacts to `--work-dir/<doc_stem>/`
- `result.blocks.json` sidecar by default (diagnostics: `content_source`, `text_coverage`, `suppressed`, `table_group`, `adaptive_fallback_*`)

Artifacts include:

```
manifest.json
result.blocks.json
result.md           # service-internal source before final copy
pages/
blocks/
qr/
visualize/          # optional
```

### `layout` / `qr-detect` / `pdf2img`

See `README_DEPLOY.md` and the original guides linked from the AgentD audit reports.

---

## Repo layout

```
agentd-ocr-cli/
  README.md                    # this file
  README_DEPLOY.md             # server install / upgrade / rollback
  pyproject.toml
  requirements.txt
  bin/
    ocr-cli                    # bash wrapper that resolves .venv + service.env
  src/
    ocr/                       # all service code (layout, vlm, pipeline, ...)
  tests/
    test_hybrid_pdf_extraction.py
  config/
    service.env.example
  scripts/
    install.sh                 # release into /opt/agentd-services/ocr-cli/releases/{version}
    upgrade.sh                 # switch the 'current' symlink
    smoke_test.sh              # health + optional to-markdown smoke
  agentd/
    cli_registry.example.json  # AgentD CLI registry entry template
    skill_install_notes.md     # minimal AgentD wiring + skill expectations
```

## License

Apache 2.0 (proposed). See `LICENSE` (to be added in a future commit).
