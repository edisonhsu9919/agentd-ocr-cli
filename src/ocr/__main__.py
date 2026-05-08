"""Allow running as `python -m ocr`."""

from .cli import main
raise SystemExit(main())
