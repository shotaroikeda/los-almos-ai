"""Allow running via `python -m los_alamos`."""

from los_alamos.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
