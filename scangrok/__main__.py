"""Allow ScanGrok to run with python -m scangrok."""

from scangrok.main import main

if __name__ == "__main__":
    raise SystemExit(main())
