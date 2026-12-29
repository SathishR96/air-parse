"""Allow ``python -m docparser``."""

import sys

from docparser.cli import main

if __name__ == "__main__":
    sys.exit(main())
