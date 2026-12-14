#!/usr/bin/env python3
"""Invoke the PageTurn data preparation command."""

import sys

from pageturn.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["data", "prepare", *sys.argv[1:]]))
