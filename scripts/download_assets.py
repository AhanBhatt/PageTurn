#!/usr/bin/env python3
"""Download the assets specified by the committed lock."""

from argparse import ArgumentParser

from pageturn.assets import download_assets

if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-only", action="store_true")
    options = parser.parse_args()
    download_assets(model_only=options.model_only)
