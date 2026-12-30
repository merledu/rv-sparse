#!/usr/bin/env python3
# Copyright (C) 2026 rv-sparse contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Run Clang's path-sensitive analyzer on core and format translation units."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compiler", default="clang")
    p.add_argument("--output", type=Path, default=Path("build/static-analysis"))
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output.resolve()
    sources = sorted([*root.glob("src/core/*.c"), *root.glob("src/formats/*.c")])
    for source in sources:
        name = "_".join(source.relative_to(root).parts).replace(".c", ".plist")
        argv = [args.compiler, "--analyze", "-std=c11", "-I" + str(root / "include"),
                "-Xanalyzer", "-analyzer-werror", "-Xanalyzer", "-analyzer-output=text",
                str(source), "-o", str(output / name)]
        result = subprocess.run(argv, text=True, capture_output=True, check=False)
        if result.stdout: print(result.stdout, end="")
        if result.stderr: print(result.stderr, file=sys.stderr, end="")
        if result.returncode: return result.returncode
    print(f"Clang static analysis: {len(sources)} core/format files passed")
    return 0


if __name__ == "__main__": sys.exit(main())
