#!/usr/bin/env python3
# Copyright (C) 2026 rv-sparse contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Verify mixed-ISA object isolation and inspect expected vector instructions."""
import argparse
from pathlib import Path
import re
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", type=Path)
    p.add_argument("--objdump", default="riscv64-linux-gnu-objdump")
    args = p.parse_args()
    base = sorted((args.build / "CMakeFiles/rvsparse.dir").rglob("*.o"))
    vector = sorted((args.build / "CMakeFiles/rvsparse_rvv.dir").rglob("*.o"))
    if not base or not vector:
        p.error("expected a CMake RVV build with separate scalar/vector objects")
    def dump(path):
        return subprocess.check_output([args.objdump, "-d", str(path)], text=True)
    for path in base:
        if re.search(r"\t(v[a-z0-9.]+)\s", dump(path)):
            sys.exit(f"V instruction leaked into scalar/dispatcher object: {path}")
    assembly = "\n".join(dump(path) for path in vector)
    required = ["vsetvli", "vfmacc.vf", "vluxei32.v", "vsuxei32.v", "vluxei64.v", "vsuxei64.v", "vfredusum.vs"]
    missing = [instruction for instruction in required if instruction not in assembly]
    if missing:
        sys.exit(f"expected vector instructions absent: {missing}")
    explicit = [path for path in vector if path.name == "accum_window_asm_f32.c.o"]
    if explicit:
        scheduled = dump(explicit[0])
        if "window_span" not in scheduled or any(op not in scheduled for op in
                ["vsetvli", "vfmacc.vf", "vluxei32.v", "vsuxei32.v", "vsub.vx", "vsll.vi"]):
            sys.exit("explicit window asm helper or its expected local-offset schedule is absent")
    print(f"ISA isolation: {len(base)} scalar objects, {len(vector)} vector objects; expected instructions present")


if __name__ == "__main__": main()
