"""Genera data dummy"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from plagio.data import describe
from plagio.dummy import write_dummy

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/dummy")
    ap.add_argument("--n", type=int, default=3000)
    args = ap.parse_args()
    splits = write_dummy(args.out, args.n)
    print(describe(splits))
