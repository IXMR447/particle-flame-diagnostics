import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from combustion_vision.analysis import analyze_combustion


def main():
    parser = argparse.ArgumentParser(description="Analyze flame association CSV output.")
    parser.add_argument("--run-dir", default=None, help="Specific output/runN directory. Defaults to latest run.")
    parser.add_argument("--dataset", default=None, help="Dataset name under output/. Ignored when --run-dir is set.")
    args = parser.parse_args()
    analyze_combustion(args.run_dir, dataset=args.dataset)


if __name__ == "__main__":
    main()
