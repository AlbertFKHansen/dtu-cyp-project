#!/usr/bin/env python3
"""combine optuna db files matching a pattern into one database.

Studies with the same name across files are merged into a single study
(trials appended); studies with unique names are copied as-is.

Example:
    combine.py --pattern 'atom_jepa_explore_*.db' --output atom_jepa_all.db
"""
import argparse
import glob
import sys
from pathlib import Path

import optuna


def resolve(pattern: str) -> list[Path]:
    return sorted(Path(p) for p in glob.glob(pattern))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pattern", required=True, help="file pattern, e.g. 'atom_jepa_explore_*.db'")
    ap.add_argument("--output", required=True, help="output .db file")
    ap.add_argument("--overwrite", action="store_true", help="replace output if it exists")
    args = ap.parse_args()

    out = Path(args.output)
    study_name = out.stem
    if out.exists():
        if not args.overwrite:
            sys.exit(f"{out} exists; use --overwrite")
        out.unlink()

    sources = [p for p in resolve(args.pattern) if p.resolve() != out.resolve()]
    if not sources:
        sys.exit(f"no files match {args.pattern!r}")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    dst_url = f"sqlite:///{out}"

    for src in sources:
        src_url = f"sqlite:///{src}"
        for s in optuna.study.get_all_study_summaries(src_url):
            study = optuna.load_study(study_name=s.study_name, storage=src_url)
            dst = optuna.create_study(
                study_name=study_name,
                storage=dst_url,
                directions=study.directions,
                load_if_exists=True,
            )
            if dst.directions != study.directions:
                sys.exit(f"direction mismatch for study {s.study_name!r} in {src}")
            for k, v in study.user_attrs.items():
                dst.set_user_attr(k, v)
            dst.add_trials(study.trials)
            print(f"{src}: {s.study_name} +{len(study.trials)} trials")

    print(f"wrote {out} from {len(sources)} file(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
