"""Move the raw output of run folders into <run folder>/out/ (layout of eval/run_format.py).

    python scripts/migrate_run_layout.py [PATH ...] [--dry-run]      # default PATH: results/

A run folder is any folder (not named out/eval/comp) that directly holds raw output: status.txt,
poses_per_image.csv, traj.txt, traj_final.txt, log.txt or stdout.log. Everything in it moves to
out/, except the derived outputs that stay in the run folder: eval/, comp/, results.json,
errors_per_image.csv, timeline.csv and *.png (old eval.evaluate outputs). Tracked files are moved
with `git mv` (history follows the rename), untracked ones with a plain rename. Idempotent: a
folder that already has out/ and no raw files left is skipped.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

OUT_DIR = "out"                                            # = eval.run_format.OUT_DIR
DERIVED = {"eval", "comp", OUT_DIR, "results.json", "errors_per_image.csv", "timeline.csv"}  # = DERIVED_IN_RUN_DIR
MARKERS = ("status.txt", "poses_per_image.csv", "traj.txt", "traj_final.txt", "log.txt", "stdout.log")


def run_folders(root: Path) -> list[Path]:
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        d = Path(dirpath)
        dirnames[:] = [n for n in dirnames if n not in (OUT_DIR, "eval", "comp")]
        if d.name in (OUT_DIR, "eval", "comp"):
            continue
        if any(m in filenames for m in MARKERS):
            out.append(d)
    return sorted(out)


def raw_entries(run: Path) -> list[Path]:
    return sorted(p for p in run.iterdir() if p.name not in DERIVED and p.suffix != ".png")


def tracked(repo: Path) -> set[str]:
    r = subprocess.run(["git", "ls-files", "-z"], cwd=repo, capture_output=True, text=True)
    return set(r.stdout.split("\0")) if r.returncode == 0 else set()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", type=Path, default=[Path("results")])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    top = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    repo = Path(top.stdout.strip()) if top.returncode == 0 else None
    tr = tracked(repo) if repo else set()
    n_runs = n_git = n_plain = 0
    for root in a.paths:
        for run in run_folders(root.resolve()):
            ents = raw_entries(run)
            if not ents:
                continue
            n_runs += 1
            dest = run / OUT_DIR
            def rel(p):
                try:
                    return str(p.relative_to(repo)) if repo else None
                except ValueError:                  # outside the repository: never tracked
                    return None

            def is_tracked(p):
                r = rel(p)
                return r is not None and ((r in tr) if p.is_file() else any(t.startswith(r + "/") for t in tr))
            git_src = [p for p in ents if repo and is_tracked(p)]
            plain = [p for p in ents if p not in git_src]
            if a.dry_run:
                print(f"[migrate] {run}: {len(git_src)} git mv, {len(plain)} move -> {OUT_DIR}/")
                continue
            dest.mkdir(exist_ok=True)
            if git_src:
                subprocess.run(["git", "mv", *[rel(p) for p in git_src], rel(dest) + "/"], cwd=repo, check=True)
            for p in plain:
                if p.exists():
                    p.rename(dest / p.name)
            n_git += len(git_src)
            n_plain += len(plain)
    print(f"[migrate] {n_runs} run folders, {n_git} tracked entries moved with git mv, {n_plain} untracked moved"
          + (" (dry run)" if a.dry_run else ""))


if __name__ == "__main__":
    sys.exit(main())
