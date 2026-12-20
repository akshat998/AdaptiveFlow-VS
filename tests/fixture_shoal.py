#!/usr/bin/env python3
"""A deterministic stand-in for the Shoal GPU docking engine.

It accepts the arguments the AdaptiveFlow worker passes to Shoal for a
batched run, writes one pose file per input and the score summary CSV in
the columns the production docking_finish_shoal parser reads. The score is
a fixed function of the ligand name, so a test can tell whether a score was
attributed to the right molecule in a batch.

A ligand whose name contains "unscorable" is reported as failed in the
summary and the process exits nonzero, which is how the real engine
reports a partial batch: the poses of the other ligands are still written.

This stub exists so that the batch addressing contract can be exercised on
a host with no OpenCL device. It is not a docking program and its scores
have no physical meaning.
"""

import argparse
import csv
import sys
from pathlib import Path

FAILING = "unscorable"


def expected_score(ligand_name):
    return -5.0 - (sum(ord(char) for char in ligand_name) % 70) / 10.0


def read_index(path):
    entries = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            candidate = Path(line)
            if not candidate.is_absolute():
                candidate = Path(path).parent / candidate
            entries.append(candidate)
    return entries


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--receptor', required=True)
    parser.add_argument('--ligand-index', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--summary', required=True)
    parser.add_argument('--scoring', default="vina")
    parser.add_argument('--num-modes', default="9")
    parser.add_argument('--center', nargs=3, required=True)
    parser.add_argument('--size', nargs=3, required=True)
    parser.add_argument('--starts', default=None)
    parser.add_argument('--steps', default=None)
    parser.add_argument('--seed', default=None)
    parser.add_argument('--device', default=None)
    parser.add_argument('--workers', default=None)
    parser.add_argument('--batch', default=None)
    args, _unknown = parser.parse_known_args(argv)

    if not Path(args.receptor).is_file():
        print(f"Cannot read receptor file {args.receptor}", file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    failed = 0
    rows = []
    for ligand in read_index(args.ligand_index):
        if not ligand.is_file():
            rows.append({'ligand': str(ligand), 'best_score': "", 'pose_path': "",
                         'status': "failed", 'error': "missing input", 'cnn_score': ""})
            failed += 1
            continue
        if FAILING in ligand.name:
            rows.append({'ligand': str(ligand), 'best_score': "", 'pose_path': "",
                         'status': "failed", 'error': "Atom outside ROOT or BRANCH",
                         'cnn_score': ""})
            failed += 1
            continue
        score = expected_score(ligand.stem)
        pose_path = out_dir / f"{ligand.stem}_out.pdbqt"
        pose_lines = ["MODEL 1", f"REMARK VINA RESULT:  {score:.3f}      0.000      0.000"]
        pose_lines.extend(
            line for line in ligand.read_text(encoding="utf-8").splitlines()
            if line.startswith("ATOM")
        )
        pose_lines.append("ENDMDL")
        pose_path.write_text("\n".join(pose_lines) + "\n", encoding="utf-8")
        rows.append({'ligand': str(ligand), 'best_score': repr(score),
                     'pose_path': str(pose_path), 'status': "ok", 'error': "",
                     'cnn_score': ""})

    with open(summary_path, "w", newline="", encoding="utf-8") as summary_file:
        writer = csv.DictWriter(summary_file, fieldnames=[
            'ligand', 'best_score', 'pose_path', 'status', 'error', 'cnn_score'])
        writer.writeheader()
        writer.writerows(rows)

    docked = len(rows) - failed
    print(f"Saved results for {docked} of {len(rows)} ligands. "
          f"Score summary: {summary_path}")
    # The real engine exits nonzero when any ligand in the batch failed.
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
