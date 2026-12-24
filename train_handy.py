"""Train HandyMechanics on cached OOF predictions and export artifacts.

Usage:
    python train_handy.py
    python train_handy.py --export-base   # also re-export from model.joblib/pt
"""

import argparse
import os
import time


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train HandyMechanics sub-engines")
    parser.add_argument("--base-dir", default=".")
    parser.add_argument(
        "--export-base",
        action="store_true",
        help="Re-export base artifacts from model.joblib and redhanded_engine.pt",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--oof-out", default=None)
    args = parser.parse_args(argv)
    base_dir = os.path.abspath(args.base_dir)
    if args.export_base or not os.path.exists(
        os.path.join(base_dir, "redhanded_weights.npz")
    ):
        from engine.export_artifacts import export_base_artifacts

        export_base_artifacts(base_dir)
    from handy_mechanics.training import train_handy

    started = time.time()
    handy_meta, sizes = train_handy(
        base_dir, seed=args.seed, oof_out=args.oof_out
    )
    print("HandyMechanics training finished in %.1f s" % (time.time() - started))
    print("OOF competition_f1: %.4f" % handy_meta["cv"]["oof_competition_f1"])
    print("Artifact sizes: %s" % sizes)


if __name__ == "__main__":
    main()
