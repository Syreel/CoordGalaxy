"""Run extra multiplex community-detection algorithms on an ALREADY SAVED network.

Why this exists: russia1 and uae were run with `multiplex_algorithm_dict` trimmed to glouvain
only -- see the comments in their configs, disk pressure on this VM -- so for those two corpora
the thesis cannot check whether the results depend on the clustering algorithm. That check is
already possible on venezuela1, ecuador and iran1, which kept the full sweep.

Nothing is recomputed and nothing existing is touched. CommunityDetectionManager reads the
multiplex network already on disk under .../multi_co_action/<filters>/graph/, and each
algorithm writes its own .../community/<algorithm>/user_dataframe/com_df.csv next to the
existing glouvain_omega_0.1_gamma_1.

Parameters come from configs/venezuela1.py, which still has the full sweep enabled, so the
variants produced here are comparable with the corpora that already have them.

CharacterizationManager (summary statistics, node metrics, plots) is deliberately NOT run:
only com_df.csv is needed, and the characterization stage costs time and disk.

Usage:
    python scripts/run_extra_multiplex_algorithms.py --dataset russia1
    python scripts/run_extra_multiplex_algorithms.py --dataset uae --algorithms ginfomap
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))

from CommunityDetectionManager.CommunityDetectionManager import CommunityDetectionManager  # noqa: E402
from Objects.CDAlgorithm.CDAlgorithm import CDAlgorithm  # noqa: E402
from configs import load_config  # noqa: E402

# Exactly the parameters venezuela1/ecuador/iran1 were run with, so the partitions are
# comparable across corpora. Directory names become ginfomap_interlayer_weight_0.15 and
# flat_weighted_sum_louvain_resolution_1.
ALGORITHMS = {
    "ginfomap": {"interlayer_weight": 0.15},
    "flat_weighted_sum_louvain": {"resolution": 1},
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--algorithms", nargs="*", default=list(ALGORITHMS),
                    help=f"Subset of {', '.join(ALGORITHMS)} (default: both).")
    ap.add_argument("--force", action="store_true",
                    help="Recompute even if com_df.csv already exists for that algorithm.")
    args = ap.parse_args()

    config = load_config(args.dataset)
    final_filter = config.co_action_filters["final"]

    for name in args.algorithms:
        if name not in ALGORITHMS:
            raise SystemExit(f"unknown algorithm {name!r}; available: {', '.join(ALGORITHMS)}")
        cda = CDAlgorithm(name, ALGORITHMS[name])
        cdm = CommunityDetectionManager(
            config.dataset_name, config.user_fraction, config.type_filter,
            config.tw, config.list_ca, final_filter, cda,
        )
        out = cdm.dm.path_user_dataframe + "com_df.csv"
        if os.path.exists(out) and not args.force:
            print(f"[{args.dataset}] {name}: com_df.csv already there, skipped -> {out}", flush=True)
            continue

        print(f"[{args.dataset}] {name}: start", flush=True)
        t0 = time.time()
        cdm.compute_community_detection()
        print(f"[{args.dataset}] {name}: done in {(time.time()-t0)/60:.1f} min -> {out}", flush=True)


if __name__ == "__main__":
    main()
