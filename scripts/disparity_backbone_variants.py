"""Rebuild the multiplex from disparity-filter skeletons, keeping the clustering unchanged.

The question this answers: today two accounts are linked when they co-act above thresholds
chosen by hand, so the communities could in principle be an artefact of those thresholds
rather than of coordination. Two accounts can co-act by chance -- retweeting the same viral
tweet, using the same popular hashtag.

The current chain per layer is:
  raw merged edge list -> mfa: keep edges with nAction >= N  (2, or 7 for co-hashtag)
                       -> md : keep edges with w_ >= median(w_ of the survivors)
`md` is a median, so it removes half the edges by construction, whether or not any structure
is there. The disparity filter (Serrano, Boguna & Vespignani 2009, PNAS 106(16):6483-6488)
replaces that with a per-node null model: an edge survives when its weight is incompatible
with the null in which a node's strength is distributed uniformly at random over its links.

Two variants, answering two different questions:
  A  on the raw edge list, before mfa and md  -> do the communities depend on the hand-set
     thresholds at all?
  B  after mfa, replacing only md             -> isolates the effect of md, keeping the
     "at least N shared actions" requirement.
Both are then clustered with glouvain omega=0.1 gamma=1, exactly as today: only the network
changes, so a difference cannot be attributed to the algorithm.

Implementation notes, all deliberate:

* The alpha scores come from the repo's own BackboneNetwork formula, but evaluated in closed
  form: the integral in Serrano's expression is exact, alpha = (1 - p_ij)^(k-1). Over 2.2M
  edges scipy.integrate.quad per edge would take hours for the same numbers. --verify-sample
  checks the two against each other and reports the largest deviation.

* FilterGraphManager._filter_backbone is NOT reused, because it writes 3-field tuples
  (u, v, alpha), dropping w_, nAction and twCount, while ConversionManager.from_edge_list_to_graph
  reads indices 2, 3 and 4. Going through it would either crash or silently weight the graph by
  alpha, where a LOWER value means a STRONGER edge. This script keeps the original 5-field
  tuple, so the multiplex is built with the real weight.

* An edge is kept when min(alpha_u, alpha_v) < alpha, Serrano's rule: significant for at least
  one endpoint. For a degree-1 endpoint alpha is undefined (p_ij is 1 by construction), so the
  decision falls to the other endpoint; edges with both endpoints at degree 1 cannot be decided
  either way and are kept. Both counts are reported.

Nothing existing is overwritten: DirectoryManager derives new directories from the filter
chain, so the skeletons land in <layer>/tfidf_cosine_similarity/backbone_<alpha>/ (A) and
.../merge_filter_action_<N>/backbone_<alpha>/ (B), and the multiplex in its own
multi_co_action/... folder.

Usage:
    python scripts/disparity_backbone_variants.py --dataset venezuela1
    python scripts/disparity_backbone_variants.py --dataset venezuela1 --variants A --no-build
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))

from CommunityDetectionManager.CommunityDetectionManager import CommunityDetectionManager  # noqa: E402
from DirectoryManager import DirectoryManager  # noqa: E402
from NetworkManager import NetworkManager  # noqa: E402
from Objects.CDAlgorithm.CDAlgorithm import CDAlgorithm  # noqa: E402
from Objects.Filter.Filter import Filter  # noqa: E402
from configs import load_config  # noqa: E402
from utils.Checkpoint.Checkpoint import Checkpoint  # noqa: E402

absolute_path = os.path.dirname(os.path.abspath(__file__))
results_root = os.path.join(absolute_path, f"..{os.sep}results{os.sep}")
# DirectoryManager derives the directory depth from the manager name via
# utils.common_variables.level, and only knows the framework managers. This script does
# FilterGraphManager's job -- writing filtered edge lists at level 2 -- so it identifies
# itself as that manager, which is also what makes the output paths line up with the ones
# the normal pipeline would have produced.
file_name = "FilterGraphManager"

# Same clustering as the partition the thesis uses: only the network changes.
GLOUVAIN = ("glouvain", {"omega": 0.1, "gamma": 1})


def build_dm(dataset, config, ca, filter_instance):
    """Directory context for one co-action and one filter, as FilterGraphManager builds it."""
    return DirectoryManager(
        file_name, dataset, results=results_root,
        user_fraction=config.user_fraction, type_filter=config.type_filter,
        tw=config.tw, ca=ca, filter_instance=filter_instance,
    )


def read_single_edge_list(ch, path):
    """Merged networks store exactly one pickle per layer; fail loudly if that changes."""
    files = sorted(f for f in os.listdir(path) if f.endswith(".p"))
    if len(files) != 1:
        raise RuntimeError(f"expected exactly one edge-list pickle in {path}, found {len(files)}")
    return files[0], ch.load_object(path + files[0])


def alpha_per_endpoint(edge_list):
    """Serrano's alpha for each endpoint of each edge: alpha = (1 - p_ij)^(k-1).

    Returns a list of (alpha_u, alpha_v), None where the endpoint has degree 1 and alpha is
    undefined. Degree and strength are computed on the input edge list itself.
    """
    degree = Counter()
    strength = defaultdict(float)
    for edge in edge_list:
        u, v, w = edge[0], edge[1], abs(edge[2])
        degree[u] += 1
        degree[v] += 1
        strength[u] += w
        strength[v] += w

    def alpha(node, w):
        k = degree[node]
        if k <= 1:
            return None
        s = strength[node]
        if s <= 0:
            return None
        p = min(max(w / s, 0.0), 1.0)
        return (1.0 - p) ** (k - 1)

    return [(alpha(e[0], abs(e[2])), alpha(e[1], abs(e[2]))) for e in edge_list]


def verify_closed_form(edge_list, alphas, sample):
    """Check the closed form against the repo's numerical integration on a random sample."""
    import random

    import numpy as np
    from scipy import integrate

    degree = Counter()
    strength = defaultdict(float)
    for edge in edge_list:
        u, v, w = edge[0], edge[1], abs(edge[2])
        degree[u] += 1; degree[v] += 1
        strength[u] += w; strength[v] += w

    random.seed(0)
    idx = random.sample(range(len(edge_list)), min(sample, len(edge_list)))
    worst = 0.0
    checked = 0
    for i in idx:
        edge = edge_list[i]
        for node, a_closed in ((edge[0], alphas[i][0]), (edge[1], alphas[i][1])):
            if a_closed is None:
                continue
            k = degree[node]
            p = min(max(abs(edge[2]) / strength[node], 0.0), 1.0)
            a_quad = 1 - (k - 1) * integrate.quad(lambda x: (1 - x) ** (k - 2), 0, p)[0]
            worst = max(worst, abs(a_quad - a_closed))
            checked += 1
    return checked, worst


def apply_backbone(edge_list, alphas, alpha_t):
    """Keep edges significant for at least one endpoint, preserving the full 5-field tuple."""
    kept = []
    decided_one_endpoint = 0
    undecidable = 0
    for edge, (a_u, a_v) in zip(edge_list, alphas):
        defined = [a for a in (a_u, a_v) if a is not None]
        if not defined:
            undecidable += 1
            kept.append(edge)
            continue
        if len(defined) == 1:
            decided_one_endpoint += 1
        if min(defined) < alpha_t:
            kept.append(edge)
    return kept, decided_one_endpoint, undecidable


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--variants", nargs="*", default=["A", "B"], choices=["A", "B"])
    ap.add_argument("--verify-sample", type=int, default=2000,
                    help="Edges sampled to check the closed form against scipy.quad (0 to skip).")
    ap.add_argument("--no-build", action="store_true",
                    help="Only write the skeletons; skip multiplex construction and glouvain.")
    ap.add_argument("--report", default=None, help="Where to write the summary table.")
    args = ap.parse_args()

    config = load_config(args.dataset)
    ch = Checkpoint()
    mfa_filters = config.co_action_filters["n_action"]
    final_filters = config.co_action_filters["final"]
    ca_by_name = {ca.get_co_action(): ca for ca in config.list_ca}

    # The network in use today, to measure how much of it each skeleton keeps.
    current = {}
    for name in config.co_action_list:
        dm = build_dm(args.dataset, config, ca_by_name[name], final_filters[name])
        _, edges = read_single_edge_list(ch, dm.path_filter_edge_list)
        current[name] = {frozenset((e[0], e[1])) for e in edges}

    rows = []
    for variant in args.variants:
        print(f"\n===== variant {variant} "
              f"({'raw edge list, replaces mfa and md' if variant == 'A' else 'after mfa, replaces md only'})",
              flush=True)
        variant_filters = {}
        for name in config.co_action_list:
            previous = None if variant == "A" else Filter(
                "merge_filter_action", mfa_filters[name].get_threshold(), None)
            variant_filters[name] = Filter("backbone", args.alpha, previous)

        for name in config.co_action_list:
            ca = ca_by_name[name]
            dm = build_dm(args.dataset, config, ca, variant_filters[name])
            source = dm.path_edge_list if variant == "A" else dm.path_previous_filter_edge_list
            filename, edge_list = read_single_edge_list(ch, source)

            t0 = time.time()
            alphas = alpha_per_endpoint(edge_list)
            kept, one_endpoint, undecidable = apply_backbone(edge_list, alphas, args.alpha)
            ch.save_object(kept, dm.path_filter_edge_list + filename)

            checked = worst = 0
            if args.verify_sample:
                checked, worst = verify_closed_form(edge_list, alphas, args.verify_sample)

            survived = len({frozenset((e[0], e[1])) for e in kept} & current[name])
            rows.append({
                "variant": variant, "layer": name,
                "input_edges": len(edge_list), "skeleton_edges": len(kept),
                "current_edges": len(current[name]), "current_kept": survived,
                "one_endpoint": one_endpoint, "undecidable": undecidable,
            })
            print(f"  {name:<14} {len(edge_list):>9,} -> {len(kept):>8,} edges "
                  f"({100*len(kept)/max(len(edge_list),1):5.1f}%) | of the current network "
                  f"{survived:,}/{len(current[name]):,} kept "
                  f"({100*survived/max(len(current[name]),1):5.1f}%) | "
                  f"one-endpoint {one_endpoint:,}, undecidable {undecidable:,} | "
                  f"{time.time()-t0:.1f}s"
                  + (f" | closed-form vs quad on {checked:,}: max dev {worst:.2e}" if checked else ""),
                  flush=True)

        if args.no_build:
            continue

        print(f"  building multiplex and running glouvain {GLOUVAIN[1]}", flush=True)
        t0 = time.time()
        nm = NetworkManager(config.dataset_name, config.user_fraction, config.type_filter,
                            config.tw, config.list_ca, variant_filters)
        nm.create_weighted_graph()
        nm.create_weighted_multiplex_network()
        cda = CDAlgorithm(*GLOUVAIN)
        cdm = CommunityDetectionManager(config.dataset_name, config.user_fraction,
                                        config.type_filter, config.tw, config.list_ca,
                                        variant_filters, cda)
        cdm.compute_community_detection()
        print(f"  done in {(time.time()-t0)/60:.1f} min -> {cdm.dm.path_user_dataframe}com_df.csv",
              flush=True)

    import pandas as pd
    df = pd.DataFrame(rows)
    out = args.report or os.path.join(absolute_path, os.pardir, "logs",
                                      f"{args.dataset}_backbone_alpha{args.alpha}_summary.csv")
    df.to_csv(out, index=False)
    print(f"\nsummary -> {out}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
