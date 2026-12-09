"""Profile a dataset's communities: are they usable for a between-community comparison?

Community detection always returns communities. Whether they support the analysis is a
separate question, and three distinct defects have already disqualified datasets:

  empty coordinated side   qatar: 29 Information Operations accounts against 19,481 controls
  empty control side       cuba2 ~37k control posts; russia2 9,199 against 724,559 coordinated
  concentrated posts       cuba1 78.8% of posts in one community, russia2 96.5%

This script measures them in one pass, so the verdict does not depend on remembering which
number mattered. It also reports whether the large communities split by language, which is
not a defect in itself -- a community in any supported language can be scored -- but means a
comparison across those communities also compares the scoring tools.

Two measurement choices, both deliberate:

  Accounts are counted once, under their modal community. com_df.csv has one row per
  (actor, layer) in the multiplex network, so counting rows would weight an account by how
  many co-action layers it appears in.

  Concentration is reported over POSTS as well as accounts, and the post figure is the one
  that decides. Russia2 is the reason: by accounts it looks well spread -- 29.4/18.8/18.1/15.0
  across four communities -- while a single community holds 96.5% of the posts. The analysis
  is post-level, so the account view would have passed a dataset the post view rejects.

This script only reads finished detection results; it filters nothing upstream.

Usage:
    python scripts/community_profile.py --dataset china2
    python scripts/community_profile.py --dataset iran6 --algorithm glouvain_omega_0.1_gamma_1
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import pandas as pd

# Languages with an already-validated tool: English via HateXplain, Spanish and Arabic via the
# CNERG monolingual models. The rest of the corpus cannot be scored without new resources.
SUPPORTED_LANGUAGES = ("en", "es", "ar")


def load_communities(results_root: str, dataset: str, algorithm: str) -> pd.DataFrame:
    """Read com_df.csv and reduce it to one row per account, with its modal community."""
    pattern = f"{results_root}/{dataset}/**/{algorithm}/user_dataframe/com_df.csv"
    hits = glob.glob(pattern, recursive=True)
    if not hits:
        raise FileNotFoundError(
            f"com_df.csv not found for {dataset} with {algorithm}.\n"
            f"  searched: {pattern}\n"
            f"  if community detection has not finished yet, that is why.")
    d = pd.read_csv(hits[0])
    return (d.groupby("actor")["cid"]
             .agg(lambda s: s.mode().iat[0])
             .rename("cid").reset_index())


def map_accounts(acc: pd.DataFrame, data_root: str, dataset: str) -> pd.DataFrame:
    """Translate the internal u_* actor ids back to the raw account ids."""
    p = f"{data_root}/{dataset}/temp_data/user_id_mapping.json"
    m = json.load(open(p))
    # The mapping may be stored in either direction: orient it as u_* -> accountid.
    first = next(iter(m))
    inv = m if str(first).startswith("u_") else {v: k for k, v in m.items()}
    acc = acc.copy()
    acc["accountid"] = acc["actor"].map(inv).astype(str)
    return acc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--algorithm", default="glouvain_omega_0.1_gamma_1")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--results-root", default=None)
    ap.add_argument("--top", type=int, default=8, help="Communities shown in detail.")
    args = ap.parse_args()

    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
    data_root = args.data_root or os.path.join(repo, "data")
    results_root = args.results_root or os.path.join(repo, "results")
    ds = args.dataset

    acc = map_accounts(load_communities(results_root, ds, args.algorithm), data_root, ds)

    post = pd.read_csv(f"{data_root}/{ds}/original/{ds}.csv",
                       usecols=["accountid", "post_language", "is_control"],
                       dtype={"accountid": str}, low_memory=False)
    ctrl = post["is_control"].astype(str).str.lower().isin(("true", "1"))
    io_ids = set(post.loc[~ctrl, "accountid"])

    n = lambda x: format(int(x), ",")
    print(f"=== {ds} | {args.algorithm} ===\n")
    print("  CORPUS")
    print("    posts    coordinated %14s | control %14s"
          % (n((~ctrl).sum()), n(ctrl.sum())))
    print("    accounts coordinated %14s | control %14s"
          % (n(post.loc[~ctrl, "accountid"].nunique()), n(post.loc[ctrl, "accountid"].nunique())))

    ctrl_share = 100 * ctrl.mean()
    if ctrl_share < 5:
        print(f"    WARNING: control is {ctrl_share:.1f}% of posts. Below 5% the")
        print( "    coordinated-vs-control comparison does not survive the lexicon filter (~0.5%).")

    acc["io"] = acc["accountid"].isin(io_ids)
    io = acc[acc["io"]]
    print(f"\n  NETWORK\n    accounts in network: {n(len(acc))} | coordinated: {n(len(io))}")
    if len(io) == 0:
        print("    no coordinated account in the network: nothing to profile."); return

    # Posts of coordinated accounts only, attributed to their author's community.
    j = post[~ctrl].merge(io[["accountid", "cid"]], on="accountid", how="inner")
    per_acc = io["cid"].value_counts()
    per_post = j["cid"].value_counts()

    print(f"\n  COORDINATED COMMUNITIES ({len(per_acc)} distinct)")
    print("    with >=10 accounts: %d | with >=30: %d"
          % ((per_acc >= 10).sum(), (per_acc >= 30).sum()))
    print("\n    %-10s %8s %8s %12s %8s   %s"
          % ("cid", "accounts", "% acc", "posts", "% posts", "top languages"))
    for cid in per_post.index[:args.top]:
        s = j[j["cid"] == cid]
        q = s["post_language"].value_counts(normalize=True)
        langs = "  ".join(f"{l} {100*q[l]:.0f}%" for l in q.head(3).index)
        print("    %-10s %8d %7.1f%% %12s %7.1f%%   %s"
              % (cid, per_acc.get(cid, 0), 100 * per_acc.get(cid, 0) / len(io),
                 n(per_post[cid]), 100 * per_post[cid] / len(j), langs))

    print("\n  VERDICT")
    top_post = 100 * per_post.iloc[0] / len(j)
    top_acc = 100 * per_acc.iloc[0] / len(io)
    print(f"    concentration: {top_post:.1f}% of posts and {top_acc:.1f}% of accounts"
          f" in the largest community")
    if top_post >= 60:
        print("    -> REJECTED on concentration: like cuba1 (78.8%) and russia2 (96.5%).")
        print("       With posts this concentrated the between-community comparison has nothing to stand on.")
    elif top_post >= 40:
        print("    -> BORDERLINE: above ecuador (28.1%) and venezuela1 (23.7%), below the rejected ones.")
    else:
        print("    -> ok on concentration (ecuador 28.1%, venezuela1 23.7%, uae 17.6%).")

    # A community counts as monolingual if one language covers at least two thirds of its posts.
    large = [c for c in per_acc.index if per_acc[c] >= 10]
    if len(large) >= 2:
        dom = {}
        for cid in large:
            q = j[j["cid"] == cid]["post_language"].value_counts(normalize=True)
            if len(q) and q.iloc[0] >= 0.66:
                dom[cid] = q.index[0]
        if len(dom) >= 2 and len(set(dom.values())) >= 2:
            print(f"    -> NOTE on language: {len(dom)} of {len(large)} large communities are")
            print(f"       monolingual (66%+) in different languages ({', '.join(sorted(set(dom.values())))}).")
            print( "       Not a defect -- each can be scored with its own tool -- but comparing them")
            print( "       also compares the tools. See community_by_language.py for coverage.")
        else:
            print("    -> large communities do not split by language.")

    q = j["post_language"].value_counts(normalize=True)
    useful = sum(q.get(l, 0) for l in SUPPORTED_LANGUAGES)
    print(f"    scorable with current tools: {100*useful:.1f}% of coordinated posts"
          f" ({', '.join(SUPPORTED_LANGUAGES)})")


if __name__ == "__main__":
    main()
