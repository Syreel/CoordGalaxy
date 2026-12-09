"""List the communities whose posts are mostly written in languages the pipeline can handle.

A community does not need to be monolingual to be analysable. Each post is scored with the
model for its own language:

    en  HateXplain-BERT
    es  dehatebert-mono-spanish
    ar  dehatebert-mono-arabic, native path (AUC 0.664 on Multilingual HateCheck Arabic
        against 0.530 for translate-then-score)

so a community that is half Arabic and half English is fully covered. What disqualifies a
community is a large share of posts in languages with no validated tool -- Chinese,
Portuguese, Farsi, Indonesian, or the `und` bucket -- since those posts can only be dropped,
and dropping most of a community's posts changes what is left.

Coverage is therefore the COMBINED share of the covered languages, measured over posts.
Posts, not accounts: the analysis is post-level, and in china2 the community holding 27.9% of
accounts holds 10.8% of the posts while a 15-account community holds 49.1%.

This script only reads finished detection results; it filters nothing upstream. Community
detection always runs on every post, in every language.

--languages changes which languages count as covered, e.g. en,es,ar,fr to see what adding a
French tool would bring. The pipeline has no validated French tool today.

Usage:
    python scripts/community_by_language.py --dataset china2
    python scripts/community_by_language.py --dataset iran1 --languages en,es,ar,fr
    python scripts/community_by_language.py --dataset iran2 --min-accounts 3 --min-coverage 0.5
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

from community_profile import SUPPORTED_LANGUAGES, load_communities, map_accounts  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--algorithm", default="glouvain_omega_0.1_gamma_1")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--results-root", default=None)
    ap.add_argument("--min-accounts", type=int, default=5,
                    help="Minimum coordinated accounts for a community to be listed (default: 5). "
                         "The permutation test shuffles accounts, so below this it has little "
                         "to shuffle.")
    ap.add_argument("--min-coverage", type=float, default=0.66,
                    help="Minimum combined share of posts in the covered languages (default: 0.66).")
    ap.add_argument("--languages", default=",".join(SUPPORTED_LANGUAGES),
                    help="Comma-separated languages counted as covered (default: en,es,ar).")
    args = ap.parse_args()
    langs = tuple(l.strip() for l in args.languages.split(",") if l.strip())

    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
    data_root = args.data_root or os.path.join(repo, "data")
    results_root = args.results_root or os.path.join(repo, "results")
    ds = args.dataset

    acc = map_accounts(load_communities(results_root, ds, args.algorithm), data_root, ds)
    post = pd.read_csv(f"{data_root}/{ds}/original/{ds}.csv",
                       usecols=["accountid", "post_language", "is_control"],
                       dtype={"accountid": str}, low_memory=False)
    ctrl = post["is_control"].astype(str).str.lower().isin(("true", "1"))
    io = acc[acc["accountid"].isin(set(post.loc[~ctrl, "accountid"]))]
    j = post[~ctrl].merge(io[["accountid", "cid"]], on="accountid", how="inner")

    per_acc = io["cid"].value_counts()
    rows = []
    for cid in per_acc.index:
        if per_acc[cid] < args.min_accounts:
            continue
        s = j[j["cid"] == cid]
        if s.empty:
            continue
        q = s["post_language"].value_counts(normalize=True)
        shares = {l: float(q.get(l, 0.0)) for l in langs}
        cov = sum(shares.values())
        # The heaviest uncovered language: what would be lost by dropping it.
        rest = q.drop(labels=[l for l in langs if l in q.index], errors="ignore")
        rows.append({"cid": cid, "accounts": int(per_acc[cid]), "posts": len(s),
                     "shares": shares, "cov": cov,
                     "lost": (rest.index[0], float(rest.iloc[0])) if len(rest) else None})

    tot_posts = len(j)
    covered = "+".join(langs)
    print(f"=== {ds}: communities with at least {args.min_accounts} coordinated accounts ===")
    print(f"    coverage = share of posts in {covered}; threshold {args.min_coverage:.0%}\n")
    if not rows:
        print("  no community reaches the account threshold."); return

    head = "".join("%7s" % l for l in langs)
    print("  %-8s %9s %12s %8s%s %9s   %s"
          % ("cid", "accounts", "posts", "% posts", head, "coverage", "top uncovered"))
    for r in sorted(rows, key=lambda x: -x["posts"]):
        ok = r["cov"] >= args.min_coverage
        lost = "--" if not r["lost"] else "%s %.0f%%" % (r["lost"][0], 100 * r["lost"][1])
        shares = "".join("%6.0f%%" % (100 * r["shares"][l]) for l in langs)
        print("  %-8s %9d %12s %7.1f%%%s %8.0f%% %s  %s"
              % (r["cid"], r["accounts"], format(r["posts"], ","), 100 * r["posts"] / tot_posts,
                 shares, 100 * r["cov"], " " if ok else "~", lost))

    usable = [r for r in rows if r["cov"] >= args.min_coverage]
    print(f"\n  USABLE: {len(usable)} of {len(rows)} communities above threshold")
    if usable:
        acc_u = sum(r["accounts"] for r in usable)
        posts_u = sum(r["posts"] for r in usable)
        # Only posts in the covered languages are actually scorable, not every post in a
        # community that passes the threshold.
        posts_s = sum(int(r["posts"] * r["cov"]) for r in usable)
        print(f"    {acc_u} coordinated accounts | {format(posts_u, ',')} posts in these communities"
              f" ({100*posts_u/tot_posts:.1f}% of coordinated)")
        print(f"    of which in {'/'.join(langs)}, i.e. actually scorable: {format(posts_s, ',')}"
              f" ({100*posts_s/tot_posts:.1f}% of coordinated)")
        if len(usable) >= 2:
            print(f"    {len(usable)} communities above threshold -- check their post volumes above"
                  f" before relying on a between-community comparison.")
        else:
            print( "    only one community above threshold: coordinated-vs-control only,"
                   " no between-community comparison.")

    below = [r for r in rows if r["cov"] < args.min_coverage]
    if below:
        print(f"\n  below threshold: {len(below)} communities, "
              f"{format(sum(r['posts'] for r in below), ',')} posts"
              f" ({100*sum(r['posts'] for r in below)/tot_posts:.1f}% of coordinated)")


if __name__ == "__main__":
    main()
