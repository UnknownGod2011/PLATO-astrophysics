"""Audit frozen Planetary Systems mass-limit flags and original-source evidence."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data import DATA, load_snapshot, valid_errors, vetted


DESTINATION = DATA / "benchmark"
RADIUS_CAPS = (3, 4, 5)


def audit_limits(ps, reviews, exclusions):
    confirmed_default = ps.default_flag.eq(1) & ps.soltype.eq("Published Confirmed")
    if ps.loc[confirmed_default, "pl_name"].duplicated().any():
        raise ValueError("Expected at most one published-confirmed default per planet")
    reviewed_point_flags = reviews.loc[reviews.source_class.eq("limit_despite_point_flag")]
    reference_token = ps.pl_refname.str.extract(r"refstr=([^\s>]+)", expand=False)
    hidden_limit = pd.MultiIndex.from_arrays([reference_token, ps.pl_name]).isin(
        pd.MultiIndex.from_frame(reviewed_point_flags[["reference_token", "pl_name"]])
    )
    selected = ps.pl_masselim.isin([1, -1]) | (ps.pl_masselim.eq(0) & hidden_limit)
    columns = ["pl_name", "hostname", "default_flag", "soltype", "pl_refname", "pl_pubdate",
               "releasedate", "rowupdate", "discoverymethod", "tran_flag", "rv_flag", "ttv_flag",
               "pl_rade", "pl_radeerr1", "pl_radeerr2", "pl_radelim", "pl_masse", "pl_masseerr1",
               "pl_masseerr2", "pl_masselim", "pl_bmasse", "pl_bmasseerr1", "pl_bmasseerr2",
               "pl_bmasselim", "pl_bmassprov"]
    rows = ps.loc[selected, columns].copy()
    rows.insert(0, "source_row", rows.index + 1)
    rows["reference_token"] = reference_token[selected]
    rows["confirmed_default"] = confirmed_default[selected]
    rows["radius_errors_usable"] = valid_errors(rows, "pl_rade")
    rows["mass_errors_present"] = valid_errors(rows, "pl_masse")
    rows["pass_radius_and_mass_metadata"] = (
        rows.confirmed_default & rows.pl_rade.gt(0) & rows.pl_radelim.eq(0) & rows.radius_errors_usable
        & rows.pl_bmassprov.eq("Mass") & np.isfinite(rows.pl_masse) & rows.pl_masse.gt(0)
        & vetted(rows, exclusions.loc[exclusions.reference_token.isna()])
    )
    review_columns = ["source_class", "source_url", "source_location", "evidence"]
    specific = reviews.loc[reviews.pl_name.notna()].set_index(["reference_token", "pl_name"])[review_columns]
    general = reviews.loc[reviews.pl_name.isna()].set_index("reference_token")[review_columns]
    rows = rows.join(general.add_prefix("general_"), on="reference_token", validate="many_to_one")
    rows = rows.join(specific, on=["reference_token", "pl_name"], validate="many_to_one")
    for field in review_columns:
        rows[field] = rows[field].fillna(rows.pop(f"general_{field}").where(rows.pl_masselim.eq(1)))
    rows["source_class"] = rows.source_class.fillna("unreviewed_source")
    rows["eligibility_for_archive_threshold_model"] = "insufficient_event_evidence"
    rows.loc[rows.source_class.eq("point_despite_upper_flag"), "eligibility_for_archive_threshold_model"] = "source_point_detection"
    rows.loc[rows.source_class.eq("injection_recovery_curve"), "eligibility_for_archive_threshold_model"] = "requires_source_recovery_curve"
    return rows.reset_index(drop=True)


def summarize(rows):
    upper = rows.pl_masselim.eq(1)
    lower = rows.pl_masselim.eq(-1)
    point_flag = rows.pl_masselim.eq(0)
    conflicted = rows.source_class.eq("point_despite_upper_flag")
    summary = {
        "source": "Frozen Planetary Systems TAP snapshot",
        "all_ps": {"upper_flags": int(upper.sum()), "lower_flags": int(lower.sum()),
                   "source_reviewed_point_flags": int(point_flag.sum())},
        "published_confirmed_default": {
            "upper_flags": int((upper & rows.confirmed_default).sum()),
            "lower_flags": int((lower & rows.confirmed_default).sum()),
        },
        "by_reported_radius_cut": {},
    }
    for cap in RADIUS_CAPS:
        nominal = rows.confirmed_default & rows.pl_rade.gt(0) & rows.pl_rade.le(cap)
        eligible = rows.loc[nominal & upper & rows.pass_radius_and_mass_metadata]
        bounds = rows.loc[nominal & upper & rows.pass_radius_and_mass_metadata & ~conflicted]
        conflicts = rows.loc[nominal & upper & rows.pass_radius_and_mass_metadata & conflicted]
        summary["by_reported_radius_cut"][str(cap)] = {
            "upper_flags": int((nominal & upper).sum()),
            "lower_flags": int((nominal & lower).sum()),
            "source_reviewed_point_flags": rows.loc[nominal & point_flag, "pl_name"].tolist(),
            "metadata_eligible_upper_flags": len(eligible),
            "metadata_eligible_hosts": int(eligible.hostname.nunique()),
            "metadata_eligible_references": int(eligible.pl_refname.nunique()),
            "metadata_eligible_with_both_mass_errors": int(eligible.mass_errors_present.sum()),
            "point_detection_disagreements": conflicts.pl_name.tolist(),
            "remaining_bound_like_rows": len(bounds),
            "remaining_bound_like_median_earth_masses": float(bounds.pl_masse.median()) if len(bounds) else None,
            "eligible_upper_flags_by_source_class": eligible.source_class.value_counts().to_dict(),
            "valid_events_from_archive_fields_alone": 0,
            "published_recovery_curve_candidates": eligible.loc[
                eligible.source_class.eq("injection_recovery_curve"), "pl_name"
            ].tolist(),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=DATA / "raw")
    parser.add_argument("--review", type=Path, default=DESTINATION / "limit-source-review.csv")
    parser.add_argument("--out", type=Path, default=DESTINATION)
    args = parser.parse_args()
    ps = load_snapshot(args.snapshot)["ps"]
    reviews = pd.read_csv(args.review)
    exclusions = pd.read_csv(DATA / "exclusions.csv")
    rows = audit_limits(ps, reviews, exclusions)
    summary = summarize(rows)
    manifest = json.loads((args.snapshot / "manifest.json").read_text(encoding="utf-8"))["ps"]
    summary["snapshot_sha256"] = manifest["uncompressed_sha256"]
    review_text = args.review.read_text(encoding="utf-8")
    summary["source_review_utf8_lf_sha256"] = hashlib.sha256(review_text.encode("utf-8")).hexdigest()
    args.out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.out / "ps-limit-audit.csv", index=False, lineterminator="\n")
    (args.out / "ps-limit-audit.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n",
    )
    print(json.dumps(summary["by_reported_radius_cut"], indent=2))


if __name__ == "__main__":
    main()
