"""Download and audit NASA Exoplanet Archive mass–radius measurements."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
SOURCES = {
    "ps": "https://doi.org/10.26133/NEA12",
    "pscomppars": "https://doi.org/10.26133/NEA13",
}


def retrieve(table):
    query = (DATA / "queries" / f"{table}.adql").read_text(encoding="utf-8")
    url = f"{TAP}?{urlencode({'query': query, 'format': 'csv'})}"
    count_query = f"SELECT COUNT(*) AS n FROM {table}"
    count_url = f"{TAP}?{urlencode({'query': count_query, 'format': 'csv'})}"
    with urlopen(url, timeout=120) as response:
        raw = response.read()
    retrieved = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = csv.reader(io.StringIO(raw.decode("utf-8")))
    if next(rows)[0] != "pl_name":
        raise ValueError(f"Unexpected {table} CSV header")
    n_rows = sum(1 for row in rows if row)
    with urlopen(count_url, timeout=60) as response:
        expected_rows = int(next(csv.DictReader(io.StringIO(response.read().decode("utf-8"))))["n"])
    if n_rows != expected_rows:
        raise ValueError(f"{table}: received {n_rows} rows, COUNT(*) reported {expected_rows}")
    return raw, {
        "table": table,
        "source_doi": SOURCES[table],
        "retrieved_utc": retrieved,
        "query": query,
        "request_url": url,
        "count_query": count_query,
        "count_request_url": count_url,
        "rows": n_rows,
        "uncompressed_bytes": len(raw),
        "uncompressed_sha256": hashlib.sha256(raw).hexdigest(),
    }


def download(destination):
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Use a new snapshot directory: {destination}")
    with ThreadPoolExecutor(max_workers=2) as pool:
        snapshots = list(pool.map(retrieve, SOURCES))
    destination.mkdir(parents=True, exist_ok=True)
    metadata = {}
    for raw, record in snapshots:
        table = record["table"]
        (destination / f"{table}.csv.gz").write_bytes(gzip.compress(raw, mtime=0))
        metadata[table] = record
    (destination / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def load_snapshot(source):
    import pandas as pd

    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    frames = {}
    for table, metadata in manifest.items():
        raw = gzip.decompress((source / f"{table}.csv.gz").read_bytes())
        if hashlib.sha256(raw).hexdigest() != metadata["uncompressed_sha256"]:
            raise ValueError(f"Digest mismatch for {table}")
        frames[table] = pd.read_csv(io.BytesIO(raw))
        if len(frames[table]) != metadata["rows"]:
            raise ValueError(f"Row-count mismatch for {table}")
    return frames


def valid_errors(frame, base):
    import numpy as np

    plus = frame[f"{base}err1"]
    minus = frame[f"{base}err2"]
    return np.isfinite(plus) & np.isfinite(minus) & plus.gt(0) & minus.lt(0)


def vetted(frame, exclusions):
    reference = frame["pl_refname"] if "pl_refname" in frame else frame["pl_bmasse_reflink"]
    passes = ~frame.pl_name.isin(exclusions.loc[exclusions.reference_token.isna(), "pl_name"])
    for row in exclusions.loc[exclusions.reference_token.notna()].itertuples():
        passes &= ~(frame.pl_name.eq(row.pl_name) & reference.str.contains(row.reference_token, regex=False, na=False))
    return passes


def sample(frame, mass_column, provenance, exclusions, max_radius=5.0, report=None):
    import numpy as np

    checks = {
        "positive radius at or below cap": frame.pl_rade.gt(0) & frame.pl_rade.le(max_radius),
        "unflagged radius": frame.pl_radelim.eq(0),
        "both finite nonzero radius errors with expected signs": valid_errors(frame, "pl_rade"),
        f"best mass provenance {provenance}": frame.pl_bmassprov.eq(provenance),
        "positive finite mass": np.isfinite(frame[mass_column]) & frame[mass_column].gt(0),
        "unflagged mass": frame[f"{mass_column}lim"].eq(0),
        "both finite nonzero mass errors with expected signs": valid_errors(frame, mass_column),
        "passes literature vetting": vetted(frame, exclusions),
    }
    columns = {
        "pl_rade": "radius", "pl_radeerr1": "radius_err_plus",
        "pl_radeerr2": "radius_err_minus", mass_column: "mass",
        f"{mass_column}err1": "mass_err_plus", f"{mass_column}err2": "mass_err_minus",
    }
    for label, check in checks.items():
        frame = frame.loc[check.reindex(frame.index)]
        if report is not None:
            report[label] = len(frame)
    meta = [
        "pl_name", "hostname", "default_flag", "soltype", "pl_refname", "pl_pubdate",
        "releasedate", "rowupdate", "discoverymethod", "tran_flag", "rv_flag", "ttv_flag",
        "pl_bmassprov", "pl_orbincl", "pl_rade_reflink", "pl_bmasse_reflink",
    ]
    result = frame[[key for key in meta if key in frame] + list(columns)].rename(columns=columns).copy()
    result[["mass_err_minus", "radius_err_minus"]] *= -1
    result["mass_field"] = mass_column
    return result


def prepare(frames, exclusions):
    import pandas as pd

    ps = frames["ps"]
    defaults = ps.loc[ps.default_flag.eq(1)]
    if defaults.pl_name.duplicated().any() or set(defaults.pl_name) != set(ps.pl_name):
        raise ValueError("PS snapshot does not have one default row per planet")
    confirmed = ps.loc[ps.soltype.eq("Published Confirmed")]
    confirmed_defaults = defaults.loc[defaults.soltype.eq("Published Confirmed")]
    composite = frames["pscomppars"]
    if composite.pl_name.duplicated().any():
        raise ValueError("PSCompPars must have one row per planet")
    # Calculated composite values have no independent mass–radius information.
    calculated = "CALCULATED_VALUE"
    literature_composite = composite.loc[
        composite.pl_rade_reflink.notna() & composite.pl_bmasse_reflink.notna()
        & ~composite.pl_rade_reflink.str.contains(calculated, na=False)
        & ~composite.pl_bmasse_reflink.str.contains(calculated, na=False)
    ]
    funnel = {"confirmed defaults": len(confirmed_defaults)}
    primary = sample(confirmed_defaults, "pl_masse", "Mass", exclusions, report=funnel)
    radius_only = sample(confirmed_defaults, "pl_masse", "Mass", exclusions.loc[exclusions.pl_name.ne("KOI-2513.01")])
    all_ps = sample(confirmed, "pl_masse", "Mass", exclusions)
    expanded = all_ps.sort_values(
        ["pl_name", "default_flag", "pl_pubdate", "releasedate", "rowupdate", "pl_refname",
         "radius", "radius_err_minus", "radius_err_plus", "mass", "mass_err_minus", "mass_err_plus"],
        ascending=[True, False, False, False, False, True, True, True, True, True, True, True],
    ).drop_duplicates("pl_name")
    deprojected = sample(confirmed_defaults, "pl_cmasse", "Msin(i)/sin(i)", exclusions)
    return {
        "ps-default": primary,
        "ps-brown-dwarf-stress": radius_only,
        "ps-expanded": expanded,
        "ps-deprojected": pd.concat([primary, deprojected], ignore_index=True),
        "pscomppars": sample(literature_composite, "pl_bmasse", "Mass", exclusions),
    }, funnel


def flag_counts(series):
    return {str(int(flag)): int(series.eq(flag).sum()) for flag in (-1, 0, 1)} | {
        "missing": int(series.isna().sum()),
        "other": int((series.notna() & ~series.isin([-1, 0, 1])).sum()),
    }


def catalog_summary(frame):
    fields = [base + suffix for base in ("pl_rade", "pl_masse", "pl_bmasse", "pl_cmasse", "pl_msinie")
              for suffix in ("", "err1", "err2") if base + suffix in frame]
    limits = [name for name in frame if name.startswith("pl_") and name.endswith("lim")]
    names = frame.pl_name.value_counts()
    return {
        "rows": len(frame),
        "planets": len(names),
        "planets_with_multiple_rows": int(names.gt(1).sum()),
        "excess_rows_per_name": len(frame) - len(names),
        "excess_rows_per_name_and_reference": int(frame.duplicated(["pl_name", "pl_refname"]).sum())
        if "pl_refname" in frame else None,
        "exact_duplicate_projected_rows": int(frame.duplicated().sum()),
        "missing": {key: int(frame[key].isna().sum()) for key in fields},
        "nonpositive_unflagged_centers": {
            base: int((frame[base].le(0) & frame[f"{base}lim"].eq(0)).sum())
            for base in ("pl_rade", "pl_masse", "pl_bmasse", "pl_cmasse", "pl_msinie") if base in frame
        },
        "limit_flags": {name: flag_counts(frame[name]) for name in limits},
        "best_mass_provenance": frame.pl_bmassprov.fillna("missing").value_counts().to_dict(),
        "solution_types": frame.soltype.fillna("missing").value_counts().to_dict() if "soltype" in frame else {},
    }


def precision(frame, field):
    center = frame[field].to_numpy()
    minus = frame[f"{field}_err_minus"].to_numpy()
    plus = frame[f"{field}_err_plus"].to_numpy()
    return center / minus, center / plus


def sample_summary(frame):
    import numpy as np

    result = {
        "planets": len(frame),
        "hosts": int(frame.hostname.nunique()),
        "discovery_methods": frame.discoverymethod.value_counts().to_dict(),
        "detection_flags": {name: int(frame[name].eq(1).sum()) for name in ("tran_flag", "rv_flag", "ttv_flag")},
        "mass_provenance": frame.pl_bmassprov.value_counts().to_dict(),
    }
    for field in ("radius", "mass"):
        low, high = precision(frame, field)
        conservative = np.minimum(low, high)
        result[field] = {
            "range": [float(frame[field].min()), float(frame[field].max())],
            "median_signal_over_lower_error": float(np.median(low)),
            "median_signal_over_upper_error": float(np.median(high)),
            "conservative_precision_percentiles_10_25_50_75_90": np.percentile(conservative, [10, 25, 50, 75, 90]).tolist(),
            "fraction_precision_ge_10": float(np.mean(conservative >= 10)),
            "fraction_precision_le_2": float(np.mean(conservative <= 2)),
            "fraction_precision_1p5_to_2p5": float(np.mean((conservative >= 1.5) & (conservative <= 2.5))),
            "fraction_asymmetric": float(np.mean(low != high)),
            "max_fractional_lower_error": float(np.max(1 / low)),
            "max_fractional_upper_error": float(np.max(1 / high)),
            "nonpositive_lower_endpoints": frame.loc[low <= 1, "pl_name"].tolist(),
        }
    return result


def write_audit(frames, samples, funnel, exclusions, destination):
    ps = frames["ps"]
    defaults = ps.loc[ps.default_flag.eq(1)]
    confirmed = defaults.loc[defaults.soltype.eq("Published Confirmed")]
    small = confirmed.loc[confirmed.pl_rade.gt(0) & confirmed.pl_rade.le(4)]
    composite = frames["pscomppars"]
    catalogs = {"PS": ps, "PS-default": defaults, "PS-confirmed-default": confirmed,
                "PS-confirmed-default-R4": small, "PSCompPars": composite,
                "PSCompPars-R4": composite.loc[composite.pl_rade.gt(0) & composite.pl_rade.le(4)]}
    primary_funnel_r4 = {"confirmed defaults": len(confirmed)}
    primary = sample(confirmed, "pl_masse", "Mass", exclusions, max_radius=4, report=primary_funnel_r4)
    ps_best_mass = small.loc[small.pl_bmassprov.eq("Mass")]
    primary_names = set(primary.pl_name)
    common_composite = samples["pscomppars"].loc[samples["pscomppars"].pl_name.isin(primary_names) & samples["pscomppars"].radius.le(4)]
    paired = primary.merge(common_composite, on="pl_name", suffixes=("_ps", "_composite"))
    comparison = {
        "primary_names_in_composite_R4": len(paired),
        "different_radius_for_common_planet": int(paired.radius_ps.ne(paired.radius_composite).sum()),
        "different_mass_for_common_planet": int(paired.mass_ps.ne(paired.mass_composite).sum()),
        "PSCompPars_R4_with_distinct_mass_radius_references": int(
            (samples["pscomppars"].pl_bmasse_reflink.ne(samples["pscomppars"].pl_rade_reflink) &
             samples["pscomppars"].radius.le(4)).sum()),
    }
    audit = {
        "catalogs": {name: catalog_summary(frame) for name, frame in catalogs.items()},
        "primary_funnel_R4": primary_funnel_r4,
        "primary_funnel_R5": funnel,
        "PS_best_mass_disagreement_in_confirmed_default_R4_Mass": int((
            ps_best_mass.pl_masse.ne(ps_best_mass.pl_bmasse) | ps_best_mass.pl_masselim.ne(ps_best_mass.pl_bmasselim)
        ).sum()),
        "samples_by_radius_cap": {
            name: {str(cap): sample_summary(frame.loc[frame.radius.le(cap)]) for cap in (3, 4, 5)}
            for name, frame in samples.items()
        },
        "composite_comparison": comparison,
    }
    (destination / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


def plot_data(primary, destination):
    import matplotlib.pyplot as plt
    import numpy as np

    frame = primary.loc[primary.radius.le(4)]
    nr, nm = (np.minimum(*precision(frame, axis)) for axis in ("radius", "mass"))
    blue, rust = "#225987", "#b64726"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "axes.axisbelow": True})
    fig, (obs, cdf) = plt.subplots(1, 2, figsize=(9.2, 3.9), layout="constrained")
    for mask, color, label in [(nm >= 3, blue, "Mass precision ≥ 3"), (nm < 3, rust, "Mass precision < 3")]:
        subset = frame.loc[mask]
        obs.errorbar(subset.radius, subset.mass,
                     xerr=subset[["radius_err_minus", "radius_err_plus"]].to_numpy().T,
                     yerr=subset[["mass_err_minus", "mass_err_plus"]].to_numpy().T,
                     fmt="none", ecolor=color, alpha=0.20, elinewidth=0.7)
        obs.scatter(subset.radius, subset.mass, c=color, label=label, s=9, alpha=0.7, linewidths=0)
    obs.set(xlabel=r"Reported radius ($R_\oplus$)", ylabel=r"Reported mass ($M_\oplus$)",
            yscale="log", title=f"Planetary Systems sample ($N={len(frame)}$)")
    obs.axvline(4, color="0.6", linewidth=0.7, linestyle="--")
    obs.legend(frameon=False, loc="lower right", fontsize=9)
    for values, color, label in [(nr, blue, "Radius"), (nm, rust, "Mass")]:
        cdf.step(np.sort(values), np.arange(1, len(values) + 1) / len(values), where="post",
                 color=color, label=f"{label} (median {np.median(values):.1f})", linewidth=1.8)
    for threshold in (2, 10):
        cdf.axvline(threshold, color="0.65", linewidth=0.9, linestyle="--")
    cdf.set(xlabel=r"Precision proxy $\hat{x}/\max(\sigma_-,\,\sigma_+)$", ylabel="Fraction at or below",
            xscale="log", title="Reported measurement precision", ylim=(0, 1.02))
    cdf.legend(frameon=False, loc="lower right", fontsize=9)
    for ax in (obs, cdf):
        ax.grid(axis="y", color="0.9", linewidth=0.6)
    destination.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination / "data-audit.png", dpi=220)
    fig.savefig(destination / "data-audit.pdf")
    plt.close(fig)


def audit(source, destination, figures):
    import pandas as pd

    frames = load_snapshot(source)
    exclusions = pd.read_csv(DATA / "exclusions.csv")
    samples, funnel = prepare(frames, exclusions)
    destination.mkdir(parents=True, exist_ok=True)
    for name, frame in samples.items():
        frame.sort_values("pl_name").to_csv(destination / f"{name}.csv", index=False, lineterminator="\r\n")
    write_audit(frames, samples, funnel, exclusions, destination)
    if figures:
        plot_data(samples["ps-default"], figures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-to", type=Path)
    parser.add_argument("--snapshot", type=Path, default=DATA / "raw")
    parser.add_argument("--audit-to", type=Path, default=DATA / "clean")
    parser.add_argument("--figures", type=Path)
    args = parser.parse_args()
    if args.download_to:
        download(args.download_to)
    else:
        audit(args.snapshot, args.audit_to, args.figures)
