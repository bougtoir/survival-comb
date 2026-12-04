"""Real-data application (Section 5): NCCTG lung cancer data by sex.

Renders the two-group Survival Comb (L2) of overall survival by sex from
data/derived/ncctg_lung.csv, decodes it through the vector (SVG) path and
the raster (PNG, 300 dpi) path, and repeats the prespecified survival
analyses on the source data and on the decoded pseudo-IPD.

Prespecified estimands (fixed before decoding; protocol constants):
  KM median with 95% CI, landmark survival at LANDMARK_DAYS,
  RMST at TAU_DAYS, log-rank test, Cox PH hazard ratio (female vs male).

Outputs (FINAL_RESULTS/):
  application_lung_recovery.csv  event-process recovery per decode path
  application_lung_analysis.csv  source vs decoded analyses (Table 11)
Figure 11 (figures/FIGURE_11_application.svg/.png) is the rendered comb.
"""
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

# byte-reproducible SVG output: fixed element ids and no timestamp
matplotlib.rcParams["svg.hashsalt"] = "survival-comb"
os.environ.setdefault("SOURCE_DATE_EPOCH", "0")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comb import (decode_survival_comb, decode_survival_comb_svg,  # noqa: E402
                  km_event_process, render_survival_comb, to_pseudo_ipd)
from metrics import recovery_report                                # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA = os.path.join(ROOT, "data", "derived", "ncctg_lung.csv")
FR = os.path.join(ROOT, "FINAL_RESULTS")
FIG = os.path.join(ROOT, "figures")

LANDMARK_DAYS = 365.0
TAU_DAYS = 730.0
RASTER_DPI = 300
GROUPS = ((1, "Male"), (2, "Female"))      # survival::lung coding of sex


def source_groups(lung):
    """Event processes by sex; status 2 = death (event), 1 = censored."""
    return [km_event_process(lung.loc[lung.sex == code, "time"].values,
                             (lung.loc[lung.sex == code, "status"] == 2)
                             .astype(int).values, label)
            for code, label in GROUPS]


def ipd_frame(groups):
    """Expand event processes to (time, status, arm) rows; arm 1 = Female."""
    frames = []
    for arm, g in enumerate(groups):     # decoded groups keep render order
        df = pd.DataFrame(to_pseudo_ipd([g]))
        df["arm"] = arm
        frames.append(df[["time", "status", "arm"]])
    return pd.concat(frames, ignore_index=True)


def analyses(df):
    """Prespecified estimands on a (time, status, arm) frame -> dict."""
    from lifelines import CoxPHFitter, KaplanMeierFitter
    from lifelines.statistics import logrank_test
    from lifelines.utils import (median_survival_times,
                                 restricted_mean_survival_time)
    out = {}
    for arm, (_, label) in enumerate(GROUPS):
        sub = df[df.arm == arm]
        km = KaplanMeierFitter().fit(sub.time, sub.status)
        ci = median_survival_times(km.confidence_interval_)
        out[f"median_{label}"] = float(km.median_survival_time_)
        out[f"median_{label}_lo"] = float(ci.iloc[0, 0])
        out[f"median_{label}_hi"] = float(ci.iloc[0, 1])
        out[f"S{int(LANDMARK_DAYS)}_{label}"] = float(
            km.survival_function_at_times(LANDMARK_DAYS).iloc[0])
        out[f"RMST{int(TAU_DAYS)}_{label}"] = float(
            restricted_mean_survival_time(km, t=TAU_DAYS))
    out[f"RMST{int(TAU_DAYS)}_diff"] = (out[f"RMST{int(TAU_DAYS)}_Female"]
                                        - out[f"RMST{int(TAU_DAYS)}_Male"])
    m, f = df[df.arm == 0], df[df.arm == 1]
    lr = logrank_test(m.time, f.time, m.status, f.status)
    out["logrank_chi2"] = float(lr.test_statistic)
    out["logrank_p"] = float(lr.p_value)
    cox = CoxPHFitter().fit(df, "time", "status").summary.loc["arm"]
    out["cox_HR"] = float(cox["exp(coef)"])
    out["cox_HR_lo"] = float(cox["exp(coef) lower 95%"])
    out["cox_HR_hi"] = float(cox["exp(coef) upper 95%"])
    out["cox_p"] = float(cox["p"])
    return out


def recovery_rows(path, status, truth, decoded, tol):
    """One row per group comparing decoded and true event processes."""
    rows = []
    for gi, tg in enumerate(truth):
        dg = decoded[gi] if gi < len(decoded) else None
        rr = (recovery_report(tg, dg, tol) if dg is not None
              else {"exact": False, "d_err": int(tg.d.sum()),
                    "c_err": int(tg.c.sum()), "time_recall": 0.0})
        same = dg is not None and len(dg.times) == len(tg.times)
        rows.append(dict(
            path=path, status=status, group=tg.label, n0=int(tg.n0),
            slots_true=len(tg.times),
            slots_decoded=len(dg.times) if dg is not None else 0,
            events_true=int(tg.d.sum()),
            events_decoded=int(dg.d.sum()) if dg is not None else 0,
            censored_true=int(tg.c.sum()),
            censored_decoded=int(dg.c.sum()) if dg is not None else 0,
            d_err=rr["d_err"], c_err=rr["c_err"],
            max_abs_time_err_days=(float(np.max(np.abs(dg.times - tg.times)))
                                   if same else np.nan),
            time_tolerance_days=tol, exact=bool(rr["exact"])))
    return rows


def main():
    os.makedirs(FR, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    lung = pd.read_csv(DATA)
    truth = source_groups(lung)
    t_max = max(float(g.times[-1]) for g in truth)
    tol = max(0.007 * t_max, 0.5)          # same rule as the benchmark

    svg = os.path.join(FIG, "FIGURE_11_application.svg")
    png = os.path.join(FIG, "FIGURE_11_application.png")
    render_survival_comb(truth, svg)
    render_survival_comb(truth, png, dpi=RASTER_DPI)

    vec = decode_survival_comb_svg(svg)
    ras = decode_survival_comb(png, n_groups=len(truth))
    rec = (recovery_rows("vector (SVG)", vec.status, truth, vec.groups, tol)
           + recovery_rows(f"raster (PNG {RASTER_DPI} dpi)", ras.status,
                           truth, ras.groups, tol))
    pd.DataFrame(rec).to_csv(
        os.path.join(FR, "application_lung_recovery.csv"), index=False)

    src = analyses(pd.DataFrame({
        "time": lung.time.values,
        "status": (lung.status == 2).astype(int).values,
        "arm": (lung.sex == GROUPS[1][0]).astype(int).values}))
    rows = []
    # the raster decode enters reanalysis only if its gate accepted it
    decodes = [("vector", vec)] + ([("raster", ras)]
                                   if ras.status == "OK" else [])
    dec = {name: analyses(ipd_frame(r.groups)) for name, r in decodes}
    for k, v in src.items():
        row = dict(quantity=k, source=v)
        for name, _ in decodes:
            dv = dec[name][k]
            row[f"decoded_{name}"] = dv
            row[f"abs_diff_{name}"] = abs(dv - v)
            row[f"rel_diff_{name}"] = (abs(dv - v) / abs(v)
                                       if v not in (0.0,) and not k.endswith("_p")
                                       else np.nan)
        rows.append(row)
    pd.DataFrame(rows).to_csv(
        os.path.join(FR, "application_lung_analysis.csv"), index=False)
    print(pd.DataFrame(rec)[["path", "status", "group", "exact",
                             "max_abs_time_err_days"]].to_string())
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()
