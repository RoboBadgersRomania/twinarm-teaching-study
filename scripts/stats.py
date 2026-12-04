"""S6: the study's tests, as fixed before the data (notes: intrebare-ipoteze, "Planul de analiza").

Input: conditions.csv and participants.csv from parse_study.py. Differences are always J - M (jog minus master), so
a positive difference means the master did better on time, corrections and workload, and worse on SUS and placement.

    H1     T_teach (geometric mean over the trials): Wilcoxon signed-rank, two-sided; matched-pairs rank-biserial r;
           Hodges-Lehmann median difference with a 95 % bootstrap CI (percentile, 10 000 resamples, fixed seed)
    H2-H4  N_corr, RTLX, SUS, e_place: the same, Holm over the four; H4 also gives the CI of (M - J) for e_place
           against the margin delta (--delta, fixed after the pilot): non-inferior if the CI's upper end is < delta
    success  McNemar exact on trial 1 (binomial on the discordant pairs); success rates per condition
    H5     Friedman over the trials within each condition; Wilcoxon on (T1 - T3) between the conditions
    order  Mann-Whitney on log(T_J) - log(T_M) between the orders JM and MJ; if p < .05, the first period alone,
           between subjects (Mann-Whitney on T_teach of period 1, J against M), as the sensitivity analysis
    descriptives  median and IQR of every measure per condition
Who is in: no pilot (X..), novices only, both conditions present and not excluded (the excluded are counted).
"""
import argparse
import os

import numpy as np
from scipy import stats

import common
from energy import holm, iqr

B, SEED = 10000, 20261204


def hodges_lehmann(d):
    d = np.asarray(d, float)
    i, j = np.triu_indices(len(d))
    return float(np.median((d[i] + d[j]) / 2))


def rank_biserial(d):
    d = np.asarray([v for v in d if v != 0], float)
    if not len(d):
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def boot_ci(d, fn, rng):
    d = np.asarray(d, float)
    idx = rng.integers(0, len(d), (B, len(d)))
    vals = np.array([fn(d[k]) for k in idx])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def paired(j, m, rng):
    d = np.asarray(j, float) - np.asarray(m, float)
    out = {"n": int(len(d)), "median_J": float(np.median(j)), "median_M": float(np.median(m)),
           "hl_diff_J_minus_M": hodges_lehmann(d), "rank_biserial_r": rank_biserial(d)}
    if np.count_nonzero(d) >= 1:
        w = stats.wilcoxon(j, m, alternative="two-sided")
        out.update({"W": float(w.statistic), "p": float(w.pvalue)})
    else:
        out.update({"W": float("nan"), "p": 1.0})
    out["hl_ci95"] = boot_ci(d, hodges_lehmann, rng)
    return out


def load_pairs(folder):
    """The participants the analysis keeps, each as {"J": conditions row, "M": conditions row}; the exclusions; and
    whether the inputs are synthetic. Used by the tests here and by the figures, so both see the same people."""
    cp = common.find(folder, "conditions.csv")
    pp = common.find(folder, "participants.csv")
    if not cp:
        raise SystemExit("no conditions.csv in " + folder)
    syn = common.synthetic_of(cp + pp)
    conds = common.read_csv(cp[0])
    parts = {r["code"]: r for r in common.read_csv(pp[0])} if pp else {}

    def keep(code):
        p = parts.get(code, {})
        return not code.startswith("X") and p.get("novice", "1") in ("1", "")

    by = {}
    for r in conds:
        by.setdefault(r["code"], {})[r["cond"]] = r
    out = {"excluded": {"pilot": sorted(c for c in by if c.startswith("X")),
                        "not_novice": sorted(c for c in by if not c.startswith("X") and not keep(c)),
                        "condition_excluded_or_missing": []}}
    pairs = []
    for code, cs in sorted(by.items()):
        if not keep(code):
            continue
        if set(cs) != {"J", "M"} or any(cs[c]["excluded"] == "1" for c in cs):
            out["excluded"]["condition_excluded_or_missing"].append(code)
            continue
        pairs.append(cs)
    return pairs, out["excluded"], syn


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", default=os.path.join(common.ROOT, "data", "study"))
    ap.add_argument("--delta", type=float, help="non-inferiority margin for e_place, mm (fixed after the pilot)")
    ap.add_argument("--results")
    a = ap.parse_args()
    pairs, excluded, syn = load_pairs(a.study)
    res = a.results or common.default_dirs(syn)["results"]
    rng = np.random.default_rng(SEED)
    out = {"excluded": excluded, "n_pairs": len(pairs)}
    col = lambda c, k: np.array([common.num(p[c][k]) for p in pairs])

    def complete(k):
        j, m = col("J", k), col("M", k)
        ok = ~np.isnan(j) & ~np.isnan(m)
        return j[ok], m[ok]

    # descriptives
    measures = ["t_teach_geo_s", "t1_s", "t2_s", "t3_s", "learn_ratio", "learn_slope", "success_rate", "n_corr_mean",
                "n_wp_mean", "e_place_mm", "t_cycle_s", "rtlx", "tlx_mental", "tlx_physical", "tlx_temporal",
                "tlx_performance", "tlx_effort", "tlx_frustration", "sus"]
    desc = []
    for k in measures:
        for c in ("J", "M"):
            med, q1, q3, n = iqr(col(c, k))
            desc.append({"measure": k, "cond": c, "n": n, "median": med, "q1": q1, "q3": q3})
    out["descriptives"] = desc
    # H1
    j, m = complete("t_teach_geo_s")
    out["H1_t_teach"] = paired(j, m, rng)
    # H2-H4 with Holm
    sec = {}
    for name_, k in (("H2_n_corr", "n_corr_mean"), ("H3_rtlx", "rtlx"), ("H3_sus", "sus"), ("H4_e_place", "e_place_mm")):
        j, m = complete(k)
        sec[name_] = paired(j, m, rng) if len(j) >= 2 else {"n": int(len(j)), "p": float("nan")}
    names = [n_ for n_ in sec if sec[n_]["p"] == sec[n_]["p"]]
    for n_, p in zip(names, holm([sec[n_]["p"] for n_ in names])):
        sec[n_]["p_holm"] = p
    j, m = complete("e_place_mm")
    if len(j) >= 2:
        ci = boot_ci(m - j, hodges_lehmann, rng)
        sec["H4_e_place"]["hl_M_minus_J"] = hodges_lehmann(m - j)
        sec["H4_e_place"]["ci95_M_minus_J"] = ci
        sec["H4_e_place"]["delta_mm"] = a.delta
        sec["H4_e_place"]["non_inferior"] = (ci[1] < a.delta) if a.delta is not None else "delta not fixed"
    out.update(sec)
    # success: McNemar exact on trial 1
    s = [(p["J"]["success_t1"], p["M"]["success_t1"]) for p in pairs if p["J"]["success_t1"] and p["M"]["success_t1"]]
    b = sum(1 for x, y in s if x == "1" and y == "0")
    c = sum(1 for x, y in s if x == "0" and y == "1")
    out["success_trial1_mcnemar"] = {"n": len(s), "J_only": b, "M_only": c,
                                     "p": float(stats.binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0}
    out["success_rate"] = {cnd: float(np.nanmean(col(cnd, "success_rate"))) for cnd in ("J", "M")}
    # H5
    h5 = {}
    for cnd in ("J", "M"):
        T = np.column_stack([col(cnd, "t1_s"), col(cnd, "t2_s"), col(cnd, "t3_s")])
        T = T[~np.isnan(T).any(axis=1)]
        if len(T) >= 3:
            f = stats.friedmanchisquare(*T.T)
            h5["friedman_" + cnd] = {"n": int(len(T)), "chi2": float(f.statistic), "p": float(f.pvalue),
                                     "median_by_trial": [float(np.median(T[:, k])) for k in range(3)]}
    dj = col("J", "t1_s") - col("J", "t3_s")
    dm = col("M", "t1_s") - col("M", "t3_s")
    ok = ~np.isnan(dj) & ~np.isnan(dm)
    if ok.sum() >= 2:
        h5["t1_minus_t3_J_vs_M"] = paired(dj[ok], dm[ok], rng)
    out["H5_learning"] = h5
    # order and carry-over
    lj, lm = np.log(col("J", "t_teach_geo_s")), np.log(col("M", "t_teach_geo_s"))
    order = np.array([p["J"]["order"] for p in pairs])
    diff = lj - lm
    g1, g2 = diff[order == "JM"], diff[order == "MJ"]
    if len(g1) >= 2 and len(g2) >= 2:
        u = stats.mannwhitneyu(g1, g2, alternative="two-sided")
        out["order_effect"] = {"n_JM": len(g1), "n_MJ": len(g2), "median_logdiff_JM": float(np.median(g1)),
                               "median_logdiff_MJ": float(np.median(g2)), "U": float(u.statistic),
                               "p": float(u.pvalue)}
        if u.pvalue < 0.05:
            first_j = [common.num(p["J"]["t_teach_geo_s"]) for p in pairs if p["J"]["period"] == "1"]
            first_m = [common.num(p["M"]["t_teach_geo_s"]) for p in pairs if p["M"]["period"] == "1"]
            u1 = stats.mannwhitneyu(first_j, first_m, alternative="two-sided")
            out["first_period_only"] = {"n_J": len(first_j), "n_M": len(first_m),
                                        "median_J": float(np.median(first_j)), "median_M": float(np.median(first_m)),
                                        "U": float(u1.statistic), "p": float(u1.pvalue)}
    out["robustness_mixed_model"] = "optional, not run here (needs statsmodels)"
    path = common.write_json(common.out_path(res, "study_stats.json", syn), out, syn)
    rows = [{"test": k, **{x: v for x, v in out[k].items() if not isinstance(v, (list, dict))}}
            for k in ("H1_t_teach", "H2_n_corr", "H3_rtlx", "H3_sus", "H4_e_place") if k in out]
    common.write_csv(common.out_path(res, "study_tests.csv", syn), rows,
                     ["test", "n", "median_J", "median_M", "hl_diff_J_minus_M", "rank_biserial_r", "W", "p", "p_holm"],
                     syn)
    common.write_csv(common.out_path(res, "study_descriptives.csv", syn), desc,
                     ["measure", "cond", "n", "median", "q1", "q3"], syn)
    print("%d pairs; H1 p = %.3g -> %s" % (len(pairs), out["H1_t_teach"]["p"], path))


if __name__ == "__main__":
    main()
