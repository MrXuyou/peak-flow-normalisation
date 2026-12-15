"""Reproduce the reported summaries. No row-level data are written."""
import numpy as np

import curves
from estimation import (Design, STRATEGIES, MAIN_FIELDS, rank_contrast,
                        fixed_retention, pooled, by_rating, transition,
                        signed_summary, upper_tail, bootstrap_tails)


def simulation():
    rng = np.random.default_rng(20261214)
    n = 100_000
    exponent = rng.uniform(.8, 1.6, (n, 1)) + rng.uniform(-.1, .1, (n, 2))
    shape = ((1-curves.GRID)/.9)**exponent[:, :, None]
    g = rng.normal(size=(n, 2))
    e = rng.normal(size=(n, 2))

    def rms(z):
        return np.sqrt((z*z).mean(axis=1))

    reference = rms(shape[:, 0]-shape[:, 1])
    out = []
    for sg, se in ((0, 0), (0, .05), (.05, 0), (.05, .05),
                   (0, .10), (.10, 0), (.10, .10)):
        flow = shape * np.exp(sg * g[:, :, None])
        peak = np.exp(sg*g + se*e)
        a = rms(flow[:, 0]/peak[:, 0, None] - flow[:, 1]/peak[:, 1, None])
        b = rms((flow[:, 0]-flow[:, 1])/peak.mean(1)[:, None])
        out.append(dict(sigma_g=sg, sigma_e=se, individual=np.mean(abs(a-reference)),
                        shared=np.mean(abs(b-reference))))
    return out


def characteristics(main):
    out = {}
    for key in ("overall", *curves.CYCLES):
        mask = (main.people.cycle.eq(key).to_numpy() if key != "overall"
                else np.ones(len(main.people), bool))
        p = main.people.loc[mask]
        def mean(x):
            return np.average(x, weights=main.weights[mask])
        out[key] = dict(n=len(p), curves=4*len(p), age=mean(p.RIDAGEYR),
                        female=mean(p.RIAGENDR.eq(2)), fev1_l=mean(p.SPXNFEV1)/1000,
                        fvc_l=mean(p.SPXNFVC)/1000, ratio=mean(p.ratio),
                        all_a=mean(main.group[mask]))
    return out


def sensitivity(main, a):
    w = main.weights
    high = main.max_discrepancy > .20
    rows = {"primary": rank_contrast(a, w)}
    composition = {}
    for key in curves.CYCLES:
        mask = main.people.cycle.eq(key).to_numpy()
        rows[key] = rank_contrast(a[mask], w[mask])
    for label, kwargs in (
        ("13_24", dict(order=(0, 2, 1, 3))),
        ("14_23", dict(order=(0, 3, 1, 2))),
        ("25_75", dict(grid=np.linspace(.25, .75, 21))),
        ("40_60", dict(grid=np.linspace(.4, .6, 9))),
        ("30ms", dict(width=3)),
        ("90ms", dict(width=9)),
    ):
        v = curves.scores(main, **kwargs)
        rows[label] = rank_contrast(v, w)
        if "order" in kwargs:
            composition[label] = [upper_tail(v[:, j], w, high) for j in (0, 1)]
    for key, limit in (("within_20", .20), ("within_10", .10)):
        mask = main.max_discrepancy <= limit
        rows[key] = rank_contrast(a[mask], w[mask])
    return rows, composition


def quality(sample, a, design):
    group = sample.group
    ci = design.jackknife(lambda w: by_rating(a, group, w))
    return dict(n=len(group), n_all_a=group.sum(), n_other=(~group).sum(),
                rho_a_all_a=ci[0, 0], rho_b_all_a=ci[1, 0], delta_all_a=ci[2],
                rho_a_other=ci[3, 0], rho_b_other=ci[4, 0], delta_other=ci[5],
                other_minus_all_a=ci[6])


def run(inputs):
    main, six, flow = curves.load(inputs)
    design = Design(main)
    a = curves.scores(main)
    w = main.weights
    p = design.jackknife(lambda v: pooled(a, v))
    labels = (*STRATEGIES, "B-A", "C-A", "D-C", "D-C-B+A")
    primary = {key: dict(zip(MAIN_FIELDS, row)) for key, row in zip(labels, p)}
    fixed = design.jackknife(lambda v: fixed_retention(a, v))
    signed = {key: signed_summary(a[:, j], w) for j, key in enumerate("AB")}
    matrices = {key: transition(a[:, j], w) for j, key in enumerate("AB")}
    for key in "AB":
        np.testing.assert_allclose(matrices[key].sum(axis=1), 1, atol=1e-12)
        np.testing.assert_allclose(matrices[key][3, 3],
                                   primary[key]["retention_relative"][0], atol=1e-12)

    discrepancy = main.max_discrepancy
    tail = bootstrap_tails(a, design, discrepancy)
    volume = {}
    for k, (name, mask) in enumerate((
        ("full", np.ones(len(w), bool)), ("within_20", discrepancy <= .20),
        ("within_10", discrepancy <= .10),
    )):
        mean_abs = [np.average(abs(a[mask, j, 1]-a[mask, j, 0]), weights=w[mask])
                    for j in (0, 1)]
        volume[name] = dict(n=mask.sum(), mean_abs=mean_abs,
                            p95=tail[:2, k, 0], delta_p95=tail[2, k])
    v10 = discrepancy <= .10
    delta10 = design.jackknife(lambda v: rank_contrast(a[v10], v[v10]))[2]
    variants, alternative = sensitivity(main, a)
    summary = dict(
        flow=flow, design=dict(strata=len(design.strata), psu=design.n_psu, df=design.df),
        characteristics=characteristics(main), primary=primary,
        fixed=dict(zip(("A", "B", "B-A"), fixed)), agreement=signed, transitions=matrices,
        volume=volume, upper_tail=dict(n_over_20=(discrepancy > .20).sum(),
            proportion_over_20=np.average(discrepancy > .20, weights=w),
            A=tail[0, 3], B=tail[1, 3], difference=tail[2, 3], alternative=alternative),
        simulation=simulation(), sensitivity=variants, delta_rho_within_10=delta10,
        four=quality(main, a, design), six=quality(six, curves.scores(six), Design(six)))
    return summary, a
