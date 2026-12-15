"""Survey estimators used for the two pairs of curve-distance scores."""
import numpy as np

# Two-sided 95% intervals, t with 94 - 45 = 49 design degrees of freedom.
T_CRIT = 2.009575
STRATEGIES = ("A", "B", "C", "D")
MAIN_FIELDS = ("rho", "concordance", "mean_abs", "retention_relative")


def quantile(values, probability, weights):
    """Left-continuous inverse of the weighted empirical distribution."""
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    cut = np.searchsorted(cumulative, cumulative[-1] * np.asarray(probability))
    return values[order[cut]]


def spearman(pair, weights):
    """Product-moment correlation of weighted midranks, with ties."""
    w = weights / weights.sum()

    def standardise(x):
        _, idx = np.unique(x, return_inverse=True)
        mass = np.bincount(idx, weights=w)
        centered = (mass.cumsum() - mass/2)[idx] - .5
        return centered / np.sqrt(w @ centered**2)

    return w @ (standardise(pair[:, 0]) * standardise(pair[:, 1]))


def rank_contrast(scores, weights):
    a, b = [spearman(scores[:, j], weights) for j in range(2)]
    return np.array([a, b, b - a])


def summarise(pair, weights):
    x, y = pair.T
    w = weights / weights.sum()
    mx, my = w @ x, w @ y
    dx, dy = x - mx, y - my
    ccc = 2 * (w @ (dx * dy)) / (w @ (dx**2 + dy**2) + (mx - my)**2)
    initial = x >= quantile(x, .75, w)
    retained = y >= quantile(y, .75, w)
    return np.array([spearman(pair, w), ccc, w @ abs(y - x),
                     (w @ (initial & retained)) / (w @ initial)])


def pooled(scores, w):
    a, b, c, d = [summarise(scores[:, j], w) for j in range(4)]
    return np.stack([a, b, c, d, b-a, c-a, d-c, (d-c)-(b-a)])


def fixed_retention(scores, weights):
    ret = []
    for j in (0, 1):
        x, y = scores[:, j].T
        cut = quantile(x, .75, weights)
        initial = x >= cut
        ret.append(weights[initial & (y >= cut)].sum() / weights[initial].sum())
    return np.array([*ret, ret[1] - ret[0]])


def by_rating(scores, group, w):
    a = rank_contrast(scores[group], w[group])
    b = rank_contrast(scores[~group], w[~group])
    return np.r_[a, b, b[2] - a[2]]


def transition(pair, weights):
    x, y = pair.T
    def category(z):
        cuts = quantile(z, [.25, .50, .75], weights)
        return np.searchsorted(cuts, z, side="right")
    counts = np.bincount(4*category(x)+category(y), weights=weights, minlength=16)
    matrix = counts.reshape(4, 4)
    return matrix / matrix.sum(axis=1, keepdims=True)


def signed_summary(pair, weights):
    x, y = pair.T
    d = y - x
    return dict(mean_signed=np.average(d, weights=weights),
                central_95=quantile(d, [.025, .975], weights),
                quartile_1=quantile(x, .75, weights),
                quartile_2=quantile(y, .75, weights))


def upper_tail(pair, weights, high_discrepancy):
    d = abs(pair[:, 1]-pair[:, 0])
    tail = d >= quantile(d, .95, weights)
    return np.average(high_discrepancy[tail], weights=weights[tail])


class Design:
    """Use the full analytic design for subgroup contrasts in each replicate."""
    def __init__(self, sample):
        people = sample.people
        self.weights = sample.weights
        if people[["SDMVSTRA", "SDMVPSU"]].isna().any().any():
            raise ValueError("Missing survey design values")
        if people.groupby("SDMVSTRA").cycle.nunique().max() > 1:
            raise ValueError("Stratum codes overlap across cycles")
        self.strata = []
        psu = people.SDMVPSU.to_numpy()
        for idx in people.groupby("SDMVSTRA", sort=True).indices.values():
            codes, local = np.unique(psu[idx], return_inverse=True)
            if len(codes) < 2:
                raise ValueError("Stratum with fewer than two observed PSUs")
            self.strata.append((idx, local, len(codes)))
        self.n_psu = sum(h for _, _, h in self.strata)
        self.df = self.n_psu - len(self.strata)
        if (len(self.strata), self.n_psu, self.df) != (45, 94, 49):
            raise ValueError("Design differs from the recorded analysis")

    def jackknife(self, estimator):
        point = estimator(self.weights)
        variance = np.zeros_like(point)
        for idx, local, h in self.strata:
            estimates = []
            for omitted in range(h):
                w = self.weights.copy()
                w[idx] *= (local != omitted) * (h/(h-1))
                estimates.append(estimator(w))
            centred = np.asarray(estimates) - np.mean(estimates, axis=0)
            variance += ((h-1)/h) * (centred**2).sum(axis=0)
        margin = T_CRIT * np.sqrt(variance)
        return np.stack([point, point-margin, point+margin], axis=-1)

    def bootstrap_weights(self, rng, size):
        weights = np.empty((size, len(self.weights)))
        for idx, local, h in self.strata:
            counts = rng.multinomial(h-1, np.full(h, 1/h), size=size)
            weights[:, idx] = counts[:, local] * (h/(h-1)) * self.weights[idx]
        return weights


def bootstrap_tails(scores, design, discrepancy):
    """P95 in three nested samples and composition of each full-sample upper tail."""
    rng = np.random.default_rng(20261215)
    differences = [abs(scores[:, j, 1]-scores[:, j, 0]) for j in (0, 1)]
    orders = [np.argsort(d) for d in differences]
    masks = [np.ones(len(discrepancy), bool), discrepancy <= .20, discrepancy <= .10]

    def estimate(weights):
        result = []
        for d, order in zip(differences, orders):
            cuts = []
            for mask in masks:
                cum = np.cumsum((weights*mask)[:, order], axis=1)
                pos = (cum >= cum[:, [-1]]*.95).argmax(axis=1)
                cuts.append(d[order[pos]])
            tail_w = weights * (d >= cuts[0][:, None])
            proportion = tail_w[:, ~masks[1]].sum(axis=1) / tail_w.sum(axis=1)
            result.append(np.column_stack([*cuts, proportion]))
        return np.stack([*result, result[1]-result[0]], axis=1)

    full = estimate(design.weights[None, :])[0]
    replicates = np.concatenate([estimate(design.bootstrap_weights(rng, 50))
                                 for _ in range(100)])
    lower, upper = np.quantile(replicates, [.025, .975], axis=0, method="linear")
    return np.stack([full, lower, upper], axis=-1)
