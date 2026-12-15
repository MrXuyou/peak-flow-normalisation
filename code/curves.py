"""Read public NHANES files and reconstruct the published pairs in memory."""
from dataclasses import dataclass
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

# Use the exact mid-section of the grid used in the original calculations.
GRID = np.linspace(.05, .95, 37)[12:25]
CYCLES = {"E": "2007–2008", "F": "2009–2010", "G": "2011–2012"}


def transport(root, stem, fields):
    d = pd.read_sas(root / f"{stem}.xpt", format="xport", encoding="latin-1")
    return d.set_index("SEQN", verify_integrity=True)[fields]


def select(root, cycle):
    demo = transport(root, f"DEMO_{cycle}",
                     ["RIDAGEYR", "RIAGENDR", "WTMEC2YR", "SDMVSTRA", "SDMVPSU"])
    spx = transport(root, f"SPX_{cycle}",
                    ["SPXNSTAT", "SPXNQFV1", "SPXNQFVC", "SPXNFEV1", "SPXNFVC", "SPDNACC"])
    mcq = transport(root, f"MCQ_{cycle}", ["MCQ160G", "MCQ160K", "MCQ035"])
    d = demo.loc[demo.RIDAGEYR.between(40, 79) & demo.WTMEC2YR.gt(0)].join(spx).join(mcq)
    d["cycle"] = cycle
    d["ratio"] = d.SPXNFEV1 / d.SPXNFVC
    flow = {"age_and_weight": len(d)}
    filters = [
        ("baseline_test", d.SPXNSTAT.eq(1)),
        ("clinical_and_session_criteria",
         d.SPXNQFV1.isin(["A", "B"]) & d.SPXNQFVC.isin(["A", "B"])
         & d.ratio.ge(.70) & np.isfinite(d.ratio)
         & ~d[["MCQ160G", "MCQ160K", "MCQ035"]].eq(1).any(axis=1)),
        ("four_acceptable", d.SPDNACC.ge(4)),
    ]
    for key, allowed in filters:
        d = d.loc[allowed.reindex(d.index)]
        flow[key] = len(d)
    return d.sort_index(), flow


def read_waveforms(root, cycle, participants):
    """Select the first six acceptable baseline manoeuvres, before waveform checks."""
    keep = []
    with zipfile.ZipFile(root / f"SPXRAW_{cycle}.zip") as archive:
        names = [f for f in archive.namelist()
                 if Path(f).name.lower() == f"spxraw_{cycle.lower()}.sas7bdat"]
        if len(names) != 1:
            raise ValueError(f"Expected one raw SAS file for cycle {cycle}")
        with archive.open(names[0]) as stream:
            reader = pd.read_sas(stream, format="sas7bdat", chunksize=2000, encoding="latin-1")
            for block in reader:
                mask = (block.SEQN.isin(participants.index) & block.SPATTYPE.eq("Pre")
                        & block.SPAACC.eq("Y"))
                keep.append(block.loc[mask, ["SEQN", "SPAMANU", "SPXRAW", "SPXPTS",
                                             "SPAFACT", "SPAQEFF"]].copy())
    df = pd.concat(keep, ignore_index=True).sort_values(["SEQN", "SPAMANU"])
    if df.duplicated(["SEQN", "SPAMANU"]).any():
        raise ValueError("Non-unique manoeuvre number")
    return df.groupby("SEQN", sort=False).head(6)


@dataclass
class Wave:
    increments: np.ndarray
    volume: np.ndarray
    maximum: float

    def smooth(self, width):
        # Values are mL per 10 ms. Multiplication by 100 would cancel in F/PEF.
        return np.convolve(self.increments, np.ones(width) / width, mode="same")


def reconstruct(row):
    readings = np.fromstring(row.SPXRAW, sep=",")
    if len(readings) != row.SPXPTS or not np.isfinite(readings).all():
        raise ValueError("Invalid waveform length or value")
    inc = readings * row.SPAFACT
    vol = np.maximum.accumulate(inc.cumsum())
    return Wave(inc, vol, vol[-1])


@dataclass
class Sample:
    people: pd.DataFrame
    curves: list
    group: np.ndarray
    max_discrepancy: np.ndarray

    @property
    def weights(self):
        return self.people.WTMEC2YR.to_numpy() / 3


def prepare(people, raw, n):
    """The quality checks apply to all n manoeuvres before selecting the scoring pairs."""
    selected = people.loc[people.SPDNACC.ge(n)]
    rows = raw.loc[raw.SEQN.isin(selected.index)].groupby("SEQN", sort=False).head(n)
    if not np.array_equal(rows.SEQN.to_numpy(), np.repeat(selected.index.to_numpy(), n)):
        raise ValueError(f"Participant order or counts inconsistent for n={n}")
    waves = [reconstruct(row) for row in rows.itertuples(index=False)]
    eligible = np.array([len(c.increments) >= 100 and c.maximum > 0
                         and c.smooth(5).max() > 0 for c in waves]).reshape(-1, n).all(1)
    unique = rows.groupby("SEQN").SPXRAW.nunique().reindex(selected.index).eq(n).to_numpy()
    ok = eligible & unique
    selected = selected.loc[ok].copy()
    ratings = rows.SPAQEFF.to_numpy().reshape(-1, n)[ok]
    group = (ratings[:, :4 if n == 4 else 2] == "A").all(1)
    # The six-manoeuvre analysis uses the last four of the first six for the distances.
    profiles = [waves[i*n+n-4:(i+1)*n] for i in np.flatnonzero(ok)]
    volumes = np.array([[c.maximum for c in person] for person in profiles])
    discrepancy = np.abs(volumes / selected.SPXNFVC.to_numpy()[:, None] - 1).max(1)
    return Sample(selected, profiles, group, discrepancy)


def load(root):
    participants, records, counts = [], [], []
    for cycle in ("G", "F", "E"):
        persons, flow = select(root, cycle)
        rows = read_waveforms(root, cycle, persons)
        participants.append(persons)
        records.append(rows)
        counts.append(flow)
    people = pd.concat(participants, verify_integrity=True)
    raw = pd.concat(records, ignore_index=True)
    four = prepare(people, raw, 4)
    six = prepare(people, raw, 6)
    flow = {key: sum(t[key] for t in counts) for key in counts[0]}
    flow.update(removed_waveform_checks=len(people)-len(four.people),
                included=len(four.people), curves=4*len(four.people))
    return four, six, flow


def scores(sample, order=(0, 1, 2, 3), grid=GRID, width=5):
    """Output axes are participant, strategy (A–D) and pair (first, second)."""
    result = np.empty((len(sample.people), 4, 2))
    for r, waves in enumerate(sample.curves):
        for pair, (i, j) in enumerate((order[:2], order[2:])):
            a, b = waves[i], waves[j]
            fa, fb = a.smooth(width), b.smooth(width)
            p, q = fa.max(), fb.max()
            shared = min(a.maximum, b.maximum)
            for k, (v, u) in enumerate(((a.maximum, b.maximum), (shared, shared))):
                x = fa[np.searchsorted(a.volume, grid*v)].clip(min=0)
                y = fb[np.searchsorted(b.volume, grid*u)].clip(min=0)
                for h, diff in enumerate((x/p-y/q, 2*(x-y)/(p+q))):
                    result[r, 2*k+h, pair] = np.sqrt(np.mean(diff**2))
    if not np.isfinite(result).all():
        raise ValueError("Non-finite normalised distance")
    return result
