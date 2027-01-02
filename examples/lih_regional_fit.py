"""LiH model selection on training lengths alone, with per-strategy pair counts."""

import runpy
from dataclasses import asdict
from pathlib import Path

import numpy as np

import generaldia as gd
from generaldia.electronic_structure.determinant_overlaps import DeterminantColumnReader

HERE = Path(__file__).resolve().parent
P = runpy.run_path(str(HERE / "29_lih_adaptive.py"))
D = P["D"]
R = runpy.run_path(str(HERE / "lih_regions.py"))
H, S = R["STEP"], R["SPACING"]
BLOCKS = P["BLOCKS"]
BUDGETS = P["BUDGETS"]
TRAIN_LIMIT, LIMIT = P["TRAIN_LIMIT"], P["LIMIT"]
POOLED = {"pooled": slice(0, 37)}
REGIONAL = {"left": slice(0, 5), "interior": slice(5, 40), "right": slice(40, 45)}
GLOBAL = tuple((d, 0) for d in P["DEGREES"])
LOCAL = tuple(
    sorted(((d, k) for k in (5, 9, 13) for d in range(3, 17 - k, 2)), key=lambda t: (sum(t), t[0]))
)
ARMS = {
    "pooled_global": GLOBAL,
    "pooled_spline": LOCAL,
    "regional_global": GLOBAL,
    "regional_spline": LOCAL,
}
PRIOR = {"sto-3g": (5, 7, 253), "6-31g": (10, 11, 398)}


def features(r, spec):
    degree, intervals = spec
    if intervals:
        return gd.spline_features(r, lower=1.35, upper=1.85, degree=degree, intervals=intervals)
    return P["chart"](r, degree)


def describe(spec):
    degree, intervals = spec
    return {"degree": degree, "intervals": intervals, "size": degree + (intervals or 1)}


def predict(model, spec, c, r):
    """Return (derivative/finite, ground/pair, source) symmetric predictions."""
    x, dx = features(r, spec)
    f = model.frames(x)
    both = r + np.array([[-H], [H]])
    g = model.frames(features(both.ravel(), spec)[0]).reshape(2, *f.shape)
    rows = []
    for block in BLOCKS:
        v = c[:, :, block]
        psi = f @ v
        residual = psi - g @ (g.swapaxes(-1, -2) @ psi)
        loss = np.mean(np.sum(residual**2, axis=-2), axis=(0, 2))
        rate = model.subspace_loss_rate(x, dx, v)
        rows.append(np.stack((H**2 * rate, loss)))
    return np.stack(rows, axis=1)


def relative_errors(p, truth, groups):
    """Retain each region, estimator and source block, in that order."""
    p, y = np.asarray(p), np.asarray(truth)
    if y.ndim != 2 or y.shape[0] != 2 or p.shape != (2, *y.shape) or np.min(p) < 0:
        raise ValueError("invalid regional predictions")
    return np.stack([P["errors"](p[..., sl], y[..., sl]) for sl in groups.values()])


def short_links(regional):
    if not regional:
        return P["stencil_pairs"](41)
    return {(i, i + d) for d in (1, 2) for i in range(41 - d)}


def ledger(ids, regional):
    columns = {(i, j) for i in range(41) for j in range(i + 1, 41) if i in ids or j in ids}
    links = short_links(regional)
    return {
        "columns": len(columns),
        "links": len(links),
        "extra": len(links - columns),
        "total": len(links | columns),
    }


def proxy(reader, centers=None):
    kw = {"blocks": BLOCKS, "step": H, "spacing": S}
    if centers is None:
        return gd.training_loss_stencil(reader.pair, 41, **kw)
    return gd.boundary_loss_stencil(reader.pair, 41, centers=centers, **kw)


def choose_arm(frames, train, energies, name):
    """Run one isolated reader so a comparison arm cannot subsidize this fit."""
    specs = ARMS[name]
    regional = name.startswith("regional")
    groups = REGIONAL if regional else POOLED
    reader = DeterminantColumnReader(frames, 4)
    centers = R["score_centers"]() if regional else None
    target = proxy(reader, centers)
    if reader.pairs != len(short_links(regional)):
        raise ValueError("incorrect loss stencil cost")
    ham = P["hamiltonian"](train, energies, reader(P["ANCHOR"]))
    r = 1.35 + S * centers if regional else train[2:-2]
    c = P["states"](ham, r)
    # The dev18 selector sorts integer keys. Use the ordinal in the frozen
    # complexity order since distinct spline spaces can have the same degree.
    designs = {i: features(train, spec)[0] for i, spec in enumerate(specs)}
    measured = []

    def score(i, model):
        p = predict(model, specs[i], c, r)
        errors = relative_errors(p, target.estimate, groups)
        measured.append((p.tolist(), errors.tolist()))
        return float(errors.max())

    chosen = gd.select_frame_complexity(
        designs,
        reader,
        score,
        anchor_index=P["ANCHOR"],
        cutoffs=(2, 4),
        min_landmarks=BUDGETS[0],
        max_landmarks=BUDGETS[-1],
        target=TRAIN_LIMIT,
    )
    cost = ledger(chosen.acquired, regional)
    if reader.indices != chosen.acquired or reader.pairs != cost["total"]:
        raise ValueError("selection disagrees with the pair ledger")
    spec = specs[chosen.degree]
    trials = []
    for t, (p, e) in zip(chosen.trials, measured, strict=True):
        trials.append({**asdict(t), **describe(specs[t.degree]), "prediction": p, "errors": e})
    trial = next(
        t
        for t in trials
        if t["count"] == len(chosen.indices) and (t["degree"], t["intervals"]) == spec
    )
    record = {
        **describe(spec),
        "indices": list(chosen.indices),
        "acquired": list(chosen.acquired),
        "cost": cost,
        "satisfied": chosen.satisfied,
        "score": trial["score"],
        "residual": trial["residual"],
        "trials": trials,
    }
    return record, (chosen.model, spec, ham, reader), target


def preference(arms):
    """Only regional training successes can be recommended."""
    eligible = [n for n in ("regional_global", "regional_spline") if arms[n]["satisfied"]]
    return min(eligible, key=lambda n: (arms[n]["cost"]["total"], arms[n]["size"], n), default=None)


def choose(basis):
    train = D["split"]()[0]
    frames = D["solve"](basis, train)
    spectrum = D["spectrum"](frames)
    arms, contexts, stencils = {}, {}, {}
    for name in ARMS:
        row, ctx, target = choose_arm(frames, train, np.array(spectrum["energies_hartree"]), name)
        arms[name], contexts[name] = row, ctx
        kind = name.split("_")[0]
        record = {k: v.tolist() for k, v in asdict(target).items()}
        if stencils.setdefault(kind, record) != record:
            raise ValueError("scoring data changed across families")
    prior = arms["pooled_global"]
    if (
        not prior["satisfied"]
        or (len(prior["indices"]), prior["degree"], prior["cost"]["total"]) != PRIOR[basis]
    ):
        raise ValueError("could not reproduce dev18 control")
    return {
        "arms": arms,
        "stencils": stencils,
        "spectrum": spectrum,
        "recommended": preference(arms),
    }, (train, frames, contexts)


def export_arrays(basis, selection, context):
    """Save each frozen model and the original measured blocks in its own gauge."""
    _, _, contexts = context
    data = {}
    for name, (model, spec, ham, reader) in contexts.items():
        row = selection["arms"][name]
        prefix = f"{basis}_{name}_"
        ids = row["indices"]
        links = sorted(short_links(name.startswith("regional")))
        arrays = {
            "coefficients": model.coefficients,
            "degree": spec[0],
            "intervals": spec[1],
            "indices": ids,
            "hamiltonian": ham,
            "columns": np.stack([reader(j) for j in ids], axis=1),
            "pairs": links,
            "blocks": np.stack([reader.pair(*pair) for pair in links]),
        }
        if reader.pairs != row["cost"]["total"] or list(reader.indices) != row["acquired"]:
            raise ValueError("export used new measurements")
        data.update({prefix + k: np.asarray(v) for k, v in arrays.items()})
    return data
