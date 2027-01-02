"""Feature fits and validation metrics for the four independent BeH2 cuts."""

from math import comb

import numpy as np

import generaldia as gd

DIRECTIONS = {
    "symmetric": (0.12, 0.0, 0.0),
    "asymmetric": (0.0, 0.10, 0.0),
    "bend": (0.0, 0.0, np.deg2rad(24)),
    "mixed": (0.10, 0.08, np.deg2rad(18)),
}
TRAIN = np.linspace(-1, 1, 21)
ANCHOR = 10
H = 0.025
CENTERS = np.linspace(0.25, 19.75, 81)
MODELS = {"global7": (7, 0), "spline5": (3, 5), "global11": (11, 0), "spline9": (3, 9)}
GROUPS = (slice(0, 2), slice(2, 10), slice(10, 12))
LIMIT = 0.0005


def geometry(name, u):
    return gd.beh2_geometry(*(np.asarray(DIRECTIONS[name]) * u))


def probes():
    positive = np.array([0.073, 0.239, 0.467, 0.711, 0.913, 0.974])
    r = np.r_[-positive[::-1], positive]
    t = r + np.array([[-H], [H]])
    new = np.r_[r, t.ravel()]
    if np.unique(np.r_[TRAIN, new].round(9)).size != 57 or np.max(abs(new)) >= 1:
        raise ValueError("invalid BeH2 probe")
    all_xyz = np.stack([geometry(name, u) for name in DIRECTIONS for u in np.r_[TRAIN, new]])
    if len(np.unique(all_xyz.reshape(len(all_xyz), 9).round(9), axis=0)) != 225:
        raise ValueError("unexpected duplicate BeH2 geometry")
    return r, t


def dimensions(n):
    """Counts for six electrons in n spatial orbitals. Memory is one dense matrix."""
    m = comb(n, 3) ** 2
    return {
        "orbitals": n,
        "determinants": m,
        "singlets": m - comb(n, 2) * comb(n, 4),
        "dense_bytes": 8 * m * m,
    }


def screen(frames, anchor_blocks):
    e = np.stack([f.energies for f in frames])
    s = np.asarray(anchor_blocks)
    if e.shape != (len(frames), 7) or s.shape != (len(frames), 7, 7):
        raise ValueError("expected seven states and aligned overlap blocks")
    spin = float(np.max(abs(np.stack([f.spin_square for f in frames]))))
    residual = float(np.max(np.stack([f.residuals for f in frames])))
    gaps = np.diff(e, axis=1)
    if (
        not np.isfinite(e).all()
        or not np.isfinite(s).all()
        or gaps.min() < -1e-10
        or not 0 <= spin <= 1e-7
        or not 0 <= residual <= 1e-7
    ):
        raise ValueError("invalid BeH2 singlet frame")
    minimum = {str(k): float(np.linalg.svd(s[:, :k, :k], compute_uv=False).min()) for k in (3, 5)}
    return {
        "energies": e.tolist(),
        "spin_max": spin,
        "residual_max": residual,
        "minimum_gaps": gaps.min(axis=0).tolist(),
        "anchor_min": minimum,
    }


def eligible(screening, k):
    gaps = screening["minimum_gaps"]
    return min(gaps[0], gaps[k - 1]) > 0.001 and screening["anchor_min"][str(k)] >= 0.85


def common_window(screens):
    if not screens:
        raise ValueError("empty state screen")
    for k in (5, 3):
        if all(eligible(s, k) for s in screens):
            return k
    return None


def chart(u, d, k=0):
    if k:
        return gd.spline_features(u, lower=-1.0, upper=1.0, degree=d, intervals=k)
    return gd.chebyshev_features(u, center=0.0, scale=1.0, degree=d)


def hamiltonian(energies, column):
    k = column.shape[-1]
    left, _, right = np.linalg.svd(column.swapaxes(1, 2))
    q = left @ right
    h = (q * np.array(energies)[:, None, :k]) @ q.swapaxes(1, 2)
    return np.linalg.lstsq(chart(TRAIN, 7)[0], h.reshape(len(TRAIN), -1), rcond=None)[0]


def predict(model, spec, ham, u):
    """Return (derivative/finite, ground/mean excited, source) symmetric losses."""
    u = np.asarray(u)
    if u.ndim != 1 or not len(u) or not np.isfinite(u).all() or np.max(abs(u)) > 1 - H + 1e-14:
        raise ValueError("both steps must be inside the training interval")
    k = model.coefficients.shape[-1]
    h = (chart(u, 7)[0] @ ham).reshape(-1, k, k)
    e, c = np.linalg.eigh((h + h.swapaxes(1, 2)) / 2)
    if np.min(e[:, 1] - e[:, 0]) <= 1e-3:
        raise ValueError("unresolved fitted ground state")
    x, dx = chart(u, *spec)
    f = model.frames(x)
    t = u + np.array([[-H], [H]])
    g = model.frames(chart(t.ravel(), *spec)[0]).reshape(2, *f.shape)
    rows = []
    for v in (c[:, :, :1], c[:, :, 1:]):
        psi = f @ v
        residual = psi - g @ (g.swapaxes(-1, -2) @ psi)
        finite = np.mean(np.sum(residual**2, axis=-2), axis=(0, 2))
        leading = H**2 * model.subspace_loss_rate(x, dx, v)
        rows.append(np.stack((leading, finite)))
    return np.stack(rows, axis=1)


def errors(p, truth):
    p, y = np.asarray(p), np.asarray(truth)
    if (
        y.ndim != 2
        or y.shape[0] != 2
        or p.shape != (2, *y.shape)
        or not np.isfinite(p).all()
        or not np.isfinite(y).all()
        or y.min() <= 0
        or p.min() < 0
    ):
        raise ValueError("invalid BeH2 loss data")
    return abs(p - y) / y


def choose(records):
    """Training score first, then fewer coefficients and then global in exact ties."""

    def key(name):
        r = records[name]
        return r["score"], r["degree"] + max(1, r["intervals"]), bool(r["intervals"])

    if not records or any(not 0 <= c["score"] < np.inf for c in records.values()):
        raise ValueError("invalid training scores")
    return min(records, key=key)


def fit(columns, energies, k):
    """Full pair design. The step proxy and the fits share all measurements."""
    a = columns[:, :, :k, :k]
    ham = hamiltonian(energies, a[:, ANCHOR])
    proxy = gd.boundary_loss_stencil(
        lambda i, j: a[i, j],
        len(TRAIN),
        spacing=0.1,
        step=H,
        blocks=((0,), tuple(range(1, k))),
        centers=CENTERS,
    ).estimate
    u = CENTERS / 10 - 1
    records, models = {}, {}
    for name, spec in MODELS.items():
        x = chart(TRAIN, *spec)[0]
        m = gd.fit_frame_transport(x, a, range(len(TRAIN)), ANCHOR)
        p = predict(m, spec, ham, u)
        records[name] = {
            "degree": spec[0],
            "intervals": spec[1],
            "rank": m.coefficients.shape[1],
            "score": float(errors(p, proxy).max()),
            "proxy_prediction": p.tolist(),
        }
        models[name] = m
    return {"models": records, "chosen": choose(records), "proxy": proxy.tolist()}, models, ham


def evaluate(row):
    """Score each candidate while preserving the earlier training-only choice."""
    selection = row["chosen"]
    y = np.mean(row["reference"]["directed"], axis=0)
    if y.shape != (2, 12):
        raise ValueError("expected two blocks at twelve probes")
    for record in row["models"].values():
        p = np.asarray(record["prediction"])
        pointwise = errors(p, y)
        regional = np.stack(
            [abs(p[..., sl] - y[..., sl]).sum(axis=-1) / y[..., sl].sum(axis=-1) for sl in GROUPS]
        )
        record.update(
            regional=regional.tolist(),
            worst=float(regional.max()),
            peak=float(pointwise.max()),
            misses=int(np.sum(pointwise.max(axis=(0, 1)) >= LIMIT)),
        )
    picked = row["models"][selection]
    row["regional_pass"] = picked["worst"] < LIMIT
    row["pointwise_pass"] = picked["peak"] < LIMIT
