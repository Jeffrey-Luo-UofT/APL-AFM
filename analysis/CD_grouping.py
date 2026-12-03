"""Assign CD pits to EFM run lengths (3T-11T) and find the channel bit."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from scipy import ndimage, optimize, stats
from scipy.special import erf

MODE = "fit"
LENGTH = "edgefit"
P_SOLID = 0.9
PRINT_PITS = False

F_BIT = 4.3218e6
RUNS = np.arange(3, 12)
SPEEDS = {"1.2": 1.2, "1.3": 1.3, "1.4": 1.4}


def bit_length(v):
    return v / F_BIT * 1e6


def pit_lengths(features, t, measure=LENGTH, z=None, dx=None, dy=None, feature_is_low=True):
    """Length of every pit [µm] and its 1-sigma uncertainty (0 where not estimated).
    For "edgefit", pits whose fit fails get NaN."""
    if measure == "ellipse":
        L = np.array([2 * f["a"] for f in features])
        return L, np.zeros_like(L)
    if measure == "feret":
        L = np.array([np.ptp(f["outline"] @ t) for f in features])
        return L, np.zeros_like(L)
    res = [edge_fit(f, t, z, dx, dy, feature_is_low) for f in features]
    for f, r in zip(features, res):
        f["edgefit"] = r
    return np.array([r["L"] for r in res]), np.array([r["sL"] for r in res])


def _edge_model(u, c0, c1, D, u1, u2, s1, s2):
    """Land (c0 + c1 u) minus a pit of depth D whose two walls are blurred steps (error
    functions) centred at u1 and u2 with widths s1, s2.  u1, u2 are the half-depth points."""
    r2 = np.sqrt(2)
    return c0 + c1 * u - D * 0.5 * (erf((u - u1) / (r2 * s1)) - erf((u - u2) / (r2 * s2)))


def edge_fit(f, t, z, dx, dy, feature_is_low=True, margin=None, s_max=0.5, sL_max=0.2):
    """
    Sub-pixel pit length: sample the height along the track direction through the pit
    centre (bilinear interpolation, half-pixel steps), average over the central 60 % of
    the pit width, and fit `_edge_model`.  L = u2 - u1 with its standard error from the
    fit covariance.  The model also copes with short pits whose bottom the tip cannot
    reach (the two error functions overlap and D is extrapolated).
    """
    nan = dict(L=np.nan, sL=np.nan, u=None, prof=None, popt=None)
    n = np.array([-t[1], t[0]])
    half, w = f["a"], f["b"]
    margin = max(0.5, 2.5 * w) if margin is None else margin
    ds = 0.5 * min(dx, dy)
    u = np.arange(-(half + margin), half + margin + ds / 2, ds)
    sg = np.linspace(-0.6 * w, 0.6 * w, 7)
    X = f["x"] + u[None, :] * t[0] + sg[:, None] * n[0]
    Y = f["y"] + u[None, :] * t[1] + sg[:, None] * n[1]
    prof = ndimage.map_coordinates(z, [Y / dy - 0.5, X / dx - 0.5], order=1, mode="nearest").mean(0)
    y = prof if feature_is_low else -prof
    edge = np.r_[y[:5], y[-5:]]
    p0 = [np.median(edge), 0.0, max(np.median(edge) - y.min(), 1e-6), -half, half, 0.08, 0.08]
    lo = [-np.inf, -np.inf, 0, -(half + margin), 0, 0.01, 0.01]
    hi = [np.inf, np.inf, np.inf, 0, half + margin, s_max, s_max]
    try:
        popt, pcov = optimize.curve_fit(_edge_model, u, y, p0=p0, bounds=(lo, hi), maxfev=5000)
    except (RuntimeError, ValueError):
        return nan
    var = pcov[3, 3] + pcov[4, 4] - 2 * pcov[3, 4]
    L, sL = popt[4] - popt[3], np.sqrt(var) if var > 0 else np.nan
    if not (np.isfinite(sL) and sL < sL_max and max(popt[5], popt[6]) < 0.9 * s_max and L > 0):
        return nan
    return dict(L=L, sL=sL, u=u, prof=prof, popt=popt)


def _unpack(p, fixed_l):
    mu3, l = p[0], (fixed_l if fixed_l else p[1])
    k = 1 if fixed_l else 2
    s_edge, eps = np.exp(p[k]), np.exp(p[k + 1])
    logits = np.r_[p[k + 2:], 0.0]
    w = np.exp(logits - logits.max()); w /= w.sum()
    return mu3, l, s_edge, eps, w


def _components(L, mu3, l, s_edge, eps, w, span, sL=0.0):
    """sL = per-pit length uncertainty (added in quadrature to the bin width)."""
    mu = mu3 + (RUNS - 3) * l
    s = np.sqrt(s_edge ** 2 + (eps * mu) ** 2)
    s_full = np.sqrt(s[None, :] ** 2 + np.asarray(sL, float).reshape(-1, 1) ** 2)
    dens = w[:-1] * stats.norm.pdf(L[:, None], mu, s_full)
    out = np.full((len(L), 1), w[-1] / span)
    return mu, s, np.hstack([dens, out]), s_full


def _nll(p, L, fixed_l, span, sL):
    mu3, l, s_edge, eps, w = _unpack(p, fixed_l)
    return -np.sum(np.log(_components(L, mu3, l, s_edge, eps, w, span, sL)[2].sum(1) + 1e-300))


def first_peak(L):
    """Position of the shortest well-populated cluster (anchor for 3T)."""
    x = np.linspace(L.min(), L.max(), 2000)
    kde = stats.gaussian_kde(L, bw_method=0.08)(x)
    peaks = [i for i in range(1, len(x) - 1) if kde[i] >= kde[i - 1] and kde[i] > kde[i + 1]]
    strong = [i for i in peaks if kde[i] > 0.3 * kde.max()]
    return x[strong[0]] if strong else x[np.argmax(kde)]


def fit(L, mode=MODE, sL=0.0):
    fixed_l = bit_length(SPEEDS[mode]) if mode in SPEEDS else None
    span = np.ptp(L) + 1.0
    peak = first_peak(L)
    best = None
    l_starts = [fixed_l] if fixed_l else np.arange(0.24, 0.40, 0.02)
    for l0 in l_starts:
        p0 = [peak] + ([] if fixed_l else [l0]) + [np.log(0.06), np.log(0.03)] + [0.0] * 9
        bounds = [(peak - 0.15, peak + 0.15)] + ([] if fixed_l else [(0.20, 0.45)]) + \
                 [(np.log(0.005), np.log(0.5)), (np.log(1e-4), np.log(0.3))] + [(-8, 8)] * 9
        r = optimize.minimize(_nll, p0, args=(L, fixed_l, span, sL), method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    p = best.x
    mu3, l, s_edge, eps, w = _unpack(p, fixed_l)

    k = 1 if fixed_l else 2
    H = _hessian(lambda q: _nll(np.r_[q, p[k:]], L, fixed_l, span, sL), p[:k])
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    se_mu3, se_l = se[0], (0.0 if fixed_l else se[1])
    return dict(mu3=mu3, l=l, s_edge=s_edge, eps=eps, w=w, span=span, mode=mode,
                se_mu3=se_mu3, se_l=se_l, offset=mu3 - 3 * l, nll=best.fun, anchor=peak, sL=sL)


def _hessian(f, x, h=1e-4):
    n = len(x)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            e_i, e_j = np.eye(n)[i] * h, np.eye(n)[j] * h
            H[i, j] = (f(x + e_i + e_j) - f(x + e_i - e_j) - f(x - e_i + e_j) + f(x - e_i - e_j)) / (4 * h * h)
    return H


def assign(L, m):
    mu, s, dens, sf = _components(L, m["mu3"], m["l"], m["s_edge"], m["eps"], m["w"], m["span"], m["sL"])
    post = dens / dens.sum(1, keepdims=True)
    k = np.argmax(post[:, :-1], axis=1)
    z = (L - mu[k]) / sf[np.arange(len(L)), k]
    dist = np.abs(L[:, None] - mu[None, :]) / sf
    dist[np.arange(len(L)), k] = np.inf
    return dict(n=RUNS[k], P=post[np.arange(len(L)), k], P_out=post[:, -1],
                z=z, z_next=dist.min(1), mu=mu, s=s, post=post)


def report(L, m, a, pits=None):
    l, sl = m["l"], m["se_l"]
    v, sv = l * 1e-6 * F_BIT, sl * 1e-6 * F_BIT
    print(f"\n=== EFM run-length grouping  ({len(L)} pits, length = {LENGTH}, mode = {m['mode']})")
    if m["mode"] in SPEEDS:
        print(f"Channel bit length l: {l * 1e3:.1f} nm (fixed: {m['mode']} m/s)")
    else:
        near = min(SPEEDS, key=lambda s: abs(bit_length(SPEEDS[s]) - l))
        print(f"Channel bit length l: {l * 1e3:.1f} ± {sl * 1e3:.1f} nm   ->  scanning speed "
              f"{v:.3f} ± {sv:.3f} m/s   (closest standard: {near} m/s)")
        txt = []
        for s in SPEEDS:
            d = 2 * (fit(L, s, m["sL"])["nll"] - m["nll"])
            txt.append(f"{s} m/s: {np.sqrt(max(d, 0)):.1f}σ")
        print("  fixed-speed models disfavoured by (likelihood ratio): " + ", ".join(txt))
    print(f"3T centre: {m['mu3'] * 1e3:.0f} ± {m['se_mu3'] * 1e3:.0f} nm   "
          f"offset d = mu_n - n*l: {m['offset'] * 1e3:+.0f} nm")
    print(f"Bin width: s_edge = {m['s_edge'] * 1e3:.0f} nm, scale error eps = {m['eps'] * 100:.1f} %   "
          f"-> bins are {l / a['s'][0]:.1f} sd apart at 3T, {l / a['s'][-1]:.1f} sd at 11T")
    solid = a["P"] > P_SOLID
    if np.any(m["sL"]):
        print(f"Per-pit length uncertainty (edge fit): median {np.median(m['sL']) * 1e3:.0f} nm, "
              f"90th pct {np.percentile(m['sL'], 90) * 1e3:.0f} nm")
    print(f"Confident assignments (P > {P_SOLID}): {solid.sum()}/{len(L)}   "
          f"median |z| = {np.median(np.abs(a['z'])):.2f}   "
          f"likely outliers (P_out > 0.5): {(a['P_out'] > 0.5).sum()}")
    print(f"\n{'run':>4} {'centre':>8} {'sd':>6} {'table 1.2/1.3/1.4 m/s':>23} {'N':>4} "
          f"{'N conf':>6} {'mean P':>7} {'mean|z|':>7}")
    for i, n in enumerate(RUNS):
        sel = a["n"] == n
        tab = "/".join(f"{n * bit_length(SPEEDS[s]):.2f}" for s in SPEEDS)
        mp = f"{a['P'][sel].mean():.2f}" if sel.any() else "-"
        mz = f"{np.abs(a['z'][sel]).mean():.2f}" if sel.any() else "-"
        print(f"{n:>3}T {a['mu'][i]:>7.3f}µ {a['s'][i] * 1e3:>5.0f}n {tab:>23} {sel.sum():>4} "
              f"{(sel & solid).sum():>6} {mp:>7} {mz:>7}")
    if PRINT_PITS and pits is not None:
        print(f"\n{'pit':>4} {'x [µm]':>7} {'y [µm]':>7} {'L [µm]':>7} {'run':>4} {'P':>5} "
              f"{'z':>6} {'z_next':>6} {'P_out':>6}")
        for j in np.argsort(L):
            print(f"{j:>4} {pits[j]['x']:>7.2f} {pits[j]['y']:>7.2f} {L[j]:>7.3f} {a['n'][j]:>3}T "
                  f"{a['P'][j]:>5.2f} {a['z'][j]:>+6.2f} {a['z_next'][j]:>6.2f} {a['P_out'][j]:>6.2f}")


def plot(L, m, a, pits, z, dx, dy, title=""):
    ny, nx = z.shape
    cmap = plt.get_cmap("viridis", len(RUNS))
    fig, ax = plt.subplots(2, 2, figsize=(13, 10.5), layout="constrained")
    fig.suptitle(f"EFM run lengths  |  {title}  |  l = {m['l'] * 1e3:.0f} nm "
                 f"({m['l'] * 1e-6 * F_BIT:.2f} m/s)", fontsize=11)

    x = np.linspace(0, L.max() + 0.5, 1500)
    _, _, dens, _ = _components(x, m["mu3"], m["l"], m["s_edge"], m["eps"], m["w"], m["span"])
    b = ax[0, 0]
    bw = 0.04
    b.hist(L, bins=np.arange(0, L.max() + 0.5, bw), color="0.75", label="measured")
    for i, n in enumerate(RUNS):
        b.plot(x, dens[:, i] * len(L) * bw, color=cmap(i), lw=1.2)
        b.text(a["mu"][i], b.get_ylim()[1] * 0.97, f"{n}T", ha="center", va="top", fontsize=8, color=cmap(i))
    b.plot(x, dens.sum(1) * len(L) * bw, "k", lw=1, label="model")
    for s, ls in zip(SPEEDS, (":", "--", "-.")):
        for n in RUNS:
            b.axvline(n * bit_length(SPEEDS[s]), color="r", lw=0.5, ls=ls, alpha=0.5)
    b.plot([], [], "r:", lw=0.8, label="table 1.2 / 1.3 / 1.4 m/s (: -- -.)")
    b.set_xlabel("pit length [µm]"); b.set_ylabel("count")
    b.set_title("Length histogram and fitted comb mixture", fontsize=10)
    b.legend(fontsize=8, loc="upper right")

    b = ax[0, 1]
    lo, hi = np.percentile(z, [1, 99])
    b.imshow(z, origin="lower", cmap="gray", vmin=lo, vmax=hi, extent=[0, nx * dx, 0, ny * dy])
    for f, n, P in zip(pits, a["n"], a["P"]):
        col = cmap(n - 3)
        b.add_patch(Polygon(f["outline"], closed=True, fc=col if P > P_SOLID else "none",
                            ec=col, lw=1.2, alpha=0.8 if P > P_SOLID else 1, ls="-" if P > P_SOLID else "--"))
        b.text(f["x"], f["y"], str(n), ha="center", va="center", fontsize=6,
               color="w" if P > P_SOLID else "r")
    b.set_title(f"Assigned run length (filled = P > {P_SOLID}, dashed/red = uncertain)", fontsize=10)
    b.set_xlabel("X* [µm]"); b.set_ylabel("Y* [µm]")

    b = ax[1, 0]
    nn = np.arange(2.5, 11.6, 0.1)
    mu_c = m["mu3"] + (nn - 3) * m["l"]
    s_c = np.sqrt(m["s_edge"] ** 2 + (m["eps"] * mu_c) ** 2)
    b.fill_between(nn, mu_c - s_c, mu_c + s_c, color="0.85", label="± 1 sd")
    b.plot(nn, mu_c, "k-", lw=1, label=f"fit: {m['offset'] * 1e3:+.0f} nm + n × {m['l'] * 1e3:.0f} nm")
    jit = (np.random.default_rng(0).random(len(L)) - 0.5) * 0.3
    sc = b.scatter(a["n"] + jit, L, c=a["P"], cmap="RdYlGn", vmin=0.3, vmax=1, s=14, edgecolor="k", lw=0.3)
    fig.colorbar(sc, ax=b, label="posterior P")
    b.set_xticks(RUNS, [f"{n}T" for n in RUNS])
    b.set_ylabel("pit length [µm]"); b.set_title("Length vs assigned run length", fontsize=10)
    b.legend(fontsize=8, loc="upper left"); b.grid(alpha=0.3)

    b = ax[1, 1]
    solid = a["P"] > P_SOLID
    c1 = [np.sum((a["n"] == n) & solid) for n in RUNS]
    c2 = [np.sum((a["n"] == n) & ~solid) for n in RUNS]
    b.bar(RUNS, c1, color="tab:green", label=f"P > {P_SOLID}")
    b.bar(RUNS, c2, bottom=c1, color="tab:orange", label=f"P ≤ {P_SOLID}")
    b.set_xticks(RUNS, [f"{n}T" for n in RUNS])
    b.set_ylabel("pits"); b.set_title("Pits per run length and confidence", fontsize=10)
    ins = b.inset_axes([0.55, 0.45, 0.42, 0.45])
    ins.hist(np.abs(a["z"]), bins=np.arange(0, 3.01, 0.25), color="0.6")
    ins.set_xlabel("|z| (sd from bin centre)", fontsize=7); ins.tick_params(labelsize=6)
    b.legend(fontsize=8, loc="upper left"); b.grid(alpha=0.3, axis="y")
    return fig


def plot_edge_fits(pits, a, title="", n_show=8):
    """Height profiles along the track with the fitted two-edge model, for pits spread
    over the length range (shortest to longest)."""
    order = np.argsort([p["edgefit"]["L"] for p in pits])
    pick = order[np.linspace(0, len(order) - 1, min(n_show, len(order))).astype(int)]
    fig, ax = plt.subplots(2, (len(pick) + 1) // 2, figsize=(14, 6), layout="constrained", squeeze=False)
    fig.suptitle(f"Edge fits along the track  |  {title}", fontsize=11)
    for b, j in zip(ax.flat, pick):
        e = pits[j]["edgefit"]
        uu = np.linspace(e["u"][0], e["u"][-1], 400)
        b.plot(e["u"], e["prof"], ".", ms=3, color="0.4", label="data (strip mean)")
        b.plot(uu, _edge_model(uu, *e["popt"]), "r-", lw=1.2, label="fit")
        for x in e["popt"][3:5]:
            b.axvline(x, color="b", lw=0.8, ls="--")
        b.set_title(f"{a['n'][j]}T  L = {e['L'] * 1e3:.0f} ± {e['sL'] * 1e3:.0f} nm  (P {a['P'][j]:.2f})",
                    fontsize=9)
        b.set_xlabel("position along track [µm]", fontsize=8); b.tick_params(labelsize=7)
        b.grid(alpha=0.3)
    ax.flat[0].legend(fontsize=7)
    return fig


def main(track_result, z, dx, dy, title="", show=True):
    """track_result = return value of analysis.track.main (features + grouping)."""
    pits = track_result["features"]
    L, sL = pit_lengths(pits, track_result["grouping"]["t"], LENGTH, z, dx, dy)
    ok = np.isfinite(L) & np.isfinite(sL)
    if (~ok).any():
        print(f"\n{(~ok).sum()} of {len(L)} pits dropped (edge fit failed)")
    pits, L, sL = [p for p, o in zip(pits, ok) if o], L[ok], sL[ok]
    m = fit(L, MODE, sL)
    a = assign(L, m)
    report(L, m, a, pits)
    fig = plot(L, m, a, pits, z, dx, dy, title)
    if LENGTH == "edgefit":
        plot_edge_fits(pits, a, title)
    if show:
        plt.show()
    return dict(lengths=L, model=m, assignment=a, figure=fig)
