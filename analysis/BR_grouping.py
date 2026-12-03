"""Assign Blu-ray pits to 1,7PP run lengths (2T-8T) and find the channel bit."""
import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize, stats

from analysis.CD_grouping import edge_fit, _hessian

LENGTH = "feret"
L_MODE = "comb"
N_BOOT = 300
L_RANGE = (0.055, 0.110)
EDGE_MARGIN = 0.12
EDGE_S_MAX = 0.10
EDGE_SL_MAX = 0.05
P_SOLID = 0.9

T_NOMINAL = 0.0745
RUNS = np.arange(2, 9)
N0 = RUNS[0]


def maxentropic():
    """Expected run-length frequencies P(n) for a maximum-entropy (1,7) sequence."""
    lam = optimize.brentq(lambda x: np.sum(x ** -RUNS.astype(float)) - 1, 1.01, 2.0)
    p = lam ** -RUNS.astype(float)
    return p / p.sum(), lam


def pit_lengths(features, t, z, dx, dy, measure=None, feature_is_low=True):
    measure = measure or LENGTH
    if measure == "feret":
        L = np.array([np.ptp(f["outline"] @ t) for f in features])
        return L, np.zeros_like(L)
    res = [edge_fit(f, t, z, dx, dy, feature_is_low, margin=EDGE_MARGIN,
                    s_max=EDGE_S_MAX, sL_max=EDGE_SL_MAX) for f in features]
    for f, r in zip(features, res):
        f["edgefit"] = r
    return np.array([r["L"] for r in res]), np.array([r["sL"] for r in res])


def _unpack(p, fixed_l):
    mu0, l = p[0], (fixed_l if fixed_l else p[1])
    k = 1 if fixed_l else 2
    s_edge, eps = np.exp(p[k]), np.exp(p[k + 1])
    logits = np.r_[p[k + 2:], 0.0]
    w = np.exp(logits - logits.max()); w /= w.sum()
    return mu0, l, s_edge, eps, w


def _components(L, mu0, l, s_edge, eps, w, span, sL=0.0):
    mu = mu0 + (RUNS - N0) * l
    s = np.sqrt(s_edge ** 2 + (eps * mu) ** 2)
    s_full = np.sqrt(s[None, :] ** 2 + np.asarray(sL, float).reshape(-1, 1) ** 2)
    dens = w[:-1] * stats.norm.pdf(L[:, None], mu, s_full)
    out = np.full((len(L), 1), w[-1] / span)
    return mu, s, np.hstack([dens, out]), s_full


def _nll(p, L, fixed_l, span, sL):
    mu0, l, s_edge, eps, w = _unpack(p, fixed_l)
    return -np.sum(np.log(_components(L, mu0, l, s_edge, eps, w, span, sL)[2].sum(1) + 1e-300))


def first_peak(L, bw=0.08):
    x = np.linspace(L.min(), L.max(), 2000)
    kde = stats.gaussian_kde(L, bw_method=bw)(x)
    peaks = [i for i in range(1, len(x) - 1) if kde[i] >= kde[i - 1] and kde[i] > kde[i + 1]]
    strong = [i for i in peaks if kde[i] > 0.3 * kde.max()]
    return x[strong[0]] if strong else x[np.argmax(kde)]


def fit(L, sL=0.0, fixed_l=None):
    span = np.ptp(L) + 0.2
    peak = first_peak(L)
    best = None
    l_starts = [fixed_l] if fixed_l else np.linspace(*L_RANGE, 12)
    nw = len(RUNS)
    starts = [(l0, s0) for l0 in l_starts for s0 in (0.01, 0.025, 0.04)]
    for l0, s0 in starts:
        p0 = [peak] + ([] if fixed_l else [l0]) + [np.log(s0), np.log(0.02)] + [0.0] * nw
        bounds = [(peak - 0.05, peak + 0.05)] + ([] if fixed_l else [L_RANGE]) + \
                 [(np.log(0.002), np.log(0.1)), (np.log(1e-4), np.log(0.3))] + [(-8, 8)] * nw
        r = optimize.minimize(_nll, p0, args=(L, fixed_l, span, sL), method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    p = best.x
    mu0, l, s_edge, eps, w = _unpack(p, fixed_l)
    k = 1 if fixed_l else 2
    H = _hessian(lambda q: _nll(np.r_[q, p[k:]], L, fixed_l, span, sL), p[:k])
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return dict(mu0=mu0, l=l, s_edge=s_edge, eps=eps, w=w, span=span, fixed_l=fixed_l,
                se_mu0=se[0], se_l=(0.0 if fixed_l else se[1]), offset=mu0 - N0 * l,
                nll=best.fun, anchor=peak, sL=sL)


def run(L, sL):
    """Channel bit (comb or fit) + mixture + assignment.  Returns (model, assignment, comb)."""
    comb = comb_estimate(L)
    if L_MODE == "comb":
        m = fit(L, sL, fixed_l=comb["l"])
        m["se_l"] = comb["se"]
    else:
        m = fit(L, sL)
    return m, assign(L, m), comb


def assign(L, m):
    mu, s, dens, sf = _components(L, m["mu0"], m["l"], m["s_edge"], m["eps"], m["w"], m["span"], m["sL"])
    post = dens / dens.sum(1, keepdims=True)
    k = np.argmax(post[:, :-1], axis=1)
    z = (L - mu[k]) / sf[np.arange(len(L)), k]
    dist = np.abs(L[:, None] - mu[None, :]) / sf
    dist[np.arange(len(L)), k] = np.inf
    return dict(n=RUNS[k], P=post[np.arange(len(L)), k], P_out=post[:, -1],
                z=z, z_next=dist.min(1), mu=mu, s=s, post=post)


def comb_scan(L, ls=np.linspace(0.04, 0.16, 1201)):
    """Comb periodogram |mean exp(2 pi i L / l)|^2 vs l (offset-free test for a length quantum)."""
    S = np.abs(np.exp(2j * np.pi * L[:, None] / ls[None, :]).mean(0)) ** 2
    return ls, S


def comb_estimate(L, n_boot=N_BOOT, seed=0):
    """Channel bit from the comb periodogram peak in L_RANGE; SE from a bootstrap
    (peak searched within ±15 % of the full-data peak so the 2l harmonic is not picked).
    Significance: under random lengths N*S ~ Exp(1), so p ~ n_trials * exp(-N*S)."""
    ls = np.linspace(*L_RANGE, 1101)
    _, S = comb_scan(L, ls)
    i = np.argmax(S)
    l0 = ls[i]
    win = (ls > 0.85 * l0) & (ls < 1.15 * l0)
    rng = np.random.default_rng(seed)
    boot = np.array([ls[win][np.argmax(comb_scan(rng.choice(L, len(L)), ls[win])[1])] for _ in range(n_boot)])
    trials = np.ptp(L) * (1 / L_RANGE[0] - 1 / L_RANGE[1])
    p = min(1.0, trials * np.exp(-len(L) * S[i]))
    return dict(l=l0, se=boot.std(ddof=1), S=S[i], p=p, S_nominal=np.interp(T_NOMINAL, ls, S),
                ls=ls, spec=S, boot=boot)


def report(L, m, a, pitch_scale=None, comb=None):
    l, sl = m["l"], m["se_l"]
    p_exp, lam = maxentropic()
    print(f"\n=== 1,7PP run-length grouping  ({len(L)} pits, length = {LENGTH}, l from {L_MODE})")
    if comb is not None:
        print(f"Comb periodogram: peak S = {comb['S']:.4f} (random ~ {1 / len(L):.4f}), "
              f"N*S = {len(L) * comb['S']:.1f}, false-alarm p ~ {comb['p']:.1e};  "
              f"S at 74.5 nm = {comb['S_nominal']:.4f}")
    print(f"Channel bit l: {l * 1e3:.1f} ± {sl * 1e3:.1f} nm   (nominal {T_NOMINAL * 1e3:.1f} nm; "
          f"ratio {l / T_NOMINAL:.3f} ± {sl / T_NOMINAL:.3f})")
    if pitch_scale:
        print(f"  l / nominal = {l / T_NOMINAL:.3f} along the track vs pitch / nominal = {pitch_scale:.3f} "
              f"across it -> suggests anisotropic X/Y scanner scale (track runs mostly along Y*); check with a grating")
    print(f"2T centre: {m['mu0'] * 1e3:.0f} ± {m['se_mu0'] * 1e3:.0f} nm   offset d = {m['offset'] * 1e3:+.0f} nm")
    print(f"Bin width: s_edge = {m['s_edge'] * 1e3:.1f} nm, eps = {m['eps'] * 100:.1f} %   "
          f"-> bins {l / a['s'][0]:.1f} sd apart at 2T, {l / a['s'][-1]:.1f} sd at 8T")
    if np.any(m["sL"]):
        print(f"Per-pit edge-fit uncertainty: median {np.median(m['sL']) * 1e3:.1f} nm, "
              f"90th pct {np.percentile(m['sL'], 90) * 1e3:.1f} nm")
    solid = a["P"] > P_SOLID
    print(f"Confident (P > {P_SOLID}): {solid.sum()}/{len(L)}   median |z| = {np.median(np.abs(a['z'])):.2f}   "
          f"outliers (P_out > 0.5): {(a['P_out'] > 0.5).sum()}")
    n_in = int((a["P_out"] <= 0.5).sum())
    print(f"\n{'run':>4} {'centre':>8} {'sd':>6} {'nominal':>8} {'N':>4} {'N conf':>6} "
          f"{'frac':>6} {'maxent':>7} {'fit w':>6} {'mean P':>7}")
    for i, n in enumerate(RUNS):
        sel = (a["n"] == n) & (a["P_out"] <= 0.5)
        mp = f"{a['P'][sel].mean():.2f}" if sel.any() else "-"
        print(f"{n:>3}T {a['mu'][i] * 1e3:>6.0f}nm {a['s'][i] * 1e3:>4.0f}nm {n * T_NOMINAL * 1e3:>6.0f}nm "
              f"{sel.sum():>4} {(sel & solid).sum():>6} {sel.sum() / max(n_in, 1):>6.2f} "
              f"{p_exp[i]:>7.2f} {m['w'][i] / (1 - m['w'][-1]):>6.2f} {mp:>7}")


def plot(L, m, a, title="", comb=None):
    """groups: optional array of scan labels per pit (colours the scatter)."""
    cmap = plt.get_cmap("viridis", len(RUNS))
    fig, ax = plt.subplots(2, 2, figsize=(13, 10), layout="constrained")
    fig.suptitle(f"1,7PP run lengths  |  {title}  |  l = {m['l'] * 1e3:.1f} ± {m['se_l'] * 1e3:.1f} nm",
                 fontsize=11)

    b = ax[0, 0]
    bw = 0.01
    x = np.linspace(0, L.max() + 0.1, 1500)
    _, _, dens, _ = _components(x, m["mu0"], m["l"], m["s_edge"], m["eps"], m["w"], m["span"],
                                np.median(m["sL"]) if np.any(m["sL"]) else 0.0)
    b.hist(L, bins=np.arange(0, L.max() + 0.1, bw), color="0.75", label="measured")
    for i, n in enumerate(RUNS):
        b.plot(x, dens[:, i] * len(L) * bw, color=cmap(i), lw=1.2)
        b.text(a["mu"][i], b.get_ylim()[1] * 0.97, f"{n}T", ha="center", va="top", fontsize=8, color=cmap(i))
    b.plot(x, dens.sum(1) * len(L) * bw, "k", lw=1, label="model")
    for n in RUNS:
        b.axvline(n * T_NOMINAL, color="r", lw=0.5, ls=":", alpha=0.6)
    b.plot([], [], "r:", lw=0.8, label="n × 74.5 nm (nominal)")
    b.set_xlabel("pit length [µm]"); b.set_ylabel("count")
    b.set_title("Length histogram and fitted 2T–8T comb", fontsize=10)
    b.legend(fontsize=8, loc="upper right")

    b = ax[0, 1]
    ls, S = comb_scan(L)
    b.plot(ls * 1e3, S, "k", lw=1)
    if comb is not None:
        b.axvspan((comb["l"] - comb["se"]) * 1e3, (comb["l"] + comb["se"]) * 1e3, color="tab:blue",
                  alpha=0.15, label="bootstrap ± 1 SE")
    b.axhline(1 / len(L), color="0.5", ls="--", lw=0.8, label="random lengths (1/N)")
    b.axvline(m["l"] * 1e3, color="tab:blue", lw=1, label=f"l = {m['l'] * 1e3:.1f} nm")
    b.axvline(T_NOMINAL * 1e3, color="r", ls=":", lw=1, label="nominal 74.5 nm")
    b.set_xlabel("comb spacing [nm]"); b.set_ylabel("|mean exp(2πi L / l)|²")
    b.set_title("Comb periodogram (offset-independent)", fontsize=10)
    b.legend(fontsize=8)

    b = ax[1, 0]
    nn = np.arange(N0 - 0.5, RUNS[-1] + 0.6, 0.1)
    mu_c = m["mu0"] + (nn - N0) * m["l"]
    s_c = np.sqrt(m["s_edge"] ** 2 + (m["eps"] * mu_c) ** 2)
    b.fill_between(nn, mu_c - s_c, mu_c + s_c, color="0.85", label="± 1 sd")
    b.plot(nn, mu_c, "k-", lw=1, label=f"fit: {m['offset'] * 1e3:+.0f} nm + n × {m['l'] * 1e3:.1f} nm")
    jit = (np.random.default_rng(0).random(len(L)) - 0.5) * 0.3
    sc = b.scatter(a["n"] + jit, L, c=a["P"], cmap="RdYlGn", vmin=0.3, vmax=1, s=12, edgecolor="k", lw=0.3)
    fig.colorbar(sc, ax=b, label="posterior P")
    b.set_xticks(RUNS, [f"{n}T" for n in RUNS])
    b.set_ylabel("pit length [µm]"); b.set_title("Length vs assigned run length", fontsize=10)
    b.legend(fontsize=8, loc="upper left"); b.grid(alpha=0.3)

    b = ax[1, 1]
    inl = a["P_out"] <= 0.5
    solid = a["P"] > P_SOLID
    c1 = np.array([np.sum((a["n"] == n) & solid & inl) for n in RUNS])
    c2 = np.array([np.sum((a["n"] == n) & ~solid & inl) for n in RUNS])
    b.bar(RUNS, c1, color="tab:green", label=f"P > {P_SOLID}")
    b.bar(RUNS, c2, bottom=c1, color="tab:orange", label=f"P ≤ {P_SOLID}")
    p_exp, _ = maxentropic()
    b.plot(RUNS, p_exp * inl.sum(), "ko--", ms=4, lw=1, label="max-entropy (1,7) × N")
    b.set_xticks(RUNS, [f"{n}T" for n in RUNS])
    b.set_ylabel("pits"); b.set_title(f"Pits per run length (N = {inl.sum()}, outliers removed)", fontsize=10)
    b.legend(fontsize=8); b.grid(alpha=0.3, axis="y")
    return fig
