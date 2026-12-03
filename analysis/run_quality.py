"""Gaussian goodness of fit (reduced chi^2) of each run-length bin, and the comb in units of the channel bit."""
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

from analysis.manufacturing import em_widths

MIN_EXPECTED = 5.0
BIN_FRACTION = 0.5


def _expected(edges, B, span, Ntot):
    x0, x1 = edges[:-1], edges[1:]
    g = B["w"][None, :] * (stats.norm.cdf((x1[:, None] - B["mu"]) / B["s"])
                           - stats.norm.cdf((x0[:, None] - B["mu"]) / B["s"]))
    return Ntot * (g.sum(1) + B["w_out"] * (x1 - x0) / span), g


def _merge(O, E, min_e=MIN_EXPECTED):
    """Merge consecutive bins until each expects >= min_e (the remainder joins the last)."""
    Om, Em, o, e = [], [], 0.0, 0.0
    for oi, ei in zip(O, E):
        o += oi; e += ei
        if e >= min_e:
            Om.append(o); Em.append(e); o = e = 0.0
    if e > 0:
        if Em:
            Om[-1] += o; Em[-1] += e
        else:
            Om.append(o); Em.append(e)
    return np.array(Om), np.array(Em)


def analyse(L, m, a, runs, code=""):
    B = em_widths(L, m, a)
    Ntot = len(L)
    width = BIN_FRACTION * np.median(B["s"])
    lo = max(0.0, L.min() - width)
    edges = np.arange(lo, L.max() + 2 * width, width)
    O, _ = np.histogram(L, edges)
    E, g = _expected(edges, B, m["span"], Ntot)
    owner = np.argmax(g, axis=1)
    rows = []
    all_O, all_E = [], []
    for i, n in enumerate(runs):
        sel = owner == i
        Om, Em = _merge(O[sel], E[sel])
        chi2 = float(np.sum((Om - Em) ** 2 / Em)) if len(Em) else np.nan
        dof = len(Em) - 3
        all_O.append(Om); all_E.append(Em)
        rows.append(dict(run=int(n), N=float(B["neff"][i]), mu=B["mu"][i], s=B["s"][i], nbins=len(Em),
                         chi2=chi2, dof=dof, red=chi2 / dof if dof >= 1 else np.nan,
                         p=stats.chi2.sf(chi2, dof) if dof >= 1 else np.nan))
    Oa, Ea = np.concatenate(all_O), np.concatenate(all_E)
    chi2_tot = float(np.sum((Oa - Ea) ** 2 / Ea))
    dof_tot = len(Ea) - 3 * len(runs) - 1
    return dict(code=code, rows=rows, B=B, edges=edges, O=O, E=E, owner=owner, width=width,
                chi2=chi2_tot, dof=dof_tot, red=chi2_tot / dof_tot if dof_tot > 0 else np.nan,
                p=stats.chi2.sf(chi2_tot, dof_tot) if dof_tot > 0 else np.nan, span=m["span"])


def report(q):
    nm = lambda x: x * 1e3
    print(f"\n=== Run-length bin quality, {q['code']}  (Gaussian per bin, binned χ², "
          f"histogram bin {nm(q['width']):.1f} nm, merged to E ≥ {MIN_EXPECTED:.0f})")
    print(f"{'run':>4} {'N_eff':>6} {'centre':>9} {'sd':>7} {'bins':>5} {'χ²':>7} {'dof':>4} "
          f"{'χ²_red':>7} {'p':>7}")
    for r in q["rows"]:
        red = f"{r['red']:>7.2f}" if np.isfinite(r["red"]) else f"{'-':>7}"
        p = f"{r['p']:>7.3f}" if np.isfinite(r["p"]) else f"{'-':>7}"
        note = "" if r["dof"] >= 1 else "   (too few pits to test)"
        print(f"{r['run']:>3}T {r['N']:>6.1f} {nm(r['mu']):>7.0f}nm {nm(r['s']):>5.1f}nm {r['nbins']:>5} "
              f"{r['chi2']:>7.2f} {r['dof']:>4} {red} {p}{note}")
    tested = [r for r in q["rows"] if r["dof"] >= 1]
    print(f"  all bins: χ² = {q['chi2']:.1f} / {q['dof']} dof = {q['red']:.2f} (p = {q['p']:.3f})")
    if tested:
        w = max(tested, key=lambda r: r["red"])
        print(f"  -> {q['code']} shows {len(q['rows'])} bins ({len(tested)} with enough pits to test); "
              f"highest χ²_red = {w['red']:.2f} at {w['run']}T (p = {w['p']:.3f}, {w['dof']} dof)")


def plot(L, q, title=""):
    B, edges, O, E = q["B"], q["edges"], q["O"], q["E"]
    K = len(q["rows"])
    cmap = plt.get_cmap("viridis", K)
    c = 0.5 * (edges[:-1] + edges[1:]) * 1e3
    fig, ax = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True, height_ratios=[3, 1.3], layout="constrained")
    fig.suptitle(f"Run-length bins vs Gaussians  |  {q['code']}  |  {title}", fontsize=11)
    b = ax[0]
    b.bar(c, O, width=q["width"] * 1e3, color=[cmap(k) for k in q["owner"]], alpha=0.45, edgecolor="none",
          label="measured (colour = run region)")
    x = np.linspace(edges[0], edges[-1], 2000)
    tot = np.zeros_like(x)
    for i, r in enumerate(q["rows"]):
        y = len(L) * q["width"] * B["w"][i] * stats.norm.pdf(x, B["mu"][i], B["s"][i])
        tot += y
        b.plot(x * 1e3, y, color=cmap(i), lw=1.3)
        lab = f"{r['run']}T\nχ²r {r['red']:.2f}" if np.isfinite(r["red"]) else f"{r['run']}T\n(few)"
        b.text(r["mu"] * 1e3, y.max() * 1.05 + 0.5, lab, ha="center", va="bottom", fontsize=7, color=cmap(i))
    b.plot(x * 1e3, tot + len(L) * q["width"] * B["w_out"] / q["span"], "k", lw=0.9, label="mixture")
    b.set_ylabel("pits per bin")
    b.set_title(f"all bins: χ²_red = {q['red']:.2f} ({q['dof']} dof, p = {q['p']:.3f})", fontsize=10)
    b.legend(fontsize=8)
    b = ax[1]
    pull = np.where(E > 0, (O - E) / np.sqrt(np.maximum(E, 1e-9)), 0)
    b.bar(c, pull, width=q["width"] * 1e3, color=[cmap(k) for k in q["owner"]], alpha=0.7)
    for yv in (-2, 2):
        b.axhline(yv, color="r", ls=":", lw=0.8)
    b.axhline(0, color="k", lw=0.6)
    b.set_ylabel("(O − E)/√E"); b.set_xlabel("pit length [nm, scanner]")
    return fig


def steps(q, l, s_l_stat, s_l_meas, s_L_meas, expect_min, expect_span, alt_min, alt_span):
    """Shortest bin and span of the comb in units of the step l, derivative-method errors.

    shortest  z = mu_min / l
        s_z^2 = (s_mu / l)^2 + (mu s_l / l^2)^2        (stat and meas parts separately;
        s_mu,stat = sd / sqrt(N_eff),  s_mu,meas = s_L_meas = noise-floor length error)
    span      S = (mu_max - mu_min) / l
        s_S^2 = (s_mu_max^2 + s_mu_min^2) / l^2 + (S s_l / l)^2
        the noise-floor length error is common to all lengths -> cancels in the difference,
        so only l carries a measurement part.  The edge offset d also cancels: S is the
        cleanest test of which code is on the disc.
    """
    B = q["B"]
    i0, i1 = 0, len(B["mu"]) - 1
    mu0, mu1 = B["mu"][i0], B["mu"][i1]
    se0 = B["s"][i0] / np.sqrt(B["neff"][i0])
    se1 = B["s"][i1] / np.sqrt(B["neff"][i1])
    z = mu0 / l
    z_stat = np.sqrt((se0 / l) ** 2 + (mu0 * s_l_stat / l ** 2) ** 2)
    z_meas = np.sqrt((s_L_meas / l) ** 2 + (mu0 * s_l_meas / l ** 2) ** 2)
    S = (mu1 - mu0) / l
    S_stat = np.sqrt((se0 ** 2 + se1 ** 2) / l ** 2 + (S * s_l_stat / l) ** 2)
    S_meas = S * s_l_meas / l
    zt, St = np.hypot(z_stat, z_meas), np.hypot(S_stat, S_meas)
    runs = [r["run"] for r in q["rows"]]
    print(f"\n=== Comb in units of the step l = {l * 1e3:.1f} nm  ({q['code']})")
    print(f"  shortest bin ({runs[0]}T): {mu0 * 1e3:.1f} ± {se0 * 1e3:.1f} (stat) ± {s_L_meas * 1e3:.1f} (meas) nm")
    print(f"     z = mu/l = {z:.2f} ± {z_stat:.2f} (stat) ± {z_meas:.2f} (meas) = {z:.2f} ± {zt:.2f} steps"
          f"   -> {abs(z - expect_min) / zt:.1f}σ from {expect_min}, {abs(z - alt_min) / zt:.1f}σ from {alt_min}")
    print(f"  span ({runs[-1]}T - {runs[0]}T): ({mu1 * 1e3:.1f} ± {se1 * 1e3:.1f}) - ({mu0 * 1e3:.1f} ± {se0 * 1e3:.1f}) nm")
    print(f"     S = span/l = {S:.2f} ± {S_stat:.2f} (stat) ± {S_meas:.2f} (meas) = {S:.2f} ± {St:.2f} steps"
          f"   -> {abs(S - expect_span) / St:.1f}σ from {expect_span}, {abs(S - alt_span) / St:.1f}σ from {alt_span}")
    print(f"  (the shortest-bin ratio contains the edge offset d, so it need not be an integer;"
          f" the span does not)")
    return dict(z=z, z_stat=z_stat, z_meas=z_meas, z_tot=zt, S=S, S_stat=S_stat, S_meas=S_meas, S_tot=St)
