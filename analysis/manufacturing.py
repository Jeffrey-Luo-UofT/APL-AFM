"""Upper limit on the manufacturing spread of pit lengths, from bin widths minus measurement noise."""
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

from analysis import BR_grouping

BR_CODE = dict(name="1,7PP (BD)", runs=BR_grouping.RUNS, T_ref=BR_grouping.T_NOMINAL, v=4.917,
               f_bit=66.0e6, jitter_spec=0.065)
CD_CODE = dict(name="EFM (CD)", runs=np.arange(3, 12), T_ref=None, v=None,
               f_bit=4.3218e6, jitter_spec=35e-9 * 4.3218e6)

MATCH_TOL = 0.08
MIN_NEFF = 5
EM_ITER = 300


def em_widths(L, m, a):
    """Mixture with free centre, width and weight per bin + fixed-density outlier
    component.  Starts from the grouping model m / assignment a."""
    mu, s = a["mu"].copy(), np.sqrt(a["s"] ** 2 + np.median(m["sL"]) ** 2) if np.any(m["sL"]) else a["s"].copy()
    w = m["w"][:-1].copy()
    w_out, span = m["w"][-1], m["span"]
    for _ in range(EM_ITER):
        dens = w * stats.norm.pdf(L[:, None], mu, s)
        out = np.full((len(L), 1), w_out / span)
        R = np.hstack([dens, out])
        R /= R.sum(1, keepdims=True)
        neff = R[:, :-1].sum(0)
        ok = neff > 1.0
        mu[ok] = (R[:, :-1][:, ok] * L[:, None]).sum(0) / neff[ok]
        s[ok] = np.sqrt((R[:, :-1][:, ok] * (L[:, None] - mu[ok]) ** 2).sum(0) / neff[ok])
        s = np.maximum(s, 1e-3)
        w = neff / len(L)
        w_out = R[:, -1].mean()
    var = s ** 2
    se_var = var * np.sqrt(2 / np.maximum(neff - 1, 1))
    return dict(mu=mu, s=s, var=var, se_var=se_var, neff=neff, w=w, w_out=w_out, resp=R)


def match_fb(fwd, bwd, lag_um, tol=MATCH_TOL):
    """fwd, bwd: dicts with arrays x, y, L.  Backward centres are shifted by the scan
    lag; mutual nearest neighbours within tol are pairs.  Returns (Lf, Lb)."""
    Pf = np.c_[fwd["x"], fwd["y"]]
    Pb = np.c_[bwd["x"] + lag_um, bwd["y"]]
    for _ in range(2):
        D = np.linalg.norm(Pf[:, None] - Pb[None], axis=2)
        i, j = np.arange(len(Pf)), D.argmin(1)
        mutual = D.argmin(0)[j] == i
        good = mutual & (D[i, j] < 3 * tol)
        if good.sum() > 3:
            Pb = Pb + np.median(Pf[i[good]] - Pb[j[good]], axis=0)
    D = np.linalg.norm(Pf[:, None] - Pb[None], axis=2)
    i, j = np.arange(len(Pf)), D.argmin(1)
    keep = (D.argmin(0)[j] == i) & (D[i, j] < tol)
    return fwd["L"][i[keep]], bwd["L"][j[keep]]


def measurement_noise(Lf, Lb, floor_L=0.0):
    """Forward/backward pit-length differences, plus the noise-floor length error
    floor_L (from series.noise_floor) added in quadrature."""
    Lbar, d = 0.5 * (Lf + Lb), Lf - Lb
    coef = np.polyfit(Lbar, d, 1)
    r = d - np.polyval(coef, Lbar)
    sd = 1.4826 * np.median(np.abs(r - np.median(r)))
    n = len(d)
    se_sd = sd / np.sqrt(2 * (n - 1)) * 1.1
    var = sd ** 2 / 4 + floor_L ** 2
    return dict(n=n, d=d, Lbar=Lbar, resid=r, coef=coef, sd_diff=sd,
                single=sd / np.sqrt(2), fb_avg=sd / 2, floor=floor_L,
                avg=np.sqrt(var), var_avg=var, se_var_avg=2 * sd * se_sd / 4)


def variance_model(B, noise):
    use = B["neff"] >= MIN_NEFF
    x, y, se = B["mu"][use] ** 2, B["var"][use], B["se_var"][use]
    W = np.diag(1 / se ** 2)
    X = np.c_[np.ones_like(x), x]
    cov = np.linalg.inv(X.T @ W @ X)
    a, b = cov @ X.T @ W @ y
    chi2 = np.sum(((y - X @ [a, b]) / se) ** 2)
    var_mfg = a - noise["var_avg"]
    se_mfg = np.sqrt(cov[0, 0] + noise["se_var_avg"] ** 2)
    per_bin = B["var"] - noise["var_avg"] - b * B["mu"] ** 2
    se_bin = np.sqrt(B["se_var"] ** 2 + noise["se_var_avg"] ** 2 + (B["mu"] ** 2) ** 2 * cov[1, 1])
    return dict(use=use, a=a, b=b, se_a=np.sqrt(cov[0, 0]), se_b=np.sqrt(cov[1, 1]),
                chi2=chi2, dof=use.sum() - 2, var_mfg=var_mfg, se_var_mfg=se_mfg,
                per_bin=per_bin, se_bin=se_bin)


def _sigma(var, se, z95=1.645):
    """sigma from a variance estimate; 95 % upper limit if not > 2 SE above zero."""
    if var > 2 * se:
        s = np.sqrt(var)
        return s, se / (2 * s), None
    return None, None, np.sqrt(max(var, 0) + z95 * se)


def run(L, m, a, Lf, Lb, floor_L=0.0, code=BR_CODE):
    code = dict(code)
    B = em_widths(L, m, a)
    noise = measurement_noise(Lf, Lb, floor_L)
    V = variance_model(B, noise)
    T = code["T_ref"] or m["l"]
    code.update(T=T, v=code["v"] or m["l"] * 1e-6 * code["f_bit"])
    k = T / m["l"]
    s, ss, ul = _sigma(V["var_mfg"], V["se_var_mfg"])
    return dict(bins=B, noise=noise, model=V, scale=k, sigma_mfg=s, se_sigma_mfg=ss, ul_mfg=ul,
                code=code, runs=np.asarray(code["runs"]))


def report(res):
    B, N, V, k = res["bins"], res["noise"], res["model"], res["scale"]
    C, RUNS = res["code"], res["runs"]
    nm = lambda x: x * 1e3
    print(f"\n=== Manufacturing error of pit lengths, {C['name']}  "
          f"(T = {nm(C['T']):.1f} nm, scale to T: x{k:.3f})")
    print(f"Measurement noise from {N['n']} forward/backward pit pairs:")
    print(f"  L_fwd - L_bwd: trend {N['coef'][0]:+.3f}·L {nm(N['coef'][1]):+.1f} nm, "
          f"robust SD of residual {nm(N['sd_diff']):.1f} nm")
    print(f"  -> one direction {nm(N['single']):.1f} nm, averaged image {nm(N['fb_avg']):.1f} nm "
          f"(misses common-mode errors)")
    print(f"  noise floor (land RMS -> edge position): {nm(N['floor']):.1f} nm")
    print(f"  sigma_meas = sqrt(fb^2 + floor^2) = {nm(N['avg']):.1f} nm")
    print(f"\n{'run':>4} {'n_eff':>6} {'centre':>8} {'sigma_obs':>10} {'± ':>5} "
          f"{'scale part':>10} {'sigma_mfg (bin)':>16}")
    for i, n in enumerate(RUNS):
        sc = np.sqrt(V["b"] * B["mu"][i] ** 2) if V["b"] > 0 else 0.0
        pb, sb = V["per_bin"][i], V["se_bin"][i]
        if pb > 2 * sb:
            txt = f"{nm(np.sqrt(pb)):.1f} ± {nm(sb / (2 * np.sqrt(pb))):.1f}"
        else:
            txt = f"< {nm(np.sqrt(max(pb, 0) + 1.645 * sb)):.1f} (95%)"
        flag = "" if V["use"][i] else "  (not used: few pits)"
        print(f"{n:>3}T {B['neff'][i]:>6.1f} {nm(B['mu'][i]):>6.0f}nm {nm(B['s'][i]):>8.1f}nm "
              f"{nm(B['se_var'][i] / (2 * B['s'][i])):>5.1f} {nm(sc):>8.1f}nm {txt:>16}{flag}")
    print(f"\nFit sigma_n^2 = a + b mu_n^2 over {V['use'].sum()} bins: "
          f"sqrt(a) = {nm(np.sqrt(max(V['a'], 0))):.1f} nm (length-independent), "
          f"sqrt(b) = {np.sqrt(max(V['b'], 0)) * 100:.1f} % (scale), chi2/dof = {V['chi2']:.1f}/{V['dof']}")
    print(f"sigma_mfg^2 = a - sigma_meas^2 = {nm(nm(V['var_mfg'])):.0f} ± {nm(nm(V['se_var_mfg'])):.0f} nm^2")
    for lab, var_m in (("f/b only", N["fb_avg"] ** 2), ("floor only", N["floor"] ** 2),
                       ("quadrature", N["var_avg"])):
        d = V["a"] - var_m
        print(f"  {lab:>10}: sigma_meas {nm(np.sqrt(var_m)):5.1f} nm -> a - sigma_meas^2 = "
              f"{nm(nm(d)):+5.0f} ± {nm(nm(V['se_var_mfg'])):.0f} nm^2")
    if V["var_mfg"] < -2 * V["se_var_mfg"]:
        print(f"  WARNING: the measurement variance exceeds the observed bin variance by "
              f"{-V['var_mfg'] / V['se_var_mfg']:.1f} SE -> the noise estimate is too large (double "
              f"counting / land roughness counted as noise).  The bins are fully explained by "
              f"measurement noise; no upper limit is quoted from this subtraction.")
        res["inconsistent"] = True
    k_ = res["scale"]
    if res["sigma_mfg"] is not None:
        s, ss = res["sigma_mfg"], res["se_sigma_mfg"]
        print(f"\nManufacturing pit-length error  sigma_mfg = {nm(s):.1f} ± {nm(ss):.1f} nm (scanner) "
              f"= {nm(s * k_):.1f} ± {nm(ss * k_):.1f} nm physical   [upper bound, see docstring]")
        s_phys = s * k_
    elif res.get("inconsistent"):
        d = V["a"] - N["fb_avg"] ** 2
        ul = np.sqrt(max(d, 0) + 1.645 * V["se_var_mfg"])
        res["ul_mfg"] = ul
        print(f"\nManufacturing pit-length error not resolved (bins = measurement noise). Upper limit "
              f"from the f/b noise (a lower bound on the noise): sigma_mfg < {nm(ul):.1f} nm (95 %, scanner) "
              f"= {nm(ul * k_):.1f} nm physical")
        s_phys = ul * k_
    else:
        print(f"\nManufacturing pit-length error not resolved: sigma_mfg < {nm(res['ul_mfg']):.1f} nm "
              f"(95 %, scanner) = {nm(res['ul_mfg'] * k_):.1f} nm physical")
        s_phys = res["ul_mfg"] * k_
    e = s_phys / np.sqrt(2)
    T, J = C["T"], C["jitter_spec"]
    p_bad = 2 * stats.norm.sf(T / 2 / e)
    print(f"  per edge: {nm(e):.1f} nm = {e / T * 100:.1f} % of T = {e * 1e-6 / C['v'] * 1e9:.2f} ns "
          f"at {C['v']:.2f} m/s (read-back jitter limit ~{J * 100:.1f} % of T = {nm(J * T):.1f} nm)")
    print(f"  edge shifted by > T/2 ({nm(T / 2):.0f} nm, a 'corrupt' run length): P = {p_bad:.1e} per edge"
          f"{'' if res['sigma_mfg'] is not None else ' (upper limit)'}")


def plot(L, res, title=""):
    B, N, V, k = res["bins"], res["noise"], res["model"], res["scale"]
    C, RUNS = res["code"], res["runs"]
    cmap = plt.get_cmap("viridis", len(RUNS))
    fig, ax = plt.subplots(2, 2, figsize=(13, 9.5), layout="constrained")
    fig.suptitle(f"Pit-length manufacturing error  |  {title}", fontsize=11)

    b = ax[0, 0]
    bw = C["T"] / k / 8
    x = np.linspace(0, L.max() + 0.05, 1500)
    b.hist(L * 1e3, bins=np.arange(0, L.max() + 0.05, bw) * 1e3, color="0.78", label="measured")
    tot = np.zeros_like(x)
    for i, n in enumerate(RUNS):
        g = B["w"][i] * stats.norm.pdf(x, B["mu"][i], B["s"][i]) * len(L) * bw
        tot += g
        b.plot(x * 1e3, g, color=cmap(i), lw=1.3)
        b.text(B["mu"][i] * 1e3, g.max() + 1, f"{n}T\n{B['s'][i] * 1e3:.0f}", ha="center", fontsize=7,
               color=cmap(i))
    b.plot(x * 1e3, tot, "k", lw=0.8, label="sum")
    b.set_xlabel("pit length [nm, scanner]"); b.set_ylabel("count")
    b.set_title("Free-width Gaussian per bin (label: sd in nm)", fontsize=10); b.legend(fontsize=8)

    b = ax[0, 1]
    use = V["use"]
    xx = np.linspace(0, (B["mu"].max() * 1.05) ** 2, 100)
    b.errorbar((B["mu"] ** 2)[use] * 1e6, B["var"][use] * 1e6, B["se_var"][use] * 1e6, fmt="o", capsize=3,
               label="bin variance")
    if (~use).any():
        b.errorbar((B["mu"] ** 2)[~use] * 1e6, B["var"][~use] * 1e6, B["se_var"][~use] * 1e6, fmt="o",
                   mfc="none", color="0.5", capsize=3, label="not used (few pits)")
    b.plot(xx * 1e6, (V["a"] + V["b"] * xx) * 1e6, "k-", lw=1,
           label=f"a + b·mu²: √a = {np.sqrt(max(V['a'], 0)) * 1e3:.1f} nm, √b = {np.sqrt(max(V['b'], 0)) * 100:.1f} %")
    b.axhline(N["var_avg"] * 1e6, color="tab:red", ls="--", lw=1,
              label=f"σ_meas² = fb² + floor² ({N['avg'] * 1e3:.1f} nm)²")
    b.set_xlabel("bin centre² [nm²]"); b.set_ylabel("bin variance [nm²]")
    b.set_title("Variance vs length²: intercept = length-independent part", fontsize=10)
    b.legend(fontsize=8); b.grid(alpha=0.3)

    b = ax[1, 0]
    b.scatter(N["Lbar"] * 1e3, N["d"] * 1e3, s=8, color="0.4")
    xs = np.linspace(N["Lbar"].min(), N["Lbar"].max(), 10)
    b.plot(xs * 1e3, np.polyval(N["coef"], xs) * 1e3, "r-", lw=1, label="trend (direction scale)")
    b.set_xlabel("mean length [nm]"); b.set_ylabel("L_fwd − L_bwd [nm]")
    b.set_title(f"Forward vs backward: {N['n']} pits, residual SD {N['sd_diff'] * 1e3:.1f} nm", fontsize=10)
    ins = b.inset_axes([0.62, 0.62, 0.35, 0.33])
    ins.hist(N["resid"] * 1e3, bins=30, color="0.6"); ins.tick_params(labelsize=6)
    ins.set_xlabel("residual [nm]", fontsize=7)
    b.legend(fontsize=8, loc="lower left"); b.grid(alpha=0.3)

    b = ax[1, 1]
    pb, sb = V["per_bin"], V["se_bin"]
    sig = np.sqrt(np.clip(pb, 0, None)) * k * 1e3
    lo = np.sqrt(np.clip(pb - sb, 0, None)) * k * 1e3
    hi = np.sqrt(np.clip(pb + sb, 0, None)) * k * 1e3
    b.errorbar(RUNS[use], sig[use], [sig[use] - lo[use], hi[use] - sig[use]], fmt="s", capsize=3,
               label="per bin (± 1 SE)")
    if res["sigma_mfg"] is not None:
        s, ss = res["sigma_mfg"] * k * 1e3, res["se_sigma_mfg"] * k * 1e3
        b.axhspan(s - ss, s + ss, color="tab:blue", alpha=0.15)
        b.axhline(s, color="tab:blue", lw=1, label=f"combined {s:.1f} ± {ss:.1f} nm")
    else:
        b.axhline(res["ul_mfg"] * k * 1e3, color="tab:blue", ls="--", label="95 % upper limit")
    b.axhline(np.sqrt(2) * C["jitter_spec"] * C["T"] * 1e3, color="tab:red", ls=":",
              label=f"√2 × read-jitter limit ({C['jitter_spec'] * 100:.1f} % T per edge)")
    b.set_xticks(RUNS, [f"{n}T" for n in RUNS])
    b.set_ylabel("σ_mfg of pit length [nm, physical]")
    b.set_title("Manufacturing spread (measurement + scale parts removed)", fontsize=10)
    b.legend(fontsize=8); b.grid(alpha=0.3)
    return fig
