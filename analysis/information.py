"""Information content of the run-length distribution, with uncertainties propagated from the counts."""
import numpy as np
from scipy import optimize, stats

LN2 = np.log(2)

CODES = {
    "1,7PP (BD)": dict(runs=np.arange(2, 9), rate=2 / 3, d=1, k=7),
    "EFM (CD)": dict(runs=np.arange(3, 12), rate=8 / 17, d=2, k=10),
}


def capacity(runs):
    """lambda, C = log2 lambda, and the max-entropy distribution P(n) = lambda^-n."""
    r = np.asarray(runs, float)
    lam = optimize.brentq(lambda x: np.sum(x ** -r) - 1, 1.0001, 2.0)
    p = lam ** -r
    return lam, np.log2(lam), p / p.sum()


def counts_from(a, runs):
    """Hard counts of inlier pits per run length and the assignment variance per bin
    from the posteriors a['post'] (N x K+1, last column = outlier)."""
    inl = a["P_out"] <= 0.5
    N = np.array([np.sum((a["n"] == n) & inl) for n in runs], float)
    post = a["post"][inl, :-1]
    post = post / post.sum(1, keepdims=True)
    var_meas = np.sum(post * (1 - post), axis=0)
    return N, var_meas


def propagate(N, var_meas, runs):
    """All four stages with statistical, measurement and total uncertainties."""
    runs = np.asarray(runs, float)
    ok = N > 0
    Nt = N.sum()
    p = N / Nt
    logp = np.zeros_like(p)
    logp[ok] = np.log2(p[ok])
    H = -np.sum(p[ok] * logp[ok])
    E = np.sum(runs * p)
    R = H / E
    var = {"stat": N.copy(), "meas": np.asarray(var_meas, float)}
    dp = (np.eye(len(N)) - p[:, None]) / Nt
    dH = np.where(ok, (-logp - H) / Nt, 0.0)
    dE = (runs - E) / Nt
    dR = dH / E - H * dE / E ** 2
    out = dict(N=N, Ntot=Nt, p=p, H=H, E=E, R=R, runs=runs, dH=dH, dE=dE, dR=dR, var_meas=var["meas"])
    for kind in ("stat", "meas"):
        v = var[kind]
        out[f"s_p_{kind}"] = np.sqrt((dp ** 2) @ v)
        out[f"s_H_{kind}"] = np.sqrt(np.sum(dH ** 2 * v))
        out[f"s_E_{kind}"] = np.sqrt(np.sum(dE ** 2 * v))
        out[f"s_R_{kind}"] = np.sqrt(np.sum(dR ** 2 * v))
    for q in ("p", "H", "E", "R"):
        out[f"s_{q}"] = np.hypot(out[f"s_{q}_stat"], out[f"s_{q}_meas"])
    out["bias_H"] = (ok.sum() - 1) / (2 * Nt * LN2)
    return out


def analyse(a, code_name):
    code = CODES[code_name]
    N, vm = counts_from(a, code["runs"])
    res = propagate(N, vm, code["runs"])
    lam, C, pmax = capacity(code["runs"])
    res.update(code=code_name, rate=code["rate"], lam=lam, C=C, p_maxent=pmax, d=code["d"], k=code["k"])
    e = pmax * res["Ntot"]
    res["chi2"] = np.sum((N - e) ** 2 / e)
    res["chi2_p"] = stats.chi2.sf(res["chi2"], len(N) - 1)
    okp = N > 0
    res["KL"] = np.sum(res["p"][okp] * np.log2(res["p"][okp] / pmax[okp]))
    dD = C * res["dE"] - res["dH"]
    for kind, v in (("stat", N), ("meas", res["var_meas"])):
        res[f"s_KL_{kind}"] = np.sqrt(np.sum(dD ** 2 * v))
    res["s_KL"] = np.hypot(res["s_KL_stat"], res["s_KL_meas"])
    res["gap"], res["s_gap"] = C - res["R"], res["s_R"]
    res["eff_stat"], res["s_eff_stat"] = res["R"] / C, res["s_R"] / C
    res["eff_code"] = code["rate"] / C
    res["bits_run"], res["s_bits_run"] = code["rate"] * res["E"], code["rate"] * res["s_E"]
    return res


def report(res):
    print(f"\n=== Information content of the run lengths, {res['code']}  (d={res['d']}, k={res['k']}, "
          f"N = {res['Ntot']:.0f} pits)")
    print(f"{'run':>4} {'N':>5} {'±stat':>6} {'±meas':>6} {'p':>7} {'±p':>7} {'max-ent':>8} "
          f"{'-p log2 p':>10} {'dR/dN [1e-4]':>13}")
    for i, n in enumerate(res["runs"].astype(int)):
        pl = -res["p"][i] * np.log2(res["p"][i]) if res["N"][i] > 0 else 0.0
        print(f"{n:>3}T {res['N'][i]:>5.0f} {np.sqrt(res['N'][i]):>6.1f} {np.sqrt(res['var_meas'][i]):>6.1f} "
              f"{res['p'][i]:>7.3f} {res['s_p'][i]:>7.3f} {res['p_maxent'][i]:>8.3f} {pl:>10.3f} "
              f"{res['dR'][i] * 1e4:>13.2f}")
    row = lambda name, v, q, unit: print(
        f"  {name:<34} {v:>8.4f}  ± {res[f's_{q}_stat']:.4f} (stat) ± {res[f's_{q}_meas']:.4f} (meas)"
        f"  = ± {res[f's_{q}']:.4f}  {unit}")
    print()
    row("information per run    H = -Σ p log2 p", res["H"], "H", "bits/run")
    row("mean run length        E = Σ n p", res["E"], "E", "channel bits/run")
    row("info per channel bit   R = H / E", res["R"], "R", "bits/channel bit")
    print(f"  plug-in entropy bias ≈ -{res['bias_H']:.4f} bits/run = -{res['bias_H'] / res['E']:.4f} "
          f"bits/channel bit (estimate reads low by this much)")
    print(f"  capacity C = log2 λ = {res['C']:.4f} (λ = {res['lam']:.4f}),  code rate = {res['rate']:.4f}  "
          f"-> efficiency rate/C = {res['rate'] / res['C'] * 100:.1f} %")
    lo, hi = res["rate"], res["C"]
    z_lo, z_hi = (res["R"] - lo) / res["s_R"], (hi - res["R"]) / res["s_R"]
    print(f"  measured R is {z_lo:+.1f} σ above the code rate and {z_hi:+.1f} σ below the capacity "
          f"(a working code needs rate <= R <= C)")
    print(f"  vs max-entropy λ^-n: chi² = {res['chi2']:.1f} / {len(res['N']) - 1} dof (p = {res['chi2_p']:.3f}), "
          f"KL divergence = {res['KL']:.4f} bits/run")
    print(f"  data bits per run = rate × E = {res['bits_run']:.3f} ± {res['s_bits_run']:.3f}")
    print(f"  gap to capacity  G = C - R = {res['gap']:.4f} ± {res['s_gap']:.4f}  "
          f"({res['gap'] / res['s_gap']:.1f} σ from 0)")
    print(f"  KL divergence    D = C·E - H = {res['KL']:.4f} ± {res['s_KL']:.4f} bits/run "
          f"(stat {res['s_KL_stat']:.4f}, meas {res['s_KL_meas']:.4f});  D/E = {res['KL'] / res['E']:.4f} = G")
    print(f"  statistical efficiency R/C = {res['eff_stat'] * 100:.2f} ± {res['s_eff_stat'] * 100:.2f} %;  "
          f"code efficiency rate/C = {res['eff_code'] * 100:.2f} % (exact)")
