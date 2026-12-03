"""Per-scan processing and pooled summaries shared by the scan-series scripts."""
import contextlib
import io
import warnings

import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage

from analysis import filter as filt, track, pit_shape

warnings.filterwarnings("ignore", category=RuntimeWarning)

MASK_R = 1.6
SMOOTH_WIDTHS = 2.0


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def steps_for(path, feature_is_low=True):
    return [(n, {**o, "feature_is_low": feature_is_low}) if n == "level" else (n, o)
            for n, o in filt.preset_for(path)]


def detect(path, z, dx, dy, method, track_input, steps):
    res = filt.run(z, dx, dy, steps)
    track.METHOD, track.FEATURE_IS_LOW = method, True
    with quiet():
        tr = track.main(path, z=res[track_input], dx=dx, dy=dy, show=False)
    if tr is not None:
        plt.close(tr["figure"])
    return res, tr


def noise_floor(features, t, z, dx, dy):
    """Robust RMS height noise of the land [nm] (see module docstring)."""
    t, n = pit_shape._frame(t)
    ny, nx = z.shape
    Xg, Yg = (np.arange(nx) + 0.5) * dx, (np.arange(ny) + 0.5) * dy
    pit = np.zeros(z.shape, bool)
    widths = []
    for f in features:
        h, w = pit_shape._extent(f, t, n)
        widths.append(2 * w)
        R = MASK_R * max(h, w)
        c0, c1 = max(int((f["x"] - R) / dx), 0), min(int((f["x"] + R) / dx) + 2, nx)
        r0, r1 = max(int((f["y"] - R) / dy), 0), min(int((f["y"] + R) / dy) + 2, ny)
        X, Y = np.meshgrid(Xg[c0:c1] - f["x"], Yg[r0:r1] - f["y"])
        r = np.hypot((X * t[0] + Y * t[1]) / h, (X * n[0] + Y * n[1]) / w)
        pit[r0:r1, c0:c1] |= r < MASK_R
    land = ~pit
    sig = SMOOTH_WIDTHS * np.median(widths)
    sx, sy = sig / dx, sig / dy
    num = ndimage.gaussian_filter(np.where(land, z, 0.0), (sy, sx))
    den = ndimage.gaussian_filter(land.astype(float), (sy, sx))
    resid = (z - num / np.maximum(den, 1e-6))[land & (den > 0.2)]
    return 1.4826 * np.median(np.abs(resid - np.median(resid))), land.mean()


def edge_slope(P):
    """Steepest wall slope [nm/nm] of the mean along-track profile (all pits)."""
    m = np.nanmean(P["along"], 0)
    u = P["u"] * 1e3
    core = np.abs(P["u"]) < np.median(P["L"])
    g = np.abs(np.gradient(m, u))
    return np.nanmax(g[core])


def process(path, method="watershed", track_input="enhanced", direction="average"):
    """One scan -> dict(res, tr, dx, dy, steps, depth, profiles, sigma_z, slope, sigma_L_floor)."""
    with quiet():
        z, dx, dy = filt.load_height(path, "Z-Axis", direction)
    steps = steps_for(path)
    res, tr = detect(path, z, dx, dy, method, track_input, steps)
    t = tr["grouping"]["t"]
    D = pit_shape.depths(tr["features"], t, res["height"], dx, dy)
    P = pit_shape.profiles(tr["features"], t, res["height"], dx, dy)
    sz, land_frac = noise_floor(tr["features"], t, res["height"], dx, dy)
    slope = edge_slope(P)
    m_across = np.nanmean(P["across"], 0)
    slope_x = np.nanmax(np.abs(np.gradient(m_across, P["v"] * 1e3)))
    return dict(name=path.stem, path=path, res=res, tr=tr, dx=dx, dy=dy, steps=steps,
                depth=D[np.isfinite(D)], profiles=P, sigma_z=sz, land_frac=land_frac, slope=slope, slope_across=slope_x,
               sigma_L_floor=np.sqrt(2) * sz / slope * 1e-3,
               sigma_c=sz / slope_x * 1e-3 / np.sqrt(2))


def direction_lengths(path, t, steps, method, track_input, length_fn):
    """Pits detected separately in the forward and backward image; length_fn(features, t,
    height, dx, dy) -> lengths [µm].  Also returns the forward/backward lag [µm]."""
    out = {}
    for d in ("Scan forward", "Scan backward"):
        with quiet():
            z, dx, dy = filt.load_height(path, "Z-Axis", d)
        res, tr = detect(path, z, dx, dy, method, track_input, steps)
        with quiet():
            L = np.asarray(length_fn(tr["features"], t, res["height"], dx, dy))
        ok = np.isfinite(L)
        out[d] = dict(x=np.array([f["x"] for f in tr["features"]])[ok],
                      y=np.array([f["y"] for f in tr["features"]])[ok], L=L[ok], z=z)
    lag = filt.scan_lag(out["Scan forward"]["z"], out["Scan backward"]["z"]) * dx
    return dict(fwd=out["Scan forward"], bwd=out["Scan backward"], lag=lag)


def track_spacings(tr, sigma_c=0.0):
    """One pitch measurement per pair of adjacent tracks: difference of the mean
    across-track position v of the pits on track k+1 and on track k.
    Returns (spacings, measurement error of each spacing): a pit centre carries the
    noise-floor error sigma_c, a track mean of n pits sigma_c/sqrt(n)."""
    g = tr["grouping"]
    ids = np.unique(g["id"])
    vbar = {k: g["v"][g["id"] == k].mean() for k in ids}
    cnt = {k: np.sum(g["id"] == k) for k in ids}
    pairs = [k for k in ids if k + 1 in vbar]
    sp = np.array([abs(vbar[k + 1] - vbar[k]) for k in pairs])
    sm = np.array([sigma_c * np.sqrt(1 / cnt[k] + 1 / cnt[k + 1]) for k in pairs])
    return sp, sm


def pitch_summary(rows, nominal, label=""):
    print(f"\n=== Track pitch, {len(rows)} scans {label}")
    print(f"{'scan':>10} {'pits':>5} {'merged':>6} {'tracks':>6} {'angle':>8} "
          f"{'spacings':>8} {'mean [nm]':>9} {'SD [nm]':>7} {'lattice':>7}")
    for r in rows:
        g = r["tr"]["grouping"]
        sp, r["spacing_meas"] = track_spacings(r["tr"], r.get("sigma_c", 0.0))
        r["spacings"] = sp
        nm = sum(f.get("merged", 1) - 1 for f in r["tr"]["features"])
        mtxt = f"{sp.mean() * 1e3:>9.1f}" if len(sp) else f"{'-':>9}"
        stxt = f"{sp.std(ddof=1) * 1e3:>7.1f}" if len(sp) > 1 else f"{'-':>7}"
        print(f"{r['name']:>10} {len(r['tr']['features']):>5} {nm:>6} {len(np.unique(g['id'])):>6} "
              f"{np.rad2deg(g['theta']):>+7.2f}° {len(sp):>8} {mtxt} {stxt} {g['power']:>7.2f}")
    sp = np.concatenate([r["spacings"] for r in rows])
    sm = np.concatenate([r["spacing_meas"] for r in rows])
    n, mean, sd = len(sp), sp.mean(), sp.std(ddof=1)
    se = sd / np.sqrt(n)
    meas = np.sqrt(np.mean(sm ** 2))
    tot = np.hypot(se, meas)
    print(f"\nAll adjacent-track spacings pooled: N = {n}")
    print(f"Mean pitch = {mean * 1e3:.1f} nm,  SD = {sd * 1e3:.1f} nm")
    print(f"  statistical  SE = SD/sqrt(N) = {se * 1e3:.2f} nm")
    print(f"  measurement  (noise floor -> pit centres -> one spacing, RMS) = {meas * 1e3:.2f} nm")
    print(f"  -> pitch = {mean * 1e3:.1f} ± {tot * 1e3:.1f} nm   (sqrt(SE² + meas²); AFM calibration not included)")
    print(f"Ratio to nominal {nominal * 1e3:.0f} nm: {mean / nominal:.3f} ± {tot / nominal:.3f}")
    return dict(spacings=sp, mean=mean, sd=sd, se=se, meas=meas, total=tot, n=n)


def depth_summary(rows, exclude=()):
    """Pooled pit depth.  `exclude`: scan names listed in the table but left out of the
    pooled depth (e.g. scans too coarse for the tip to reach the pit bottom)."""
    print(f"\n=== Pit depth and noise floor, {len(rows)} scans"
          + (f"  (not pooled: {', '.join(exclude)})" if exclude else ""))
    all_rows = rows
    rows = [r for r in rows if r["name"] not in exclude]
    print(f"{'scan':>10} {'pits':>5} {'depth [nm]':>11} {'SD':>6} {'noise σz':>9} {'wall slope':>10} "
          f"{'σL floor':>9}")
    for r in all_rows:
        d = r["depth"]
        print(f"{r['name']:>10} {len(d):>5} {d.mean():>11.1f} {d.std(ddof=1):>6.1f} {r['sigma_z']:>7.2f}nm "
              f"{np.degrees(np.arctan(r['slope'])):>9.1f}° {r['sigma_L_floor'] * 1e3:>7.1f}nm"
              + ("   (excluded)" if r["name"] in exclude else ""))
    D = np.concatenate([r["depth"] for r in rows])
    n_per = np.array([len(r["depth"]) for r in rows])
    sz = np.sqrt(np.sum(n_per * np.array([r["sigma_z"] for r in rows]) ** 2) / n_per.sum())
    mean, sd = D.mean(), D.std(ddof=1)
    se = sd / np.sqrt(len(D))
    tot = np.hypot(se, sz)
    print(f"\nAll pits pooled: N = {len(D)}, mean depth {mean:.1f} nm, SD {sd:.1f} nm")
    print(f"  standard error SD/sqrt(N) = {se:.2f} nm")
    print(f"  measurement error (noise floor σz, pit-weighted RMS over scans) = {sz:.2f} nm")
    print(f"  -> depth = {mean:.1f} ± {tot:.1f} nm   (sqrt(SE² + σz²))")
    se_eff = se
    if len(rows) > 1:
        mu = np.array([r["depth"].mean() for r in rows])
        se_i = np.array([np.nanstd(r["depth"], ddof=1) / np.sqrt(n) for r, n in zip(rows, n_per)])
        chi2 = np.sum(((mu - mean) / se_i) ** 2) / (len(rows) - 1)
        sd_scan = mu.std(ddof=1)
        print(f"  scan-to-scan: SD of scan means {sd_scan:.1f} nm, chi²/dof = {chi2:.1f}")
        if chi2 > 3:
            print(f"  WARNING: scan means disagree far beyond their SE -> depth depends on the scan "
                  f"(resolution / speed / tip), so SE understates the error.  Scan-level error: "
                  f"SD/sqrt(n_scans) = {sd_scan / np.sqrt(len(rows)):.1f} nm (used as the statistical error)")
            se_eff = max(se, sd_scan / np.sqrt(len(rows)))
    n_all = np.array([len(r["depth"]) for r in all_rows])
    sl = np.array([r["sigma_L_floor"] for r in all_rows])
    sL = np.sqrt(np.sum(n_all * sl ** 2) / n_all.sum())
    print(f"Length measurement error from the noise floor: σL = √2·σz/slope = {sL * 1e3:.1f} nm "
          f"(pit-weighted RMS over all scans)")
    return dict(depths=D, mean=mean, sd=sd, se=se, se_eff=se_eff, sigma_z=sz, total=np.hypot(se_eff, sz),
                sigma_L_floor=sL)


def slope_meas(sigma_L, n):
    """Noise-floor error of a comb slope (channel bit) fitted to lengths of runs n:
    sigma_L / sqrt(sum (n - mean n)^2).  A common offset of all lengths cancels."""
    n = np.asarray(n, float)
    return sigma_L / np.sqrt(np.sum((n - n.mean()) ** 2))


def uncertainty_table(entries, title="Uncertainty summary"):
    """entries: [(name, value, stat, meas, unit)] -> prints value, statistical and
    measurement parts and the total sqrt(stat^2 + meas^2)."""
    print(f"\n=== {title}  (total = sqrt(statistical² + measurement²); AFM calibration not included)")
    print(f"{'quantity':>26} {'value':>10} {'statistical':>12} {'measurement':>12} {'total':>10}")
    out = {}
    for name, val, st, me, unit in entries:
        tot = np.hypot(st, me)
        out[name] = (val, tot)
        print(f"{name:>26} {val:>10.3f} {st:>12.3f} {me:>12.3f} {tot:>10.3f}  {unit}")
    return out


def plot_summary(rows, pitch, depth, lengths, groups, nominal_pitch, title="", xlabels=None):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), layout="constrained")
    fig.suptitle(title, fontsize=11)
    x = np.arange(len(rows))
    names = xlabels or [r["name"] for r in rows]
    rng = np.random.default_rng(0)

    b = ax[0]
    for xi, r in zip(x, rows):
        sp = r["spacings"]
        b.plot(xi + (rng.random(len(sp)) - 0.5) * 0.3, sp * 1e3, ".", color="0.6", ms=4)
        if len(sp):
            b.plot(xi, sp.mean() * 1e3, "o", color="tab:blue")
    b.axhspan((pitch["mean"] - pitch["total"]) * 1e3, (pitch["mean"] + pitch["total"]) * 1e3, color="tab:blue",
              alpha=0.15, label=f"pooled {pitch['mean'] * 1e3:.1f} ± {pitch['total'] * 1e3:.1f} nm (√(SE²+meas²))")
    b.axhline(nominal_pitch * 1e3, color="r", ls=":", label=f"nominal {nominal_pitch * 1e3:.0f} nm")
    b.set_xticks(x, names, rotation=30, fontsize=8)
    b.set_ylabel("adjacent-track spacing [nm]"); b.set_title("Track pitch", fontsize=10)
    b.legend(fontsize=8); b.grid(alpha=0.3)

    b = ax[1]
    for xi, r in zip(x, rows):
        d = r["depth"]
        b.plot(xi + (rng.random(len(d)) - 0.5) * 0.3, d, ".", color="0.6", ms=4)
        b.errorbar(xi, d.mean(), r["sigma_z"], fmt="o", color="tab:blue", capsize=3)
    b.axhspan(depth["mean"] - depth["total"], depth["mean"] + depth["total"], color="tab:blue", alpha=0.15,
              label=f"pooled {depth['mean']:.1f} ± {depth['total']:.1f} nm (√(SE²+σz²))")
    b.plot([], [], "o", color="tab:blue", label="scan mean, bar = noise floor σz")
    b.set_xticks(x, names, rotation=30, fontsize=8)
    b.set_ylabel("pit core depth [nm]"); b.set_title("Pit depth", fontsize=10)
    b.legend(fontsize=8); b.grid(alpha=0.3)

    b = ax[2]
    hi = np.percentile(lengths, 99.5) * 1.1
    bins = np.linspace(0, hi, 70)
    for i, r in enumerate(rows):
        b.hist(lengths[groups == i] * 1e3, bins=bins * 1e3, histtype="step", lw=1.2,
               label=f"{names[i]} (N={np.sum(groups == i)})")
    b.set_xlabel("pit length [nm]"); b.set_ylabel("count")
    b.set_title("Pit lengths per scan", fontsize=10); b.legend(fontsize=8)
    return fig
