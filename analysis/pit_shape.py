"""Pit depth and average pit shape."""
import warnings

import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage

warnings.filterwarnings("ignore", category=RuntimeWarning)

CORE = 0.5
BG_RING = (1.4, 2.2)
N_GROUPS = 3
QUARTER_WAVE = {"CD": 780 / (4 * 1.58), "BR": 405 / (4 * 1.58)}


def _frame(t):
    t = np.asarray(t, float) / np.hypot(*t)
    return t, np.array([-t[1], t[0]])


def _extent(f, t, n):
    return 0.5 * np.ptp(f["outline"] @ t), 0.5 * np.ptp(f["outline"] @ n)


def _sample(z, dx, dy, X, Y):
    return ndimage.map_coordinates(z, [Y / dy - 0.5, X / dx - 0.5], order=1, mode="constant", cval=np.nan)


def depths(features, t, z, dx, dy):
    """Per-pit background, core depth, max depth [nm] (in place: f['bg'], f['depth_nm'] ...)."""
    t, n = _frame(t)
    ny, nx = z.shape
    Xg, Yg = (np.arange(nx) + 0.5) * dx, (np.arange(ny) + 0.5) * dy
    ext = [_extent(f, t, n) for f in features]
    mask = np.zeros(z.shape, bool)
    win = []
    for f, (h, w) in zip(features, ext):
        R = BG_RING[1] * max(h, w)
        c0, c1 = max(int((f["x"] - R) / dx), 0), min(int((f["x"] + R) / dx) + 2, nx)
        r0, r1 = max(int((f["y"] - R) / dy), 0), min(int((f["y"] + R) / dy) + 2, ny)
        X, Y = np.meshgrid(Xg[c0:c1] - f["x"], Yg[r0:r1] - f["y"])
        r = np.hypot((X * t[0] + Y * t[1]) / h, (X * n[0] + Y * n[1]) / w)
        mask[r0:r1, c0:c1] |= r < 1.2
        win.append((r0, r1, c0, c1, r))
    out = []
    for f, (r0, r1, c0, c1, r) in zip(features, win):
        sub = z[r0:r1, c0:c1]
        ring = (r > BG_RING[0]) & (r < BG_RING[1]) & ~mask[r0:r1, c0:c1]
        if ring.sum() < 10:
            ring = (r > 1.2) & (r < 3.0) & ~mask[r0:r1, c0:c1]
        if ring.sum() < 5 or (r < CORE).sum() < 3:
            f.update(bg=np.nan, depth_nm=np.nan, depth_max=np.nan)
        else:
            bg = np.median(sub[ring])
            f.update(bg=bg, depth_nm=bg - sub[r < CORE].mean(), depth_max=bg - np.percentile(sub[r < 1], 5))
        out.append(f["depth_nm"])
    return np.array(out)


def profiles(features, t, z, dx, dy):
    t, n = _frame(t)
    ext = np.array([_extent(f, t, n) for f in features])
    ds = 0.5 * min(dx, dy)
    W = np.median(ext[:, 1])
    v = np.arange(-3 * W, 3 * W + ds / 2, ds)
    U = 1.3 * ext[:, 0].max() + W
    u = np.arange(-U, U + ds / 2, ds)
    across, along = [], []
    for f, (h, w) in zip(features, ext):
        c = np.array([f["x"], f["y"]])
        su = np.linspace(-0.3 * h, 0.3 * h, 5)
        P = c + su[:, None, None] * t + v[None, :, None] * n
        across.append(np.nanmean(_sample(z, dx, dy, P[..., 0], P[..., 1]), 0) - f["bg"])
        sv = np.linspace(-0.3 * w, 0.3 * w, 5)
        P = c + u[None, :, None] * t + sv[:, None, None] * n
        along.append(np.nanmean(_sample(z, dx, dy, P[..., 0], P[..., 1]), 0) - f["bg"])
    L = 2 * ext[:, 0]
    typ = np.abs(L / np.median(L) - 1) < 0.15
    uu = np.arange(-2.0 * np.median(ext[:, 0]) - W, 2.0 * np.median(ext[:, 0]) + W + ds / 2, ds)
    UU, VV = np.meshgrid(uu, v)
    stack = []
    for f, ok in zip(features, typ):
        if ok:
            X = f["x"] + UU * t[0] + VV * n[0]
            Y = f["y"] + UU * t[1] + VV * n[1]
            stack.append(_sample(z, dx, dy, X, Y) - f["bg"])
    mean2d = np.nanmean(stack, 0) if stack else None
    return dict(v=v, across=np.array(across), u=u, along=np.array(along), L=L, width=2 * ext[:, 1],
                uu=uu, mean2d=mean2d, n_typ=int(typ.sum()))


def _fwhm_slope(x, y):
    """Apparent FWHM and max wall slope (deg) of a pit profile y(x) (pit negative, nm; x in µm)."""
    d = -y
    i0 = np.nanargmax(d)
    half = d[i0] / 2
    above = d > half
    lo, hi = i0, i0
    while lo > 0 and above[lo - 1]:
        lo -= 1
    while hi < len(d) - 1 and above[hi + 1]:
        hi += 1
    interp = lambda a, b: x[a] + (half - d[a]) * (x[b] - x[a]) / (d[b] - d[a])
    fw = (interp(hi, hi + 1) if hi + 1 < len(d) else x[hi]) - (interp(lo, lo - 1) if lo > 0 else x[lo])
    slope = np.nanmax(np.abs(np.gradient(y, x * 1e3)))
    return fw, np.degrees(np.arctan(slope))


def report(D, P, features, disc=None):
    ok = np.isfinite(D)
    d = D[ok]
    print(f"\n=== Pit depth  ({ok.sum()} pits, core = r < {CORE}, background ring {BG_RING})")
    print(f"Core depth: mean {d.mean():.1f} nm, SD {d.std(ddof=1):.1f} nm "
          f"({d.std(ddof=1) / d.mean() * 100:.0f} %), SE {d.std(ddof=1) / np.sqrt(len(d)):.1f} nm, "
          f"median {np.median(d):.1f} nm")
    dm = np.array([f["depth_max"] for f in features])[ok]
    print(f"Max depth (5th pct): mean {dm.mean():.1f} nm, SD {dm.std(ddof=1):.1f} nm")
    L = P["L"][ok]
    k = np.polyfit(L, d, 1)
    q = np.quantile(L, [1 / 3, 2 / 3])
    groups = [d[L <= q[0]], d[(L > q[0]) & (L <= q[1])], d[L > q[1]]]
    print(f"Depth vs length: slope {k[0]:+.1f} nm/µm;  short/medium/long thirds: "
          + ", ".join(f"{g.mean():.1f}±{g.std(ddof=1) / np.sqrt(len(g)):.1f}" for g in groups) + " nm")
    xy = np.array([[f["x"], f["y"]] for f in features])[ok]
    A = np.c_[np.ones(len(d)), xy]
    c, *_ = np.linalg.lstsq(A, d, rcond=None)
    print(f"Depth vs position: {c[1]:+.2f} nm/µm in X, {c[2]:+.2f} nm/µm in Y "
          f"(residual SD {np.std(d - A @ c, ddof=3):.1f} nm)")
    m = np.nanmean(P["across"], 0)
    fw, sl = _fwhm_slope(P["v"], m)
    print(f"Mean cross-section: apparent FWHM width {fw * 1e3:.0f} nm, max wall slope {sl:.0f}° "
          f"(tip-convolved)")
    if disc in QUARTER_WAVE:
        print(f"Quarter-wave guide λ/4n ≈ {QUARTER_WAVE[disc]:.0f} nm (approx.; pressed pits are often shallower)")


def plot(D, P, features, z, dx, dy, title="", disc=None):
    ok = np.isfinite(D)
    fig, ax = plt.subplots(2, 3, figsize=(16, 9.5), layout="constrained")
    fig.suptitle(f"Pit depth and shape  |  {title}", fontsize=11)

    b = ax[0, 0]
    d = D[ok]
    b.hist(d, bins=25, color="0.6")
    b.axvline(d.mean(), color="tab:blue", lw=1.5,
              label=f"mean {d.mean():.1f} ± {d.std(ddof=1) / np.sqrt(len(d)):.1f} nm (SE)")
    b.axvspan(d.mean() - d.std(ddof=1), d.mean() + d.std(ddof=1), color="tab:blue", alpha=0.12,
              label=f"± SD {d.std(ddof=1):.1f} nm")
    if disc in QUARTER_WAVE:
        b.axvline(QUARTER_WAVE[disc], color="r", ls=":", label=f"λ/4n ≈ {QUARTER_WAVE[disc]:.0f} nm")
    b.set_xlabel("core depth [nm]"); b.set_ylabel("pits")
    b.set_title("Pit depth (local background − core)", fontsize=10); b.legend(fontsize=8)

    b = ax[0, 1]
    L = P["L"][ok] * 1e3
    b.scatter(L, d, s=12, color="0.35")
    edges = np.quantile(L, np.linspace(0, 1, 7))
    cen = [L[(L >= a) & (L <= c)].mean() for a, c in zip(edges[:-1], edges[1:])]
    mu = [d[(L >= a) & (L <= c)].mean() for a, c in zip(edges[:-1], edges[1:])]
    se = [d[(L >= a) & (L <= c)].std(ddof=1) / np.sqrt(((L >= a) & (L <= c)).sum())
          for a, c in zip(edges[:-1], edges[1:])]
    b.errorbar(cen, mu, se, fmt="o-", color="tab:red", capsize=3, label="binned mean ± SE")
    b.set_xlabel("pit length along track [nm]"); b.set_ylabel("core depth [nm]")
    b.set_title("Depth vs length (short + shallow = tip-limited)", fontsize=10)
    b.legend(fontsize=8); b.grid(alpha=0.3)

    b = ax[0, 2]
    ny, nx = z.shape
    lo, hi = np.percentile(z, [1, 99])
    b.imshow(z, origin="lower", cmap="gray", vmin=lo, vmax=hi, extent=[0, nx * dx, 0, ny * dy])
    xy = np.array([[f["x"], f["y"]] for f in features])[ok]
    sc = b.scatter(xy[:, 0], xy[:, 1], c=d, cmap="viridis", s=22, edgecolor="w", lw=0.4)
    fig.colorbar(sc, ax=b, label="core depth [nm]")
    b.set_xlabel("X* [µm]"); b.set_ylabel("Y* [µm]")
    b.set_title("Depth over the image (consistency)", fontsize=10)

    b = ax[1, 0]
    A = P["across"][ok]
    m, s = np.nanmean(A, 0), np.nanstd(A, 0)
    v = P["v"] * 1e3
    b.fill_between(v, m - s, m + s, color="tab:blue", alpha=0.2, label="± SD over pits")
    b.plot(v, m, color="tab:blue", lw=1.5, label=f"mean of {ok.sum()} pits")
    fw, sl = _fwhm_slope(P["v"], m)
    b.axhline(m.min() / 2, color="0.5", ls="--", lw=0.8, label=f"half depth: FWHM {fw * 1e3:.0f} nm")
    b.set_xlabel("across track [nm]"); b.set_ylabel("height − local background [nm]")
    b.set_title(f"Cross-section (max wall slope {sl:.0f}°, tip-convolved)", fontsize=10)
    b.legend(fontsize=8); b.grid(alpha=0.3)

    b = ax[1, 1]
    q = np.quantile(P["L"][ok], np.linspace(0, 1, N_GROUPS + 1))
    cmap = plt.get_cmap("viridis", N_GROUPS)
    Lr = P["L"][ok]
    for g in range(N_GROUPS):
        sel = (Lr >= q[g]) & (Lr <= q[g + 1])
        mm = np.nanmean(P["along"][ok][sel], 0)
        b.plot(P["u"] * 1e3, mm, color=cmap(g), lw=1.5,
               label=f"L {q[g] * 1e3:.0f}–{q[g + 1] * 1e3:.0f} nm (N={sel.sum()})")
    b.set_xlabel("along track [nm]"); b.set_ylabel("height − local background [nm]")
    b.set_title("Along-track profile, mean per length group", fontsize=10)
    b.legend(fontsize=8); b.grid(alpha=0.3)

    b = ax[1, 2]
    if P["mean2d"] is not None:
        M = P["mean2d"]
        ext = [P["uu"][0] * 1e3, P["uu"][-1] * 1e3, P["v"][0] * 1e3, P["v"][-1] * 1e3]
        im = b.imshow(M, origin="lower", cmap="magma", extent=ext, aspect="equal")
        b.contour(P["uu"] * 1e3, P["v"] * 1e3, M, levels=[np.nanmin(M) / 2], colors="c", linewidths=1)
        fig.colorbar(im, ax=b, label="height − background [nm]")
        b.set_title(f"Mean typical pit (N={P['n_typ']}, cyan = half depth)", fontsize=10)
        b.set_xlabel("along track [nm]"); b.set_ylabel("across track [nm]")
    return fig


def main(track_result, z, dx, dy, title="", disc=None, show=True):
    """track_result: return value of analysis.track.main; z: height image in nm."""
    feats = track_result["features"]
    t = track_result["grouping"]["t"]
    D = depths(feats, t, z, dx, dy)
    P = profiles(feats, t, z, dx, dy)
    report(D, P, feats, disc)
    fig = plot(D, P, feats, z, dx, dy, title, disc)
    if show:
        plt.show()
    return dict(depth=D, profiles=P, figure=fig)
