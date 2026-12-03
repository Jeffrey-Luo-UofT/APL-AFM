"""Detect pits, fit each with an ellipse, and group their centres into tracks."""
from pathlib import Path
import warnings

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Circle
from scipy import ndimage
from skimage import feature, measure, morphology, segmentation

from analysis.filter import load_height, robust_level

FILENAME = "Data/BR/br5m.nid"
CHANNEL = "Z-Axis"
DIRECTION = "Scan forward"
FEATURE_IS_LOW = True

METHOD = "watershed"

WS_SIGMA = 1.0
WS_H = 0.3
WS_MARKER_MIN = 0.4
WS_MASK = 0.15
WS_LEVEL = 0.5

CANNY_SIGMA = 2.0
CANNY_LOW, CANNY_HIGH = 0.60, 0.85
CLOSE_RADIUS = 3
MIN_AREA_PX = 15
MAX_ELLIPSE_RMS = 0.25
TRACK_ANGLE_SEARCH = 90.0
PITCH_RANGE = None
MIN_PER_TRACK = 4
MERGE_GAP = 0.06
SAVE_FIG = False


def fit_feature(contour_xy):
    """Least-squares ellipse and circle through outline points (N x 2, µm)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        em, cm = measure.EllipseModel(), measure.CircleModel()
        ok_e = em.estimate(contour_xy)
        ok_c = cm.estimate(contour_xy)
    if not (ok_e and ok_c):
        return None
    xc, yc, a, b, th = em.params
    if b > a:
        a, b, th = b, a, th + np.pi / 2
    th = (th + np.pi / 2) % np.pi - np.pi / 2
    rms_e = np.sqrt(np.mean(em.residuals(contour_xy) ** 2))
    rms_c = np.sqrt(np.mean(cm.residuals(contour_xy) ** 2))
    return dict(x=xc, y=yc, a=a, b=b, theta=th, rms_e=rms_e,
                cx=cm.params[0], cy=cm.params[1], r=cm.params[2], rms_c=rms_c)


def detect(z, dx, dy):
    return detect_watershed(z, dx, dy) if METHOD == "watershed" else detect_canny(z, dx, dy)


def detect_watershed(z, dx, dy):
    depth = ndimage.gaussian_filter(-z if FEATURE_IS_LOW else z, WS_SIGMA)
    depth = depth - np.median(depth)
    noise = 1.4826 * np.median(np.abs(depth))
    noise = max(noise, 1e-3 * np.ptp(depth))
    cand = feature.peak_local_max(depth, min_distance=3, threshold_abs=5 * noise)
    dref = np.median(depth[tuple(cand.T)]) if len(cand) else np.percentile(depth, 99)
    q = np.round(depth / dref * 1000).astype(np.int64)
    peaks = morphology.h_maxima(q, int(WS_H * 1000)).astype(bool) & (depth > WS_MARKER_MIN * dref)
    markers = measure.label(peaks)
    labels = segmentation.watershed(-depth, markers, mask=depth > WS_MASK * dref)

    feats, rejected = [], []
    ny, nx = z.shape
    pad = 4
    for reg in measure.regionprops(labels):
        r0, c0, r1, c1 = reg.bbox
        if r0 == 0 or c0 == 0 or r1 == ny or c1 == nx:
            continue
        R0, C0, R1, C1 = max(r0 - pad, 0), max(c0 - pad, 0), min(r1 + pad, ny), min(c1 + pad, nx)
        sub = depth[R0:R1, C0:C1]
        own = labels[R0:R1, C0:C1] == reg.label
        ring = morphology.binary_dilation(own, morphology.disk(3)) & (labels[R0:R1, C0:C1] == 0)
        bg = np.median(sub[ring]) if ring.any() else 0.0
        d = sub[own].max() - bg
        level = bg + WS_LEVEL * d
        field = np.where(own, sub, bg - d)
        area = (field > level).sum()
        if area < MIN_AREA_PX:
            continue
        cs = [c for c in measure.find_contours(field, level) if np.allclose(c[0], c[-1])]
        if not cs:
            continue
        cont = max(cs, key=len)
        xy = np.c_[(cont[:, 1] + C0 + 0.5) * dx, (cont[:, 0] + R0 + 0.5) * dy]
        f = fit_feature(xy)
        if f is None:
            continue
        f.update(depth=d, area=area * dx * dy, outline=xy)
        (feats if 0 < f["b"] and f["rms_e"] <= MAX_ELLIPSE_RMS * f["b"] else rejected).append(f)
    return segmentation.find_boundaries(labels, mode="inner"), feats, rejected


def detect_canny(z, dx, dy):
    img = -z if FEATURE_IS_LOW else z
    edges = feature.canny(img, sigma=CANNY_SIGMA, low_threshold=CANNY_LOW,
                          high_threshold=CANNY_HIGH, use_quantiles=True)
    closed = morphology.binary_closing(edges, morphology.disk(CLOSE_RADIUS))
    filled = ndimage.binary_fill_holes(closed)
    labels = measure.label(filled)

    feats, rejected = [], []
    ny, nx = z.shape
    for reg in measure.regionprops(labels, intensity_image=z):
        r0, c0, r1, c1 = reg.bbox
        if reg.area < MIN_AREA_PX or r0 == 0 or c0 == 0 or r1 == ny or c1 == nx:
            continue
        ring = morphology.binary_dilation(reg.image, morphology.disk(3)) ^ reg.image
        sub = z[max(r0 - 3, 0):r1 + 3, max(c0 - 3, 0):c1 + 3]
        pad = np.pad(ring, ((r0 - max(r0 - 3, 0), min(r1 + 3, ny) - r1),
                            (c0 - max(c0 - 3, 0), min(c1 + 3, nx) - c1)))
        inner = np.pad(reg.image, ((r0 - max(r0 - 3, 0), min(r1 + 3, ny) - r1),
                                   (c0 - max(c0 - 3, 0), min(c1 + 3, nx) - c1)))
        if not inner.any() or not pad.any():
            continue
        contrast = sub[inner].mean() - sub[pad].mean()
        if (contrast > 0) == FEATURE_IS_LOW:
            continue
        cont = max(measure.find_contours(np.pad(reg.image, 1).astype(float), 0.5), key=len)
        xy = np.c_[(cont[:, 1] - 1 + c0 + 0.5) * dx, (cont[:, 0] - 1 + r0 + 0.5) * dy]
        f = fit_feature(xy)
        if f is None:
            continue
        f.update(depth=abs(contrast), area=reg.area * dx * dy, outline=xy)
        (feats if f["rms_e"] <= MAX_ELLIPSE_RMS * f["b"] and f["b"] > 0 else rejected).append(f)
    return edges, feats, rejected


def lattice_power(P, thetas, ks):
    """|sum_j exp(2πi k v_j)|^2 / N^2 for every (theta, k); v = distance across the track."""
    out = np.empty((len(thetas), len(ks)))
    for i, th in enumerate(thetas):
        v = P @ np.array([-np.sin(th), np.cos(th)])
        out[i] = np.abs(np.exp(2j * np.pi * np.outer(ks, v)).sum(1)) ** 2 / len(v) ** 2
    return out


def group_tracks(feats):
    """
    Assign pits to tracks by finding the set of equally spaced parallel lines
    (angle theta, pitch p) that the centres line up on best: maximise the
    'periodogram' |sum exp(2πi v/p)|^2 of the across-track coordinates v.
    Missing pits and tracks don't matter; each pit gets an integer track index.
    """
    P = np.array([[f["x"], f["y"]] for f in feats])
    th = np.array([f["theta"] for f in feats])
    w = np.clip(np.array([f["a"] / f["b"] for f in feats]) - 1, 0.05, None)
    th0 = 0.5 * np.arctan2(np.sum(w * np.sin(2 * th)), np.sum(w * np.cos(2 * th)))
    width = np.median([2 * f["b"] for f in feats])

    pmin, pmax = PITCH_RANGE if PITCH_RANGE else (1.1 * width, 6 * width)
    half = min(TRACK_ANGLE_SEARCH, 90.0)
    thetas = th0 + np.deg2rad(np.arange(-half, half if half >= 90 else half + 1e-9, 0.5))
    ks = np.linspace(1 / pmax, 1 / pmin, 400)
    S = lattice_power(P, thetas, ks)
    i, j = np.unravel_index(np.argmax(S), S.shape)
    for m in (3, 2):
        kk = ks[j] / m
        if kk >= ks[0] and lattice_power(P, [thetas[i]], [kk])[0, 0] > 0.5 * S[i, j]:
            j = np.argmin(np.abs(ks - kk))
            break
    th_f = thetas[i] + np.deg2rad(np.linspace(-0.5, 0.5, 51))
    k_f = ks[j] * np.linspace(0.97, 1.03, 241)
    Sf = lattice_power(P, th_f, k_f)
    i, j = np.unravel_index(np.argmax(Sf), Sf.shape)
    track_th, k0 = th_f[i], k_f[j]

    t = np.array([np.cos(track_th), np.sin(track_th)])
    n = np.array([-t[1], t[0]])
    u, v = P @ t, P @ n
    phase = np.angle(np.exp(2j * np.pi * k0 * v).sum()) / (2 * np.pi * k0)
    track_id = np.round((v - phase) * k0).astype(int)
    return dict(theta=track_th, theta_pits=th0, pitch=1 / k0, t=t, n=n, u=u, v=v,
                id=track_id, phase=phase, power=Sf[i, j], scan=(thetas, ks, S))


def _hull_outline(pts, step):
    """Convex hull of points, resampled along its perimeter every `step` µm."""
    from scipy.spatial import ConvexHull
    h = pts[ConvexHull(pts).vertices]
    h = np.vstack([h, h[:1]])
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(h, axis=0).T))]
    s_new = np.arange(0, seg[-1], step)
    return np.c_[np.interp(s_new, seg, h[:, 0]), np.interp(s_new, seg, h[:, 1])]


def merge_split(feats, G, dx, dy, gap=None):
    """
    Merge features that are one pit cut in two: same track, along-track gap between
    their outlines < `gap`, centres within half a pit width across the track.
    The merged outline is the convex hull of both outlines (bridges the cut),
    refitted with an ellipse.  Returns (features, number of merges).
    """
    gap = MERGE_GAP if gap is None else gap
    if not gap or len(feats) < 2:
        return feats, 0
    t = G["t"]
    width = np.median([2 * f["b"] for f in feats])
    lo = np.array([(f["outline"] @ t).min() for f in feats])
    hi = np.array([(f["outline"] @ t).max() for f in feats])
    out, n_merged = [], 0
    for k in np.unique(G["id"]):
        idx = np.where(G["id"] == k)[0]
        idx = idx[np.argsort(G["u"][idx])]
        groups = [[idx[0]]]
        for j in idx[1:]:
            prev = groups[-1]
            end = max(hi[i] for i in prev)
            if lo[j] - end < gap and abs(G["v"][j] - np.mean(G["v"][prev])) < 0.5 * width:
                prev.append(j)
            else:
                groups.append([j])
        for grp in groups:
            if len(grp) == 1:
                out.append(feats[grp[0]])
                continue
            pts = np.vstack([feats[i]["outline"] for i in grp])
            outline = _hull_outline(pts, 0.5 * min(dx, dy))
            f = fit_feature(outline)
            if f is None:
                out.extend(feats[i] for i in grp)
                continue
            f.update(depth=max(feats[i]["depth"] for i in grp),
                     area=sum(feats[i]["area"] for i in grp), outline=outline, merged=len(grp))
            out.append(f)
            n_merged += len(grp) - 1
    return out, n_merged


def fit_track(u, v):
    """Quadratic fit v = a + b u + c u^2 -> curvature, radius and their uncertainties."""
    u0 = u.mean()
    if len(u) >= 4:
        coef, cov = np.polyfit(u - u0, v, 2, cov=True)
        c, b, a = coef
        sc, sb = np.sqrt(cov[0, 0]), np.sqrt(cov[1, 1])
        kappa = 2 * c / (1 + b ** 2) ** 1.5
        s_kappa = 2 * sc / (1 + b ** 2) ** 1.5
    else:
        coef = np.polyfit(u - u0, v, 2)
        c, b, a = coef
        kappa, s_kappa = 2 * c / (1 + b ** 2) ** 1.5, np.nan
    line = np.polyfit(u - u0, v, 1)
    rms_line = np.sqrt(np.mean((v - np.polyval(line, u - u0)) ** 2))
    return dict(u0=u0, coef=coef, kappa=kappa, s_kappa=s_kappa, rms_line=rms_line,
                line=line, n=len(u), length=np.ptp(u))


def main(path=None, z=None, dx=None, dy=None, label="", show=True):
    """
    Run detection + track fitting.  Either give `path` (the file is loaded and
    levelled here) or a ready image `z` with pixel sizes dx, dy [µm] (e.g. the
    output of analysis.filter).  Returns a dict with the features and tracks.
    """
    path = Path(path) if path is not None else Path(__file__).parents[1] / FILENAME
    if z is None:
        z, dx, dy = load_height(path, CHANNEL, DIRECTION)
        z = robust_level(z, FEATURE_IS_LOW)
    ny, nx = z.shape
    edges, feats, rejected = detect(z, dx, dy)
    print(f"\n=== track: {path.name} {label}  {nx}x{ny} px, {nx * dx:.2f} x {ny * dy:.2f} µm")
    print(f"Method: {METHOD}   Features accepted: {len(feats)}   rejected (poor ellipse fit): {len(rejected)}")
    if len(feats) < 3:
        print("Too few features found; adjust CANNY_* / MIN_AREA_PX.")
        return None

    G = group_tracks(feats)
    feats, n_merged = merge_split(feats, G, dx, dy)
    if n_merged:
        print(f"Merged {n_merged} split features (along-track gap < {MERGE_GAP * 1e3:.0f} nm) "
              f"-> {len(feats)} features")
        G = group_tracks(feats)
    track_th, t, nvec, u, v, tid = G["theta"], G["t"], G["n"], G["u"], G["v"], G["id"]
    resid = v - (G["phase"] + tid * G["pitch"])
    if len(np.unique(tid)) > 2:
        (pitch_fit, _), cov = np.polyfit(tid, v, 1, cov=True)
        pitch_err = np.sqrt(cov[0, 0])
    else:
        pitch_fit, pitch_err = G["pitch"], np.nan
    print(f"Track direction: {np.rad2deg(track_th):+.2f}° from X*   "
          f"(pit long axes: {np.rad2deg(G['theta_pits']):+.2f}°)")
    print(f"Track pitch: {pitch_fit * 1e3:.0f} ± {pitch_err * 1e3:.0f} nm   "
          f"(lattice score {G['power']:.2f}, 1 = perfect)")
    print(f"Across-track scatter of pit centres: {resid.std() * 1e3:.0f} nm RMS")

    A = np.array([2 * f["a"] for f in feats]) * 1e3
    B = np.array([2 * f["b"] for f in feats]) * 1e3
    print(f"Pit length (major axis): median {np.median(A):.0f} nm, range {A.min():.0f}-{A.max():.0f} nm")
    print(f"Pit width  (minor axis): {B.mean():.0f} ± {B.std():.0f} nm")
    print(f"Ellipse fit RMS: median {np.median([f['rms_e'] for f in feats]) * 1e3:.1f} nm, "
          f"circle fit RMS: median {np.median([f['rms_c'] for f in feats]) * 1e3:.1f} nm")

    tracks = []
    print(f"\n{'track':>5} {'n':>3} {'v [µm]':>8} {'len [µm]':>8} {'line rms [nm]':>13} "
          f"{'curvature [1/mm]':>18} {'R':>16}")
    for k in np.unique(tid):
        m = tid == k
        if m.sum() < MIN_PER_TRACK:
            continue
        tr = fit_track(u[m], v[m])
        tr.update(id=k, mask=m, v_mean=v[m].mean())
        tracks.append(tr)
        kap, sk = tr["kappa"] * 1e3, tr["s_kappa"] * 1e3
        if np.isfinite(sk) and abs(kap) < 2 * sk:
            rtxt = f"> {1 / (abs(kap) + 2 * sk):.2f} mm (2σ)"
        else:
            rtxt = f"{1 / kap:+.2f} mm" if kap else "inf"
        print(f"{k:>5} {tr['n']:>3} {tr['v_mean']:>8.3f} {tr['length']:>8.2f} "
              f"{tr['rms_line'] * 1e3:>13.1f} {kap:>9.2f} ± {sk:<6.2f} {rtxt:>16}")

    ext = [0, nx * dx, 0, ny * dy]
    lo, hi = np.percentile(z, [1, 99])
    fig, ax = plt.subplots(2, 2, figsize=(13, 11.5), layout="constrained")
    fig.suptitle(f"{path.name} {label} |  {METHOD}: {len(feats)} features, {len(tracks)} tracks, "
                 f"track direction {np.rad2deg(track_th):+.1f}°, pitch {pitch_fit * 1e3:.0f} nm", fontsize=11)
    cmap = plt.get_cmap("tab10")

    a = ax[0, 0]
    a.imshow(z, origin="lower", extent=ext, cmap="gray", vmin=lo, vmax=hi)
    ey, ex = np.nonzero(edges)
    a.plot((ex + 0.5) * dx, (ey + 0.5) * dy, ",", color="lime")
    a.set_title(f"Watershed basins (σ = {WS_SIGMA} px)" if METHOD == "watershed"
                else f"Canny edges (σ = {CANNY_SIGMA} px)", fontsize=10)

    a = ax[0, 1]
    a.imshow(z, origin="lower", extent=ext, cmap="afmhot", vmin=lo, vmax=hi)
    for f in rejected:
        a.plot(*f["outline"].T, color="0.6", lw=0.6)
    for f, k in zip(feats, tid):
        col = cmap(k % 10)
        a.add_patch(Ellipse((f["x"], f["y"]), 2 * f["a"], 2 * f["b"], angle=np.rad2deg(f["theta"]),
                            fill=False, ec=col, lw=1.2))
        a.add_patch(Circle((f["cx"], f["cy"]), f["r"], fill=False, ec="w", lw=0.5, ls=":"))
        a.plot(f["x"], f["y"], "+", color=col, ms=5)
    a.set_title("Ellipse fits (colour = track), circle fits (dotted), rejected (grey)", fontsize=10)

    a = ax[1, 0]
    a.imshow(z, origin="lower", extent=ext, cmap="afmhot", vmin=lo, vmax=hi, alpha=0.6)
    for tr in tracks:
        col = cmap(tr["id"] % 10)
        m = tr["mask"]
        a.plot(np.array([f["x"] for f, mm in zip(feats, m) if mm]),
               np.array([f["y"] for f, mm in zip(feats, m) if mm]), "o", color=col, ms=4)
        uu = tr["u0"] + np.linspace(-0.6, 0.6, 200) * (tr["length"] + 2)
        vv = np.polyval(tr["coef"], uu - tr["u0"])
        xy = np.outer(uu, t) + np.outer(vv, nvec)
        a.plot(xy[:, 0], xy[:, 1], "-", color=col, lw=1)
    a.set_xlim(ext[:2]); a.set_ylim(ext[2:])
    a.set_title("Track fits through pit centres", fontsize=10)

    for a in (ax[0, 0], ax[0, 1], ax[1, 0]):
        a.set_xlabel("X* [µm]"); a.set_ylabel("Y* [µm]")

    a = ax[1, 1]
    a.hist(A, bins=30, color="tab:blue", alpha=0.7, label="length (major axis)")
    a.hist(B, bins=30, color="tab:orange", alpha=0.7, label="width (minor axis)")
    a.set_xlabel("size [nm]"); a.set_ylabel("count")
    a.set_title("Pit size distribution (from ellipse fits)", fontsize=10)
    a.legend(fontsize=8); a.grid(alpha=0.3)

    if SAVE_FIG:
        fig.savefig(path.with_name(path.stem + "_tracks.png"), dpi=200)
    if show:
        plt.show()
    return dict(features=feats, rejected=rejected, tracks=tracks, grouping=G,
                pitch=pitch_fit, pitch_err=pitch_err, figure=fig)


if __name__ == "__main__":
    main()
