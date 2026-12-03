"""Load height images and apply levelling, denoising and contrast enhancement."""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from skimage import exposure, transform

from analysis.view import read_nid, plane_level


def load_height(path, channel="Z-Axis", direction="Scan forward"):
    _, channels = read_nid(path)
    get = lambda d: next(c for c in channels if c["name"] == channel and c["group"] == d)
    ch = get("Scan forward" if direction == "average" else direction)
    ny, nx = ch["data"].shape
    dx, dy = ch["x_range"] / nx * 1e6, ch["y_range"] / ny * 1e6
    if direction != "average":
        return ch["data"] * 1e9, dx, dy
    z, lag = align_average(ch["data"] * 1e9, get("Scan backward")["data"] * 1e9)
    print(f"forward/backward lag: {lag:+.2f} px = {lag * dx * 1e3:+.0f} nm  "
          f"({abs(int(np.ceil(abs(lag))))} columns cropped)")
    return z, dx, dy


def scan_lag(zf, zb):
    a, b = robust_level(zf), robust_level(zb)
    n = a.shape[1]
    lags = []
    for x, y in zip(a, b):
        c = np.correlate(x - x.mean(), y - y.mean(), "full")
        k = int(np.argmax(c))
        if 0 < k < len(c) - 1:
            den = c[k - 1] - 2 * c[k] + c[k + 1]
            k = k + (0.5 * (c[k - 1] - c[k + 1]) / den if den != 0 else 0)
        lags.append(k - (n - 1))
    return float(np.median(lags))


def align_average(zf, zb):
    lag = scan_lag(zf, zb)
    zb_s = ndimage.shift(zb, (0, lag), order=1, mode="nearest")
    m = int(np.ceil(abs(lag)))
    cols = slice(m, None) if lag > 0 else slice(0, zf.shape[1] - m if m else None)
    return 0.5 * (zf[:, cols] - np.median(zf[:, cols], 1, keepdims=True)
                  + zb_s[:, cols] - np.median(zb_s[:, cols], 1, keepdims=True)), lag


def robust_level(z, feature_is_low=True, n_iter=3):
    z = plane_level(z)
    mask = np.ones_like(z, bool)
    for _ in range(n_iter):
        rows = np.array([np.median(r[m]) if m.any() else np.median(r) for r, m in zip(z, mask)])
        z = z - rows[:, None]
        z = z - np.median(z[mask])
        dev = -z if feature_is_low else z
        mask = dev < 2.5 * 1.4826 * np.median(np.abs(z[mask]))
    return z


def level(z, dx, dy, feature_is_low=True):
    return robust_level(z, feature_is_low)


def lowpass(z, dx, dy, cutoff_nm=80.0, axis="y", order=2):
    ny, nx = z.shape
    zp = np.pad(z, ((ny // 2, ny // 2), (nx // 2, nx // 2)), mode="reflect")
    Ny, Nx = zp.shape
    kx = np.fft.fftfreq(Nx, dx * 1e3)[None, :]
    ky = np.fft.fftfreq(Ny, dy * 1e3)[:, None]
    kc = 1.0 / cutoff_nm
    k = {"y": np.abs(ky) + 0 * kx, "x": np.abs(kx) + 0 * ky, "both": np.hypot(kx, ky)}[axis]
    H = 1.0 / (1.0 + (k / kc) ** (2 * order))
    out = np.real(np.fft.ifft2(np.fft.fft2(zp) * H))
    return out[ny // 2: ny // 2 + ny, nx // 2: nx // 2 + nx]


def smooth_slow_axis(z, dx, dy, sigma_nm=20.0):
    return ndimage.gaussian_filter1d(z, sigma_nm / (dy * 1e3), axis=0, mode="nearest")


def median(z, dx, dy, size=(3, 1)):
    return ndimage.median_filter(z, size=size, mode="nearest")


def stretch(z, dx, dy, low=1.0, high=99.0, gamma=1.5, dark_features=True):

    lo, hi = np.percentile(z, [low, high])
    n = np.clip((z - lo) / (hi - lo), 0, 1)
    return n ** gamma if dark_features else 1 - (1 - n) ** gamma


def clahe(z, dx, dy, clip=0.01, tile_um=None):
    """Contrast-limited adaptive histogram equalisation (local contrast; evens out
    background variations). tile_um = tile size in µm (default 1/8 of the image)."""
    lo, hi = np.percentile(z, [0.5, 99.5])
    n = np.clip((z - lo) / (hi - lo), 0, 1)
    ks = None if tile_um is None else max(8, int(tile_um / dx))
    return exposure.equalize_adapthist(n, kernel_size=ks, clip_limit=clip)


def local_contrast(z, dx, dy, tile_um=5.0, pct=95.0, feature_is_low=True):
    """
    Divide by the local pit depth so every pit has depth ~1 wherever it is in the image.
    (Pit contrast often fades across a scan - tip wear, feedback, drift - and a single
    global threshold then misses the shallow region.)
    The local depth is the `pct` percentile of the depth in tiles of `tile_um` µm
    (each tile should hold several pits), bilinearly interpolated and smoothed.
    Input must be levelled (land ~ 0). Output: land ~ 0, pits ~ -1 (dimensionless).
    """
    depth = -z if feature_is_low else z
    ny, nx = z.shape
    ty, tx = max(8, int(round(tile_um / dy))), max(8, int(round(tile_um / dx)))
    nby, nbx = max(1, ny // ty), max(1, nx // tx)
    env = np.empty((nby, nbx))
    for i in range(nby):
        for j in range(nbx):
            blk = depth[i * ny // nby:(i + 1) * ny // nby, j * nx // nbx:(j + 1) * nx // nbx]
            env[i, j] = np.percentile(blk, pct)
    env = np.maximum(env, 0.2 * np.median(env))
    env = transform.resize(env, z.shape, order=1, mode="edge", anti_aliasing=False)
    env = ndimage.gaussian_filter(env, (ty / 2, tx / 2), mode="nearest")
    return z / env


FILTERS = dict(level=level, lowpass=lowpass, smooth_slow_axis=smooth_slow_axis,
               median=median, stretch=stretch, clahe=clahe, local_contrast=local_contrast)
ENHANCE = {"stretch", "clahe", "local_contrast"}

PRESETS = {
    "BR":  [("level", {}),
            ("lowpass", dict(cutoff_nm=80, axis="y")),
            ("stretch", dict(gamma=1.5))],
    "CD":  [("level", {}),
            ("local_contrast", dict(tile_um=5))],
    "CDR": [("level", {})],
}
DEFAULT = [("level", {})]


def preset_for(path):
    """Preset of the nearest parent folder that has one (Data/BR/5scan/x.nid -> "BR")."""
    for parent in Path(path).parents:
        if parent.name in PRESETS:
            return PRESETS[parent.name]
    return DEFAULT


def run(z, dx, dy, steps):
    """
    Apply `steps` = [(name, {options}), ...] in order.
    Returns dict:
      stages   : [(label, image), ...] starting with the raw (plane-levelled) image
      height   : last image still in nm (after denoising, before any enhancement)
      enhanced : final image (same as height if there is no enhancement step)
    """
    stages = [("raw (plane levelled)", plane_level(z))]
    cur, height = z, None
    for name, opts in steps:
        cur = FILTERS[name](cur, dx, dy, **opts)
        if name in ENHANCE and height is None:
            height = stages[-1][1]
        label = name + ("" if not opts else " (" + ", ".join(f"{k}={v}" for k, v in opts.items()) + ")")
        stages.append((label, cur))
    if height is None:
        height = cur
    return dict(stages=stages, height=height, enhanced=cur, dx=dx, dy=dy)


def spectra(z, dx, dy):
    """Mean power spectra along X (rows) and along Y (columns)."""
    zz = z - z.mean()
    px = np.mean(np.abs(np.fft.rfft(zz * np.hanning(z.shape[1]), axis=1)) ** 2, axis=0)
    py = np.mean(np.abs(np.fft.rfft(zz.T * np.hanning(z.shape[0]), axis=1)) ** 2, axis=0)
    return (np.fft.rfftfreq(z.shape[1], dx), px / px[1:].max()), \
           (np.fft.rfftfreq(z.shape[0], dy), py / py[1:].max())


def plot(result, title="", zoom=1 / 3, show=True):
    """Stages side by side: full image, centre zoom, and X / Y spectra."""
    stages, dx, dy = result["stages"], result["dx"], result["dy"]
    n = len(stages)
    fig, ax = plt.subplots(3, n, figsize=(3.6 * n, 10), layout="constrained", squeeze=False)
    fig.suptitle(f"Filters  |  {title}", fontsize=11)
    ny, nx = stages[0][1].shape
    hy, hx = int(ny * zoom / 2), int(nx * zoom / 2)
    cy, cx = ny // 2, nx // 2
    for i, (label, img) in enumerate(stages):
        lo, hi = np.percentile(img, [1, 99])
        ax[0, i].imshow(img, origin="lower", cmap="afmhot", vmin=lo, vmax=hi,
                        extent=[0, nx * dx, 0, ny * dy])
        ax[0, i].set_title(label, fontsize=9)
        ax[0, i].add_patch(plt.Rectangle(((cx - hx) * dx, (cy - hy) * dy), 2 * hx * dx, 2 * hy * dy,
                                         fill=False, ec="cyan", lw=0.8))
        sub = img[cy - hy:cy + hy, cx - hx:cx + hx]
        ax[1, i].imshow(sub, origin="lower", cmap="gray", vmin=lo, vmax=hi,
                        extent=[(cx - hx) * dx, (cx + hx) * dx, (cy - hy) * dy, (cy + hy) * dy])
        ax[1, i].set_title("centre zoom", fontsize=9)
        (kx, px), (ky, py) = spectra(img, dx, dy)
        ax[2, i].semilogy(kx[1:], px[1:], lw=1, label="along X (fast)")
        ax[2, i].semilogy(ky[1:], py[1:], lw=1, label="along Y (slow)")
        ax[2, i].set_xlabel("spatial frequency [1/µm]", fontsize=8)
        ax[2, i].set_ylim(1e-6, 2)
        ax[2, i].grid(alpha=0.3)
        for a in ax[:2, i]:
            a.tick_params(labelsize=7)
        ax[2, i].tick_params(labelsize=7)
    ax[2, 0].set_ylabel("normalised power", fontsize=8)
    ax[2, 0].legend(fontsize=7)
    ax[0, 0].set_ylabel("Y* [µm]"); ax[1, 0].set_ylabel("Y* [µm]")
    if show:
        plt.show()
    return fig
