"""Plot every channel of a Nanosurf .nid file with line profiles."""
import re
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

FILENAME = "Data/BR/br5m.nid"
PROFILE_LINE = None
LEVEL_Z = "plane"
SAVE_FIGS = False

UNIT_SCALE = {"m": (1e6, "µm"), "V": (1, "V"), "°": (1, "°"), "A": (1e9, "nA"), "N": (1e9, "nN")}
Z_SCALE = {"m": (1e9, "nm")}


def parse_header(text):
    """Return {section_name: {key: value}} from the INI-style .nid header."""
    sections, current = {}, None
    for line in text.splitlines():
        line = line.strip()
        m = re.match(r"^\[(.+)\]$", line)
        if m:
            current = sections.setdefault(m.group(1), {})
        elif current is not None and "=" in line:
            k, v = line.split("=", 1)
            current[k.strip()] = v.strip()
    return sections


def read_nid(path):
    raw = Path(path).read_bytes()
    split = raw.find(b"#!")
    header = parse_header(raw[:split].decode("utf-8", errors="replace"))
    data = raw[split + 2:]

    ds = header["DataSet"]
    group_names = {int(k[2]): v for k, v in ds.items() if re.fullmatch(r"Gr\d+-Name", k)}
    chan_keys = [(k, v) for k, v in ds.items() if re.fullmatch(r"Gr\d+-Ch\d+", k)]

    channels, offset = [], 0
    for key, sec_name in chan_keys:
        sec = header[sec_name]
        pts, lines = int(sec["Points"]), int(sec["Lines"])
        bits = int(sec["SaveBits"])
        dtype = {16: "<i2", 32: "<i4"}[bits] if sec.get("SaveSign", "Signed") == "Signed" \
            else {16: "<u2", 32: "<u4"}[bits]
        n = pts * lines
        arr = np.frombuffer(data, dtype=dtype, count=n, offset=offset).astype(float)
        offset += n * bits // 8

        rng, vmin = float(sec["Dim2Range"]), float(sec["Dim2Min"])
        if sec.get("SaveSign", "Signed") == "Signed":
            arr = vmin + rng * (arr + 2 ** (bits - 1)) / 2 ** bits
        else:
            arr = vmin + rng * arr / 2 ** bits
        img = arr.reshape(lines, pts)

        channels.append({
            "group": group_names[int(key[2])],
            "name": sec["Dim2Name"],
            "unit": sec["Dim2Unit"],
            "x_name": sec["Dim0Name"], "x_unit": sec["Dim0Unit"],
            "x_min": float(sec["Dim0Min"]), "x_range": float(sec["Dim0Range"]),
            "y_name": sec["Dim1Name"], "y_unit": sec["Dim1Unit"],
            "y_min": float(sec["Dim1Min"]), "y_range": float(sec["Dim1Range"]),
            "data": img,
        })
    if offset != len(data):
        print(f"Warning: read {offset} bytes of data but file has {len(data)}")
    return header, channels


def level(img, mode):
    if mode == "plane":
        return plane_level(img)
    if mode == "line":
        x = np.arange(img.shape[1])
        out = img.copy()
        for i, row in enumerate(img):
            out[i] = row - np.polyval(np.polyfit(x, row, 1), x)
        return out
    return img


def plane_level(img):
    ny, nx = img.shape
    yy, xx = np.mgrid[:ny, :nx]
    ok = np.isfinite(img)
    A = np.c_[xx[ok], yy[ok], np.ones(ok.sum())]
    coef, *_ = np.linalg.lstsq(A, img[ok], rcond=None)
    return img - (coef[0] * xx + coef[1] * yy + coef[2])


def value_scale(ch):
    if ch["unit"] == "m":
        return Z_SCALE["m"]
    return UNIT_SCALE.get(ch["unit"], (1, ch["unit"]))


def main(path=None, show=True):
    path = Path(path) if path is not None else Path(__file__).parents[1] / FILENAME
    header, channels = read_nid(path)
    info = header.get("DataSet-Info", {})
    title = f"{path.name}  |  {info.get('Op. mode', '')}  |  {info.get('Image size', '')}  " \
            f"|  {info.get('Date', '')} {info.get('Time', '')}"

    groups = list(dict.fromkeys(c["group"] for c in channels))
    names = list(dict.fromkeys(c["name"] for c in channels))

    fig, axes = plt.subplots(len(groups), len(names), figsize=(3.6 * len(names), 3.0 * len(groups) + 0.6),
                             squeeze=False, sharex=True, sharey=True, layout="constrained")
    for ch in channels:
        r, c = groups.index(ch["group"]), names.index(ch["name"])
        ax = axes[r, c]
        img = ch["data"]
        if ch["unit"] == "m":
            img = level(img, LEVEL_Z)
        vs, vu = value_scale(ch)
        xs, xu = UNIT_SCALE.get(ch["x_unit"], (1, ch["x_unit"]))
        ys, yu = UNIT_SCALE.get(ch["y_unit"], (1, ch["y_unit"]))
        extent = [ch["x_min"] * xs, (ch["x_min"] + ch["x_range"]) * xs,
                  ch["y_min"] * ys, (ch["y_min"] + ch["y_range"]) * ys]
        lo, hi = np.nanpercentile(img * vs, [1, 99])
        im = ax.imshow(img * vs, origin="lower", extent=extent, cmap="afmhot",
                       vmin=lo, vmax=hi, aspect="equal")
        cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
        cb.set_label(vu, fontsize=9)
        cb.ax.tick_params(labelsize=8)
        ax.tick_params(labelsize=8)
        ax.set_title(f"{ch['name']}\n{ch['group']}", fontsize=10)
        if r == len(groups) - 1:
            ax.set_xlabel(f"{ch['x_name']} [{xu}]", fontsize=9)
        if c == 0:
            ax.set_ylabel(f"{ch['y_name']} [{yu}]", fontsize=9)
    fig.suptitle(title, fontsize=11)
    if SAVE_FIGS:
        fig.savefig(path.with_name(path.stem + "_images.png"), dpi=200)

    fig2, axes2 = plt.subplots(len(names), 1, figsize=(9, 1.9 * len(names) + 0.8),
                               squeeze=False, sharex=True, layout="constrained")
    line = None
    for ch in channels:
        ax = axes2[names.index(ch["name"]), 0]
        img = ch["data"]
        if ch["unit"] == "m":
            img = level(img, LEVEL_Z)
        line = img.shape[0] // 2 if PROFILE_LINE is None else PROFILE_LINE
        vs, vu = value_scale(ch)
        xs, xu = UNIT_SCALE.get(ch["x_unit"], (1, ch["x_unit"]))
        x = (ch["x_min"] + np.linspace(0, ch["x_range"], img.shape[1])) * xs
        ax.plot(x, img[line] * vs, lw=1, label=ch["group"])
        ax.set_ylabel(f"{ch['name']}\n[{vu}]", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.3)
    axes2[-1, 0].set_xlabel(f"{channels[0]['x_name']} [{xu}]", fontsize=9)
    handles, labels = axes2[0, 0].get_legend_handles_labels()
    fig2.legend(handles, labels, loc="outside lower center", ncols=len(groups), fontsize=8, frameon=False)
    fig2.suptitle(f"{title}\nprofile along line {line}", fontsize=11)
    if SAVE_FIGS:
        fig2.savefig(path.with_name(path.stem + "_profiles.png"), dpi=200)

    if show:
        plt.show()


if __name__ == "__main__":
    main()
