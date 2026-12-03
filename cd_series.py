"""CD scan series: pitch, pit depth, EFM run-length bins, information content and manufacturing limit, pooled over the calibration scans."""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from analysis import information, run_quality, series, CD_grouping as cdg, manufacturing as mfg

FOLDER = "Data/CD/cal_trials"
EXCLUDE = ["cd3m", "cd3m2"]
DEPTH_EXCLUDE = ["cd50m"]
DIRECTION = "average"
TRACK_INPUT = "enhanced"
METHOD = "watershed"
PITCH_NOMINAL = 1.6
LENGTH = "edgefit"
MODE = "fit"
MATCH_TOL = 0.3
MANUFACTURING = True
SHOW = True


def scan_size(path):
    s = "".join(ch for ch in path.stem.replace("cd", "").split("m")[0] if ch.isdigit())
    return int(s) if s else 0


def lengths(features, t, z, dx, dy):
    return cdg.pit_lengths(features, t, LENGTH, z, dx, dy)[0]


def main():
    files = sorted((p for p in Path(__file__).parent.joinpath(FOLDER).glob("*.nid") if p.stem not in EXCLUDE),
                   key=lambda p: (scan_size(p), p.stem))
    rows = []
    for p in files:
        r = series.process(p, METHOD, TRACK_INPUT, DIRECTION)
        t = r["tr"]["grouping"]["t"]
        with series.quiet():
            r["L"], r["sL"] = cdg.pit_lengths(r["tr"]["features"], t, LENGTH, r["res"]["height"], r["dx"], r["dy"])
        if MANUFACTURING:
            r["fb"] = series.direction_lengths(p, t, r["steps"], METHOD, TRACK_INPUT, lengths)
        rows.append(r)
    names = [f"{r['name']}\n({r['dx'] * 1e3:.0f} nm/px)" for r in rows]

    pitch = series.pitch_summary(rows, PITCH_NOMINAL, f"({DIRECTION}, {METHOD} on {TRACK_INPUT})")
    depth = series.depth_summary(rows, exclude=DEPTH_EXCLUDE)

    order = sorted(range(len(rows)), key=lambda i: -len(rows[i]["L"]))
    L, sL, grp = [], [], []
    for i in order:
        r = rows[i]
        ok = np.isfinite(r["L"])
        L.append(r["L"][ok]); sL.append(r["sL"][ok]); grp.append(np.full(ok.sum(), i))
    img0 = rows[order[0]]
    pits0 = [f for f, o in zip(img0["tr"]["features"], np.isfinite(img0["L"])) if o]
    L, sL, grp = np.concatenate(L), np.concatenate(sL), np.concatenate(grp)
    print(f"\nPits: {sum(len(r['L']) for r in rows)}, length measured ({LENGTH}): {len(L)}")
    cdg.LENGTH, cdg.MODE = LENGTH, MODE
    m = cdg.fit(L, MODE, sL)
    a = cdg.assign(L, m)
    cdg.report(L, m, a)

    series.plot_summary(rows, pitch, depth, L, grp, PITCH_NOMINAL,
                        title=f"CD series {FOLDER}  |  pitch, depth, lengths", xlabels=names)
    cdg.plot(L, m, a, pits0, img0["res"]["height"], img0["dx"], img0["dy"],
             title=f"{len(rows)} scans pooled (image: {img0['name']})")

    man = None
    if MANUFACTURING:
        pairs = [mfg.match_fb(r["fb"]["fwd"], r["fb"]["bwd"], r["fb"]["lag"], tol=MATCH_TOL) for r in rows]
        Lf = np.concatenate([q[0] for q in pairs]); Lb = np.concatenate([q[1] for q in pairs])
        man = mfg.run(L, m, a, Lf, Lb, floor_L=depth["sigma_L_floor"], code=mfg.CD_CODE)
        mfg.report(man)
        mfg.plot(L, man, title=f"{len(rows)} CD scans, {FOLDER}, {LENGTH}")
    quality = run_quality.analyse(L, m, a, cdg.RUNS, "EFM (CD)")
    run_quality.report(quality)
    run_quality.plot(L, quality, title=f"{len(rows)} scans, {FOLDER}, {LENGTH}")

    info = information.analyse(a, "EFM (CD)")
    information.report(info)

    sLf = depth["sigma_L_floor"]
    inl = a["P_out"] <= 0.5
    l_meas = series.slope_meas(sLf, a["n"][inl])
    fb = cdg.F_BIT * 1e-6
    series.uncertainty_table([
        ("track pitch", pitch["mean"] * 1e3, pitch["se"] * 1e3, pitch["meas"] * 1e3, "nm"),
        ("pit depth", depth["mean"], depth["se_eff"], depth["sigma_z"], "nm"),
        ("channel bit l", m["l"] * 1e3, m["se_l"] * 1e3, l_meas * 1e3, "nm"),
        ("scanning speed v = l·f", m["l"] * fb, m["se_l"] * fb, l_meas * fb, "m/s"),
        ("3T centre", m["mu3"] * 1e3, m["se_mu3"] * 1e3, sLf * 1e3, "nm"),
        ("info per run H", info["H"], info["s_H_stat"], info["s_H_meas"], "bits/run"),
        ("mean run length E", info["E"], info["s_E_stat"], info["s_E_meas"], "T/run"),
        ("info per channel bit H/E", info["R"], info["s_R_stat"], info["s_R_meas"], "bits/T"),
    ], title=f"CD summary ({len(rows)} scans)")
    lm = series.slope_meas(sLf, a["n"][inl])
    steps = run_quality.steps(quality, m["l"], m["se_l"], lm, sLf, expect_min=3, expect_span=8, alt_min=2, alt_span=6)
    if man is not None:
        ul = man["ul_mfg"] if man["sigma_mfg"] is None else None
        print(f"{'manufacturing σ_mfg':>26}  " + (f"< {ul * man['scale'] * 1e3:.1f} nm (95 %, measurement noise "
              f"already subtracted)" if ul is not None else
              f"{man['sigma_mfg'] * man['scale'] * 1e3:.1f} ± {man['se_sigma_mfg'] * man['scale'] * 1e3:.1f} nm"))
    if SHOW:
        plt.show()
    return dict(rows=rows, pitch=pitch, depth=depth, lengths=L, model=m, assignment=a, information=info, quality=quality, steps=steps, manufacturing=man)


if __name__ == "__main__":
    main()
