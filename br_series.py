"""Blu-ray scan series: pitch, pit depth, 1,7PP run-length bins, information content and manufacturing limit, pooled over all scans."""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from analysis import information, run_quality, series, BR_grouping as brg, manufacturing as mfg

FOLDER = "Data/BR/5scan"
DIRECTION = "average"
TRACK_INPUT = "enhanced"
METHOD = "watershed"
PITCH_NOMINAL = 0.320
MANUFACTURING = True
SHOW = True


def offset(path):
    s = path.stem.replace("br5m", "")
    return int(s[:-1]), int(s[-1])


def lengths(features, t, z, dx, dy):
    return brg.pit_lengths(features, t, z, dx, dy)[0]


def main():
    files = sorted(Path(__file__).parent.joinpath(FOLDER).glob("br5m*.nid"), key=offset)
    rows = []
    for p in files:
        r = series.process(p, METHOD, TRACK_INPUT, DIRECTION)
        r["xy"] = offset(p)
        with series.quiet():
            r["L"], r["sL"] = brg.pit_lengths(r["tr"]["features"], r["tr"]["grouping"]["t"],
                                              r["res"]["height"], r["dx"], r["dy"])
        if MANUFACTURING:
            r["fb"] = series.direction_lengths(p, r["tr"]["grouping"]["t"], r["steps"], METHOD,
                                               TRACK_INPUT, lengths)
        rows.append(r)

    pitch = series.pitch_summary(rows, PITCH_NOMINAL, f"({DIRECTION}, {METHOD} on {TRACK_INPUT})")
    depth = series.depth_summary(rows)

    L = np.concatenate([r["L"] for r in rows])
    sL = np.concatenate([r["sL"] for r in rows])
    grp = np.concatenate([np.full(len(r["L"]), i) for i, r in enumerate(rows)])
    print(f"\nPits: {sum(len(r['L']) for r in rows)}, with a length: {len(L)} ({brg.LENGTH})")
    m, a, comb = brg.run(L, sL)
    brg.report(L, m, a, pitch_scale=pitch["mean"] / PITCH_NOMINAL, comb=comb)

    series.plot_summary(rows, pitch, depth, L, grp, PITCH_NOMINAL,
                        title=f"Blu-ray series {FOLDER}  |  pitch, depth, lengths",
                        xlabels=[f"{r['name']}\n({r['xy'][0]},{r['xy'][1]})" for r in rows])
    brg.plot(L, m, a, title=f"{len(rows)} scans, {FOLDER}, {brg.LENGTH}", comb=comb)

    man = None
    if MANUFACTURING:
        pairs = [mfg.match_fb(r["fb"]["fwd"], r["fb"]["bwd"], r["fb"]["lag"]) for r in rows]
        Lf = np.concatenate([q[0] for q in pairs]); Lb = np.concatenate([q[1] for q in pairs])
        man = mfg.run(L, m, a, Lf, Lb, floor_L=depth["sigma_L_floor"], code=mfg.BR_CODE)
        mfg.report(man)
        mfg.plot(L, man, title=f"{len(rows)} scans, {FOLDER}, {brg.LENGTH}")
    quality = run_quality.analyse(L, m, a, brg.RUNS, "1,7PP (BD)")
    run_quality.report(quality)
    run_quality.plot(L, quality, title=f"{len(rows)} scans, {FOLDER}, {brg.LENGTH}")

    info = information.analyse(a, "1,7PP (BD)")
    information.report(info)

    sLf = depth["sigma_L_floor"]
    inl = a["P_out"] <= 0.5
    series.uncertainty_table([
        ("track pitch", pitch["mean"] * 1e3, pitch["se"] * 1e3, pitch["meas"] * 1e3, "nm"),
        ("pit depth", depth["mean"], depth["se_eff"], depth["sigma_z"], "nm"),
        ("channel bit l", m["l"] * 1e3, m["se_l"] * 1e3, series.slope_meas(sLf, a["n"][inl]) * 1e3, "nm"),
        ("2T centre", m["mu0"] * 1e3, m["se_mu0"] * 1e3, sLf * 1e3, "nm"),
        ("info per run H", info["H"], info["s_H_stat"], info["s_H_meas"], "bits/run"),
        ("mean run length E", info["E"], info["s_E_stat"], info["s_E_meas"], "T/run"),
        ("info per channel bit H/E", info["R"], info["s_R_stat"], info["s_R_meas"], "bits/T"),
    ], title=f"Blu-ray summary ({len(rows)} scans)")
    lm = series.slope_meas(sLf, a["n"][inl])
    steps = run_quality.steps(quality, m["l"], m["se_l"], lm, sLf, expect_min=2, expect_span=6, alt_min=3, alt_span=8)
    if man is not None:
        ul = man["ul_mfg"] if man["sigma_mfg"] is None else None
        print(f"{'manufacturing σ_mfg':>26}  " + (f"< {ul * man['scale'] * 1e3:.1f} nm (95 %, measurement noise "
              f"already subtracted)" if ul is not None else
              f"{man['sigma_mfg'] * man['scale'] * 1e3:.1f} ± {man['se_sigma_mfg'] * man['scale'] * 1e3:.1f} nm"))
    if SHOW:
        plt.show()
    return dict(rows=rows, pitch=pitch, depth=depth, lengths=L, model=m, assignment=a, information=info, quality=quality, steps=steps, comb=comb,
                manufacturing=man)


if __name__ == "__main__":
    main()
