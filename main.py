"""Choose a data file and which analyses to show: raw channels, filters, tracks, pit shape and CD run-length grouping."""
import contextlib
import io
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from analysis import view, filter as filt, track, CD_grouping, pit_shape

FILENAME = "Data/BR/5scan/br5m200.nid"

SHOW_VIEW = True
SHOW_FILTER = True
SHOW_TRACK = True
SHOW_GROUPING = True
SHOW_PITS = True

CHANNEL = "Z-Axis"
DIRECTION = "average"
FEATURE_IS_LOW = True

FILTER_STEPS = None

TRACK_INPUT = "enhanced"
TRACK_SETTINGS = {
    "CD":  dict(METHOD="canny"),
    "BR":  dict(METHOD="watershed"),
    "*":   dict(METHOD="watershed"),
}

GROUPING_DETECTION = dict(METHOD="watershed")
GROUPING_INPUT = "enhanced"
GROUPING_SETTINGS = dict(
    MODE="fit",
    LENGTH="edgefit",
    PRINT_PITS=False,
)

SAVE_FILTERED = False


def main():
    path = Path(__file__).parent / FILENAME
    steps = FILTER_STEPS if FILTER_STEPS is not None else filt.preset_for(path)

    if SHOW_VIEW:
        view.main(path, show=False)

    z, dx, dy = filt.load_height(path, CHANNEL, DIRECTION)
    steps = [(n, {**o, "feature_is_low": FEATURE_IS_LOW}) if n == "level" else (n, o) for n, o in steps]
    result = filt.run(z, dx, dy, steps)
    print(f"{path.name}: filter steps = {[n for n, _ in steps]}")

    if SAVE_FILTERED:
        out = path.with_name(path.stem + "_filtered.npz")
        np.savez(out, height=result["height"], enhanced=result["enhanced"], dx=dx, dy=dy)
        print(f"saved {out}")

    if SHOW_FILTER:
        filt.plot(result, title=f"{path.name}  ({CHANNEL}, {DIRECTION})", show=False)

    kind = disc(path)
    settings = TRACK_SETTINGS.get(kind, TRACK_SETTINGS.get("*", {}))
    tr_main = None
    if SHOW_TRACK or SHOW_PITS:
        tr_main = run_track(path, result[TRACK_INPUT], dx, dy, settings, label=f"[{TRACK_INPUT}]",
                            quiet=not SHOW_TRACK)
        if tr_main is not None and not SHOW_TRACK:
            plt.close(tr_main["figure"])

    if SHOW_PITS and tr_main is not None:
        pit_shape.main(tr_main, result["height"], dx, dy, title=f"{path.name} ({DIRECTION})",
                       disc=kind, show=False)

    if SHOW_GROUPING and kind == "CD":
        tr = run_track(path, result[GROUPING_INPUT], dx, dy, GROUPING_DETECTION,
                       label=f"[{GROUPING_INPUT}]", quiet=True)
        if tr is not None:
            plt.close(tr["figure"])
            for k, v in GROUPING_SETTINGS.items():
                setattr(CD_grouping, k, v)
            CD_grouping.main(tr, result["height"], dx, dy,
                             title=f"{path.name} ({GROUPING_DETECTION.get('METHOD')}, {GROUPING_INPUT})",
                             show=False)

    plt.show()


def disc(path):
    """'CD', 'BR', 'CDR' ... from the nearest parent folder with that name (Data/CD/7scan/x.nid -> 'CD')."""
    for parent in Path(path).parents:
        if parent.name.upper() in ("CD", "BR", "CDR"):
            return parent.name.upper()
    return "*"


def run_track(path, z, dx, dy, settings, label="", quiet=False):
    """Run analysis.track with the given setting overrides."""
    for k, v in settings.items():
        setattr(track, k, v)
    track.FEATURE_IS_LOW = FEATURE_IS_LOW
    with contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
        return track.main(path, z=z, dx=dx, dy=dy, label=label, show=False)


if __name__ == "__main__":
    main()
