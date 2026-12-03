# AFM analysis of CD and Blu-ray (BR)

## How to run

- `python main.py` looks at one scan. Set `FILENAME` at the top, and switch on the views you want 
- `python br_series.py` analyses all Blu-ray scans in `Data/BR/5scan` together.
- `python cd_series.py` analyses the CD scans in `Data/CD/cal_trials` together.

Required packages: numpy, scipy, matplotlib and scikit-image.

## What each script in `analysis/` does

**view.py** reads a `.nid` file. The file holds a text header (scan size, units, channel names) followed by the raw measurements. The script shows every recorded channel (height, amplitude, phase, sensor) for both scan directions as images, with a line profile through the middle of each.

**filter.py** prepares a height image for analysis. The AFM scans each line twice, left to right and back. The two passes are shifted slightly against each other, so the shift is found by sliding one over the other until they match best, and the two are then averaged. The image is levelled so the flat surface between pits sits at zero, with the pits left out so they do not drag the level down. Blu-ray scans have line noise, which is removed with a smoothing filter that acts only in the slow scan direction. Contrast steps make pits stand out more for detection. Each disc type has its own preset list of steps.

**track.py** finds the pits and the tracks they sit on. Pits are found by "watershed": starting from the deepest points, each pit is flooded outward until it meets its neighbours, and its outline is drawn at half of its own depth. Edge detection (Canny) is the alternative. Each outline is fitted with an ellipse, which gives the pit's centre, length, width and angle. Long pits that were accidentally cut in two are joined again. To find the tracks, the script tries every direction and spacing and keeps the one where the pit centres fall onto evenly spaced parallel rows, like laying a ruler over them. Every pit then gets a track number, the track spacing (pitch) comes from a straight-line fit, and each track's slight curvature is fitted as well.

**pit_shape.py** measures how deep each pit is, compared with the flat surface just around it, so a tilted or bowed image does not matter. It also averages all pits into a typical cross-section (across the track), a profile along the track for short, medium and long pits, and a 2D image of the average pit.

**series.py** holds the steps shared by the two series scripts. For every scan it runs the filters, pit and track detection, and pit shape. It estimates the instrument's noise from the flat surface between pits and converts it into an error on depth, pit length and pit position. It pools all scans to give the average pitch and depth with their errors, prints the summary table of results, and draws the summary plots.

**CD_grouping.py** sorts CD pits into their allowed lengths. A CD's code (EFM) only allows pits 3 to 11 "steps" long. Each pit's length is measured by fitting a smooth step to both of its ends in the height profile along the track, which also gives every pit its own length error. The pit lengths are then fitted with a row of evenly spaced bell curves, one per allowed length. The spacing between them is the step length, which also gives the speed the disc was written at. Every pit is assigned to the closest normal curve, along with its confidence (p-value).

**BR_grouping.py** does the same for Blu-ray, whose code (1,7PP) allows pit lengths of 2 to 8 steps. Lengths come from the pit outlines. The step length is found by testing many spacings and keeping the one at which all the pit lengths line up best with evenly spaced marks. Its error comes from repeating this on many randomly resampled sets of pits.

**run_quality.py** checks that each group of pit lengths really is a clean bell curve, by comparing the histogram with the fitted curve (a chi-squared test). It also expresses the shortest group and the full range from shortest to longest in steps. The full range tells the two codes apart: 6 steps for Blu-ray, 8 for CD.

**information.py** works out how much information the mix of pit lengths carries per step, and compares it with the most that each code's rules allow. It also counts how many data bits each pit carries on average. The errors come from the uncertainty in the number of pits in each group, carried through each step of the calculation.

**manufacturing.py** asks how precisely the pits were made. The spread within each length group comes partly from the instrument and partly from the disc itself. The instrument's part is estimated by measuring the same pits in the left-to-right and right-to-left images, and from the noise floor. What is left over is the manufacturing spread. In these scans the instrument's noise accounts for nearly all the spread, so the result is an upper limit. That limit is then turned into an error per pit edge and the chance that an edge is far enough off to change a pit's length.

