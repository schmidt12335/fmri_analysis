#!/usr/bin/env python3
"""Group analysis, version 1.0: ROI time courses and signal change maps of one or more experimental groups and a control group.

Made from two scripts in scripts/: mol_fMRI_SeroAVATar_group_analysis.py (time courses, 2026-09-29) and
Sero_group_analysis_sc_maps_inj_centered.py (injection-centred map averaging, 2026-09-09). Both parts can be run on their own
(RUN_TIMECOURSES / RUN_MAPS).

Part 1: ROI time courses
------------------------
1. Loads the percent-signal-change (PSC) time courses of every subject: every file with "PSC_time_series" in its name inside
   the group's time course folder (sub-folders included) is one subject. These are the `PSC_time_series_roi_*.txt` files of the
   ROI step of the mol_fMRI notebook; copy the files of each group into one folder per group.
2. Puts all time courses on a common time axis in seconds. The TR of a file is read from its first line (`# volume_tr_s = ...`,
   written by mol_fMRI_v5.8 from 2026-12-03 on). Older files have no such line: set "tr" of the group below, otherwise
   DEFAULT_TR_S is used and a warning is printed. If the TRs differ (e.g. EPI and SORDINO), every time course is linearly
   interpolated to the shortest TR; with one TR nothing is changed.
3. Per subject: signal change = mean over SIGNAL_WINDOW_S - mean over BASELINE_WINDOW_S. Each experimental group is compared with
   the control with Welch's t-test (unequal variances). With more than one experimental group the p-values are not corrected for
   multiple comparisons.
4. Per experimental group two figures: the group and the control mean time course (+/- SEM band, optionally the difference
   group - control; smoothed with a moving average of SMOOTH_S seconds for display only, the statistics use the unsmoothed data)
   with the injection period shaded, and a bar plot of the signal changes (mean +/- SEM, one dot per subject, significance stars).
   (The old script assumed 1 volume = 1 s; with the same windows and 1 s files this script gives the same t and p.)

   Outputs (per experimental group, into OUTPUT_FOLDER or, if that is empty, into the group's time course folder):
   <group>_vs_<control>_group_analysis[_no_diff].png/.svg, _signal_change_bar.png/.svg, _signal_changes.csv (per subject),
   _mean_timecourses.csv (time, mean and SEM, unsmoothed), _stats.txt. With ASK_BEFORE_SAVING a dialog asks first.

Part 2: signal change maps, centred on the injection site
---------------------------------------------------------
Map folder of a group: one sub-folder per subject (any name) with
    the signal change map            (MAP_PATTERN, default "*scm*.nii*"; e.g. the despeckled map in structural space),
    the structural image             (STRUCT_PATTERN, default "*struct*.nii*"; e.g. cleaned_struct.nii.gz; underlay only),
    the injection site, depending on INJECTION_SITE:
      "drawn": a ROI drawn on the injection site (INJECTION_ROI, default "inj_roi.nii.gz"; any grid of the same session);
      "roi":   the ROI of the notebook (ROI_PATTERN, default "roi_*.nii*", e.g. roi_GCaMP6f_aav_dopamine_left.nii.gz on the
               functional grid); copy it into the subject folder. With ROIs of both sides, ROI_PATTERN must pick one
               (e.g. "roi_*_left.nii.gz").
1. A missing drawn ROI is drawn in fsleyes: the structural image and the map are opened; draw the ROI in Edit mode, save it
   under exactly the name printed, close fsleyes. Existing ROIs are reused. With "roi", a subject without a notebook ROI falls
   back to its drawn ROI (fsleyes if there is none either).
   Note on "roi": an automatic notebook ROI sits on the strongest response, not on the cannula. Aligning on it makes the group
   response look more focused than it is, and in animals with little response (controls) the ROI, and so the alignment, can
   land anywhere in the striatum. "drawn" (the injection site itself) has neither problem.
2. Every map is shifted (translation only, no rotation or scaling) so that the centre of its injection ROI lies on the centre of
   the reference subject's ROI (REFERENCE_SUBJECT, default the first subject of the first experimental group), and resampled
   (linear) onto the reference subject's map grid. The same shift is used for all groups, so the group maps can be compared.
3. Group mean per voxel over the subjects that have data there (map value not 0: outside the brain and in voxels removed by the
   exclusion mask the maps are 0). Voxels covered by fewer than MIN_SUBJECTS_PER_VOXEL subjects (default 2; 0 = all subjects of
   the group; never more than the group has) are set to 0. The maps cover only the functional slab and are shifted against each
   other, so near the ends of the slab fewer subjects have data: the coverage map shows how many. The old script averaged zeros in, which lowered the mean at the edges, and resampled to 0.1 mm isotropic.
4. Difference map (group - control) for each experimental group, where both maps have values.
5. Optional (ATLAS_TEMPLATE): the reference subject's structural image is registered to the template (AFNI 3dAllineate, rigid:
   shift and rotation, cost nmi, on the template resampled to the structural voxel size), and the output maps are moved into
   template space with that one transform (all maps are already in the reference subject's space).

   Outputs (into OUTPUT_FOLDER or, if that is empty, "group_level_results" in the first experimental group's map folder):
   reference_struct.nii.gz (underlay: the reference subject's structural image), <group>_scm_inj_centered.nii.gz (mean),
   <group>_coverage.nii.gz (number of subjects per voxel), <group>_minus_<control>_scm_inj_centered.nii.gz,
   injection_centered/<group>/<subject>.nii.gz (each shifted map), map_alignment.txt (shifts and settings), and with a template
   atlas/ (the registration and the maps in template space).

Running it
----------
Fill in the settings below (or leave the folders empty to choose them in dialogs) and run:
    python mol_fMRI_group_analysis_v1.0.py
Needs numpy, scipy, matplotlib, nibabel and tkinter (fmri environment); fsleyes for drawing ROIs, AFNI for the template step.
"""

from pathlib import Path
import csv
import re
import shutil
import subprocess
import tempfile

import matplotlib.pyplot as plt
import nibabel as nib
from nibabel.affines import apply_affine
from nibabel.processing import resample_from_to
import numpy as np
from scipy import stats
from scipy.ndimage import uniform_filter1d
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog

VERSION = "1.0"

# ============================== Settings ==============================
RUN_TIMECOURSES = True
RUN_MAPS = True

# Groups: a folder with the PSC time course files ("timecourses") and a folder with one sub-folder per subject for the maps
# ("maps"); "tr" (seconds) is only used for time course files without a TR line. Leave CONTROL's folders empty and GROUPS = {}
# to choose everything in dialogs.
CONTROL = {"name": "Control", "label": "", "timecourses": "", "maps": "", "tr": None}
GROUPS: dict[str, dict] = {
    # "Sensor-AAV + 150uM": {"label": "Sensor + 150uM", "timecourses": "/path/to/timeseries/150uM", "maps": "/path/to/sc_maps/150uM", "tr": None},
}
OUTPUT_FOLDER = ""                 # "" = see the outputs of each part above

# Time courses: windows in seconds from the start of the functional scan (start, end); the end is excluded.
BASELINE_WINDOW_S = (180, 480)
INJECTION_WINDOW_S = (600, 1200)   # only shaded in the figure
SIGNAL_WINDOW_S = (1800, 2100)
SMOOTH_S = 120                     # moving-average window for the plotted curves (seconds); 0 = no smoothing
DEFAULT_TR_S = 1.0                 # TR for files without a TR line when the group has no "tr"
ASK_BEFORE_SAVING = True
PLOT_DIFFERENCE: bool | None = None   # also plot group - control; None = ask
SHOW_ANALYSIS_WINDOWS = False      # also shade the baseline and signal windows

# Maps
MAP_PATTERN = "*scm*.nii*"
STRUCT_PATTERN = "*struct*.nii*"
INJECTION_SITE = "drawn"           # "drawn": INJECTION_ROI drawn on the injection site; "roi": the notebook ROI (ROI_PATTERN)
INJECTION_ROI = "inj_roi.nii.gz"
ROI_PATTERN = "roi_*.nii*"         # notebook ROI for INJECTION_SITE = "roi"; e.g. "roi_*_left.nii.gz" if both sides are there
REFERENCE_SUBJECT = ""             # "<group name>/<subject folder>"; "" = first subject of the first experimental group
MIN_SUBJECTS_PER_VOXEL = 2         # voxels with data from fewer subjects are left out; 0 = all subjects of the group
ATLAS_TEMPLATE = ""                # template image (e.g. the SIGMA template); "" = no template step
# ======================================================================

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "figure.dpi": 110,
})

TR_LINE = re.compile(r"^#\s*volume_tr_s\s*=\s*([0-9.eE+-]+)")


def safe_name(text: str) -> str:
    return re.sub(r"[^\w.+-]+", "_", text).strip("_")


def select_folder(root: tk.Tk, title: str) -> Path | None:
    """Folder dialog; None if cancelled."""
    folder = filedialog.askdirectory(title=title, message=title, parent=root)
    return Path(folder) if folder else None


# ============================== Part 1: time courses ==============================

class TimecourseGroup:
    """PSC time courses of the subjects of one group (on their own time axis until `to_grid` is called)."""

    def __init__(self, name: str, label: str, folder: Path, files: list[Path], series: list[np.ndarray], trs: list[float]):
        self.name, self.label, self.folder, self.files, self.series, self.trs = name, label or name, folder, files, series, trs
        self.data = None  # (subjects, time points) on the common grid

    @property
    def n(self) -> int:
        return len(self.files)

    def duration_s(self) -> float:
        return min(len(s) * tr for s, tr in zip(self.series, self.trs))

    def to_grid(self, time_s: np.ndarray) -> None:
        self.data = np.array([np.interp(time_s, np.arange(len(s)) * tr, s) for s, tr in zip(self.series, self.trs)])


def find_psc_files(folder: str | Path) -> list[Path]:
    """All "*PSC_time_series*" files in `folder` and its sub-folders (macOS "._" files on network shares are skipped)."""
    return sorted(p for p in Path(folder).rglob("*PSC_time_series*") if p.is_file() and not p.name.startswith("._"))


def read_tr(path: Path) -> float | None:
    """TR from a "# volume_tr_s = ..." line at the top of the file, None if there is none."""
    with open(path) as f:
        for line in f:
            if not line.startswith("#"):
                return None
            match = TR_LINE.match(line)
            if match:
                return float(match.group(1))
    return None


def load_timecourse_group(name: str, label: str, folder: Path, group_tr: float | None) -> TimecourseGroup | None:
    """Load all PSC time courses of a group folder with their TRs; None if the folder has none."""
    files = find_psc_files(folder)
    if not files:
        print(f"[WARN] No PSC_time_series files in {folder} (group '{name}').")
        return None
    series, trs, guessed = [], [], []
    for path in files:
        series.append(np.loadtxt(path, ndmin=1))
        tr = read_tr(path)
        if tr is None:
            tr = group_tr or DEFAULT_TR_S
            if not group_tr:
                guessed.append(path.name)
        trs.append(float(tr))
    if guessed:
        print(f"[WARN] '{name}': no TR in {len(guessed)} file(s) and no \"tr\" set for this group; DEFAULT_TR_S = {DEFAULT_TR_S} s is used: "
              + ", ".join(guessed))
    print(f"[OK] '{name}': {len(files)} time course(s) from {folder} (TR {', '.join(f'{t:g}' for t in sorted(set(trs)))} s)")
    for path, s, tr in zip(files, series, trs):
        print(f"       {path.name}: {len(s)} volumes, {len(s) * tr:.0f} s")
    return TimecourseGroup(name, label, Path(folder), files, series, trs)


def sem(data: np.ndarray, axis: int = 0) -> np.ndarray:
    """Standard error of the mean (NaN for a single subject)."""
    n = data.shape[axis]
    return np.std(data, axis=axis, ddof=1) / np.sqrt(n) if n > 1 else np.full(np.delete(data.shape, axis), np.nan)


def p_to_stars(p: float) -> str:
    if not np.isfinite(p):
        return "n/a"
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def window_mean(data: np.ndarray, time_s: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    """Mean of each subject over the time points within [start, end)."""
    inside = (time_s >= window[0]) & (time_s < window[1])
    return data[:, inside].mean(axis=1)


def check_windows(duration_s: float) -> None:
    for name, (start, end) in (("BASELINE_WINDOW_S", BASELINE_WINDOW_S), ("SIGNAL_WINDOW_S", SIGNAL_WINDOW_S)):
        if not 0 <= start < end:
            raise ValueError(f"{name} = {(start, end)}: start must be >= 0 and before the end.")
        if end > duration_s:
            raise ValueError(f"{name} ends at {end} s, but the shortest time course is only {duration_s:.0f} s long.")


def styled(ax) -> None:
    ax.grid(axis="y", linestyle="--", alpha=0.25, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.setp(ax.get_xticklabels() + ax.get_yticklabels(), fontweight="bold")


def compare_timecourses(group: TimecourseGroup, control: TimecourseGroup, time_s: np.ndarray, show_diff: bool, root: tk.Tk) -> None:
    """Figures, statistics and outputs of one experimental group against the control."""
    dt = time_s[1] - time_s[0] if len(time_s) > 1 else 1.0
    group_change = window_mean(group.data, time_s, SIGNAL_WINDOW_S) - window_mean(group.data, time_s, BASELINE_WINDOW_S)
    control_change = window_mean(control.data, time_s, SIGNAL_WINDOW_S) - window_mean(control.data, time_s, BASELINE_WINDOW_S)
    if group.n > 1 and control.n > 1:
        t_stat, p_value = stats.ttest_ind(group_change, control_change, equal_var=False)
    else:
        t_stat, p_value = np.nan, np.nan
        print(f"[WARN] '{group.name}' or '{control.name}' has only one subject: no t-test.")
    print(f"[{group.name} vs {control.name}] change {group_change.mean():.3f} vs {control_change.mean():.3f} %, "
          f"Welch t = {t_stat:.3f}, p = {p_value:.4g} {p_to_stars(p_value)}")

    mean_g, sem_g = group.data.mean(axis=0), sem(group.data)
    mean_c, sem_c = control.data.mean(axis=0), sem(control.data)
    size = int(round(SMOOTH_S / dt)) if SMOOTH_S else 1
    plot_g, plot_sem_g, plot_c, plot_sem_c = (uniform_filter1d(x, size=size, mode="nearest") if size > 1 else x
                                              for x in (mean_g, sem_g, mean_c, sem_c))

    group_color, control_color, diff_color = "tab:red", "tab:green", "tab:blue"
    minutes = time_s / 60

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(minutes, plot_g, label=group.label, color=group_color, linewidth=2, zorder=10)
    ax.plot(minutes, plot_c, label=control.label, color=control_color, linewidth=2, zorder=10)
    ax.fill_between(minutes, plot_g - plot_sem_g, plot_g + plot_sem_g, color=group_color, alpha=0.2, zorder=9)
    ax.fill_between(minutes, plot_c - plot_sem_c, plot_c + plot_sem_c, color=control_color, alpha=0.2, zorder=8)
    if show_diff:
        ax.plot(minutes, plot_g - plot_c, label="Difference", color=diff_color, linewidth=2, zorder=10)
    spans = [(INJECTION_WINDOW_S, "#e07a5f", "Injection")]
    if SHOW_ANALYSIS_WINDOWS:
        spans += [(BASELINE_WINDOW_S, "0.6", "Baseline"), (SIGNAL_WINDOW_S, "tab:blue", "Signal")]
    for (start, end), color, text in spans:
        ax.axvspan(start / 60, end / 60, color=color, alpha=0.18 if text == "Injection" else 0.10, zorder=1)
        ax.text((start + end) / 120, 0.01, text, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Time [min]", fontweight="bold")
    ax.set_ylabel("Signal Change [%]", fontweight="bold")
    legend = ax.legend(loc="upper left", ncol=1)
    plt.setp(legend.get_texts(), fontweight="bold")
    styled(ax)
    fig.tight_layout()

    # bar plot of the per-subject signal changes
    x_bar = np.arange(2)
    means = [group_change.mean(), control_change.mean()]
    errors = [sem(group_change[:, None]).item() if group.n > 1 else 0, sem(control_change[:, None]).item() if control.n > 1 else 0]
    fig_bar, ax_bar = plt.subplots(figsize=(4, 5))
    ax_bar.bar(x_bar, means, yerr=errors, width=0.6, capsize=5, error_kw={"elinewidth": 1.2, "ecolor": "black"},
               color=[group_color, control_color], edgecolor=["darkred", "darkgreen"], linewidth=1.2, alpha=0.85, zorder=2)
    rng = np.random.default_rng(0)
    for i, changes in enumerate((group_change, control_change)):
        ax_bar.scatter(x_bar[i] + rng.uniform(-0.12, 0.12, size=len(changes)), changes, color="black", edgecolor="white",
                       linewidth=0.5, s=32, alpha=0.8, zorder=3)
    all_values = np.concatenate([group_change, control_change])
    y_min, y_max = min(all_values.min(), 0), max(all_values.max(), 0)
    y_range = (y_max - y_min) or 1
    y_sig, h = y_max + 0.20 * y_range, 0.08 * y_range
    ax_bar.set_ylim(y_min - 0.15 * y_range, y_sig + h + 0.25 * y_range)
    ax_bar.set_xlim(x_bar[0] - 0.6, x_bar[1] + 0.6)
    ax_bar.plot([x_bar[0], x_bar[0], x_bar[1], x_bar[1]], [y_sig, y_sig + h, y_sig + h, y_sig], color="black", linewidth=2.2, zorder=10)
    ax_bar.text(x_bar.mean(), y_sig + h, p_to_stars(p_value), ha="center", va="bottom", fontsize=16, fontweight="bold", zorder=10)
    ax_bar.axhline(0, color="black", linewidth=0.8)
    ax_bar.set_xticks(x_bar)
    ax_bar.set_xticklabels([f"{group.label}\nn={group.n}", f"{control.label}\nn={control.n}"])
    ax_bar.set_ylabel("Signal Change [%]", fontweight="bold")
    styled(ax_bar)
    fig_bar.tight_layout()

    plt.show()

    out_dir = Path(OUTPUT_FOLDER) if OUTPUT_FOLDER else group.folder
    if ASK_BEFORE_SAVING and not messagebox.askyesno("Save", f"Save the '{group.name}' figures and tables to {out_dir}?", parent=root):
        plt.close(fig)
        plt.close(fig_bar)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{safe_name(group.name)}_vs_{safe_name(control.name)}"
    for figure, name in ((fig, f"group_analysis{'' if show_diff else '_no_diff'}"), (fig_bar, "signal_change_bar")):
        for ext in ("png", "svg"):
            figure.savefig(out_dir / f"{stem}_{name}.{ext}", dpi=300)
    plt.close(fig)
    plt.close(fig_bar)

    with open(out_dir / f"{stem}_signal_changes.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "file", "tr_s", "baseline_mean_pct", "signal_mean_pct", "signal_change_pct"])
        for g in (group, control):
            base, sig = window_mean(g.data, time_s, BASELINE_WINDOW_S), window_mean(g.data, time_s, SIGNAL_WINDOW_S)
            for path, tr, b, s in zip(g.files, g.trs, base, sig):
                writer.writerow([g.name, str(path), tr, f"{b:.6g}", f"{s:.6g}", f"{s - b:.6g}"])
    np.savetxt(out_dir / f"{stem}_mean_timecourses.csv", np.column_stack([time_s, mean_g, sem_g, mean_c, sem_c]), delimiter=",",
               header=f"time_s,{group.name}_mean,{group.name}_sem,{control.name}_mean,{control.name}_sem", comments="", fmt="%.6g")
    with open(out_dir / f"{stem}_stats.txt", "w") as f:
        f.write(f"mol_fMRI_group_analysis v{VERSION}\n")
        f.write(f"Baseline window {BASELINE_WINDOW_S[0]}-{BASELINE_WINDOW_S[1]} s, signal window {SIGNAL_WINDOW_S[0]}-{SIGNAL_WINDOW_S[1]} s, "
                f"time step {dt:g} s\n")
        for g, change in ((group, group_change), (control, control_change)):
            spread = f" +/- {sem(change[:, None]).item():.4f} (SEM)" if g.n > 1 else ""
            f.write(f"{g.name}: n = {g.n}, signal change {change.mean():.4f}{spread} %, folder {g.folder}\n")
        f.write(f"Welch's t-test: t = {t_stat:.4f}, p = {p_value:.4g} ({p_to_stars(p_value)})\n")
    print(f"[OK] Saved figures and tables to {out_dir} ({stem}_*)")


def run_timecourses(control_cfg: dict, group_cfgs: dict[str, dict], root: tk.Tk) -> None:
    control = (load_timecourse_group(control_cfg["name"], control_cfg.get("label"), Path(control_cfg["timecourses"]), control_cfg.get("tr"))
               if control_cfg.get("timecourses") else None)
    if control is None:
        print("[WARN] Time courses: no control files, part 1 is skipped.")
        return
    groups = [g for name, cfg in group_cfgs.items() if cfg.get("timecourses")
              for g in [load_timecourse_group(name, cfg.get("label"), Path(cfg["timecourses"]), cfg.get("tr"))] if g]
    if not groups:
        print("[WARN] Time courses: no experimental group files, part 1 is skipped.")
        return

    # common time axis: the shortest TR, up to the end of the shortest time course
    everyone = [control] + groups
    dt = min(tr for g in everyone for tr in g.trs)
    duration = min(g.duration_s() for g in everyone)
    time_s = np.arange(0, duration - 1e-9, dt)
    if len({tr for g in everyone for tr in g.trs}) > 1:
        print(f"[NOTE] Different TRs: all time courses are interpolated to a {dt:g} s time step.")
    print(f"Common time axis: 0-{time_s[-1]:.0f} s in steps of {dt:g} s ({len(time_s)} points)")
    check_windows(duration)
    for g in everyone:
        g.to_grid(time_s)
    if len(groups) > 1:
        print(f"[NOTE] {len(groups)} groups are compared with the control: the p-values are not corrected for multiple comparisons.")

    show_diff = PLOT_DIFFERENCE if PLOT_DIFFERENCE is not None else messagebox.askyesno(
        "Difference", "Also plot the difference (group - control)?", parent=root)
    for group in groups:
        compare_timecourses(group, control, time_s, show_diff, root)


# ============================== Part 2: maps ==============================

def find_one(folder: Path, pattern: str) -> Path | None:
    """The single file matching `pattern` in `folder` (None if there is none; error if there are several)."""
    matches = sorted(p for p in folder.glob(pattern) if p.is_file() and not p.name.startswith("._") and p.name != INJECTION_ROI
                     and not (pattern != ROI_PATTERN and p.match(ROI_PATTERN)))
    if len(matches) > 1:
        raise ValueError(f"Several files match '{pattern}' in {folder}: {[m.name for m in matches]}")
    return matches[0] if matches else None


def map_subjects(folder: Path, group: str) -> list[dict]:
    """Subjects of a map folder: every sub-folder with a map (MAP_PATTERN)."""
    subjects = []
    for sub in sorted(p for p in Path(folder).iterdir() if p.is_dir() and not p.name.startswith((".", "_")) and p.name != "group_level_results"):
        map_file = find_one(sub, MAP_PATTERN)
        if map_file is None:
            print(f"[WARN] '{group}': no map ({MAP_PATTERN}) in {sub}, skipped.")
            continue
        subjects.append({"group": group, "name": sub.name, "dir": sub, "map": map_file, "struct": find_one(sub, STRUCT_PATTERN)})
    print(f"[OK] '{group}': {len(subjects)} subject map(s) in {folder}: {', '.join(s['name'] for s in subjects)}")
    return subjects


def injection_roi(subject: dict) -> Path:
    """The ROI that marks the subject's injection site: the notebook ROI (INJECTION_SITE = "roi") or the drawn ROI, which is
    drawn in fsleyes if it does not exist yet."""
    if INJECTION_SITE == "roi":
        roi = find_one(subject["dir"], ROI_PATTERN)
        if roi is not None:
            return roi
        print(f"[WARN] {subject['group']}/{subject['name']}: no notebook ROI ({ROI_PATTERN}); the drawn ROI {INJECTION_ROI} is used.")
    elif INJECTION_SITE != "drawn":
        raise ValueError(f"INJECTION_SITE must be \"drawn\" or \"roi\", not {INJECTION_SITE!r}.")
    roi = subject["dir"] / INJECTION_ROI
    if roi.exists():
        return roi
    fsleyes = shutil.which("fsleyes")
    if fsleyes is None:
        raise RuntimeError(f"fsleyes not found: draw the injection ROI of {subject['dir']} and save it as {roi}.")
    print(f"[INFO] {subject['group']}/{subject['name']}: draw the injection ROI in fsleyes (Edit mode), save it as exactly\n"
          f"       {roi}\n       and close fsleyes to continue.")
    command = [fsleyes] + ([str(subject["struct"])] if subject["struct"] else []) + [str(subject["map"]), "-cm", "red-yellow",
                                                                                      "-nc", "blue-lightblue", "-un", "-a", "80"]
    subprocess.run(command, check=False)
    if not roi.exists():
        raise FileNotFoundError(f"No injection ROI at {roi} after fsleyes was closed (saved under another name?).")
    return roi


def roi_centre_mm(roi: Path) -> np.ndarray:
    """Centre of the ROI in scanner coordinates (mm), so the ROI can be on any grid of the session."""
    img = nib.load(str(roi))
    voxels = np.argwhere(np.asarray(img.dataobj).squeeze() > 0)
    if not len(voxels):
        raise ValueError(f"The injection ROI {roi} is empty.")
    return apply_affine(img.affine, voxels.mean(axis=0))


def shifted_to_grid(path: Path, shift_mm: np.ndarray, grid: nib.Nifti1Image) -> np.ndarray:
    """Image moved by `shift_mm` (scanner coordinates) and resampled linearly onto `grid`; outside = 0."""
    img = nib.load(str(path))
    data = np.asarray(img.dataobj, dtype=np.float32).squeeze()
    affine = img.affine.copy()
    affine[:3, 3] += shift_mm
    return np.asarray(resample_from_to(nib.Nifti1Image(np.nan_to_num(data), affine), grid, order=1, cval=0).dataobj, dtype=np.float32)


def save_like(data: np.ndarray, grid: nib.Nifti1Image, path: Path) -> Path:
    header = grid.header.copy()
    header.set_data_dtype(np.float32)
    nib.save(nib.Nifti1Image(data.astype(np.float32), grid.affine, header), str(path))
    return path


def register_to_template(struct: Path, template: Path, out_dir: Path) -> tuple[Path, Path]:
    """Rigid registration of `struct` to the template (resampled to the structural voxel size); returns (matrix, template grid)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    zooms = [f"{z:g}" for z in nib.load(str(struct)).header.get_zooms()[:3]]
    base = out_dir / "template_resampled.nii.gz"
    matrix = out_dir / "reference_struct_to_template.aff12.1D"
    quiet = {"check": True, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    subprocess.run(["3dresample", "-overwrite", "-dxyz", *zooms, "-rmode", "Cu", "-prefix", str(base), "-input", str(template)], **quiet)
    subprocess.run(["3dAllineate", "-overwrite", "-source", str(struct), "-base", str(base), "-warp", "shift_rotate", "-cost", "nmi",
                    "-twopass", "-1Dmatrix_save", str(matrix), "-1Dparam_save", str(out_dir / "reference_struct_to_template_params.1D"),
                    "-prefix", str(out_dir / "reference_struct_in_template.nii.gz")], **quiet)
    return matrix, base


def apply_template_transform(image: Path, matrix: Path, base: Path, out: Path) -> None:
    subprocess.run(["3dAllineate", "-overwrite", "-source", str(image), "-1Dmatrix_apply", str(matrix), "-master", str(base),
                    "-final", "linear", "-prefix", str(out)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def run_maps(control_cfg: dict, group_cfgs: dict[str, dict]) -> None:
    group_folders = [(name, Path(cfg["maps"])) for name, cfg in group_cfgs.items() if cfg.get("maps")]
    if not group_folders:
        print("[WARN] Maps: no experimental group map folders, part 2 is skipped.")
        return
    folders = group_folders + ([(control_cfg["name"], Path(control_cfg["maps"]))] if control_cfg.get("maps") else [])
    subjects = {name: map_subjects(folder, name) for name, folder in folders}
    subjects = {name: subs for name, subs in subjects.items() if subs}
    if group_folders[0][0] not in subjects:
        print("[WARN] Maps: the first experimental group has no subject maps, part 2 is skipped.")
        return
    out_dir = Path(OUTPUT_FOLDER) if OUTPUT_FOLDER else group_folders[0][1] / "group_level_results"
    out_dir.mkdir(parents=True, exist_ok=True)

    everyone = [s for subs in subjects.values() for s in subs]
    if REFERENCE_SUBJECT:
        reference = next((s for s in everyone if f"{s['group']}/{s['name']}" == REFERENCE_SUBJECT), None)
        if reference is None:
            raise ValueError(f"REFERENCE_SUBJECT '{REFERENCE_SUBJECT}' not found; use '<group name>/<subject folder>'.")
    else:
        reference = subjects[group_folders[0][0]][0]
    print(f"Reference subject: {reference['group']}/{reference['name']} (all maps are moved onto its grid)")

    if INJECTION_SITE == "roi":
        print("[NOTE] The maps are aligned on the notebook ROIs. Automatic ROIs sit on the strongest response, not on the cannula: "
              "the group response looks more focused than it is, and in animals with little response the alignment is unreliable.")
    for s in everyone:
        s["roi"] = injection_roi(s)
        s["centre"] = roi_centre_mm(s["roi"])
    grid_img = nib.load(str(reference["map"]))
    grid = nib.Nifti1Image(np.zeros(grid_img.shape[:3], np.float32), grid_img.affine, grid_img.header)
    log = [f"mol_fMRI_group_analysis v{VERSION}: maps centred on the injection site",
           f"reference subject {reference['group']}/{reference['name']} ({reference['map']}), centre {np.round(reference['centre'], 2)} mm",
           f"map pattern {MAP_PATTERN}, injection site from {'the notebook ROI (' + ROI_PATTERN + ')' if INJECTION_SITE == 'roi' else 'the drawn ROI (' + INJECTION_ROI + ')'}, "
           f"minimum subjects per voxel {MIN_SUBJECTS_PER_VOXEL or 'all'}", ""]
    if reference["struct"]:
        shutil.copy(reference["struct"], out_dir / "reference_struct.nii.gz")

    means = {}
    for name, subs in subjects.items():
        (out_dir / "injection_centered" / safe_name(name)).mkdir(parents=True, exist_ok=True)
        total, count = np.zeros(grid.shape, np.float64), np.zeros(grid.shape, np.int32)
        for s in subs:
            shift = reference["centre"] - s["centre"]
            moved = shifted_to_grid(s["map"], shift, grid)
            save_like(moved, grid, out_dir / "injection_centered" / safe_name(name) / f"{safe_name(s['name'])}.nii.gz")
            has_data = moved != 0
            total[has_data] += moved[has_data]
            count += has_data
            line = f"{name}/{s['name']}: shift {np.round(shift, 2)} mm ({np.linalg.norm(shift):.2f} mm), map {s['map'].name}, ROI {s['roi'].name}"
            print("  " + line)
            log.append(line)
        needed = min(MIN_SUBJECTS_PER_VOXEL or len(subs), len(subs))
        mean = np.where(count >= needed, total / np.maximum(count, 1), 0)
        means[name] = (mean, count >= needed)
        save_like(mean, grid, out_dir / f"{safe_name(name)}_scm_inj_centered.nii.gz")
        save_like(count, grid, out_dir / f"{safe_name(name)}_coverage.nii.gz")
        log.append(f"{name}: n = {len(subs)}, mean over voxels with >= {needed} subject(s): {int((count >= needed).sum())} voxels")
        print(f"[OK] '{name}': mean of {len(subs)} map(s) -> {safe_name(name)}_scm_inj_centered.nii.gz "
              f"({int((count >= needed).sum())} voxels with data in >= {needed} subject(s))")

    outputs = [out_dir / f"{safe_name(n)}_scm_inj_centered.nii.gz" for n in means]
    control_name = control_cfg["name"]
    if control_name in means:
        for name, _ in group_folders:
            if name in means:
                diff = np.where(means[name][1] & means[control_name][1], means[name][0] - means[control_name][0], 0)
                path = save_like(diff, grid, out_dir / f"{safe_name(name)}_minus_{safe_name(control_name)}_scm_inj_centered.nii.gz")
                outputs.append(path)
                print(f"[OK] Difference map -> {path.name}")

    if ATLAS_TEMPLATE:
        if not reference["struct"]:
            print("[WARN] Template step skipped: the reference subject has no structural image.")
        else:
            atlas_dir = out_dir / "atlas"
            print(f"Registering the reference structural image to {ATLAS_TEMPLATE} (rigid; takes a few minutes)")
            matrix, base = register_to_template(reference["struct"], Path(ATLAS_TEMPLATE), atlas_dir)
            for path in outputs:
                apply_template_transform(path, matrix, base, atlas_dir / path.name.replace(".nii.gz", "_template.nii.gz"))
            log.append(f"template {ATLAS_TEMPLATE}: reference structural image registered rigidly (3dAllineate shift_rotate, nmi), "
                       f"matrix {matrix.name}; maps in {atlas_dir}")
            print(f"[OK] Maps in template space -> {atlas_dir} (check reference_struct_in_template.nii.gz on the template)")

    (out_dir / "map_alignment.txt").write_text("\n".join(log) + "\n")
    print(f"[OK] Maps saved to {out_dir} (underlay: reference_struct.nii.gz)")


# ============================== Run ==============================

def ask_groups(root: tk.Tk) -> tuple[dict, dict[str, dict]]:
    """Fill in empty folders with dialogs (as named in the settings, or new groups if GROUPS is empty)."""
    control = dict(CONTROL)
    kinds = [k for k, run in (("timecourses", RUN_TIMECOURSES), ("maps", RUN_MAPS)) if run]
    what = {"timecourses": "time course folder (PSC_time_series files)", "maps": "map folder (one sub-folder per subject)"}
    for kind in kinds:
        if not control.get(kind):
            folder = select_folder(root, f"Select the {what[kind]} of the control '{control['name']}' (Cancel = none)")
            control[kind] = str(folder) if folder else ""
    groups = {name: dict(cfg) for name, cfg in GROUPS.items()}
    if not groups:
        while True:
            name = simpledialog.askstring("Experimental group", "Name of the group (Cancel to finish)", parent=root)
            if not name:
                break
            groups[name] = {"label": "", "tr": None}
    for name, cfg in groups.items():
        for kind in kinds:
            if not cfg.get(kind):
                folder = select_folder(root, f"Select the {what[kind]} of '{name}' (Cancel = none)")
                cfg[kind] = str(folder) if folder else ""
    return control, groups


def run() -> None:
    root = tk.Tk()
    root.attributes("-topmost", True)  # before withdraw: avoids an empty window flashing up on macOS
    root.withdraw()
    try:
        control, groups = ask_groups(root)
        if not groups:
            print("[WARN] No experimental groups: nothing to do.")
            return
        if RUN_TIMECOURSES:
            print("\n===== Part 1: ROI time courses =====")
            run_timecourses(control, groups, root)
        if RUN_MAPS:
            print("\n===== Part 2: signal change maps, centred on the injection site =====")
            run_maps(control, groups)
    finally:
        root.destroy()


if __name__ == "__main__":
    run()
