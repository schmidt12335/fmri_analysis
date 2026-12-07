"""Group analysis functions for mol_fMRI_group_analysis_v1.0.ipynb: ROI time courses and signal change maps of one or more
experimental groups and a control group, picked automatically from the analysed data folders of the mol_fMRI notebook.

`scan_folder` finds every ROI of every analysis run (one `Entry` per animal, run and ROI side); the notebook shows them in a
table where the user ticks the entries to use and names their groups; `run_timecourses` and `run_maps` do the two parts.
See the notebook for the description of the method and the outputs.

Made from scripts/mol_fMRI_SeroAVATar_group_analysis.py (time courses, 2026-09-29) and
scripts/Sero_group_analysis_sc_maps_inj_centered.py (injection-centred maps, 2026-09-09), which stay unchanged.
"""

from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
import csv
import json
import os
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

VERSION = "1.0"
TR_LINE = re.compile(r"^#\s*volume_tr_s\s*=\s*([0-9.eE+-]+)")
ROI_FILE = re.compile(r"^roi_(?P<name>.+?)(?:_(?P<side>left|right))?\.nii(?:\.gz)?$")
RUN_FOLDER = re.compile(r"^\d{4}_\d{2}_\d{2}_\d{6}")          # analysis run folders: <date>_<time>_<user>
# structural-space maps of the notebook, best first ("auto" takes the first one that exists)
MAP_FILES = {"despeckled": "despeckled_signal_change_map_coregistered_structural_space.nii.gz",
             "cleaned": "cleaned_signal_change_map_coregistered_structural_space.nii.gz",
             "unmasked": "signal_change_map_coregistered_structural_space.nii.gz"}
COREG_MATRIX = "mean_func_struct_aligned.aff12.1D"
SKIP_FOLDERS = {"PCA_out", "figures", "group_analysis", "group_level_results", "atlas_registration", "qc"}

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "figure.dpi": 110,
})


def safe_name(text: str) -> str:
    return re.sub(r"[^\w.+-]+", "_", text).strip("_")


# ============================== finding the data ==============================

@dataclass
class Entry:
    """One ROI of one analysis run of one animal."""
    key: str                     # ROI file relative to the scanned folder (unique; used to remember the choices)
    animal: str                  # animal folder name
    animal_id: str               # e.g. "SD_459" (the folder name if there is no such part)
    scan: str                    # functional folder, e.g. "27functionalEPI"
    run: str                     # analysis run folder, e.g. "2026_12_03_152043_pschmidt"
    run_dir: str
    roi_file: str
    roi_name: str                # ROI name without "roi_" and the side, e.g. "FAP_aav_PBS"
    side: str                    # "left", "right" or ""
    psc_file: str = ""           # PSC_time_series_roi_*.txt ("" = computed from time_course_file)
    time_course_file: str = ""
    baseline_volumes: tuple[int, int] | None = None  # baseline of the run (for computing the PSC of old runs)
    tr: float = 0.0
    tr_source: str = ""
    maps: dict = field(default_factory=dict)          # kind -> file (structural space)
    struct_file: str = ""        # structural image on the grid of the maps (underlay)
    matrix: str = ""             # functional -> structural transform of the run
    newest_run: bool = True      # newest run of this functional scan with this ROI

    @property
    def label(self) -> str:
        return f"{self.animal_id} {self.side}".strip()

    def map_file(self, kind: str = "auto") -> str:
        if kind == "auto":
            return next((self.maps[k] for k in MAP_FILES if k in self.maps), "")
        return self.maps.get(kind, "")


def _walk_run_dirs(root: Path, max_depth: int = 6):
    """Analysis run folders (contain roi_*.nii* files) below `root`, at most `max_depth` levels deep."""
    root = Path(root)
    for current, dirs, files in os.walk(root):
        depth = len(Path(current).relative_to(root).parts)
        dirs[:] = [d for d in dirs if not d.startswith((".", "_")) and d not in SKIP_FOLDERS and depth < max_depth]
        if any(ROI_FILE.match(f) for f in files if not f.startswith("._")):
            yield Path(current), [f for f in files if not f.startswith("._")]


def _tr_from_func(func_dir: Path) -> float:
    """Volume TR from the header of func.nii.gz of the functional folder (set by the notebook), 0 if unknown."""
    path = func_dir / "func.nii.gz"
    if not path.exists():
        return 0.0
    try:
        header = nib.load(str(path)).header
        tr = float(header["pixdim"][4])
        unit = int(header["xyzt_units"]) & 0x38
        return tr / 1000 if unit == 16 else tr if tr > 0 else 0.0
    except Exception:
        return 0.0


def read_tr(path: Path) -> float | None:
    """TR from a "# volume_tr_s = ..." line at the top of a PSC file, None if there is none."""
    with open(path) as f:
        for line in f:
            if not line.startswith("#"):
                return None
            match = TR_LINE.match(line)
            if match:
                return float(match.group(1))
    return None


def _structural_for(animal_dir: Path, map_file: Path) -> str:
    """Structural image of the animal on the grid of `map_file` (cleaned_struct preferred, newest folder first)."""
    if not map_file:
        return ""
    target = nib.load(str(map_file))
    candidates = []
    for sub in animal_dir.iterdir():
        if not sub.is_dir() or sub.name.startswith((".", "_")):
            continue
        for rank, name in enumerate(("cleaned_struct.nii.gz", "struct.nii.gz")):
            path = sub / name
            if path.exists():
                img = nib.load(str(path))
                if img.shape[:3] == target.shape[:3] and np.allclose(img.affine, target.affine, atol=1e-3):
                    candidates.append((rank, -path.stat().st_mtime, str(path)))
    return sorted(candidates)[0][2] if candidates else ""


def scan_folder(root: str | Path, max_depth: int = 6) -> list[Entry]:
    """All ROIs of all analysis runs below `root` (an animal folder, a project folder or AnalysedData)."""
    root = Path(root)
    entries, struct_cache = [], {}
    for run_dir, files in _walk_run_dirs(root, max_depth):
        func_dir, animal_dir = run_dir.parent, run_dir.parent.parent
        match = re.search(r"SD_?\d+", animal_dir.name)
        animal_id = match.group(0) if match else animal_dir.name
        maps = {k: str(run_dir / f) for k, f in MAP_FILES.items() if f in files}
        baselines = sorted((run_dir / f for f in files if re.match(r"mean_baseline_image_\d+_to_\d+\.nii", f)), key=lambda p: p.stat().st_mtime)
        baseline = tuple(int(x) for x in re.findall(r"\d+", baselines[-1].name)[:2]) if baselines else None
        func_tr = _tr_from_func(func_dir)
        first_map = next((maps[k] for k in MAP_FILES if k in maps), "")
        if first_map and (animal_dir, first_map) not in struct_cache:
            struct_cache[(animal_dir, first_map)] = _structural_for(animal_dir, Path(first_map))
        for f in sorted(files):
            m = ROI_FILE.match(f)
            if not m:
                continue
            stem = f[:f.index(".nii")]
            psc = run_dir / f"PSC_time_series_{stem}.txt"
            tc = run_dir / f"time_course_{stem}.txt"
            if not psc.exists() and not tc.exists() and not maps:
                continue
            tr, source = 0.0, ""
            if psc.exists() and (file_tr := read_tr(psc)):
                tr, source = file_tr, "PSC file"
            elif func_tr:
                tr, source = func_tr, "func.nii.gz"
            entries.append(Entry(
                key=str((run_dir / f).relative_to(root)), animal=animal_dir.name, animal_id=animal_id, scan=func_dir.name, run=run_dir.name,
                run_dir=str(run_dir), roi_file=str(run_dir / f), roi_name=m.group("name"), side=m.group("side") or "",
                psc_file=str(psc) if psc.exists() else "", time_course_file=str(tc) if tc.exists() else "", baseline_volumes=baseline,
                tr=tr, tr_source=source, maps=maps, struct_file=struct_cache.get((animal_dir, first_map), ""),
                matrix=str(run_dir / COREG_MATRIX) if COREG_MATRIX in files else ""))
    # newest analysis run per functional scan (older runs of the same scan are shown, but not ticked by default)
    newest = {}
    for e in entries:
        newest[(e.animal, e.scan)] = max(newest.get((e.animal, e.scan), ""), e.run)
    for e in entries:
        e.newest_run = e.run == newest[(e.animal, e.scan)]
    return sorted(entries, key=lambda e: (e.animal_id, e.scan, e.run, e.side, e.roi_name))


# ============================== settings ==============================

@dataclass
class Settings:
    data_folder: str
    choices: dict                                # entry key -> {"use": bool, "group": str}
    control_group: str
    output_folder: str = ""                      # "" = <data folder>/group_analysis
    # time courses (seconds from the start of the functional scan; end excluded)
    baseline_window_s: tuple[float, float] = (180, 480)
    injection_window_s: tuple[float, float] = (600, 1200)
    signal_window_s: tuple[float, float] = (1800, 2100)
    smooth_s: float = 120
    default_tr_s: float = 1.0
    test: str = "auto"                           # "auto" (paired if the groups are the same animals), "welch", "paired"
    plot_difference: bool = True
    show_analysis_windows: bool = False
    show_single_traces: bool = False             # also draw every animal's time course (thin, labelled with the animal)
    save: bool = True
    # maps
    map_kind: str = "auto"                       # "auto" (despeckled, else cleaned, else unmasked) or one of MAP_FILES
    injection_site: str = "roi"                  # "roi": the ROI of the entry; "drawn": inj_roi_<side>.nii.gz in the run folder
    mirror: bool = True                          # mirror maps of the other side so that all injection sites are on one side
    reference: str = ""                          # entry key of the reference; "" = first entry of the first experimental group
    min_subjects_per_voxel: int = 2              # 0 = all subjects of the group
    atlas_template: str = ""
    map_vmin: float | None = None                # colour scale of the map figures (%); None = 0
    map_vmax: float | None = None                # None = automatic (same for all group maps)

    def to_json(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def from_json(cls, path: Path) -> "Settings":
        data = json.loads(Path(path).read_text())
        for key in ("baseline_window_s", "injection_window_s", "signal_window_s"):
            if key in data:
                data[key] = tuple(data[key])
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in known})

    @property
    def out_dir(self) -> Path:
        return Path(self.output_folder) if self.output_folder else Path(self.data_folder) / "group_analysis"


def grouped(cfg: Settings, entries: list[Entry]) -> tuple[list[Entry], dict[str, list[Entry]]]:
    """(control entries, {experimental group: entries}) of the ticked entries, groups in the order of the table."""
    groups: dict[str, list[Entry]] = {}
    for e in entries:
        choice = cfg.choices.get(e.key)
        if choice and choice.get("use") and choice.get("group", "").strip():
            groups.setdefault(choice["group"].strip(), []).append(e)
    control = groups.pop(cfg.control_group, [])
    return control, groups


# ============================== Part 1: time courses ==============================

@dataclass
class TimecourseGroup:
    name: str
    entries: list[Entry]
    series: list[np.ndarray]
    trs: list[float]
    data: np.ndarray | None = field(default=None, repr=False)  # (subjects, time points) on the common grid

    @property
    def n(self) -> int:
        return len(self.entries)

    def duration_s(self) -> float:
        return min(len(s) * tr for s, tr in zip(self.series, self.trs))

    def to_grid(self, time_s: np.ndarray) -> None:
        self.data = np.array([np.interp(time_s, np.arange(len(s)) * tr, s) for s, tr in zip(self.series, self.trs)])


def load_psc(entry: Entry) -> np.ndarray:
    """PSC time course of the entry: the PSC file, or (old runs) computed from the raw ROI time course and the run's baseline."""
    if entry.psc_file:
        return np.loadtxt(entry.psc_file, ndmin=1)
    if not entry.time_course_file or not entry.baseline_volumes:
        raise FileNotFoundError(f"{entry.key}: no PSC file and no time course with a baseline window.")
    ts = np.loadtxt(entry.time_course_file, ndmin=1)
    a, b = entry.baseline_volumes
    baseline = ts[a:b].mean()
    return (ts - baseline) / baseline * 100


def load_timecourse_group(name: str, entries: list[Entry], default_tr: float) -> TimecourseGroup | None:
    usable, series, trs = [], [], []
    for e in entries:
        try:
            series.append(load_psc(e))
        except (OSError, ValueError) as error:
            print(f"[WARN] '{name}': {e.key} left out ({error})")
            continue
        usable.append(e)
        trs.append(e.tr or default_tr)
    if not usable:
        print(f"[WARN] '{name}': no time courses.")
        return None
    print(f"[OK] '{name}': {len(usable)} time course(s)")
    for e, s, tr in zip(usable, series, trs):
        source = "PSC file" if e.psc_file else f"computed from {Path(e.time_course_file).name}, baseline volumes {e.baseline_volumes[0]}-{e.baseline_volumes[1]}"
        tr_text = f"TR {tr:g} s ({e.tr_source})" if e.tr else f"TR {tr:g} s (default, not found)"
        print(f"       {e.label}  {e.scan}/{e.run}  roi_{e.roi_name}: {len(s)} volumes, {len(s) * tr:.0f} s, {tr_text}, {source}")
    return TimecourseGroup(name, usable, series, trs)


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


def check_windows(cfg: Settings, duration_s: float) -> None:
    for name, (start, end) in (("baseline window", cfg.baseline_window_s), ("signal window", cfg.signal_window_s)):
        if not 0 <= start < end:
            raise ValueError(f"The {name} {start}-{end} s: the start must be >= 0 and before the end.")
        if end > duration_s:
            raise ValueError(f"The {name} ends at {end} s, but the shortest time course is only {duration_s:.0f} s long.")


def styled(ax) -> None:
    ax.grid(axis="y", linestyle="--", alpha=0.25, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.setp(ax.get_xticklabels() + ax.get_yticklabels(), fontweight="bold")


def statistics(cfg: Settings, group: TimecourseGroup, control: TimecourseGroup, group_change, control_change) -> tuple[str, float, float]:
    """(test name, t, p). Paired t-test when the group and the control are the same animals (each once), e.g. the two sides."""
    g_ids, c_ids = [e.animal_id for e in group.entries], [e.animal_id for e in control.entries]
    same_animals = sorted(g_ids) == sorted(c_ids) and len(set(g_ids)) == len(g_ids)
    test = cfg.test if cfg.test != "auto" else ("paired" if same_animals else "welch")
    if test == "paired" and not same_animals:
        print("[WARN] Paired test chosen, but the group and the control are not the same animals: Welch's t-test is used.")
        test = "welch"
    if group.n < 2 or control.n < 2:
        print(f"[WARN] '{group.name}' or '{control.name}' has only one subject: no t-test.")
        return test, np.nan, np.nan
    if test == "paired":
        order = {a: i for i, a in enumerate(c_ids)}
        paired_control = np.array([control_change[order[a]] for a in g_ids])
        t, p = stats.ttest_rel(group_change, paired_control)
        return "paired t-test (same animals)", float(t), float(p)
    t, p = stats.ttest_ind(group_change, control_change, equal_var=False)
    return "Welch's t-test", float(t), float(p)


def compare_timecourses(cfg: Settings, group: TimecourseGroup, control: TimecourseGroup, time_s: np.ndarray) -> dict:
    """Figures, statistics and outputs of one experimental group against the control; returns the statistics."""
    dt = time_s[1] - time_s[0] if len(time_s) > 1 else 1.0
    group_change = window_mean(group.data, time_s, cfg.signal_window_s) - window_mean(group.data, time_s, cfg.baseline_window_s)
    control_change = window_mean(control.data, time_s, cfg.signal_window_s) - window_mean(control.data, time_s, cfg.baseline_window_s)
    test, t_stat, p_value = statistics(cfg, group, control, group_change, control_change)
    print(f"[{group.name} vs {control.name}] change {group_change.mean():.3f} vs {control_change.mean():.3f} %, "
          f"{test}: t = {t_stat:.3f}, p = {p_value:.4g} {p_to_stars(p_value)}")

    mean_g, sem_g = group.data.mean(axis=0), sem(group.data)
    mean_c, sem_c = control.data.mean(axis=0), sem(control.data)
    size = int(round(cfg.smooth_s / dt)) if cfg.smooth_s else 1
    plot_g, plot_sem_g, plot_c, plot_sem_c = (uniform_filter1d(x, size=size, mode="nearest") if size > 1 else x
                                              for x in (mean_g, sem_g, mean_c, sem_c))

    group_color, control_color, diff_color = "tab:red", "tab:green", "tab:blue"
    minutes = time_s / 60

    fig, ax = plt.subplots(figsize=(10, 6))
    trace_labels = []  # (end value, text, colour) of the single-animal traces, placed after the axis range is known
    if cfg.show_single_traces:
        # every animal's time course, smoothed like the means, thin and light in its group's colour; label at the right end
        for g, color in ((group, group_color), (control, control_color)):
            for e, trace in zip(g.entries, g.data):
                shown = uniform_filter1d(trace, size=size, mode="nearest") if size > 1 else trace
                ax.plot(minutes, shown, color=color, linewidth=0.9, alpha=0.45, zorder=5)
                trace_labels.append((float(shown[-1]), f"{e.animal_id} {e.side[:1].upper()}".strip(), color))
        ax.set_xlim(right=minutes[-1] * 1.07)  # room for the labels
    ax.plot(minutes, plot_g, label=group.name, color=group_color, linewidth=2, zorder=10)
    ax.plot(minutes, plot_c, label=control.name, color=control_color, linewidth=2, zorder=10)
    ax.fill_between(minutes, plot_g - plot_sem_g, plot_g + plot_sem_g, color=group_color, alpha=0.2, zorder=9)
    ax.fill_between(minutes, plot_c - plot_sem_c, plot_c + plot_sem_c, color=control_color, alpha=0.2, zorder=8)
    if cfg.plot_difference:
        ax.plot(minutes, plot_g - plot_c, label="Difference", color=diff_color, linewidth=2, zorder=10)
    spans = [(cfg.injection_window_s, "#e07a5f", "Injection")]
    if cfg.show_analysis_windows:
        spans += [(cfg.baseline_window_s, "0.6", "Baseline"), (cfg.signal_window_s, "tab:blue", "Signal")]
    for (start, end), color, text in spans:
        ax.axvspan(start / 60, end / 60, color=color, alpha=0.18 if text == "Injection" else 0.10, zorder=1)
        ax.text((start + end) / 120, 0.01, text, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.axhline(0, color="black", linewidth=0.8)
    if trace_labels:
        # labels at the end of the traces, pushed apart where traces end at nearly the same value
        y_low, y_high = ax.get_ylim()
        gap = 0.035 * (y_high - y_low)
        placed = []
        for y, text, color in sorted(trace_labels):
            y_text = max(y, placed[-1] + gap) if placed else y
            placed.append(y_text)
            ax.annotate(text, (minutes[-1], y), xytext=(minutes[-1] + 0.01 * (minutes[-1] - minutes[0]), y_text), textcoords="data",
                        fontsize=7, color=color, va="center", ha="left", annotation_clip=False)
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
    ax_bar.set_xticklabels([f"{group.name}\nn={group.n}", f"{control.name}\nn={control.n}"])
    ax_bar.set_ylabel("Signal Change [%]", fontweight="bold")
    styled(ax_bar)
    fig_bar.tight_layout()

    result = {"group": group.name, "control": control.name, "n_group": group.n, "n_control": control.n, "test": test,
              "change_group": float(group_change.mean()), "change_control": float(control_change.mean()), "t": t_stat, "p": p_value}
    if cfg.save:
        out_dir = cfg.out_dir / "timecourses"
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{safe_name(group.name)}_vs_{safe_name(control.name)}"
        name_tc = f"group_analysis{'' if cfg.plot_difference else '_no_diff'}{'_single_animals' if cfg.show_single_traces else ''}"
        for figure, name in ((fig, name_tc), (fig_bar, "signal_change_bar")):
            for ext in ("png", "svg"):
                figure.savefig(out_dir / f"{stem}_{name}.{ext}", dpi=300)
        with open(out_dir / f"{stem}_signal_changes.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["group", "animal", "side", "scan", "run", "roi", "tr_s", "psc_source", "baseline_mean_pct", "signal_mean_pct", "signal_change_pct"])
            for g in (group, control):
                base, sig = window_mean(g.data, time_s, cfg.baseline_window_s), window_mean(g.data, time_s, cfg.signal_window_s)
                for e, tr, b, s in zip(g.entries, g.trs, base, sig):
                    writer.writerow([g.name, e.animal_id, e.side, e.scan, e.run, Path(e.roi_file).name, tr,
                                     "PSC file" if e.psc_file else "computed", f"{b:.6g}", f"{s:.6g}", f"{s - b:.6g}"])
        np.savetxt(out_dir / f"{stem}_mean_timecourses.csv", np.column_stack([time_s, mean_g, sem_g, mean_c, sem_c]), delimiter=",",
                   header=f"time_s,{group.name}_mean,{group.name}_sem,{control.name}_mean,{control.name}_sem", comments="", fmt="%.6g")
        with open(out_dir / f"{stem}_stats.txt", "w") as f:
            f.write(f"mol_fMRI_group_analysis v{VERSION}, data folder {cfg.data_folder}\n")
            f.write(f"Baseline window {cfg.baseline_window_s[0]:g}-{cfg.baseline_window_s[1]:g} s, signal window "
                    f"{cfg.signal_window_s[0]:g}-{cfg.signal_window_s[1]:g} s, time step {dt:g} s\n")
            for g, change in ((group, group_change), (control, control_change)):
                spread = f" +/- {sem(change[:, None]).item():.4f} (SEM)" if g.n > 1 else ""
                f.write(f"{g.name}: n = {g.n} ({', '.join(e.label for e in g.entries)}), signal change {change.mean():.4f}{spread} %\n")
            f.write(f"{test}: t = {t_stat:.4f}, p = {p_value:.4g} ({p_to_stars(p_value)})\n")
        print(f"[OK] Saved figures and tables to {out_dir} ({stem}_*)")
    plt.show()
    return result


def run_timecourses(cfg: Settings, entries: list[Entry]) -> list[dict]:
    """Part 1: every experimental group against the control. Returns the statistics per group."""
    control_entries, group_entries = grouped(cfg, entries)
    control = load_timecourse_group(cfg.control_group, control_entries, cfg.default_tr_s) if control_entries else None
    if control is None:
        print(f"[WARN] Time courses: no ticked entries in the control group '{cfg.control_group}'; part 1 is skipped.")
        return []
    groups = [g for name, es in group_entries.items() for g in [load_timecourse_group(name, es, cfg.default_tr_s)] if g]
    if not groups:
        print("[WARN] Time courses: no experimental group; part 1 is skipped.")
        return []
    everyone = [control] + groups
    dt = min(tr for g in everyone for tr in g.trs)
    duration = min(g.duration_s() for g in everyone)
    time_s = np.arange(0, duration - 1e-9, dt)
    if len({tr for g in everyone for tr in g.trs}) > 1:
        print(f"[NOTE] Different TRs: all time courses are interpolated to a {dt:g} s time step.")
    print(f"Common time axis: 0-{time_s[-1]:.0f} s in steps of {dt:g} s ({len(time_s)} points)")
    check_windows(cfg, duration)
    for g in everyone:
        g.to_grid(time_s)
    if len(groups) > 1:
        print(f"[NOTE] {len(groups)} groups are compared with the control: the p-values are not corrected for multiple comparisons.")
    return [compare_timecourses(cfg, group, control, time_s) for group in groups]


# ============================== Part 2: maps ==============================

MIRROR = np.diag([-1.0, 1.0, 1.0, 1.0])  # left-right mirror in scanner coordinates (RAS)


def roi_centre_in_map_space(entry: Entry, map_file: str) -> np.ndarray:
    """Centre (mm, scanner coordinates) of the entry's ROI in the space of its structural map: the functional ROI is moved with
    the run's functional -> structural transform (as the map was), linear interpolation, weighted centre."""
    roi = Path(entry.roi_file)
    if entry.matrix and Path(entry.matrix).exists():
        with tempfile.TemporaryDirectory() as tmp:
            moved = Path(tmp) / "roi_struct.nii.gz"
            subprocess.run(["3dAllineate", "-source", str(roi), "-master", str(map_file), "-1Dmatrix_apply", entry.matrix,
                            "-final", "linear", "-prefix", str(moved)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            img = nib.load(str(moved))
            weights = np.clip(np.asarray(img.dataobj, dtype=np.float64).squeeze(), 0, None)
    else:
        print(f"[WARN] {entry.label}: no {COREG_MATRIX} in the run folder; the ROI position comes from the headers only.")
        img = nib.load(str(roi))
        weights = (np.asarray(img.dataobj).squeeze() > 0).astype(np.float64)
    if weights.sum() <= 0:
        raise ValueError(f"The ROI {roi} is empty (or outside the structural image).")
    ijk = np.argwhere(weights > 0)
    centre = (ijk * weights[weights > 0][:, None]).sum(axis=0) / weights.sum()
    return apply_affine(img.affine, centre)


def drawn_roi_centre(entry: Entry, map_file: str) -> np.ndarray:
    """Centre of a ROI drawn on the injection site (inj_roi_<side>.nii.gz in the run folder; drawn in fsleyes if missing)."""
    roi = Path(entry.run_dir) / f"inj_roi{'_' + entry.side if entry.side else ''}.nii.gz"
    if not roi.exists():
        fsleyes = shutil.which("fsleyes")
        if fsleyes is None:
            raise RuntimeError(f"fsleyes not found: draw the injection site of {entry.label} and save it as {roi}.")
        print(f"[INFO] {entry.label}: draw the injection site ({entry.side or 'the'} hemisphere) in fsleyes (Edit mode), save it as exactly\n"
              f"       {roi}\n       and close fsleyes to continue.")
        command = [fsleyes] + ([entry.struct_file] if entry.struct_file else []) + [map_file, "-cm", "red-yellow", "-nc", "blue-lightblue",
                                                                                    "-un", "-a", "80"]
        subprocess.run(command, check=False)
        if not roi.exists():
            raise FileNotFoundError(f"No injection ROI at {roi} after fsleyes was closed (saved under another name?).")
    img = nib.load(str(roi))
    voxels = np.argwhere(np.asarray(img.dataobj).squeeze() > 0)
    if not len(voxels):
        raise ValueError(f"The injection ROI {roi} is empty.")
    return apply_affine(img.affine, voxels.mean(axis=0))


def moved_to_grid(path: str, world: np.ndarray, grid: nib.Nifti1Image) -> np.ndarray:
    """Image whose voxel -> scanner transform is changed by `world` (4x4: mirror and shift), resampled linearly onto `grid`."""
    img = nib.load(str(path))
    data = np.nan_to_num(np.asarray(img.dataobj, dtype=np.float32).squeeze())
    moved = nib.Nifti1Image(data, world @ img.affine)
    return np.asarray(resample_from_to(moved, grid, order=1, cval=0).dataobj, dtype=np.float32)


def save_like(data: np.ndarray, grid: nib.Nifti1Image, path: Path) -> Path:
    header = grid.header.copy()
    header.set_data_dtype(np.float32)
    nib.save(nib.Nifti1Image(data.astype(np.float32), grid.affine, header), str(path))
    return path


def register_to_template(struct: str, template: Path, out_dir: Path) -> tuple[Path, Path]:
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


def run_maps(cfg: Settings, entries: list[Entry]) -> Path | None:
    """Part 2: injection-centred group maps. Returns the output folder."""
    control_entries, group_entries = grouped(cfg, entries)
    if not group_entries:
        print("[WARN] Maps: no experimental group; part 2 is skipped.")
        return None
    groups = dict(group_entries)
    if control_entries:
        groups[cfg.control_group] = control_entries
    subjects: dict[str, list[dict]] = {}
    for name, es in groups.items():
        subs = []
        for e in es:
            map_file = e.map_file(cfg.map_kind)
            if not map_file:
                print(f"[WARN] '{name}': {e.label} {e.scan}/{e.run} has no {cfg.map_kind} structural-space map, left out of the maps.")
                continue
            subs.append({"entry": e, "map": map_file})
        if subs:
            subjects[name] = subs
    first = next(iter(group_entries))
    if first not in subjects:
        print(f"[WARN] Maps: the first experimental group '{first}' has no maps; part 2 is skipped.")
        return None
    out_dir = cfg.out_dir / "maps"
    out_dir.mkdir(parents=True, exist_ok=True)

    everyone = [s for subs in subjects.values() for s in subs]
    if cfg.reference:
        reference = next((s for s in everyone if s["entry"].key == cfg.reference), None)
        if reference is None:
            raise ValueError(f"The reference {cfg.reference} is not among the ticked entries with a map.")
    else:
        reference = subjects[first][0]
    ref = reference["entry"]
    print(f"Reference: {ref.label} {ref.scan}/{ref.run} (all maps are moved onto its grid; injection sites on the {ref.side or 'same'} side)")
    if cfg.injection_site == "roi":
        print("[NOTE] Injection sites from the notebook ROIs. Automatic ROIs sit on the strongest response, not on the cannula: "
              "the group response looks more focused than it is, and in animals with little response the alignment is unreliable.")
    for s in everyone:
        e = s["entry"]
        s["centre"] = roi_centre_in_map_space(e, s["map"]) if cfg.injection_site == "roi" else drawn_roi_centre(e, s["map"])
        s["mirror"] = bool(cfg.mirror and e.side and ref.side and e.side != ref.side)
    ref_centre = MIRROR[:3, :3] @ reference["centre"] if reference["mirror"] else reference["centre"]

    grid_img = nib.load(reference["map"])
    grid = nib.Nifti1Image(np.zeros(grid_img.shape[:3], np.float32), grid_img.affine, grid_img.header)
    log = [f"mol_fMRI_group_analysis v{VERSION}: maps centred on the injection site; data folder {cfg.data_folder}",
           f"reference {ref.label} {ref.scan}/{ref.run} ({reference['map']}), centre {np.round(ref_centre, 2)} mm",
           f"map {cfg.map_kind}, injection site from {'the notebook ROI' if cfg.injection_site == 'roi' else 'a drawn ROI'}, "
           f"other side mirrored: {cfg.mirror}, minimum subjects per voxel {cfg.min_subjects_per_voxel or 'all'}", ""]
    if ref.struct_file:
        shutil.copy(ref.struct_file, out_dir / "reference_struct.nii.gz")

    means = {}
    for name, subs in subjects.items():
        sub_dir = out_dir / "injection_centered" / safe_name(name)
        sub_dir.mkdir(parents=True, exist_ok=True)
        total, count = np.zeros(grid.shape, np.float64), np.zeros(grid.shape, np.int32)
        for s in subs:
            e = s["entry"]
            world = MIRROR.copy() if s["mirror"] else np.eye(4)
            centre = world[:3, :3] @ s["centre"]
            world[:3, 3] += ref_centre - centre
            moved = moved_to_grid(s["map"], world, grid)
            save_like(moved, grid, sub_dir / f"{safe_name(e.label)}_{safe_name(e.scan)}_{e.run[:17]}.nii.gz")
            has_data = moved != 0
            total[has_data] += moved[has_data]
            count += has_data
            line = (f"{name}: {e.label} {e.scan}/{e.run}: {'mirrored, ' if s['mirror'] else ''}shift {np.round(ref_centre - centre, 2)} mm "
                    f"({np.linalg.norm(ref_centre - centre):.2f} mm), map {Path(s['map']).name}")
            print("  " + line)
            log.append(line)
        needed = min(cfg.min_subjects_per_voxel or len(subs), len(subs))
        mean = np.where(count >= needed, total / np.maximum(count, 1), 0)
        means[name] = (mean, count >= needed)
        save_like(mean, grid, out_dir / f"{safe_name(name)}_scm_inj_centered.nii.gz")
        save_like(count, grid, out_dir / f"{safe_name(name)}_coverage.nii.gz")
        log.append(f"{name}: n = {len(subs)}, mean over voxels with >= {needed} subject(s): {int((count >= needed).sum())} voxels")
        print(f"[OK] '{name}': mean of {len(subs)} map(s) -> {safe_name(name)}_scm_inj_centered.nii.gz "
              f"({int((count >= needed).sum())} voxels with data in >= {needed} subject(s))")

    outputs = [out_dir / f"{safe_name(n)}_scm_inj_centered.nii.gz" for n in means]
    if cfg.control_group in means:
        for name in group_entries:
            if name in means:
                diff = np.where(means[name][1] & means[cfg.control_group][1], means[name][0] - means[cfg.control_group][0], 0)
                path = save_like(diff, grid, out_dir / f"{safe_name(name)}_minus_{safe_name(cfg.control_group)}_scm_inj_centered.nii.gz")
                outputs.append(path)
                print(f"[OK] Difference map -> {path.name}")

    if cfg.atlas_template:
        if not ref.struct_file:
            print("[WARN] Template step skipped: no structural image of the reference found.")
        else:
            atlas_dir = out_dir / "atlas"
            print(f"Registering the reference structural image to {cfg.atlas_template} (rigid; takes a few minutes)")
            matrix, base = register_to_template(ref.struct_file, Path(cfg.atlas_template), atlas_dir)
            for path in outputs:
                apply_template_transform(path, matrix, base, atlas_dir / path.name.replace(".nii.gz", "_template.nii.gz"))
            log.append(f"template {cfg.atlas_template}: reference structural image registered rigidly (3dAllineate shift_rotate, nmi); maps in {atlas_dir}")
            print(f"[OK] Maps in template space -> {atlas_dir} (check reference_struct_in_template.nii.gz on the template)")

    (out_dir / "map_alignment.txt").write_text("\n".join(log) + "\n")
    print(f"[OK] Maps saved to {out_dir} (underlay: reference_struct.nii.gz)")
    return out_dir


def scm_display_args(background_file, map_file, vmin, vmax) -> list[str]:
    """fsleyes overlay arguments (as in mol_fMRI_v5.8): background in grey (2nd-99.5th percentile of its non-zero voxels), map in
    blackbody from vmin to vmax. vmin None (automatic): the scale starts at 0 and only voxels > 0 are drawn. vmin given: voxels below
    vmin are not drawn (as when the minimum is set in fsleyes). Values above vmax are shown in the brightest colour."""
    bg = np.asarray(nib.load(str(background_file)).dataobj, dtype=np.float32)
    bg_values = bg[bg > 0]
    lo, hi = np.percentile(bg_values, [2, 99.5]) if bg_values.size else (0.0, 1.0)
    return [str(background_file), "-dr", f"{lo:g}", f"{hi:g}",
            str(map_file), "-n", "PSC (%)", "-cm", "brain_colours_blackbdy"] + (
        ["-ll", "-dr", "0", f"{vmax:g}", "-cr", "0.0001", "1e6"] if vmin is None else ["-dr", f"{vmin:g}", f"{vmax:g}"])


def add_lr_labels(png, grid_width, title="", strip=44):
    """Strip above the figure with L (left edge) and R (right edge of the slice grid), neurological orientation, and a title."""
    from PIL import Image as PILImage, ImageDraw, ImageFont
    image = PILImage.open(png).convert("RGB")
    out = PILImage.new("RGB", (image.width, image.height + strip), (0, 0, 0))
    out.paste(image, (0, strip))
    draw = ImageDraw.Draw(out)
    try:
        font = ImageFont.load_default(size=30)
        small = ImageFont.load_default(size=18)
    except TypeError:  # Pillow < 10.1
        font = small = ImageFont.load_default()
    draw.text((12, strip // 2), "L", fill=(255, 255, 255), font=font, anchor="lm")
    draw.text((grid_width - 12, strip // 2), "R", fill=(255, 255, 255), font=font, anchor="rm")
    text = (title + "   |   " if title else "") + "neurological orientation: left hemisphere on the left of every slice"
    draw.text((grid_width // 2, strip // 2), text, fill=(180, 180, 180), font=small, anchor="mm")
    out.save(png)


def render_scm_figure(background_file, map_file, out_png, vmin, vmax, slice_axis=1, n_cols=6, width=1800, title="") -> Path | None:
    """Lightbox figure (`fsleyes render`, neurological orientation) of `map_file` on `background_file`, as in mol_fMRI_v5.8: every
    slice along `slice_axis` (coronal) that has a positive value, plus neighbouring slices, colour bar on the right, L/R strip on top.
    Returns the PNG path, or None if the map is empty or fsleyes failed."""
    img = nib.load(str(map_file))
    data = np.asarray(img.dataobj, dtype=np.float32).squeeze()
    slices = np.where((data > 0).any(axis=tuple(i for i in range(3) if i != slice_axis)))[0]
    if len(slices) == 0:
        print(f"[NOTE] {Path(map_file).name} has no positive voxel: no figure.")
        return None
    first, last = max(int(slices.min()) - 1, 0), min(int(slices.max()) + 1, data.shape[slice_axis] - 1)
    n_slices = last - first + 1
    n_cols = min(n_cols, n_slices)
    n_rows = int(np.ceil(n_slices / n_cols))
    # fill the last row with the neighbouring slices (fsleyes would otherwise add panels of its own)
    total = min(n_rows * n_cols, data.shape[slice_axis])
    first = max(0, first - (total - n_slices) // 2)
    last = min(data.shape[slice_axis] - 1, first + total - 1)
    first = max(0, last - total + 1)
    n_rows = int(np.ceil((last - first + 1) / n_cols))
    zooms = img.header.get_zooms()[:3]
    across, up = [i for i in range(3) if i != slice_axis]
    aspect = data.shape[up] * zooms[up] / (data.shape[across] * zooms[across])
    height = int(n_rows * width / n_cols * aspect) + 60
    cmd = ["fsleyes", "render", "--outfile", str(out_png), "--scene", "lightbox", "--neuroOrientation", "--zaxis", str(slice_axis), "--asVoxels",
           "--zrange", str(first), str(last), "--sliceSpacing", "1", "--ncols", str(n_cols), "--nrows", str(n_rows),
           "--size", str(width + 150), str(height), "--bgColour", "0", "0", "0", "--hideCursor",
           "--showColourBar", "--colourBarLocation", "right", "--labelSize", "14"] + scm_display_args(background_file, map_file, vmin, vmax)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not Path(out_png).exists():
        print(f"[WARN] fsleyes render failed for {Path(map_file).name}: {result.stderr.strip()[-300:]}")
        return None
    add_lr_labels(out_png, width, title)
    return Path(out_png)


def map_figures(out_dir: Path, vmin: float | None = None, vmax: float | None = None, show: bool = True) -> tuple[list[Path], str]:
    """Figures of the group mean maps on the reference structural image, laid out as in mol_fMRI_v5.8 (fsleyes lightbox of the coronal
    slices with data, blackbody, colour bar, L/R), saved in `<out_dir>/figures/<group>_scm_inj_centered.png` and shown in the notebook.
    One colour scale for all group maps: `vmin` (None = 0, all positive values shown; given: lower values hidden) to `vmax` (None =
    99th percentile of the positive values of all group maps, rounded up). The difference maps are not drawn (blackbody shows positive
    values only); they are in the folder as NIfTI. Returns (the PNG files, the colour scale as text)."""
    out_dir = Path(out_dir)
    maps = sorted(p for p in out_dir.glob("*_scm_inj_centered.nii.gz") if "_minus_" not in p.name)
    background = out_dir / "reference_struct.nii.gz"
    if not maps:
        print("[WARN] No group maps for figures.")
        return [], ""
    if not background.exists():
        print("[WARN] No reference_struct.nii.gz (no structural image of the reference found): no figures.")
        return [], ""
    if vmax is None:
        positive = np.concatenate([d[np.isfinite(d) & (d > 0)] for d in (np.asarray(nib.load(str(p)).dataobj, dtype=np.float32) for p in maps)])
        vmax = max(1.0, float(np.ceil(np.percentile(positive, 99)))) if positive.size else 1.0
    if vmin is not None and vmin >= vmax:
        raise ValueError(f"Colour scale: min ({vmin:g}) must be below max ({vmax:g}).")
    scale = f"{'0 (automatic, all positive values shown)' if vmin is None else f'{vmin:g} (lower values hidden)'} to {vmax:g} %"
    if show:
        print(f"Colour scale: {scale}")
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    pngs = []
    for path in maps:
        name = path.name.replace("_scm_inj_centered.nii.gz", "")
        slice_axis = int(np.argmax(nib.load(str(path)).header.get_zooms()[:3]))
        png = render_scm_figure(background, path, fig_dir / f"{name}_scm_inj_centered.png", vmin, vmax, slice_axis=slice_axis,
                                title=f"{name}: group mean, centred on the injection site")
        if png:
            pngs.append(png)
            if show:
                print(f"[OK] {png}")
                from IPython.display import Image, display
                display(Image(filename=str(png)))
    return pngs, scale
