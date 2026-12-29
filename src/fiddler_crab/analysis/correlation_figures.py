#!/usr/bin/env python3

"""
Figures of male and female correlation functions (`crab analyze correlation-figures`).

Reads the ``correlations.csv`` that ``crab analyze correlations`` wrote and
draws, with one column per camera and the bootstrap (or Bartlett) band shaded:

- ``pair_correlation.png``: g(r) of males, females and male-female pairs, and
  the female/male ratio;
- ``time_mixed_ratio.png``: the same for the same-time / time-mixed ratio R(r);
- ``nearest_neighbour.png``: nearest same-sex and other-sex distance CDFs;
- ``msd.png``: mean squared displacement and the female/male ratio;
- ``alpha2.png`` and ``vacf.png``: non-Gaussian parameter and velocity ACF;
- ``van_hove.png``: self van Hove radial densities at three lags;
- ``density_acf.png``: count and cell-density autocorrelations;
- ``cross_correlation.png``: male-female count and cell-density cross-correlations;
- ``comparison_summary.png``: every female-male contrast with its paired 95%
  band, filled where the band excludes no difference;
- ``comparison_curves.png``: those contrasts as functions of lag and separation;
- ``van_hove_scaled.png``: displacement densities in units of each sex's own
  rms displacement, against the Gaussian of the same MSD;
- ``headline.csv``: a few values per camera read off these curves.

Males are blue, females red, cross terms and ratios black; in the comparison
figures the cameras are black (solid) and grey (dashed). Separations under
``DETECTION_PX`` are greyed: there the curves mix crabs with duplicate and
cross-model detections of one animal.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ----- numerics -----
import numpy as np
import pandas as pd

# ----- plotting -----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

# ============================================================
# CONSTANTS
# ============================================================

COLOR = {"male": "#1f4e9c", "female": "#c0392b", "cross": "black", "ratio": "black",
         "male_to_female": "#1f4e9c", "female_to_male": "#c0392b"}
LABEL = {"male": "Males", "female": "Females", "cross": "Male-female", "ratio": "Females / males",
         "male_to_female": "Male to nearest female", "female_to_male": "Female to nearest male"}
DT = 1001 / 30000                      # frame interval, s (as in correlations.DT)
DETECTION_PX = 25.0                    # below this, pairs are dominated by detection artefacts
RC: Dict[str, Any] = {"font.family": "serif", "mathtext.fontset": "cm", "font.size": 14,
                      "axes.linewidth": 1.0, "xtick.direction": "in", "ytick.direction": "in",
                      "xtick.top": False, "ytick.right": False}

# ============================================================
# HELPERS
# ============================================================


def curve(table: pd.DataFrame, camera: str, quantity: str, group: str) -> pd.DataFrame:
    """One curve, sorted by x, without NaN values."""
    c = table[(table.camera == camera) & (table.quantity == quantity) & (table.group == group)]
    assert len(c) > 0, f"no curve {camera} {quantity} {group}"
    c = c.sort_values("x")
    out = c[np.isfinite(c.value)]
    assert out.x.is_monotonic_increasing
    return out


def draw(ax: plt.Axes, c: pd.DataFrame, group: str, ls: str = "-", label: Optional[str] = None,
         marker: Optional[str] = None) -> None:
    """A curve and its band."""
    color = COLOR[group]
    ax.fill_between(c.x, c.lo, c.hi, color=color, alpha=0.18, lw=0)
    ax.plot(c.x, c.value, ls=ls, lw=2.0, color=color, marker=marker, ms=4,
            label=LABEL[group] if label is None else label)
    assert len(ax.lines) > 0


def guide(ax: plt.Axes, y: float) -> None:
    """A reference line under the data, without a legend entry."""
    assert np.isfinite(y)
    ax.axhline(y, color="0.6", lw=0.8, zorder=0)


def grey_detection(ax: plt.Axes) -> None:
    """Shade separations below DETECTION_PX."""
    ax.axvspan(0, DETECTION_PX, color="0.9", lw=0, zorder=0)
    assert DETECTION_PX > 0


def fit_beyond_detection(ax: plt.Axes, curves: Sequence[pd.DataFrame], floor: Optional[float] = None) -> None:
    """y limits from the bands at separations >= DETECTION_PX (the spike below is greyed, not scaled to)."""
    lo = min(float(c.lo[c.x >= DETECTION_PX].min()) for c in curves)
    hi = max(float(c.hi[c.x >= DETECTION_PX].max()) for c in curves)
    assert np.isfinite(lo) and np.isfinite(hi) and hi > lo, (lo, hi)
    pad = 0.08 * (hi - lo)
    ax.set_ylim(lo - pad if floor is None else floor, hi + pad)


def panel_grid(cameras: Sequence[str], rows: int, height: float) -> Tuple[plt.Figure, np.ndarray]:
    """``rows`` x cameras panels, titled by camera on the top row."""
    fig, axes = plt.subplots(rows, len(cameras), figsize=(5.0 * len(cameras), height), squeeze=False,
                             sharex="col")
    for ax, cam in zip(axes[0], cameras):
        ax.set_title(cam.replace("Crab_Cam_", "Camera ").replace("_", "."))
    assert axes.shape == (rows, len(cameras))
    return fig, axes


def finish(fig: plt.Figure, axes: np.ndarray, path: Path, dpi: int, ncol: int) -> Path:
    """Shared legend beneath the panels (from the first panel of each row), then save."""
    handles: List[Any] = []
    labels: List[str] = []
    for ax in axes[:, 0]:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    assert handles, "no labelled curves"
    fig.tight_layout()
    fig.legend(handles, labels, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    assert path.is_file()
    print(f"wrote {path}", flush=True)
    return path

# ============================================================
# FIGURES
# ============================================================


def pair_figure(table: pd.DataFrame, cameras: Sequence[str], quantity: str, ylabel: str,
                path: Path, dpi: int) -> Path:
    """Per-sex and cross curves of a pair statistic (top) and their female/male ratio (bottom)."""
    fig, axes = panel_grid(cameras, 2, 7.0)
    for j, cam in enumerate(cameras):
        top = [curve(table, cam, quantity, group) for group in ("male", "female", "cross")]
        for c, group in zip(top, ("male", "female", "cross")):
            draw(axes[0, j], c, group)
        ratio = curve(table, cam, quantity, "ratio")
        draw(axes[1, j], ratio, "ratio")
        fit_beyond_detection(axes[0, j], top, floor=0.0)
        fit_beyond_detection(axes[1, j], [ratio])
        for ax in axes[:, j]:
            grey_detection(ax)
            guide(ax, 1.0)
            ax.set_xlim(0, 2000)
        axes[1, j].set_xlabel(r"Pair Separation, $r$ (px)")
    axes[0, 0].set_ylabel(ylabel)
    axes[1, 0].set_ylabel("Female / Male")
    return finish(fig, axes, path, dpi, ncol=4)


def nn_figure(table: pd.DataFrame, cameras: Sequence[str], path: Path, dpi: int) -> Path:
    """Nearest same-sex (solid) and other-sex (dashed) distance CDFs."""
    fig, axes = panel_grid(cameras, 1, 4.2)
    for j, cam in enumerate(cameras):
        ax = axes[0, j]
        for group, ls in (("male", "-"), ("female", "-"), ("male_to_female", "--"), ("female_to_male", "--")):
            label = {"male": "Male to nearest male", "female": "Female to nearest female"}.get(group, LABEL[group])
            draw(ax, curve(table, cam, "nearest_neighbour_cdf", group), group, ls=ls, label=label)
        grey_detection(ax)
        ax.set(xlim=(0, 500), ylim=(0, 1), xlabel=r"Distance, $r$ (px)")
    axes[0, 0].set_ylabel(r"Cumulative Fraction, $F(r)$")
    return finish(fig, axes, path, dpi, ncol=2)


def msd_figure(table: pd.DataFrame, cameras: Sequence[str], path: Path, dpi: int) -> Path:
    """MSD of each sex (log-log, top) and the female/male MSD ratio (bottom)."""
    fig, axes = panel_grid(cameras, 2, 7.0)
    for j, cam in enumerate(cameras):
        for sex in ("male", "female"):
            draw(axes[0, j], curve(table, cam, "msd", sex), sex, marker="o")
        draw(axes[1, j], curve(table, cam, "msd", "ratio"), "ratio", marker="o")
        axes[0, j].set(xscale="log", yscale="log")
        axes[1, j].set(xscale="log", ylim=(0, 1.2))
        guide(axes[1, j], 1.0)
        axes[1, j].set_xlabel(r"Lag, $\tau$ (s)")
    axes[0, 0].set_ylabel(r"MSD, $\langle \Delta r^2 \rangle$ (px$^2$)")
    axes[1, 0].set_ylabel("Female / Male")
    return finish(fig, axes, path, dpi, ncol=3)


def lag_figure(table: pd.DataFrame, cameras: Sequence[str], quantity: str, ylabel: str,
               logx: bool, path: Path, dpi: int) -> Path:
    """One row: a lag-dependent quantity of both sexes."""
    fig, axes = panel_grid(cameras, 1, 4.2)
    for j, cam in enumerate(cameras):
        ax = axes[0, j]
        for sex in ("male", "female"):
            draw(ax, curve(table, cam, quantity, sex), sex, marker="o")
        guide(ax, 0.0)
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(r"Lag, $\tau$ (s)")
    axes[0, 0].set_ylabel(ylabel)
    return finish(fig, axes, path, dpi, ncol=2)


def van_hove_figure(table: pd.DataFrame, cameras: Sequence[str], lags: Sequence[int],
                    path: Path, dpi: int) -> Path:
    """Self van Hove radial densities; line style marks the lag."""
    fig, axes = panel_grid(cameras, 1, 4.6)
    styles = ["-", "--", ":"]
    for j, cam in enumerate(cameras):
        ax = axes[0, j]
        for lag, ls in zip(lags, styles):
            for sex in ("male", "female"):
                c = curve(table, cam, f"van_hove_{lag}", sex)
                c = c[c.value > 0].assign(lo=lambda d: d.lo.clip(lower=1e-9))
                draw(ax, c, sex, ls=ls, label=rf"{LABEL[sex]}, $\tau = {lag * 1001 / 30000:.2f}$ s")
        ax.set(xscale="log", yscale="log", xlim=(0.1, 2000), ylim=(1e-6, 10),
               xlabel=r"Displacement, $r$ (px)")
    axes[0, 0].set_ylabel(r"Density, $p(r;\tau)$ (px$^{-1}$)")
    return finish(fig, axes, path, dpi, ncol=3)


def density_figure(table: pd.DataFrame, cameras: Sequence[str], path: Path, dpi: int) -> Path:
    """Count ACF (top) and cell-density ACF (bottom) of both sexes, with Bartlett bands."""
    fig, axes = panel_grid(cameras, 2, 7.0)
    for j, cam in enumerate(cameras):
        for i, quantity in enumerate(("count_acf", "cell_acf")):
            for sex in ("male", "female"):
                draw(axes[i, j], curve(table, cam, quantity, sex), sex)
            guide(axes[i, j], 0.0)
        axes[1, j].set_xlabel(r"Lag, $\tau$ (s)")
    axes[0, 0].set_ylabel(r"Count ACF, $C_N(\tau)$")
    axes[1, 0].set_ylabel(r"Cell ACF, $C_\rho(\tau)$")
    return finish(fig, axes, path, dpi, ncol=2)


def cross_figure(table: pd.DataFrame, cameras: Sequence[str], path: Path, dpi: int) -> Path:
    """Male-female cross-correlation of counts (top, grey = independence null) and cell densities (bottom)."""
    fig, axes = panel_grid(cameras, 2, 7.0)
    for j, cam in enumerate(cameras):
        count = curve(table, cam, "count_cross_correlation", "cross")
        ax = axes[0, j]
        ax.plot(count.x, count.hi, ls="--", lw=1.2, color="0.45", label="Independent sexes, 95%")
        ax.plot(count.x, count.lo, ls="--", lw=1.2, color="0.45")
        ax.plot(count.x, count.value, lw=2.0, color="black", label=r"Males at $t$, females at $t + \tau$")
        cell = curve(table, cam, "cell_cross_correlation", "cross")
        axes[1, j].fill_between(cell.x, cell.lo, cell.hi, color="black", alpha=0.18, lw=0,
                                label="Cell bootstrap, 95%")
        axes[1, j].plot(cell.x, cell.value, lw=2.0, color="black")
        for ax in axes[:, j]:
            guide(ax, 0.0)
        axes[1, j].set_xlabel(r"Lag, $\tau$ (s)")
    axes[0, 0].set_ylabel(r"Count, $C_{MF}(\tau)$")
    axes[1, 0].set_ylabel(r"Cell Density, $C_{MF}(\tau)$")
    return finish(fig, axes, path, dpi, ncol=3)

# ============================================================
# COMPARISON FIGURES
# ============================================================

CAMERA_STYLE = ({"color": "black", "ls": "-", "marker": "o"}, {"color": "0.5", "ls": "--", "marker": "s"})

# Forest rows: (label, quantity, group, x); the contrast is a ratio unless the group is "difference".
RATIO_ROWS: Tuple[Tuple[str, str, str, float], ...] = (
    (r"MSD, $\tau = 0.1$ s", "msd", "ratio", 3 * DT),
    (r"MSD, $\tau = 1$ s", "msd", "ratio", 30 * DT),
    (r"MSD, $\tau = 10$ s", "msd", "ratio", 300 * DT),
    (r"$\alpha_2$, $\tau = 1$ s", "alpha2", "ratio", 30 * DT),
    (r"$\alpha_2$, $\tau = 10$ s", "alpha2", "ratio", 300 * DT),
    (r"$g(r)$, 50-100 px", "pair_correlation_window", "ratio", 75.0),
    (r"$g(r)$, 100-200 px", "pair_correlation_window", "ratio", 150.0),
    (r"$g(r)$, 1000-2000 px", "pair_correlation_window", "ratio", 1500.0),
    (r"$R(r)$, 25-50 px", "time_mixed_ratio_window", "ratio", 37.5),
    (r"$R(r)$, 50-100 px", "time_mixed_ratio_window", "ratio", 75.0),
    (r"$R(r)$, 100-200 px", "time_mixed_ratio_window", "ratio", 150.0),
    ("Median same-sex NN distance", "nearest_neighbour_median", "ratio", 0.0),
)
DIFFERENCE_ROWS: Tuple[Tuple[str, str, str, float], ...] = (
    (r"VACF, $\tau = 1$ s", "vacf", "difference", 30 * DT),
    (r"VACF, $\tau = 5$ s", "vacf", "difference", 150 * DT),
    (r"VACF, $\tau = 10$ s", "vacf", "difference", 300 * DT),
    (r"NN CDF, $r = 100$ px", "nearest_neighbour_cdf", "difference", 100.0),
    (r"NN CDF, $r = 200$ px", "nearest_neighbour_cdf", "difference", 200.0),
)


def point(table: pd.DataFrame, camera: str, quantity: str, group: str, x: float) -> pd.Series:
    """The row of one curve nearest to ``x`` (within 1%)."""
    c = curve(table, camera, quantity, group)
    i = int(np.argmin(np.abs(c.x.to_numpy() - x)))
    row = c.iloc[i]
    assert abs(row.x - x) <= 0.01 * max(abs(x), 1.0), (quantity, group, x, row.x)
    return row


def forest_panel(ax: plt.Axes, table: pd.DataFrame, cameras: Sequence[str],
                 rows: Sequence[Tuple[str, str, str, float]], reference: float) -> None:
    """One marker and 95% bar per camera and row; filled when the bar excludes ``reference``."""
    n = len(rows)
    offsets = np.linspace(-0.15, 0.15, len(cameras))
    for j, cam in enumerate(cameras):
        style = CAMERA_STYLE[j % len(CAMERA_STYLE)]
        for i, (_, quantity, group, x) in enumerate(rows):
            r = point(table, cam, quantity, group, x)
            y = n - 1 - i + offsets[j]
            differs = not (r.lo <= reference <= r.hi)
            ax.plot([r.lo, r.hi], [y, y], color=style["color"], lw=2.0, solid_capstyle="butt")
            ax.plot([r.value], [y], marker=style["marker"], ms=8, color=style["color"], mew=1.5,
                    mfc=style["color"] if differs else "white", ls="none",
                    label=cam.replace("Crab_Cam_", "Camera ").replace("_", ".") if i == 0 else None)
    ax.axvline(reference, color="0.6", lw=0.8, zorder=0)
    ax.set_yticks(range(n))
    ax.set_yticklabels([label for label, *_ in rows][::-1])
    ax.set_ylim(-0.6, n - 0.4)
    assert len(ax.get_yticks()) == n


def summary_figure(table: pd.DataFrame, cameras: Sequence[str], path: Path, dpi: int) -> Path:
    """Forest plot of every female-male contrast: ratios (top, log axis) and differences (bottom)."""
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 10.0),
                             gridspec_kw={"height_ratios": [len(RATIO_ROWS), len(DIFFERENCE_ROWS) + 1]})
    forest_panel(axes[0], table, cameras, RATIO_ROWS, 1.0)
    axes[0].set_xscale("log")
    ticks = [0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5]
    lo, hi = axes[0].get_xlim()
    axes[0].set_xticks([t for t in ticks if lo <= t <= hi])
    axes[0].set_xticklabels([f"{t:g}" for t in ticks if lo <= t <= hi])
    axes[0].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axes[0].set_xlabel("Female / Male")
    for y in (6.5, 3.5, 0.5):                          # between the motion, g, R and NN rows
        axes[0].axhline(y, color="0.85", lw=0.8, zorder=0)
    forest_panel(axes[1], table, cameras, DIFFERENCE_ROWS, 0.0)
    axes[1].set_xlabel("Female $-$ Male")
    for ax, (low, high) in zip(axes, (("females lower", "females higher"),) * 2):
        ax.text(0.02, 1.01, low, transform=ax.transAxes, ha="left", va="bottom", fontsize=12, color="0.4")
        ax.text(0.98, 1.01, high, transform=ax.transAxes, ha="right", va="bottom", fontsize=12, color="0.4")
    handles, labels = axes[0].get_legend_handles_labels()
    filled = plt.Line2D([], [], marker="o", color="black", ls="none", ms=8, label="95% band excludes no difference")
    hollow = plt.Line2D([], [], marker="o", color="black", mfc="white", ls="none", ms=8,
                        label="95% band includes no difference")
    fig.tight_layout()
    fig.legend(handles + [filled, hollow], labels + [filled.get_label(), hollow.get_label()],
               loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    assert path.is_file()
    print(f"wrote {path}", flush=True)
    return path


def contrast(ax: plt.Axes, table: pd.DataFrame, cameras: Sequence[str], quantity: str, group: str) -> List[pd.DataFrame]:
    """Both cameras' contrast curves with their bands, one style per camera."""
    out = []
    for j, cam in enumerate(cameras):
        style = CAMERA_STYLE[j % len(CAMERA_STYLE)]
        c = curve(table, cam, quantity, group)
        ax.fill_between(c.x, c.lo, c.hi, color=style["color"], alpha=0.18, lw=0)
        ax.plot(c.x, c.value, color=style["color"], ls=style["ls"], lw=2.0,
                label=cam.replace("Crab_Cam_", "Camera ").replace("_", "."))
        out.append(c)
    assert out
    return out


def contrast_figure(table: pd.DataFrame, cameras: Sequence[str], path: Path, dpi: int) -> Path:
    """Female-male contrasts as functions: motion (top row) and space (bottom row)."""
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.0))
    panels = ((0, 0, "msd", "ratio", r"MSD, Female / Male", True),
              (0, 1, "alpha2", "ratio", r"$\alpha_2$, Female / Male", True),
              (0, 2, "vacf", "difference", r"VACF, Female $-$ Male", False),
              (1, 0, "pair_correlation", "ratio", r"$g(r)$, Female / Male", False),
              (1, 1, "time_mixed_ratio", "ratio", r"$R(r)$, Female / Male", False),
              (1, 2, "nearest_neighbour_cdf", "difference", r"NN CDF, Female $-$ Male", False))
    for i, j, quantity, group, ylabel, logx in panels:
        ax = axes[i, j]
        curves = contrast(ax, table, cameras, quantity, group)
        guide(ax, 0.0 if group == "difference" else 1.0)
        ax.set_ylabel(ylabel)
        if i == 0:
            ax.set_xlabel(r"Lag, $\tau$ (s)")
            if logx:
                ax.set_xscale("log")
        else:
            grey_detection(ax)
            ax.set_xlabel(r"Separation, $r$ (px)")
            ax.set_xlim(0, 500 if quantity == "nearest_neighbour_cdf" else 2000)
            if quantity != "nearest_neighbour_cdf":
                fit_beyond_detection(ax, curves)
    axes[0, 0].set_ylim(0, 1.2)
    return finish(fig, axes[:, :1], path, dpi, ncol=len(cameras))


def scaled_van_hove_figure(table: pd.DataFrame, cameras: Sequence[str], lags: Sequence[int],
                           path: Path, dpi: int) -> Path:
    """Van Hove densities in units of each sex's own rms displacement, with the Gaussian of the same MSD."""
    fig, axes = plt.subplots(1, len(lags), figsize=(5.0 * len(lags), 4.4), sharey=True, squeeze=False)
    u = np.geomspace(1e-2, 30, 300)
    for ax, lag in zip(axes[0], lags):
        for j, cam in enumerate(cameras):
            ls = CAMERA_STYLE[j % len(CAMERA_STYLE)]["ls"]
            for sex in ("male", "female"):
                sigma = float(np.sqrt(point(table, cam, "msd", sex, lag * DT).value))
                c = curve(table, cam, f"van_hove_{lag}", sex)
                c = c[c.value > 0]
                name = cam.replace("Crab_Cam_", "Camera ").replace("_", ".")
                ax.plot(c.x / sigma, c.value * sigma, color=COLOR[sex], ls=ls, lw=2.0, label=f"{LABEL[sex]}, {name}")
        ax.plot(u, 2 * u * np.exp(-u**2), color="0.6", ls=":", lw=2.0, label="Gaussian, same MSD")
        ax.set(xscale="log", yscale="log", xlim=(1e-2, 30), ylim=(1e-5, 20),
               title=rf"$\tau = {lag * DT:.2f}$ s", xlabel=r"Scaled Displacement, $r / \sqrt{\mathrm{MSD}}$")
    axes[0, 0].set_ylabel(r"Scaled Density, $\sqrt{\mathrm{MSD}}\, p(r;\tau)$")
    return finish(fig, axes[:, :1], path, dpi, ncol=3)

# ============================================================
# HEADLINE NUMBERS
# ============================================================


def headline(table: pd.DataFrame, cameras: Sequence[str]) -> pd.DataFrame:
    """A few values per camera and group, read off the curves (value with band)."""
    rows = []
    picks = [("pair_correlation", (100, 200)), ("pair_correlation", (1000, 2000)),
             ("time_mixed_ratio", (50, 100)), ("time_mixed_ratio", (100, 200)),
             ("msd", (0.9, 1.1)), ("msd", (9.0, 11.0)), ("vacf", (0.9, 1.1)), ("vacf", (9.0, 11.0)),
             ("alpha2", (0.9, 1.1))]
    for cam in cameras:
        for quantity, (lo, hi) in picks:
            sel = table[(table.camera == cam) & (table.quantity == quantity) & (table.x >= lo) & (table.x <= hi)]
            for group, g in sel.groupby("group"):
                rows.append({"camera": cam, "quantity": quantity, "x_range": f"{lo}-{hi}", "group": group,
                             "value": g.value.mean(), "lo": g.lo.mean(), "hi": g.hi.mean()})
        for group in ("male", "female", "male_to_female", "female_to_male"):
            c = curve(table, cam, "nearest_neighbour_cdf", group)
            rows.append({"camera": cam, "quantity": "nearest_neighbour_median", "x_range": "", "group": group,
                         "value": float(np.interp(0.5, c.value, c.x)), "lo": float(np.interp(0.5, c.hi, c.x)),
                         "hi": float(np.interp(0.5, c.lo, c.x))})
    out = pd.DataFrame(rows)
    assert len(out) > 0 and set(out.camera) == set(cameras)
    return out

# ============================================================
# COMMAND
# ============================================================


def main(argv: Optional[Sequence[str]] = None) -> int:
    """`crab analyze correlation-figures DIR`: every figure from DIR/correlations.csv."""
    parser = argparse.ArgumentParser(prog="crab analyze correlation-figures", description=__doc__.split("\n\n")[0])
    parser.add_argument("tables", type=Path, help="folder holding correlations.csv")
    parser.add_argument("--out", type=Path, default=None, help="figure folder (default: <tables>/figures)")
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args(argv)
    table = pd.read_csv(args.tables / "correlations.csv")
    out = args.out or args.tables / "figures"
    out.mkdir(parents=True, exist_ok=True)
    cameras = sorted(table.camera.unique())
    lags = sorted(int(q.rsplit("_", 1)[1]) for q in table.quantity.unique() if q.startswith("van_hove_"))
    plt.style.use(RC)
    assert "msd" in set(table.quantity), "not a correlations table"
    pair_figure(table, cameras, "pair_correlation", r"Pair Correlation, $g(r)$", out / "pair_correlation.png", args.dpi)
    pair_figure(table, cameras, "time_mixed_ratio", r"Same-Time / Time-Mixed, $R(r)$",
                out / "time_mixed_ratio.png", args.dpi)
    nn_figure(table, cameras, out / "nearest_neighbour.png", args.dpi)
    msd_figure(table, cameras, out / "msd.png", args.dpi)
    lag_figure(table, cameras, "alpha2", r"Non-Gaussianity, $\alpha_2(\tau)$", True, out / "alpha2.png", args.dpi)
    lag_figure(table, cameras, "vacf", r"Velocity ACF, $C_v(\tau)$", False, out / "vacf.png", args.dpi)
    van_hove_figure(table, cameras, lags, out / "van_hove.png", args.dpi)
    density_figure(table, cameras, out / "density_acf.png", args.dpi)
    cross_figure(table, cameras, out / "cross_correlation.png", args.dpi)
    summary_figure(table, cameras, out / "comparison_summary.png", args.dpi)
    contrast_figure(table, cameras, out / "comparison_curves.png", args.dpi)
    scaled_van_hove_figure(table, cameras, lags, out / "van_hove_scaled.png", args.dpi)
    headline(table, cameras).to_csv(out / "headline.csv", index=False)
    print(f"wrote {out}", flush=True)
    return 0

# ============================================================
# __main__
# ============================================================

if __name__ == "__main__":
    raise SystemExit(main())
