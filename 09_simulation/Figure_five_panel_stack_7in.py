#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Desktop 7 in 幅の 5 パネル縦スタック図を生成する。

A–E を個別 PDF として描画し、パネル間隔を揃えて
`Figure_five_panel_stack_7in.pdf` に結合する（既定は Desktop へ保存）。

パネル順:
  A  h_evolution three_snapshots (hxlim ±50)
  B  spacetime horizontal
  C  max_displacement three_stages
  D  modal_amplitude three_stages
  E  dispersion three_stages

レイアウト（現行 Desktop 版）:
  - 図幅 7.0 in、正方形パネル辺 1.0 in
  - 3 パネル横ギャップ 0.55 in、B–D 幅縮小 0.45 in、右シフト 0.34 in
  - 縦パネル間隔 0.78 in、ページ高さ 22.00 cm
  - A/E: fig top → title 0.04 in、panel → title 0.05 in
  - B–D: panel → Age / Time ラベル 0.225 in、panel → tick 0.100 in
  - C: 左 y 0–8、右 y 0–0.6（左 4 ↔ 右 0.3 の比率）
  - D: 左 y 上限 50（log）、n=1 は PDF で見える点線パターン（線幅は他モードと同じ）
  - パネルラベル A–E: Arial 12 pt bold
    横: axes 左端 -55 pt、縦: axes 上端 +10 pt
  - D: legend を少し下へ
  - 縦スタック間隔: 上段下側軸ラベル下端 ↔ 下段上側軸ラベル上端 = 0.12 in
  - ページ最上端 → A 上端の余白 (STACK_TOP_MARGIN)
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import matplotlib
import matplotlib.ticker as mticker

matplotlib.use("Agg")

import numpy as np

import figures.plot_config as pc
import simulation.Figure_h_evolution_and_spacetime as hmod
import simulation.Figure_max_displacement_P_coupling as mmod
import simulation.Figure_modal_amplitude_evolution as dmod
from figures.plot_config import (
    age_offset_from_meta,
    as_simulation_time,
    label_fontsize,
)
from simulation.Figure_dispersion_P_coupling import (
    make_dispersion_snapshots_three_stages_figure,
    mu_from_meta,
)
from simulation.Figure_h_evolution_and_spacetime import (
    _THREE_SNAPSHOT_H_XLIM_FIXED,
    _THREE_SNAPSHOT_H_XTICKS_FIXED,
    make_h_evolution_three_snapshots_figure,
    make_horizontal_spacetime_figure,
)
from simulation.Figure_max_displacement_P_coupling import make_max_displacement_figure
from simulation.Figure_modal_amplitude_evolution import (
    _THREE_STAGES_MODE_LINE_STYLES,
    _THREE_STAGES_PLOT_MODES,
    make_modal_amplitude_figure,
)
from simulation.buckling_simulation_P_coupling import (
    P_cr_theory_linear,
    compute_H_series,
    estimate_t_cr_sim_from_H_minimum,
    estimate_t_rise_sim_from_H_rise,
    estimate_t_slow_sim_from_H_growth_rate,
    _DEFAULT_EI as EI,
    _DEFAULT_H_RISE,
    _DEFAULT_K_S as k_s,
    _DEFAULT_L0 as L0,
    _DEFAULT_N,
    _DEFAULT_NOISE_STD,
)
from simulation.simulation_figure_config import load_active_simulation

# ---------------------------------------------------------------------------
# Layout knobs
# ---------------------------------------------------------------------------
ORDER = [
    "Figure_buckling_P_coupling_h_evolution_three_snapshots_hxlim_pm50.pdf",
    "Figure_buckling_P_coupling_spacetime_horizontal.pdf",
    "Figure_max_displacement_P_coupling_three_stages.pdf",
    "Figure_modal_amplitude_evolution_three_stages.pdf",
    "Figure_dispersion_snapshots_three_stages.pdf",
]
TITLE_FIGS = {ORDER[0], ORDER[4]}
BD_FIGS = {ORDER[1], ORDER[2], ORDER[3]}
PANEL_LETTERS = {
    ORDER[0]: "A",
    ORDER[1]: "B",
    ORDER[2]: "C",
    ORDER[3]: "D",
    ORDER[4]: "E",
}

W = 7.0
TARGET_SIDE = 1.0
HORIZ_BASE_H = 3.0 * W / 8.4
# Legacy axes-box gap (reference only).
PANEL_TO_PANEL = 0.78
# Stack spacing: bottom axis-label of upper row ↔ top axis-label of lower row.
LABEL_TO_LABEL_GAP = 0.12
# Extra crop margin around axis labels (keep small so adjacent crops do not
# paint over the previous row's bottom xlabel).
LABEL_CROP_EDGE = 0.02
# White space above panel A on the stacked page (shifts whole stack down).
STACK_TOP_MARGIN = 0.08
PAD = 0.40
THREE_PANEL_GAP = 0.55
HORIZ_WIDTH_SHRINK = 0.45
SHIFT_RIGHT = 0.34
TITLE_GAP_TARGET = 0.05
AGE_GAP_TARGET = 0.225
XLABEL_GAP_TARGET = 0.225
TICK_GAP_TARGET = 0.100
FIG_TOP_TO_TITLE = 0.04
TARGET_PAGE_H_CM = 22.0
TARGET_PAGE_H_IN = TARGET_PAGE_H_CM / 2.54

# C: left 5 ↔ right 0.4; left ylim −0.5–8 → right scales by 0.4/5
C_LEFT_YMIN = -0.5
C_LEFT_YMAX = 8.0
C_RIGHT_SCALE = 0.4 / 5.0
C_RIGHT_YMIN = C_LEFT_YMIN * C_RIGHT_SCALE
C_RIGHT_YMAX = C_LEFT_YMAX * C_RIGHT_SCALE
# D: 10^{-4} – 5×10^{1}; major ticks every decade through 10^{1}
D_LEFT_YMIN = 1.0e-4
D_LEFT_YMAX = 5.0e1
D_YTICKS = (1e-3, 1e-1, 1e1)

STACK_NAME = "Figure_five_panel_stack_7in.pdf"


def _clear_layout_caches() -> None:
    hmod._three_snapshot_equal_axes_bbox_cache = None
    hmod._horizontal_spacetime_axes_bbox_cache = None
    hmod._horizontal_spacetime_figsize_cache = None
    hmod._horizontal_left_ylabel_axes_x_cache = None
    hmod._horizontal_left_ylabel_offset_pt_cache = None


def _measure_side(fig_h: float) -> float:
    hmod._THREE_SNAPSHOT_EQUAL_FIGSIZE = (W, fig_h)
    _clear_layout_caches()
    return hmod.three_snapshot_equal_axes_bboxes()[0][3] * fig_h


def _calibrate_square_side() -> float:
    lo, hi = 1.5, 2.6
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        if _measure_side(mid) > TARGET_SIDE:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def _apply_layout_overrides() -> dict:
    """Patch figsize / bbox caches for Desktop 7 in stack. Returns originals to restore."""
    orig = {
        "snap": hmod._THREE_SNAPSHOT_EQUAL_FIGSIZE,
        "horiz": hmod._HORIZONTAL_SPACETIME_FIGSIZE,
        "closer": hmod._FIVE_FIGURE_LEFT_YLABEL_CLOSER_PT,
        "apply5": hmod.apply_five_figure_label_sizes,
        "head": mmod._THREE_STAGES_YMAX_HEADROOM,
        "d_ylim": dmod._THREE_STAGES_YLIM,
    }
    hmod._HORIZONTAL_SPACETIME_FIGSIZE = (W, HORIZ_BASE_H)
    hmod._FIVE_FIGURE_LEFT_YLABEL_CLOSER_PT = 0.0
    hmod.apply_five_figure_label_sizes = lambda fig: None
    mmod._THREE_STAGES_YMAX_HEADROOM = 0.0
    dmod._THREE_STAGES_YLIM = (D_LEFT_YMIN, D_LEFT_YMAX)

    snap_h = _calibrate_square_side()
    _clear_layout_caches()
    hmod._THREE_SNAPSHOT_EQUAL_FIGSIZE = (W, snap_h)
    nat = hmod.three_snapshot_equal_axes_bboxes()
    hb = hmod.horizontal_spacetime_axes_bbox()
    left0 = hb[0] + SHIFT_RIGHT / W
    new_w = hb[2] - HORIZ_WIDTH_SHRINK / W
    if (left0 + new_w) * W > 6.15:
        new_w = 6.15 / W - left0
    hmod._horizontal_spacetime_axes_bbox_cache = [left0, hb[1], new_w, hb[3]]
    y0, h_frac = nat[0][1], nat[0][3]
    w_frac, gap_frac = TARGET_SIDE / W, THREE_PANEL_GAP / W
    boxes, x = [], left0
    for _ in range(3):
        boxes.append([x, y0, w_frac, h_frac])
        x += w_frac + gap_frac
    hmod._three_snapshot_equal_axes_bbox_cache = boxes
    return orig


def _restore_layout_overrides(orig: dict) -> None:
    hmod._THREE_SNAPSHOT_EQUAL_FIGSIZE = orig["snap"]
    hmod._HORIZONTAL_SPACETIME_FIGSIZE = orig["horiz"]
    hmod._FIVE_FIGURE_LEFT_YLABEL_CLOSER_PT = orig["closer"]
    hmod.apply_five_figure_label_sizes = orig["apply5"]
    mmod._THREE_STAGES_YMAX_HEADROOM = orig["head"]
    dmod._THREE_STAGES_YLIM = orig["d_ylim"]
    _clear_layout_caches()


# ---------------------------------------------------------------------------
# Gap measurement / adjustment
# ---------------------------------------------------------------------------
def _panel_edges(ax, dpi: float):
    p0 = ax.transAxes.transform((0, 0))
    p1 = ax.transAxes.transform((1, 1))
    return p0[0] / dpi, p0[1] / dpi, p1[0] / dpi, p1[1] / dpi


def _x_tick_gap(ax, renderer, dpi: float):
    left, bot, right, top = _panel_edges(ax, dpi)
    below = []
    for t in ax.get_xticklabels():
        if not (t.get_visible() and t.get_text().strip()):
            continue
        tb = t.get_window_extent(renderer)
        if (tb.y0 + tb.y1) * 0.5 / dpi < (bot + top) * 0.5:
            below.append(tb)
    if not below:
        return None
    return bot - max(b.y1 for b in below) / dpi


def _y_tick_gap(ax, renderer, dpi: float):
    left, bot, right, top = _panel_edges(ax, dpi)
    leftish = []
    for t in ax.get_yticklabels():
        if not (t.get_visible() and t.get_text().strip()):
            continue
        tb = t.get_window_extent(renderer)
        if (tb.x0 + tb.x1) * 0.5 / dpi < (left + right) * 0.5:
            leftish.append(tb)
    if not leftish:
        return None
    return left - max(b.x1 for b in leftish) / dpi


def _xlabel_gap(ax, renderer, dpi: float):
    if not ax.xaxis.label.get_text().strip() or ax.xaxis.get_label_position() != "bottom":
        return None
    left, bot, right, top = _panel_edges(ax, dpi)
    return bot - ax.xaxis.label.get_window_extent(renderer).y1 / dpi


def _age_label_gap(ax, renderer, dpi: float):
    topax = getattr(ax, "_panel_label_top_axis", None)
    if topax is None or not topax.xaxis.label.get_text().strip():
        return None
    left, bot, right, top = _panel_edges(ax, dpi)
    return topax.xaxis.label.get_window_extent(renderer).y0 / dpi - top


def _title_gap(ax, renderer, dpi: float):
    if not ax.title.get_text().strip():
        return None
    left, bot, right, top = _panel_edges(ax, dpi)
    return ax.title.get_window_extent(renderer).y0 / dpi - top


def _set_title_pad(ax, pad: float) -> None:
    t = ax.title
    ax.set_title(
        t.get_text(),
        pad=pad,
        fontsize=t.get_fontsize(),
        color=t.get_color(),
        fontweight=t.get_fontweight(),
    )


def adjust_tick_gaps(fig) -> None:
    dpi = float(fig.dpi)
    for ax in list(fig.axes):
        targets = [ax]
        top = getattr(ax, "_panel_label_top_axis", None)
        if top is not None:
            targets.append(top)
        for tax in targets:
            need_x = any(
                t.get_visible() and t.get_text().strip() for t in tax.get_xticklabels()
            )
            need_y = any(
                t.get_visible() and t.get_text().strip() for t in tax.get_yticklabels()
            )
            if need_x:
                lo_p, hi_p = 0.0, 12.0
                for _ in range(18):
                    mid = 0.5 * (lo_p + hi_p)
                    tax.tick_params(axis="x", pad=mid)
                    fig.canvas.draw()
                    r = fig.canvas.get_renderer()
                    if tax is top:
                        left, bot, right, ptop = _panel_edges(ax, dpi)
                        tt = [
                            t
                            for t in tax.get_xticklabels()
                            if t.get_visible() and t.get_text().strip()
                        ]
                        if not tt:
                            break
                        gap = min(t.get_window_extent(r).y0 for t in tt) / dpi - ptop
                    else:
                        gap = _x_tick_gap(ax, r, dpi)
                    if gap is None:
                        break
                    if gap > TICK_GAP_TARGET:
                        hi_p = mid
                    else:
                        lo_p = mid
                tax.tick_params(axis="x", pad=0.5 * (lo_p + hi_p))
            if need_y and tax is ax:
                lo_p, hi_p = 0.0, 12.0
                for _ in range(18):
                    mid = 0.5 * (lo_p + hi_p)
                    tax.tick_params(axis="y", pad=mid)
                    fig.canvas.draw()
                    gap = _y_tick_gap(ax, fig.canvas.get_renderer(), dpi)
                    if gap is None:
                        break
                    if gap > TICK_GAP_TARGET:
                        hi_p = mid
                    else:
                        lo_p = mid
                tax.tick_params(axis="y", pad=0.5 * (lo_p + hi_p))
    fig.canvas.draw()


def adjust_label_gaps(fig, *, age_xlabel: bool) -> None:
    """A/E: title gap; B–D: age + xlabel gaps (and xlabel also on A/E)."""
    dpi = float(fig.dpi)
    for ax in fig.axes:
        if not ax.title.get_text().strip():
            continue
        lo_p, hi_p = 0.5, 12.0
        for _ in range(16):
            mid = 0.5 * (lo_p + hi_p)
            _set_title_pad(ax, mid)
            fig.canvas.draw()
            gap = _title_gap(ax, fig.canvas.get_renderer(), dpi)
            if gap is None:
                break
            if gap > TITLE_GAP_TARGET:
                hi_p = mid
            else:
                lo_p = mid
        _set_title_pad(ax, 0.5 * (lo_p + hi_p))

    if age_xlabel:
        for ax in fig.axes:
            top = getattr(ax, "_panel_label_top_axis", None)
            if top is None or not top.xaxis.label.get_text().strip():
                continue
            lo_p, hi_p = -20.0, 40.0
            for _ in range(20):
                mid = 0.5 * (lo_p + hi_p)
                top.xaxis.labelpad = mid
                fig.canvas.draw()
                gap = _age_label_gap(ax, fig.canvas.get_renderer(), dpi)
                if gap is None:
                    break
                if gap > AGE_GAP_TARGET:
                    hi_p = mid
                else:
                    lo_p = mid
            top.xaxis.labelpad = 0.5 * (lo_p + hi_p)

    for ax in fig.axes:
        if not ax.xaxis.label.get_text().strip() or ax.xaxis.get_label_position() != "bottom":
            continue
        lo_p, hi_p = -25.0, 40.0
        for _ in range(22):
            mid = 0.5 * (lo_p + hi_p)
            ax.xaxis.labelpad = mid
            fig.canvas.draw()
            gap = _xlabel_gap(ax, fig.canvas.get_renderer(), dpi)
            if gap is None:
                break
            if gap > XLABEL_GAP_TARGET:
                hi_p = mid
            else:
                lo_p = mid
        ax.xaxis.labelpad = 0.5 * (lo_p + hi_p)
    fig.canvas.draw()


def shift_axes_down_pt(fig, dy_pt: float) -> None:
    """Shift every axes down by dy_pt (increases top white space)."""
    if dy_pt <= 0:
        return
    fh = float(fig.get_size_inches()[1])
    dy = dy_pt / 72.0 / fh
    for ax in fig.axes:
        pos = ax.get_position()
        ax.set_position([pos.x0, max(0.0, pos.y0 - dy), pos.width, pos.height])
    fig.canvas.draw()


def shift_to_fig_top_title_margin(fig, target_in: float) -> None:
    fh = fig.get_size_inches()[1]
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    dpi = float(fig.dpi)
    title_tops = [
        ax.title.get_window_extent(r).y1 / dpi
        for ax in fig.axes
        if ax.title.get_text().strip()
    ]
    if not title_tops:
        return
    dy = (fh - max(title_tops)) - target_in
    bots = []
    for ax in fig.axes:
        bb = ax.get_position()
        if bb.width < 0.05 or bb.height < 0.12:
            continue
        bots.append(bb.y0 * fh)
        if ax.xaxis.label.get_text().strip() and ax.xaxis.get_label_position() == "bottom":
            bots.append(ax.xaxis.label.get_window_extent(r).y0 / dpi)
    min_bot = min(bots) if bots else 0.0
    if dy > 0:
        dy = min(dy, max(0.0, min_bot - 0.02))
    for ax in fig.axes:
        bb = ax.get_position()
        ax.set_position([bb.x0, bb.y0 + dy / fh, bb.width, bb.height])
    fig.canvas.draw()


def bring_legends_to_front(fig) -> None:
    for ax in fig.axes:
        leg = ax.get_legend()
        if leg is None:
            continue
        bb = ax.get_position()
        twins = [
            o
            for o in fig.axes
            if o is not ax
            and abs(o.get_position().x0 - bb.x0) < 1e-4
            and abs(o.get_position().width - bb.width) < 1e-4
        ]
        max_z = max([ax.get_zorder()] + [t.get_zorder() for t in twins] + [0])
        ax.set_zorder(max_z + 2)
        ax.patch.set_visible(False)
        for t in twins:
            if t.get_zorder() >= ax.get_zorder():
                t.set_zorder(ax.get_zorder() - 1)
        leg.set_zorder(max_z + 10)
    fig.canvas.draw()


def _main_ax(fig):
    cands = [
        ax
        for ax in fig.axes
        if ax.get_position().width > 0.2 and ax.get_position().height > 0.2
    ]
    return max(cands, key=lambda a: a.get_position().width * a.get_position().height)


def _find_c_axes(fig):
    left_ax = right_ax = None
    for ax in fig.axes:
        if ax.get_position().width < 0.2 or ax.get_position().height < 0.2:
            continue
        ylab = ax.yaxis.label.get_text() or ""
        if "H(t)" in ylab:
            left_ax = ax
        elif "P(t)" in ylab or "Axial" in ylab:
            right_ax = ax
    if left_ax is None:
        left_ax = next(ax for ax in fig.axes if ax.get_position().width > 0.2)
    if right_ax is None:
        bb = left_ax.get_position()
        for ax in fig.axes:
            if ax is left_ax:
                continue
            ob = ax.get_position()
            if (
                abs(ob.x0 - bb.x0) < 1e-4
                and abs(ob.width - bb.width) < 1e-4
                and ax.get_position().height > 0.2
            ):
                right_ax = ax
                break
    return left_ax, right_ax


def _boost_d_n1(fig) -> None:
    """Keep n=1 lw equal to other modes; use a PDF-visible dash pattern."""
    ax = _main_ax(fig)
    for line in ax.get_lines():
        if "n=1" not in str(line.get_label()).replace(" ", ""):
            continue
        line.set_linewidth(1.2)
        line.set_alpha(1.0)
        line.set_zorder(8)
        line.set_dashes([1.5, 0.9])
        break


def _nudge_d_legend(fig) -> None:
    """Move D legend slightly downward (keep lower-right placement)."""
    ax = _main_ax(fig)
    leg = ax.get_legend()
    if leg is None:
        return
    handles, labels = ax.get_legend_handles_labels()
    keep = [(h, l) for h, l in zip(handles, labels) if not str(l).startswith("_")]
    if not keep:
        return
    hs, ls = zip(*keep)
    ax.legend(
        hs,
        ls,
        loc="lower right",
        bbox_to_anchor=D_LEGEND_BBOX,
        fontsize=leg.get_texts()[0].get_fontsize() if leg.get_texts() else None,
        ncol=1,
    )


def _leftmost_main_ax(fig):
    """Leftmost sizable axes (for A/E three-panel rows)."""
    cands = [
        ax
        for ax in fig.axes
        if ax.get_position().width > 0.15 and ax.get_position().height > 0.15
    ]
    if not cands:
        return fig.axes[0]
    return min(cands, key=lambda a: a.get_position().x0)


# Panel-letter offset from axes top-left corner (points).
PANEL_LABEL_DX_PT = -55.0
PANEL_LABEL_DY_PT = 5.0
# D legend: source uses bbox_to_anchor=(1.0, 0.14); nudge slightly down.
D_LEGEND_BBOX = (1.0, 0.08)


def add_stack_panel_label(
    fig,
    letter: str,
    *,
    dx_pt: float = PANEL_LABEL_DX_PT,
    dy_pt: float = PANEL_LABEL_DY_PT,
) -> None:
    """
    Place A–E at the top-left of the panel box.

    - Font: Arial, label_fontsize (12 pt), bold
    - Horizontal: axes left edge + dx_pt
    - Vertical: axes top edge + dy_pt

    Position is computed in figure coordinates and clamped so the glyph stays
    on the PDF page (A/E letters at +2.5 pt can otherwise sit above y=0).
    """
    ax = _leftmost_main_ax(fig)
    fig.canvas.draw()
    fw, fh = fig.get_size_inches()
    pos = ax.get_position()
    # Ideal anchor: bottom-left of letter at axes top-left + (dx, dy) pt.
    x_fig = pos.x0 + dx_pt / 72.0 / fw
    y_fig = pos.y0 + pos.height + dy_pt / 72.0 / fh
    # Approximate letter size in figure fraction (va=bottom, ha=left).
    # Use a generous height so Arial-Bold 12 pt is not clipped at the PDF top.
    letter_h = (label_fontsize * 1.45) / 72.0 / fh
    letter_w = (label_fontsize * 0.85) / 72.0 / fw
    margin = 0.006
    x_fig = min(max(x_fig, margin), 1.0 - margin - letter_w)
    y_fig = min(max(y_fig, margin), 1.0 - margin - letter_h)
    fig.text(
        x_fig,
        y_fig,
        letter,
        fontsize=label_fontsize,
        fontweight="bold",
        fontfamily="Arial",
        ha="left",
        va="bottom",
        clip_on=False,
        in_layout=False,
        zorder=20,
    )


def _axis_label_extents(fig) -> tuple[float | None, float | None]:
    """
    Return (label_top, label_bot) in inches from the top of the figure.

    label_top: top of Age-equivalent / title text (axis labels above panels)
    label_bot: bottom of Time / Spatial xlabel text (axis labels below panels)
    Panel letters A–E are excluded.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    dpi = float(fig.dpi)
    fh = float(fig.get_size_inches()[1])
    top_ys: list[float] = []
    bot_ys: list[float] = []

    def _is_panel_letter(text: str) -> bool:
        t = text.strip()
        return len(t) == 1 and t in "ABCDE"

    for ax in fig.axes:
        # Bottom x-axis label
        xlab = ax.xaxis.label
        if (
            xlab.get_text().strip()
            and ax.xaxis.get_label_position() == "bottom"
            and not _is_panel_letter(xlab.get_text())
        ):
            bb = xlab.get_window_extent(renderer)
            bot_ys.append(fh - bb.y0 / dpi)
        # Title (A/E)
        if ax.title.get_text().strip() and not _is_panel_letter(ax.title.get_text()):
            bb = ax.title.get_window_extent(renderer)
            top_ys.append(fh - bb.y1 / dpi)
        # Age-equivalent top axis label
        topax = getattr(ax, "_panel_label_top_axis", None)
        if topax is not None and topax.xaxis.label.get_text().strip():
            bb = topax.xaxis.label.get_window_extent(renderer)
            top_ys.append(fh - bb.y1 / dpi)

    label_top = min(top_ys) if top_ys else None
    label_bot = max(bot_ys) if bot_ys else None
    return label_top, label_bot


def _panel_meta(fig) -> dict:
    fw, fh = fig.get_size_inches()
    tops, bots = [], []
    for ax in fig.axes:
        bb = ax.get_position()
        if bb.width < 0.05 or bb.height < 0.15:
            continue
        tops.append((1.0 - (bb.y0 + bb.height)) * fh)
        bots.append((1.0 - bb.y0) * fh)
    panel_top, panel_bot = min(tops), max(bots)
    label_top, label_bot = _axis_label_extents(fig)
    if label_top is None:
        label_top = panel_top
    if label_bot is None:
        label_bot = panel_bot
    return {
        "fw": fw,
        "fh": fh,
        "panel_top": panel_top,
        "panel_bot": panel_bot,
        "panel_h": panel_bot - panel_top,
        "label_top": label_top,
        "label_bot": label_bot,
    }


def implied_label_to_label_gaps(
    parts: dict[str, dict], *, panel_to_panel: float = PANEL_TO_PANEL
) -> list[float]:
    """Label-to-label gaps implied by an axes-box panel_to_panel spacing."""
    gaps = []
    for i in range(len(ORDER) - 1):
        upper = parts[ORDER[i]]
        lower = parts[ORDER[i + 1]]
        gaps.append(
            panel_to_panel
            - (upper["label_bot"] - upper["panel_bot"])
            - (lower["panel_top"] - lower["label_top"])
        )
    return gaps


# ---------------------------------------------------------------------------
# Build panels + stack
# ---------------------------------------------------------------------------
def generate_panel_pdfs(
    parts_dir: Path,
    desk_dir: Path | None = None,
) -> dict[str, dict]:
    """Render A–E into parts_dir (and optionally Desktop). Return plan parts meta."""
    parts_dir.mkdir(parents=True, exist_ok=True)
    if desk_dir is not None:
        desk_dir.mkdir(parents=True, exist_ok=True)

    orig = _apply_layout_overrides()
    meta_by_name: dict[str, dict] = {}
    current: dict[str, str | None] = {"name": None}
    _orig_save = pc.save_figure

    def save_capture(fig, fname, **kwargs):
        name = current["name"]
        assert name is not None

        if name == ORDER[2]:
            left_ax, right_ax = _find_c_axes(fig)
            left_ax.set_ylim(C_LEFT_YMIN, C_LEFT_YMAX)
            right_ax.set_ylim(C_RIGHT_YMIN, C_RIGHT_YMAX)
        elif name == ORDER[3]:
            ax = _main_ax(fig)
            ax.set_ylim(D_LEFT_YMIN, D_LEFT_YMAX)
            ax.yaxis.set_major_locator(mticker.FixedLocator(list(D_YTICKS)))
            ax.yaxis.set_minor_locator(mticker.NullLocator())
            ax.tick_params(axis="y", which="minor", left=False)
            _boost_d_n1(fig)
            _nudge_d_legend(fig)

        adjust_tick_gaps(fig)
        adjust_label_gaps(fig, age_xlabel=(name in BD_FIGS) or True)
        if name in TITLE_FIGS:
            shift_to_fig_top_title_margin(fig, FIG_TOP_TO_TITLE)
            adjust_tick_gaps(fig)
            adjust_label_gaps(fig, age_xlabel=True)
            fh = fig.get_size_inches()[1]
            fig.canvas.draw()
            r = fig.canvas.get_renderer()
            dpi = float(fig.dpi)
            title_tops = [
                ax.title.get_window_extent(r).y1 / dpi
                for ax in fig.axes
                if ax.title.get_text().strip()
            ]
            margin = fh - max(title_tops) if title_tops else None
            if margin is not None and abs(margin - FIG_TOP_TO_TITLE) > 0.005:
                shift_to_fig_top_title_margin(fig, FIG_TOP_TO_TITLE)
                adjust_tick_gaps(fig)
                adjust_label_gaps(fig, age_xlabel=True)
        bring_legends_to_front(fig)
        fig.canvas.draw()

        meta = _panel_meta(fig)
        out = parts_dir / name
        fig.savefig(
            out, dpi=fig.dpi, bbox_inches=None, pad_inches=pc.savefig_pad_inches
        )
        if desk_dir is not None:
            fig.savefig(
                desk_dir / name,
                dpi=fig.dpi,
                bbox_inches=None,
                pad_inches=pc.savefig_pad_inches,
            )
        meta["path"] = str(out)
        meta_by_name[name] = meta
        print(f"saved {name}  fh={meta['fh']:.4f} panel_h={meta['panel_h']:.4f}")
        return None

    pc.save_figure = save_capture
    try:
        x, t_saved, h_saved, P_saved, meta = load_active_simulation()
        age_offset = age_offset_from_meta(meta)
        t_saved = np.asarray(t_saved, dtype=float)
        P_saved = np.asarray(P_saved, dtype=float)
        t_plot = as_simulation_time(t_saved, age_offset=age_offset)
        H = compute_H_series(h_saved)
        P_cr = P_cr_theory_linear(EI, k_s)
        cr = estimate_t_cr_sim_from_H_minimum(t_saved, H)
        idx_cr = int(cr["idx_min"]) if cr["ok"] else -1
        t_cr = float(t_plot[idx_cr]) if cr["ok"] else float("nan")
        P_cr_sim = float(P_saved[idx_cr]) if cr["ok"] else float("nan")
        slow = estimate_t_slow_sim_from_H_growth_rate(
            t_saved, H, idx_cr_sim=idx_cr
        )
        t_slow = float(t_plot[int(slow["idx_slow"])]) if slow["ok"] else float("nan")
        rise = estimate_t_rise_sim_from_H_rise(t_saved, H, _DEFAULT_H_RISE)
        idx_rise = int(rise["idx_cross"]) if rise["ok"] else -1

        current["name"] = ORDER[0]
        make_h_evolution_three_snapshots_figure(
            x,
            t_saved,
            h_saved,
            str(parts_dir / ORDER[0]),
            age_offset=age_offset,
            idx_rise_sim=idx_rise,
            h_xlim=_THREE_SNAPSHOT_H_XLIM_FIXED,
            h_xticks=_THREE_SNAPSHOT_H_XTICKS_FIXED,
            equal_aspect=True,
        )
        current["name"] = ORDER[4]
        make_dispersion_snapshots_three_stages_figure(
            t_saved,
            P_saved,
            h_saved,
            EI,
            k_s,
            L0,
            P_cr,
            str(parts_dir / ORDER[4]),
            mu=mu_from_meta(meta),
            meta=meta,
        )
        current["name"] = ORDER[1]
        make_horizontal_spacetime_figure(
            x,
            t_saved,
            h_saved,
            _DEFAULT_NOISE_STD,
            str(parts_dir / ORDER[1]),
            age_offset=age_offset,
        )
        current["name"] = ORDER[2]
        make_max_displacement_figure(
            t_saved,
            H,
            P_saved,
            P_cr,
            str(parts_dir / ORDER[2]),
            age_offset=age_offset,
            P_cr_sim=P_cr_sim,
            t_cr_sim=t_cr,
            t_slow_sim=t_slow,
            show_three_stages=True,
            panel_label=None,
            match_horizontal_spacetime_box=True,
        )
        current["name"] = ORDER[3]
        make_modal_amplitude_figure(
            t_saved,
            h_saved,
            int(meta.get("N", _DEFAULT_N)),
            str(parts_dir / ORDER[3]),
            P_saved=P_saved,
            P_cr=P_cr,
            mark_phase_markers=False,
            panel_label=None,
            age_offset=age_offset,
            meta=meta,
            t_cr_sim=t_cr,
            t_slow_sim=t_slow,
            show_three_stages=True,
            modes=_THREE_STAGES_PLOT_MODES,
            mode_line_styles=_THREE_STAGES_MODE_LINE_STYLES,
            show=False,
        )
    finally:
        pc.save_figure = _orig_save
        _restore_layout_overrides(orig)

    return meta_by_name


def _import_fitz():
    try:
        import fitz

        return fitz
    except ImportError:
        pass
    try:
        import pymupdf as fitz  # type: ignore

        return fitz
    except ImportError:
        pass
    # Fallback: Homebrew CPython often has PyMuPDF when conda env does not.
    import subprocess

    probe = subprocess.run(
        [
            "/opt/homebrew/bin/python3",
            "-c",
            "import fitz; print('ok')",
        ],
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        raise ImportError(
            "PyMuPDF (fitz) is required to stack PDFs. "
            "Install pymupdf or ensure /opt/homebrew/bin/python3 has it."
        )
    return None  # signal: use subprocess helper


def assemble_stack(
    parts: dict[str, dict],
    out_pdf: Path,
    *,
    label_to_label: float,
    pad: float = PAD,
    target_h_in: float = TARGET_PAGE_H_IN,
) -> tuple[float, float]:
    """
    Stack part PDFs so the gap between upper bottom-axis-label and lower
    top-axis-label equals label_to_label. Trim E bottom pad to hit page height.
    """
    fitz = _import_fitz()
    if fitz is None:
        return _assemble_stack_via_homebrew(
            parts,
            out_pdf,
            label_to_label=label_to_label,
            pad=pad,
            target_h_in=target_h_in,
        )

    def assemble(pad_bottom_last: float):
        placements, docs = [], []
        label_bot_abs = None
        edge = LABEL_CROP_EDGE
        for i, name in enumerate(ORDER):
            m = parts[name]
            doc = fitz.open(m["path"])
            docs.append(doc)
            fw, fh = m["fw"], m["fh"]
            pt, pb = m["panel_top"], m["panel_bot"]
            lt, lb = m["label_top"], m["label_bot"]
            # Tight crop around axis labels so the next row does not cover
            # this row's bottom xlabel (old PAD=0.40 overlapped the gap).
            # Title rows (A/E): start at page top so panel letters are not cut.
            if lt < 0.12 or i == 0:
                y0 = 0.0
            else:
                y0 = max(0.0, min(pt, lt) - edge)
            if i == len(ORDER) - 1:
                y1 = min(fh, max(pb, lb) + pad_bottom_last)
            else:
                y1 = min(fh, max(pb, lb) + edge)
            clip = fitz.Rect(0, y0 * 72, fw * 72, y1 * 72)
            crop_h = y1 - y0
            if i == 0:
                dest_y = STACK_TOP_MARGIN
            else:
                # label_top_abs = dest_y + (lt - y0) == label_bot_abs + gap
                dest_y = label_bot_abs + label_to_label - (lt - y0)
            label_bot_abs = dest_y + (lb - y0)
            placements.append((doc, clip, dest_y, fw, crop_h))
        total_h = max(d + h for _, _, d, _, h in placements)
        return placements, docs, total_h

    # E bottom pad search: allow up to ~0.6 in below last label.
    lo, hi, best = LABEL_CROP_EDGE, max(pad, 0.6), LABEL_CROP_EDGE
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        placements, docs, total_h = assemble(mid)
        for d in docs:
            d.close()
        if total_h > target_h_in:
            hi = mid
        else:
            lo = mid
            best = mid

    placements, docs, total_h = assemble(best)
    final_h = min(total_h, target_h_in)
    stacked = fitz.open()
    page = stacked.new_page(width=W * 72, height=final_h * 72)
    for doc, clip, dest_y, fw, crop_h in placements:
        top = dest_y * 72
        bot = (dest_y + crop_h) * 72
        if top >= final_h * 72:
            continue
        if bot > final_h * 72:
            keep = final_h * 72 - top
            clip = fitz.Rect(clip.x0, clip.y0, clip.x1, clip.y0 + keep)
            bot = final_h * 72
        page.show_pdf_page(
            fitz.Rect(0, top, fw * 72, bot), doc, 0, clip=clip
        )
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    stacked.save(out_pdf, deflate=True, garbage=4)
    stacked.close()
    for d in docs:
        d.close()
    return final_h, best


def _assemble_stack_via_homebrew(
    parts: dict[str, dict],
    out_pdf: Path,
    *,
    label_to_label: float,
    pad: float,
    target_h_in: float,
) -> tuple[float, float]:
    """Run assemble_stack logic under Homebrew Python that has PyMuPDF."""
    import subprocess
    import textwrap

    payload = {
        "order": ORDER,
        "parts": parts,
        "label_to_label": label_to_label,
        "edge": LABEL_CROP_EDGE,
        "stack_top_margin": STACK_TOP_MARGIN,
        "pad": pad,
        "target_h_in": target_h_in,
        "width": W,
        "out": str(out_pdf),
    }
    script = textwrap.dedent(
        """
        import json, sys
        import fitz
        cfg = json.loads(sys.stdin.read())
        order, parts = cfg["order"], cfg["parts"]
        label_to_label, edge = cfg["label_to_label"], cfg["edge"]
        stack_top_margin = cfg["stack_top_margin"]
        pad, target_h_in, W = cfg["pad"], cfg["target_h_in"], cfg["width"]
        out_pdf = cfg["out"]

        def assemble(pad_bottom_last):
            placements, docs, label_bot_abs = [], [], None
            for i, name in enumerate(order):
                m = parts[name]
                doc = fitz.open(m["path"]); docs.append(doc)
                fw, fh = m["fw"], m["fh"]
                pt, pb = m["panel_top"], m["panel_bot"]
                lt, lb = m["label_top"], m["label_bot"]
                if lt < 0.12 or i == 0:
                    y0 = 0.0
                else:
                    y0 = max(0.0, min(pt, lt) - edge)
                if i == len(order) - 1:
                    y1 = min(fh, max(pb, lb) + pad_bottom_last)
                else:
                    y1 = min(fh, max(pb, lb) + edge)
                clip = fitz.Rect(0, y0 * 72, fw * 72, y1 * 72)
                crop_h = y1 - y0
                if i == 0:
                    dest_y = stack_top_margin
                else:
                    dest_y = label_bot_abs + label_to_label - (lt - y0)
                label_bot_abs = dest_y + (lb - y0)
                placements.append((doc, clip, dest_y, fw, crop_h))
            total_h = max(d + h for _, _, d, _, h in placements)
            return placements, docs, total_h

        lo, hi, best = edge, max(pad, 0.6), edge
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            placements, docs, total_h = assemble(mid)
            for d in docs: d.close()
            if total_h > target_h_in: hi = mid
            else: lo = mid; best = mid
        placements, docs, total_h = assemble(best)
        final_h = min(total_h, target_h_in)
        stacked = fitz.open()
        page = stacked.new_page(width=W * 72, height=final_h * 72)
        for doc, clip, dest_y, fw, crop_h in placements:
            top = dest_y * 72; bot = (dest_y + crop_h) * 72
            if top >= final_h * 72: continue
            if bot > final_h * 72:
                keep = final_h * 72 - top
                clip = fitz.Rect(clip.x0, clip.y0, clip.x1, clip.y0 + keep)
                bot = final_h * 72
            page.show_pdf_page(fitz.Rect(0, top, fw * 72, bot), doc, 0, clip=clip)
        stacked.save(out_pdf, deflate=True, garbage=4); stacked.close()
        for d in docs: d.close()
        print(json.dumps({"final_h": final_h, "best": best}))
        """
    )
    proc = subprocess.run(
        ["/opt/homebrew/bin/python3", "-c", script],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    )
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")][-1]
    result = json.loads(line)
    return float(result["final_h"]), float(result["best"])


def make_five_panel_stack_7in(
    *,
    out_pdf: Path | None = None,
    parts_dir: Path | None = None,
    also_save_parts_to_desktop: bool = True,
    label_to_label: float | None = None,
) -> Path:
    """Generate A–E and write the stacked PDF. Returns output path."""
    desk = Path.home() / "Desktop"
    if out_pdf is None:
        out_pdf = desk / STACK_NAME
    if parts_dir is None:
        parts_dir = Path("/tmp/five_stack_1p0_tick100")

    desk_dir = desk if also_save_parts_to_desktop else None
    parts = generate_panel_pdfs(parts_dir, desk_dir=desk_dir)

    if label_to_label is None:
        label_to_label = float(LABEL_TO_LABEL_GAP)
    print(f"LABEL_TO_LABEL_GAP={label_to_label:.4f} in")

    plan = {
        "order": ORDER,
        "gap_mode": "label_to_label",
        "label_to_label": label_to_label,
        "label_crop_edge": LABEL_CROP_EDGE,
        "panel_to_panel_legacy": PANEL_TO_PANEL,
        "pad": PAD,
        "parts": parts,
    }
    (parts_dir / "plan.json").write_text(json.dumps(plan, indent=2))

    final_h, pad_e = assemble_stack(
        parts, out_pdf, label_to_label=label_to_label
    )
    print(f"page_in {W} x {final_h:.4f}")
    print(f"page_cm {W * 2.54:.2f} x {final_h * 2.54:.2f}")
    print(f"page_pt {W * 72:.1f} x {final_h * 72:.2f}")
    print(f"pad_bottom_E {pad_e:.6f}")
    print(f"saved {out_pdf}")
    return out_pdf


if __name__ == "__main__":
    make_five_panel_stack_7in()
