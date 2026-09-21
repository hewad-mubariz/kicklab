"""Visual diagnostics: a trajectory plot, a touch contact sheet and an HTML report.

The data files say *what* the pipeline decided. These say *why*, at a glance:

``trajectory.png``
    Three stacked panels sharing a time axis - ball height with every counted
    touch and rejected candidate marked, vertical velocity against the
    rising/falling threshold, and a per-frame detection-status strip.
``touches.png``
    A contact sheet: one thumbnail per touch, cropped around the ball, so a
    count can be checked by eye in seconds instead of by scrubbing video.
``report.html``
    A single self-contained page embedding both images plus the run statistics,
    warnings and limitations. It is a local file with no external requests -
    consistent with a laboratory that never uploads footage.
"""

from __future__ import annotations

import base64
import html
import logging
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")  # file output only; never opens a window
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .schemas import (
    AnalysisConfig,
    AnalysisSummary,
    FrameRecord,
    ObservationSource,
    RejectedCandidate,
    Touch,
)

logger = logging.getLogger(__name__)

__all__ = ["build_contact_sheet", "plot_trajectory", "write_html_report"]

# Matplotlib colours, matching the video overlay's meaning.
SOURCE_STYLE: dict[ObservationSource, tuple[str, str]] = {
    ObservationSource.DETECTED: ("#3cb371", "detected"),
    ObservationSource.TRACKED: ("#f5a623", "tracked"),
    ObservationSource.INTERPOLATED: ("#4a90d9", "interpolated"),
}
MISSING_COLOR = "#4a4a4a"
TOUCH_COLOR = "#e8453c"
REJECT_COLOR = "#9b59b6"
BACKGROUND = "#16181d"
FOREGROUND = "#e6e6e6"
GRID = "#2e323a"

MAX_CONTACT_TILES = 24
"""Cap on thumbnails, so a long clip does not produce an unreadable sheet."""


# --- trajectory plot -----------------------------------------------------


def plot_trajectory(
    path: Path,
    records: Sequence[FrameRecord],
    touches: Sequence[Touch],
    rejected: Sequence[RejectedCandidate],
    config: AnalysisConfig,
    *,
    title: str = "",
) -> None:
    """Write the three-panel trajectory diagnostic to ``path``."""
    if not records:
        logger.warning("No frames to plot; skipping %s", path.name)
        return

    times = np.array([record.timestamp_ms / 1000.0 for record in records])
    figure, (ax_y, ax_v, ax_s) = plt.subplots(
        3,
        1,
        figsize=(14, 9),
        height_ratios=[3.0, 1.4, 0.5],
        sharex=True,
        facecolor=BACKGROUND,
    )

    _plot_height(ax_y, records, times, touches, rejected, config)
    _plot_velocity(ax_v, records, times, config)
    _plot_status_strip(ax_s, records, times)

    ax_s.set_xlabel("time (seconds)", color=FOREGROUND)
    ax_y.set_xlim(times.min(), times.max() if times.max() > times.min() else times.min() + 1)
    if title:
        ax_y.set_title(title, color=FOREGROUND, fontsize=13, pad=14)

    figure.tight_layout()
    figure.savefig(path, dpi=110, facecolor=BACKGROUND)
    plt.close(figure)
    logger.info("Wrote trajectory plot -> %s", path)


def _style_axis(axis: plt.Axes) -> None:
    axis.set_facecolor(BACKGROUND)
    axis.grid(True, color=GRID, linewidth=0.7)
    axis.tick_params(colors=FOREGROUND, labelsize=9)
    for spine in axis.spines.values():
        spine.set_color(GRID)


def _plot_height(
    axis: plt.Axes,
    records: Sequence[FrameRecord],
    times: np.ndarray,
    touches: Sequence[Touch],
    rejected: Sequence[RejectedCandidate],
    config: AnalysisConfig,
) -> None:
    """Ball height over time, with the gates that produced each decision."""
    _style_axis(axis)

    # The lower-body gate, drawn as a band so it is obvious when the ball is inside it.
    lower = [(t, r.lower_body) for t, r in zip(times, records, strict=True) if r.lower_body]
    if lower:
        lt = np.array([t for t, _ in lower])
        axis.fill_between(
            lt,
            [region.y_min for _, region in lower],
            [region.y_max for _, region in lower],
            color="#ff8ad8",
            alpha=0.13,
            label="lower-body gate",
            zorder=1,
        )

    # One line segment per contiguous run, so gaps stay visibly broken.
    for run in _runs(records):
        axis.plot(
            times[run],
            [records[i].smoothed_y for i in run],
            color="#8fa3bf",
            linewidth=1.4,
            zorder=2,
        )

    # Points coloured by how each observation was obtained.
    for source, (color, label) in SOURCE_STYLE.items():
        idx = [
            i
            for i, r in enumerate(records)
            if r.observation is not None and r.observation.source is source
        ]
        if idx:
            axis.scatter(
                times[idx],
                [records[i].observation.y for i in idx],  # type: ignore[union-attr]
                s=11,
                color=color,
                label=label,
                zorder=3,
            )

    if config.ground_y is not None:
        axis.axhline(
            config.ground_y,
            color="#e8453c",
            linestyle="--",
            linewidth=1.2,
            label=f"ground line ({config.ground_y})",
            zorder=2,
        )

    for candidate in rejected:
        axis.scatter(
            candidate.timestamp_ms / 1000.0,
            candidate.y,
            marker="x",
            s=95,
            color=REJECT_COLOR,
            linewidths=2.0,
            zorder=5,
        )
        axis.annotate(
            candidate.reason.value.replace("_", " "),
            (candidate.timestamp_ms / 1000.0, candidate.y),
            textcoords="offset points",
            xytext=(0, 16),
            ha="center",
            fontsize=7,
            color=REJECT_COLOR,
            rotation=30,
        )

    for touch in touches:
        seconds = touch.timestamp_ms / 1000.0
        axis.axvline(seconds, color=TOUCH_COLOR, alpha=0.28, linewidth=1.0, zorder=1)
        axis.scatter(
            seconds, touch.y, marker="v", s=110, color=TOUCH_COLOR, zorder=6, edgecolors="none"
        )
        axis.annotate(
            str(touch.index + 1),
            (seconds, touch.y),
            textcoords="offset points",
            xytext=(0, -15),
            ha="center",
            fontsize=8,
            color=TOUCH_COLOR,
            fontweight="bold",
        )

    axis.invert_yaxis()  # image y grows downwards; flip so "up" means up in the air
    axis.set_ylabel("ball y  (0 = top of frame)", color=FOREGROUND)
    handles, _ = axis.get_legend_handles_labels()
    handles += [
        Line2D([], [], marker="v", linestyle="", color=TOUCH_COLOR, label="counted touch"),
        Line2D([], [], marker="x", linestyle="", color=REJECT_COLOR, label="rejected candidate"),
    ]
    axis.legend(
        handles=handles,
        loc="upper right",
        fontsize=8,
        facecolor="#1e2128",
        edgecolor=GRID,
        labelcolor=FOREGROUND,
        ncol=2,
    )


def _plot_velocity(
    axis: plt.Axes, records: Sequence[FrameRecord], times: np.ndarray, config: AnalysisConfig
) -> None:
    """Vertical velocity against the band that counts as 'unknown'."""
    _style_axis(axis)
    threshold = config.velocity_threshold
    axis.axhspan(-threshold, threshold, color="#5a5f6a", alpha=0.35, label="unknown band")
    axis.axhline(0, color=GRID, linewidth=1.0)
    for run in _runs(records):
        axis.plot(
            times[run], [records[i].vy for i in run], color="#63c6d6", linewidth=1.2, zorder=3
        )
    axis.set_ylabel("vy  (+ = falling)", color=FOREGROUND, fontsize=9)
    axis.legend(
        loc="upper right", fontsize=8, facecolor="#1e2128", edgecolor=GRID, labelcolor=FOREGROUND
    )


def _plot_status_strip(axis: plt.Axes, records: Sequence[FrameRecord], times: np.ndarray) -> None:
    """A dense per-frame bar of where the ball came from - coverage at a glance."""
    _style_axis(axis)
    axis.grid(False)
    width = (times[-1] - times[0]) / max(1, len(times) - 1) if len(times) > 1 else 0.03
    colors = [
        SOURCE_STYLE[r.observation.source][0] if r.observation else MISSING_COLOR for r in records
    ]
    axis.bar(times, np.ones(len(records)), width=width * 1.05, color=colors, linewidth=0)
    axis.set_ylim(0, 1)
    axis.set_yticks([])
    axis.set_ylabel("status", color=FOREGROUND, fontsize=9)
    axis.legend(
        handles=[Patch(color=c, label=lbl) for c, lbl in SOURCE_STYLE.values()]
        + [Patch(color=MISSING_COLOR, label="missing")],
        loc="upper right",
        fontsize=7,
        ncol=4,
        facecolor="#1e2128",
        edgecolor=GRID,
        labelcolor=FOREGROUND,
    )


def _runs(records: Sequence[FrameRecord]) -> list[list[int]]:
    """Index runs of consecutive frames that carry a smoothed position."""
    runs: list[list[int]] = []
    current: list[int] = []
    for index, record in enumerate(records):
        if record.smoothed_y is not None and record.vy is not None:
            current.append(index)
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    return [run for run in runs if len(run) > 1]


# --- contact sheet -------------------------------------------------------


def build_contact_sheet(
    path: Path,
    thumbnails: Mapping[int, np.ndarray],
    touches: Sequence[Touch],
    boxes: Mapping[int, tuple[float, float]] | None = None,
    *,
    columns: int = 6,
    tile: int = 240,
) -> bool:
    """Write a grid of touch close-ups. Returns ``False`` if there was nothing to draw.

    ``boxes`` maps a frame index to the normalized ``(width, height)`` of the
    ball box on that frame. Drawing the detector's actual box, rather than a
    fixed marker, makes a misfire obvious: a football is roughly square, so a
    narrow box over a white boot reads as wrong at a glance.
    """
    usable = [t for t in touches if t.frame_index in thumbnails][:MAX_CONTACT_TILES]
    if not usable:
        logger.info("No touch thumbnails captured; skipping %s", path.name)
        return False

    columns = max(1, min(columns, len(usable)))
    rows = (len(usable) + columns - 1) // columns
    sheet = np.full((rows * tile, columns * tile, 3), (24, 24, 26), dtype=np.uint8)

    for position, touch in enumerate(usable):
        row, column = divmod(position, columns)
        cell = _make_tile(
            thumbnails[touch.frame_index],
            touch,
            tile,
            (boxes or {}).get(touch.frame_index),
        )
        sheet[row * tile : (row + 1) * tile, column * tile : (column + 1) * tile] = cell

    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), sheet)
    logger.info("Wrote contact sheet (%d touches) -> %s", len(usable), path)
    return True


def _make_tile(
    frame: np.ndarray,
    touch: Touch,
    tile: int,
    box: tuple[float, float] | None = None,
) -> np.ndarray:
    """Crop around the ball, scale to a square tile and caption it."""
    height, width = frame.shape[:2]
    # A window ~30% of the frame width keeps the foot and the ball in shot.
    half = max(40, int(width * 0.15))
    cx, cy = int(touch.x * width), int(touch.y * height)
    x1, x2 = max(0, cx - half), min(width, cx + half)
    y1, y2 = max(0, cy - half), min(height, cy + half)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        crop = frame

    scale = tile / max(crop.shape[0], crop.shape[1])
    resized = cv2.resize(crop, (int(crop.shape[1] * scale), int(crop.shape[0] * scale)))
    cell = np.full((tile, tile, 3), (24, 24, 26), dtype=np.uint8)
    oy, ox = (tile - resized.shape[0]) // 2, (tile - resized.shape[1]) // 2
    cell[oy : oy + resized.shape[0], ox : ox + resized.shape[1]] = resized

    # Mark where the pipeline thought the ball was.
    ball = (int((cx - x1) * scale) + ox, int((cy - y1) * scale) + oy)
    if box is not None:
        half_w = int(box[0] * width * scale / 2)
        half_h = int(box[1] * height * scale / 2)
        cv2.rectangle(
            cell,
            (ball[0] - half_w, ball[1] - half_h),
            (ball[0] + half_w, ball[1] + half_h),
            (60, 60, 255),
            2,
        )
    else:
        cv2.circle(cell, ball, max(8, int(tile * 0.07)), (60, 60, 255), 2)
    cv2.drawMarker(cell, ball, (60, 60, 255), cv2.MARKER_CROSS, max(9, int(tile * 0.05)), 1)
    cv2.rectangle(cell, (0, 0), (tile - 1, tile - 1), (70, 70, 78), 1)
    cv2.rectangle(cell, (0, tile - 26), (tile, tile), (18, 18, 20), -1)
    cv2.putText(
        cell,
        f"#{touch.index + 1}  {touch.timestamp_ms / 1000.0:.2f}s  c={touch.confidence:.2f}",
        (7, tile - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    return cell


def capture_thumbnails(video_path: Path, frame_indices: Sequence[int]) -> dict[int, np.ndarray]:
    """Grab specific frames by seeking. Used when rendering is disabled.

    Seeking is approximate on some containers, so a thumbnail may be a frame or
    two off. The render pass captures exact frames when it runs.
    """
    wanted = sorted(set(frame_indices))
    if not wanted:
        return {}
    frames: dict[int, np.ndarray] = {}
    capture = cv2.VideoCapture(str(video_path))
    try:
        for index in wanted:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if ok and frame is not None:
                frames[index] = frame
    finally:
        capture.release()
    return frames


# --- HTML report ---------------------------------------------------------


def write_html_report(
    path: Path,
    summary: AnalysisSummary,
    touches: Sequence[Touch],
    rejected: Sequence[RejectedCandidate],
    *,
    trajectory_png: Path | None,
    contact_png: Path | None,
    annotated_video: Path | None,
) -> None:
    """Write a self-contained local HTML report (no external requests)."""
    coverage = summary.detection_coverage_pct
    coverage_class = "good" if coverage >= 60 else "warn" if coverage >= 25 else "bad"

    cards = [
        ("estimated touches", str(summary.estimated_touches), ""),
        ("ball coverage", f"{coverage:.1f}%", coverage_class),
        ("frames processed", str(summary.processed_frames), ""),
        ("avg ball confidence", f"{summary.average_ball_confidence:.3f}", ""),
        (
            "resolution / fps",
            f"{summary.video.width}x{summary.video.height} @ {summary.video.fps:.1f}",
            "",
        ),
        ("processing", f"{summary.processing_seconds:.1f}s ({summary.processing_fps:.1f} fps)", ""),
    ]
    if summary.expected_touches is not None:
        difference = summary.touch_difference or 0
        cards.insert(
            1,
            (
                "vs expected",
                f"{summary.expected_touches} ({difference:+d})",
                "good" if difference == 0 else "warn",
            ),
        )

    parts: list[str] = [
        _HTML_HEAD.replace("{{title}}", html.escape(Path(summary.video.path).name)),
        f"<h1>KickLab report <span class='sub'>"
        f"{html.escape(Path(summary.video.path).name)}</span></h1>",
        f"<p class='meta'>{html.escape(summary.video.path)} &middot; "
        f"{summary.video.duration_s:.2f}s &middot; generated "
        f"{datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}</p>",
        "<div class='cards'>",
        *(
            f"<div class='card {cls}'><div class='k'>{html.escape(k)}</div>"
            f"<div class='v'>{html.escape(v)}</div></div>"
            for k, v, cls in cards
        ),
        "</div>",
        "<div class='banner'>Touch counts are <b>unvalidated estimates</b> from a deterministic "
        "geometric rule, not measurements. Use the plot and the contact sheet below to judge "
        "them yourself.</div>",
    ]

    if summary.warnings:
        parts.append("<h2>Warnings</h2><ul class='warn-list'>")
        parts += [f"<li>{html.escape(w)}</li>" for w in summary.warnings]
        parts.append("</ul>")

    if trajectory_png and trajectory_png.exists():
        parts.append(
            "<h2>Trajectory</h2>"
            "<p class='hint'>Ball height over time. Green points are real detections, amber is "
            "tracked, blue is interpolated. Red triangles are counted touches; purple crosses are "
            "rejected candidates, labelled with the gate that discarded them. The pink band is the "
            "lower-body region a touch must land in.</p>"
            f"<img src='{_embed(trajectory_png)}' alt='trajectory plot'>"
        )

    if contact_png and contact_png.exists():
        parts.append(
            "<h2>Touch contact sheet</h2>"
            "<p class='hint'>One close-up per counted touch, cropped around the ball. The red "
            "circle is where the pipeline believed the ball was. Scan these to check the count "
            "by eye.</p>"
            f"<img src='{_embed(contact_png)}' alt='touch contact sheet'>"
        )

    if annotated_video is not None:
        parts.append(
            "<h2>Annotated video</h2>"
            f"<p class='hint'>Written to <code>{html.escape(annotated_video.name)}</code>. "
            "It is MPEG-4 Part 2, which browsers often refuse; if the player below stays blank, "
            "open it in VLC or QuickTime, or re-encode with "
            "<code>ffmpeg -i annotated.mp4 -c:v libx264 -pix_fmt yuv420p annotated-h264.mp4</code>."
            "</p>"
            f"<video controls src='{html.escape(annotated_video.name)}'></video>"
        )

    parts.append(_touch_table(touches, rejected))
    parts.append("<h2>Limitations</h2><ul class='limits'>")
    parts += [f"<li>{html.escape(item)}</li>" for item in summary.limitations]
    parts.append("</ul>")
    parts.append("</div></body></html>")

    path.write_text("\n".join(parts), encoding="utf-8")
    logger.info("Wrote HTML report -> %s", path)


def _touch_table(touches: Sequence[Touch], rejected: Sequence[RejectedCandidate]) -> str:
    rows = [
        "<h2>Touches and rejected candidates</h2>",
        "<table><thead><tr><th>#</th><th>time</th><th>frame</th><th>x, y</th>"
        "<th>confidence</th><th>verdict</th></tr></thead><tbody>",
    ]
    entries: list[tuple[float, str]] = []
    for touch in touches:
        entries.append(
            (
                touch.timestamp_ms / 1000.0,
                f"<tr class='ok'><td>{touch.index + 1}</td>"
                f"<td>{touch.timestamp_ms / 1000.0:.2f}s</td><td>{touch.frame_index}</td>"
                f"<td>{touch.x:.3f}, {touch.y:.3f}</td><td>{touch.confidence:.2f}</td>"
                f"<td><span class='pill ok'>counted</span> "
                f"{html.escape(touch.reason.value)}</td></tr>",
            )
        )
    for candidate in rejected:
        entries.append(
            (
                candidate.timestamp_ms / 1000.0,
                f"<tr class='no'><td>&mdash;</td>"
                f"<td>{candidate.timestamp_ms / 1000.0:.2f}s</td><td>{candidate.frame_index}</td>"
                f"<td>{candidate.x:.3f}, {candidate.y:.3f}</td><td>&mdash;</td>"
                f"<td><span class='pill no'>rejected</span> "
                f"{html.escape(candidate.reason.value)}</td></tr>",
            )
        )
    if not entries:
        return "<h2>Touches</h2><p class='hint'>No touches and no candidates were found.</p>"
    rows += [row for _, row in sorted(entries, key=lambda item: item[0])]
    rows.append("</tbody></table>")
    return "\n".join(rows)


def _embed(path: Path) -> str:
    """Inline a PNG as a data URI so the report is a single portable file."""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def figure_to_png_bytes(figure: plt.Figure) -> bytes:  # pragma: no cover - helper
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=110, facecolor=BACKGROUND)
    return buffer.getvalue()


_HTML_HEAD = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>KickLab &middot; {{title}}</title>
<style>
:root { color-scheme: dark; }
body { margin:0; background:#101216; color:#e6e6e6;
       font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }
.wrap { max-width:1180px; margin:0 auto; padding:32px 22px 80px; }
h1 { font-size:26px; margin:0 0 4px; font-weight:650; }
h1 .sub { color:#8b93a1; font-weight:400; font-size:17px; margin-left:8px; }
h2 { font-size:17px; margin:38px 0 10px; color:#cdd4df;
     border-bottom:1px solid #262b33; padding-bottom:7px; }
.meta { color:#7d8593; font-size:13px; margin:0 0 22px; }
.cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(165px,1fr)); gap:12px; }
.card { background:#191c22; border:1px solid #262b33; border-radius:10px; padding:13px 15px; }
.card .k { color:#858d9b; font-size:11px; text-transform:uppercase; letter-spacing:.06em; }
.card .v { font-size:22px; font-weight:600; margin-top:3px; }
.card.good .v { color:#4ec97a; } .card.warn .v { color:#e8b339; } .card.bad .v { color:#e8635c; }
.banner { margin:20px 0 0; padding:12px 15px; border-radius:9px;
          background:#2a2418; border:1px solid #5c4a1e; color:#e8cf9a; font-size:13.5px; }
.hint { color:#8b93a1; font-size:13px; margin:0 0 12px; max-width:88ch; }
img, video { width:100%; border-radius:10px; border:1px solid #262b33; background:#16181d;
             display:block; }
table { width:100%; border-collapse:collapse; font-size:13.5px; }
th { text-align:left; color:#858d9b; font-weight:500; font-size:11.5px;
     text-transform:uppercase; letter-spacing:.05em; padding:8px 10px;
     border-bottom:1px solid #262b33; }
td { padding:8px 10px; border-bottom:1px solid #1d2128; }
tr.no td { color:#96a; opacity:.85; }
.pill { display:inline-block; padding:1px 8px; border-radius:20px; font-size:11px;
        font-weight:600; margin-right:6px; }
.pill.ok { background:#1d3a26; color:#5fd188; } .pill.no { background:#33203d; color:#c48fe0; }
.warn-list li { color:#e8cf9a; margin-bottom:6px; }
.limits li { color:#8b93a1; font-size:13px; margin-bottom:6px; }
code { background:#1d2128; padding:1px 6px; border-radius:4px; font-size:12.5px; }
</style></head><body><div class="wrap">"""
