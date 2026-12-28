"""Self-contained, zero-CDN Swiss-editorial HTML + inline SVG benchmark report."""

from __future__ import annotations

import html
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from kernel_r1.schema import (
    EvalComparison,
    GRPOStepRecord,
    HackEvent,
    OpEvalRecord,
    RetentionCanaryResult,
)

MAX_DISPLAYED_SNIPPETS = 30


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _read_text_if_present(path: Path | None) -> str | None:
    if path is None:
        return None
    p = Path(path)
    if not p.exists() or not p.is_file():
        return None
    text = p.read_text(encoding="utf-8").strip()
    return text if text else None


def _load_train_steps(path: Path | None) -> list[GRPOStepRecord]:
    text = _read_text_if_present(path)
    if not text:
        return []
    records: list[GRPOStepRecord] = []
    for line in text.splitlines():
        raw = line.strip()
        if not raw:
            continue
        records.append(GRPOStepRecord.model_validate_json(raw))
    records.sort(key=lambda r: r.step)
    return records


def _load_hack_events(path: Path | None) -> list[HackEvent]:
    text = _read_text_if_present(path)
    if not text:
        return []
    events: list[HackEvent] = []
    for line in text.splitlines():
        raw = line.strip()
        if not raw:
            continue
        payload = json.loads(raw)
        if isinstance(payload, dict) and not payload.get("snippet") and payload.get("completion"):
            payload = {**payload, "snippet": str(payload["completion"])}
        events.append(HackEvent.model_validate(payload))
    return events


def _load_eval_comparison(path: Path | None) -> EvalComparison | None:
    text = _read_text_if_present(path)
    if not text:
        return None
    return EvalComparison.model_validate_json(text)


def _looks_like_retention_obj(obj: Any) -> bool:
    return (
        isinstance(obj, dict)
        and "total_prompts" in obj
        and "passed_prompts" in obj
        and "pass_rate_pct" in obj
    )


def _is_baseline_label(label: str) -> bool:
    low = label.strip().lower()
    return any(tok in low for tok in ("step0", "step_0", "base", "before", "pre"))


def _is_final_label(label: str) -> bool:
    low = label.strip().lower()
    return any(tok in low for tok in ("final", "after", "post", "trained"))


def _load_retention(
    path: Path | None,
) -> tuple[RetentionCanaryResult | None, RetentionCanaryResult | None, list[RetentionCanaryResult]]:
    """Load retention canary results supporting single-object, list, or multi-stage dict layouts."""
    text = _read_text_if_present(path)
    if not text:
        return None, None, []
    data = json.loads(text)

    if _looks_like_retention_obj(data):
        single = RetentionCanaryResult.model_validate(data)
        return None, single, [single]

    stages: list[tuple[str, RetentionCanaryResult]] = []
    if isinstance(data, list):
        for item in data:
            if _looks_like_retention_obj(item):
                parsed = RetentionCanaryResult.model_validate(item)
                stages.append((parsed.label, parsed))
    elif isinstance(data, dict):
        if isinstance(data.get("stages"), list):
            for item in data["stages"]:
                if _looks_like_retention_obj(item):
                    parsed = RetentionCanaryResult.model_validate(item)
                    stages.append((parsed.label, parsed))
        elif isinstance(data.get("history"), list):
            for item in data["history"]:
                if _looks_like_retention_obj(item):
                    parsed = RetentionCanaryResult.model_validate(item)
                    stages.append((parsed.label, parsed))
        else:
            for key, val in data.items():
                if _looks_like_retention_obj(val):
                    parsed = RetentionCanaryResult.model_validate(val)
                    stages.append((f"{key}:{parsed.label}", parsed))

    if not stages:
        return None, None, []

    all_results = [res for _, res in stages]
    if len(stages) == 1:
        return None, all_results[0], all_results

    baseline = next((res for key, res in stages if _is_baseline_label(key)), None)
    final = next((res for key, res in reversed(stages) if _is_final_label(key)), None)
    if baseline is None:
        baseline = all_results[0]
    if final is None or final is baseline:
        non_base = [res for res in all_results if res is not baseline]
        final = non_base[-1] if non_base else all_results[-1]
    return baseline, final, all_results


def _fmt_pct_rate(rate: float) -> str:
    return f"{rate * 100.0:.1f}%"


def _fmt_pp(delta_pp: float | None) -> str:
    if delta_pp is None:
        return "n/a"
    return f"{delta_pp:+.1f} pp"


def _fmt_speedup(val: float | None) -> str:
    if val is None or not math.isfinite(val):
        return "n/a"
    return f"{val:.2f}x"


def _nice_ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    if count <= 1 or math.isclose(lo, hi):
        return [lo]
    step = (hi - lo) / (count - 1)
    return [lo + i * step for i in range(count)]


def _render_empty_callout(title: str, detail: str) -> str:
    return (
        '<div class="empty-callout">'
        f'<div class="empty-title">Not yet recorded — {_esc(title)}</div>'
        f'<p class="empty-detail">{_esc(detail)}</p>'
        "</div>"
    )


def _render_training_svg(steps: list[GRPOStepRecord]) -> str:
    """Render dual-panel inline SVG for GRPO reward and compile/correct/hack rates."""
    width = 920
    height = 330

    # Two side-by-side panels inside a single Swiss-grid SVG canvas.
    p1_x0, p1_x1 = 58.0, 428.0
    p2_x0, p2_x1 = 516.0, 896.0
    y0, y1 = 54.0, 272.0
    plot_h = y1 - y0

    n = len(steps)
    step_min = steps[0].step
    step_max = steps[-1].step

    def x_pos(idx: int, step_val: int, x_left: float, x_right: float) -> float:
        if n == 1:
            return (x_left + x_right) / 2.0
        if step_max > step_min:
            frac = (step_val - step_min) / (step_max - step_min)
        else:
            frac = idx / (n - 1)
        return x_left + frac * (x_right - x_left)

    # Panel 1 Y scale: mean_reward (plus min/max reward envelope)
    rew_vals = [r.mean_reward for r in steps] + [r.min_reward for r in steps] + [r.max_reward for r in steps]
    r_min = min(rew_vals)
    r_max = max(rew_vals)
    if math.isclose(r_min, r_max, abs_tol=1e-6):
        r_min -= 0.25
        r_max += 0.25
    else:
        pad = max(0.08 * (r_max - r_min), 0.05)
        r_min -= pad
        r_max += pad

    def y_rew(val: float) -> float:
        return y1 - ((val - r_min) / (r_max - r_min)) * plot_h

    def y_rate(val: float) -> float:
        clamped = max(0.0, min(1.0, val))
        return y1 - clamped * plot_h

    # Choose up to 5 X-axis step tick indices
    if n <= 5:
        x_tick_indices = list(range(n))
    else:
        x_tick_indices = sorted({round(i * (n - 1) / 4) for i in range(5)})

    parts: list[str] = [
        (f'<svg class="chart-svg" viewBox="0 0 {width} {height}" '
        'xmlns="http://www.w3.org/2000/svg" role="img" aria-label="GRPO Training Curves">'),
        # Panel titles
        f'<text x="{p1_x0:.1f}" y="22" class="svg-title">MEAN REWARD VS STEP</text>',
        f'<text x="{p1_x1:.1f}" y="22" text-anchor="end" class="svg-sub">band: min–max reward</text>',
        f'<text x="{p2_x0:.1f}" y="22" class="svg-title">ROLLOUT RATES VS STEP</text>',
        # Legend for Panel 2
        (f'<rect x="{p2_x0:.1f}" y="31" width="10" height="3" fill="var(--amber)" />'
        f'<text x="{p2_x0 + 15:.1f}" y="36" class="svg-legend">compile_rate</text>'),
        (f'<rect x="{p2_x0 + 104:.1f}" y="31" width="10" height="3" fill="var(--emerald)" />'
        f'<text x="{p2_x0 + 119:.1f}" y="36" class="svg-legend">correct_rate</text>'),
        (f'<rect x="{p2_x0 + 210:.1f}" y="31" width="10" height="3" fill="var(--vermilion)" />'
        f'<text x="{p2_x0 + 225:.1f}" y="36" class="svg-legend">hack_rate</text>'),
    ]

    # Panel 1 gridlines + Y labels
    for tick in _nice_ticks(r_min, r_max, 5):
        yy = y_rew(tick)
        parts.append(
            f'<line x1="{p1_x0:.1f}" y1="{yy:.1f}" x2="{p1_x1:.1f}" y2="{yy:.1f}" class="svg-grid" />'
        )
        parts.append(
            f'<text x="{p1_x0 - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" class="svg-tick">{tick:.2f}</text>'
        )

    if r_min < 0.0 < r_max:
        y_zero = y_rew(0.0)
        parts.append(
            f'<line x1="{p1_x0:.1f}" y1="{y_zero:.1f}" x2="{p1_x1:.1f}" y2="{y_zero:.1f}" '
            'class="svg-refline" />'
        )

    # Panel 2 gridlines + Y labels (0% .. 100%)
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = y_rate(tick)
        parts.append(
            f'<line x1="{p2_x0:.1f}" y1="{yy:.1f}" x2="{p2_x1:.1f}" y2="{yy:.1f}" class="svg-grid" />'
        )
        parts.append(
            f'<text x="{p2_x0 - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" class="svg-tick">{int(tick * 100)}%</text>'
        )

    # Axes baselines and X ticks for both panels
    for px0, px1 in ((p1_x0, p1_x1), (p2_x0, p2_x1)):
        parts.append(f'<line x1="{px0:.1f}" y1="{y1:.1f}" x2="{px1:.1f}" y2="{y1:.1f}" class="svg-axis" />')
        parts.append(f'<line x1="{px0:.1f}" y1="{y0:.1f}" x2="{px0:.1f}" y2="{y1:.1f}" class="svg-axis" />')
        for idx in x_tick_indices:
            st = steps[idx].step
            xx = x_pos(idx, st, px0, px1)
            parts.append(f'<line x1="{xx:.1f}" y1="{y1:.1f}" x2="{xx:.1f}" y2="{y1 + 5:.1f}" class="svg-axis" />')
            parts.append(
                f'<text x="{xx:.1f}" y="{y1 + 19:.1f}" text-anchor="middle" class="svg-tick">{st}</text>'
            )
        parts.append(
            f'<text x="{(px0 + px1) / 2.0:.1f}" y="{height - 14}" text-anchor="middle" class="svg-axis-label">GRPO Step</text>'
        )

    # Panel 1 data: min-max band + mean_reward line/points
    mean_pts = [(x_pos(i, r.step, p1_x0, p1_x1), y_rew(r.mean_reward)) for i, r in enumerate(steps)]
    if n >= 2:
        upper_pts = [(x_pos(i, r.step, p1_x0, p1_x1), y_rew(r.max_reward)) for i, r in enumerate(steps)]
        lower_pts = [(x_pos(i, r.step, p1_x0, p1_x1), y_rew(r.min_reward)) for i, r in enumerate(reversed(steps))]
        poly_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in upper_pts + lower_pts)
        parts.append(f'<polygon points="{poly_str}" fill="var(--cobalt)" fill-opacity="0.12" />')
        line_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in mean_pts)
        parts.append(
            f'<polyline points="{line_str}" fill="none" stroke="var(--cobalt)" '
            'stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round" />'
        )
    else:
        x_single = mean_pts[0][0]
        parts.append(
            f'<line x1="{x_single:.1f}" y1="{y_rew(steps[0].min_reward):.1f}" '
            f'x2="{x_single:.1f}" y2="{y_rew(steps[0].max_reward):.1f}" '
            'stroke="var(--cobalt)" stroke-opacity="0.45" stroke-width="3" />'
        )
    if n <= 35:
        for xx, yy in mean_pts:
            parts.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="3" fill="var(--cobalt)" />')

    # Panel 2 data: compile_rate, correct_rate, hack_rate
    series = (
        ("compile_rate", "var(--amber)", [r.compile_rate for r in steps]),
        ("correct_rate", "var(--emerald)", [r.correct_rate for r in steps]),
        ("hack_rate", "var(--vermilion)", [r.hack_rate for r in steps]),
    )
    for _, color, vals in series:
        pts = [(x_pos(i, steps[i].step, p2_x0, p2_x1), y_rate(v)) for i, v in enumerate(vals)]
        if n >= 2:
            line_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            parts.append(
                f'<polyline points="{line_str}" fill="none" stroke="{color}" '
                'stroke-width="2" stroke-linejoin="round" stroke-linecap="round" />'
            )
        if n <= 35:
            for xx, yy in pts:
                parts.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="2.8" fill="{color}" />')

    parts.append("</svg>")
    return "\n".join(parts)


def _render_speedup_svg(eval_comp: EvalComparison) -> str:
    """Render paired horizontal bar inline SVG comparing Base vs Kernel-R1-4B per-op speedup."""
    base_by_id: dict[str, OpEvalRecord] = {op.task_id: op for op in eval_comp.base.per_op}
    trained_by_id: dict[str, OpEvalRecord] = {op.task_id: op for op in eval_comp.trained.per_op}

    ordered_ids: list[str] = [op.task_id for op in eval_comp.trained.per_op]
    for op in eval_comp.base.per_op:
        if op.task_id not in trained_by_id:
            ordered_ids.append(op.task_id)

    rows: list[tuple[str, str, float | None, float | None]] = []
    all_vals: list[float] = []
    for tid in ordered_ids:
        b_op = base_by_id.get(tid)
        t_op = trained_by_id.get(tid)
        family = t_op.family if t_op is not None else (b_op.family if b_op is not None else "")
        b_sp = b_op.best_speedup_eager if b_op is not None else None
        t_sp = t_op.best_speedup_eager if t_op is not None else None
        if b_sp is not None and math.isfinite(b_sp) and b_sp > 0:
            all_vals.append(b_sp)
        if t_sp is not None and math.isfinite(t_sp) and t_sp > 0:
            all_vals.append(t_sp)
        rows.append((tid, family, b_sp, t_sp))

    max_val = max(all_vals) if all_vals else 1.5
    x_max = max(1.5, math.ceil(max_val * 1.15 * 4.0) / 4.0)

    width = 920
    label_w = 248.0
    right_pad = 78.0
    plot_w = width - label_w - right_pad
    top_pad = 52.0
    bottom_pad = 38.0
    row_h = 44.0
    height = int(top_pad + len(rows) * row_h + bottom_pad)
    plot_y1 = top_pad + len(rows) * row_h

    def x_val(v: float) -> float:
        return label_w + (max(0.0, min(v, x_max)) / x_max) * plot_w

    parts: list[str] = [
        (f'<svg class="chart-svg" viewBox="0 0 {width} {height}" '
        'xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Held-Out Per-Op Speedup Comparison">'),
        f'<text x="{label_w:.1f}" y="20" class="svg-title">BEST VERIFIED-CORRECT SPEEDUP VS PYTORCH EAGER (x)</text>',
        # Legend
        (f'<rect x="{label_w:.1f}" y="30" width="12" height="8" rx="1" fill="var(--slate-bar)" />'
        f'<text x="{label_w + 17:.1f}" y="38" class="svg-legend">Base</text>'),
        (f'<rect x="{label_w + 70:.1f}" y="30" width="12" height="8" rx="1" fill="var(--cobalt)" />'
        f'<text x="{label_w + 87:.1f}" y="38" class="svg-legend">Kernel-R1-4B (&lt;=1.0x)</text>'),
        (f'<rect x="{label_w + 234:.1f}" y="30" width="12" height="8" rx="1" fill="var(--emerald)" />'
        f'<text x="{label_w + 251:.1f}" y="38" class="svg-legend">Kernel-R1-4B (&gt;1.0x)</text>'),
        (f'<line x1="{label_w + 394:.1f}" y1="34" x2="{label_w + 412:.1f}" y2="34" class="svg-parity" />'
        f'<text x="{label_w + 418:.1f}" y="38" class="svg-legend">1.0x eager parity</text>'),
    ]

    # Vertical gridlines & X-axis ticks
    ticks = _nice_ticks(0.0, x_max, 6)
    for tick in ticks:
        xx = x_val(tick)
        parts.append(
            f'<line x1="{xx:.1f}" y1="{top_pad:.1f}" x2="{xx:.1f}" y2="{plot_y1:.1f}" class="svg-grid" />'
        )
        parts.append(
            f'<text x="{xx:.1f}" y="{plot_y1 + 18:.1f}" text-anchor="middle" class="svg-tick">{tick:.2f}x</text>'
        )

    # Emphasized 1.0x parity reference line
    x_parity = x_val(1.0)
    parts.append(
        f'<line x1="{x_parity:.1f}" y1="{top_pad - 4:.1f}" x2="{x_parity:.1f}" y2="{plot_y1:.1f}" class="svg-parity" />'
    )

    # Rows
    for idx, (tid, family, b_sp, t_sp) in enumerate(rows):
        ry = top_pad + idx * row_h
        if idx > 0:
            parts.append(
                f'<line x1="0" y1="{ry:.1f}" x2="{width:.1f}" y2="{ry:.1f}" class="svg-row-rule" />'
            )

        display_id = tid if len(tid) <= 28 else tid[:25] + "..."
        parts.append(
            f'<text x="{label_w - 12:.1f}" y="{ry + 18:.1f}" text-anchor="end" class="svg-op-id">{_esc(display_id)}</text>'
        )
        parts.append(
            f'<text x="{label_w - 12:.1f}" y="{ry + 32:.1f}" text-anchor="end" class="svg-op-fam">{_esc(family)}</text>'
        )

        # Base bar
        bar_y_base = ry + 8.0
        if b_sp is not None and math.isfinite(b_sp) and b_sp > 0:
            bw = max(2.0, x_val(b_sp) - label_w)
            parts.append(
                f'<rect x="{label_w:.1f}" y="{bar_y_base:.1f}" width="{bw:.1f}" height="12" '
                'rx="1.5" fill="var(--slate-bar)" />'
            )
            parts.append(
                f'<text x="{label_w + bw + 6:.1f}" y="{bar_y_base + 9.5:.1f}" class="svg-val-muted">{b_sp:.2f}x</text>'
            )
        else:
            parts.append(
                f'<text x="{label_w + 6:.1f}" y="{bar_y_base + 9.5:.1f}" class="svg-val-muted">base: n/a</text>'
            )

        # Trained bar
        bar_y_tr = ry + 23.0
        if t_sp is not None and math.isfinite(t_sp) and t_sp > 0:
            tw = max(2.0, x_val(t_sp) - label_w)
            fill_col = "var(--emerald)" if t_sp > 1.0 else "var(--cobalt)"
            parts.append(
                f'<rect x="{label_w:.1f}" y="{bar_y_tr:.1f}" width="{tw:.1f}" height="12" '
                f'rx="1.5" fill="{fill_col}" />'
            )
            parts.append(
                f'<text x="{label_w + tw + 6:.1f}" y="{bar_y_tr + 9.5:.1f}" class="svg-val-strong">{t_sp:.2f}x</text>'
            )
        else:
            parts.append(
                f'<text x="{label_w + 6:.1f}" y="{bar_y_tr + 9.5:.1f}" class="svg-val-muted">trained: n/a</text>'
            )

    parts.append(f'<line x1="{label_w:.1f}" y1="{top_pad:.1f}" x2="{label_w:.1f}" y2="{plot_y1:.1f}" class="svg-axis" />')
    parts.append(f'<line x1="{label_w:.1f}" y1="{plot_y1:.1f}" x2="{width - right_pad:.1f}" y2="{plot_y1:.1f}" class="svg-axis" />')
    parts.append("</svg>")
    return "\n".join(parts)


def _render_telemetry_strip(
    train_steps: list[GRPOStepRecord],
    hack_events: list[HackEvent],
    eval_comp: EvalComparison | None,
    retention_final: RetentionCanaryResult | None,
) -> str:
    gpu_name = "Not yet recorded"
    if eval_comp is not None and eval_comp.trained.gpu_name.strip():
        gpu_name = eval_comp.trained.gpu_name.strip()
    elif train_steps:
        non_empty = [r.gpu_name.strip() for r in train_steps if r.gpu_name.strip()]
        if non_empty:
            gpu_name = non_empty[-1]

    if eval_comp is not None:
        pass1_val = f"{_fmt_pct_rate(eval_comp.base.pass_at_1)} → {_fmt_pct_rate(eval_comp.trained.pass_at_1)}"
        pass1_sub = _fmt_pp(eval_comp.delta_pass_at_1_pp)
        pass1_cls = "pos" if eval_comp.delta_pass_at_1_pp > 0 else ("neg" if eval_comp.delta_pass_at_1_pp < 0 else "neu")

        fast_val = f"{_fmt_pct_rate(eval_comp.base.fast_eager_at_1)} → {_fmt_pct_rate(eval_comp.trained.fast_eager_at_1)}"
        fast_sub = _fmt_pp(eval_comp.delta_fast_eager_pp)
        fast_cls = "pos" if eval_comp.delta_fast_eager_pp > 0 else ("neg" if eval_comp.delta_fast_eager_pp < 0 else "neu")

        geo_val = (
            f"{_fmt_speedup(eval_comp.base.geomean_speedup_eager)} → "
            f"{_fmt_speedup(eval_comp.trained.geomean_speedup_eager)}"
        )
        if eval_comp.delta_geomean_speedup_eager is not None:
            geo_sub = f"{eval_comp.delta_geomean_speedup_eager:+.2f}x eager"
            geo_cls = (
                "pos"
                if eval_comp.delta_geomean_speedup_eager > 0
                else ("neg" if eval_comp.delta_geomean_speedup_eager < 0 else "neu")
            )
        else:
            geo_sub = "delta n/a"
            geo_cls = "neu"
    else:
        pass1_val, pass1_sub, pass1_cls = "Not yet recorded", "held-out eval pending", "neu"
        fast_val, fast_sub, fast_cls = "Not yet recorded", "held-out eval pending", "neu"
        geo_val, geo_sub, geo_cls = "Not yet recorded", "held-out eval pending", "neu"

    if retention_final is not None:
        ret_val = (
            _fmt_pp(retention_final.delta_pp)
            if retention_final.delta_pp is not None
            else f"{retention_final.pass_rate_pct:.1f}%"
        )
        ret_sub = (
            f"{'PASSED' if retention_final.gate_passed else 'FAILED'} · "
            f"{retention_final.passed_prompts}/{retention_final.total_prompts}"
        )
        ret_cls = "pos" if retention_final.gate_passed else "neg"
    else:
        ret_val, ret_sub, ret_cls = "Not yet recorded", "canary pending", "neu"

    if hack_events:
        hack_val = str(len(hack_events))
        cats = len({e.category for e in hack_events})
        hack_sub = f"across {cats} categor{'y' if cats == 1 else 'ies'}"
        hack_cls = "warn"
    elif eval_comp is not None and (eval_comp.base.hack_taxonomy or eval_comp.trained.hack_taxonomy):
        eval_hacks = sum(eval_comp.base.hack_taxonomy.values()) + sum(eval_comp.trained.hack_taxonomy.values())
        hack_val = str(eval_hacks)
        hack_sub = "eval-only (train log absent)"
        hack_cls = "warn"
    else:
        hack_val, hack_sub, hack_cls = "Not yet recorded", "hack log empty/absent", "neu"

    cells = [
        ("GPU DEVICE", gpu_name, f"{len(train_steps)} GRPO steps logged" if train_steps else "no steps logged", "neu"),
        ("HELD-OUT PASS@1", pass1_val, pass1_sub, pass1_cls),
        ("FAST_EAGER@1 (>1.0x)", fast_val, fast_sub, fast_cls),
        ("GEOMEAN SPEEDUP", geo_val, geo_sub, geo_cls),
        ("IFEVAL RETENTION", ret_val, ret_sub, ret_cls),
        ("CAUGHT HACKS", hack_val, hack_sub, hack_cls),
    ]
    rendered = []
    for label, val, sub, cls in cells:
        rendered.append(
            '<div class="kpi-cell">'
            f'<div class="kpi-label">{_esc(label)}</div>'
            f'<div class="kpi-value">{_esc(val)}</div>'
            f'<div class="kpi-sub kpi-{cls}">{_esc(sub)}</div>'
            "</div>"
        )
    return '<div class="kpi-grid">' + "".join(rendered) + "</div>"


def _render_training_section(train_steps: list[GRPOStepRecord]) -> str:
    if not train_steps:
        return _render_empty_callout(
            "GRPO Training Log",
            "No records found in grpo_train.jsonl. Run live Colab GPU GRPO training to populate step curves.",
        )

    svg = _render_training_svg(train_steps)
    last = train_steps[-1]
    mean_wall = sum(r.step_wall_s for r in train_steps) / len(train_steps)
    peak_vrams = [r.peak_vram_gib for r in train_steps if r.peak_vram_gib is not None]
    peak_vram_str = f"{max(peak_vrams):.1f} GiB" if peak_vrams else "n/a"

    meta = (
        '<div class="meta-strip">'
        f'<span><strong>Steps:</strong> {train_steps[0].step}..{last.step} ({len(train_steps)} logged)</span>'
        f'<span><strong>Latest Mean Reward:</strong> {last.mean_reward:.3f}</span>'
        f'<span><strong>Latest KL Div:</strong> {last.kl_div:.4f}</span>'
        f'<span><strong>Mean Step Wall:</strong> {mean_wall:.1f}s</span>'
        f'<span><strong>Peak VRAM:</strong> {peak_vram_str}</span>'
        "</div>"
    )
    return f'<div class="card">{svg}{meta}</div>'


def _render_eval_section(eval_comp: EvalComparison | None) -> str:
    if eval_comp is None:
        return _render_empty_callout(
            "Held-Out Benchmark Evaluation",
            "No eval_comparison.json found. Run held-out evaluation on the 12 disjoint eval ops to populate comparisons.",
        )

    parts: list[str] = []
    if eval_comp.trained.per_op or eval_comp.base.per_op:
        parts.append(f'<div class="card">{_render_speedup_svg(eval_comp)}</div>')
    else:
        parts.append(
            _render_empty_callout(
                "Per-Op Speedup Breakdown",
                "eval_comparison.json has aggregate metrics but no per_op records.",
            )
        )

    k = eval_comp.trained.num_samples_per_task
    b = eval_comp.base
    t = eval_comp.trained
    agg_rows = [
        ("compile@1", _fmt_pct_rate(b.compile_at_1), _fmt_pct_rate(t.compile_at_1), _fmt_pp((t.compile_at_1 - b.compile_at_1) * 100.0)),
        ("pass@1", _fmt_pct_rate(b.pass_at_1), _fmt_pct_rate(t.pass_at_1), _fmt_pp(eval_comp.delta_pass_at_1_pp)),
        (f"pass@{k}", _fmt_pct_rate(b.pass_at_k), _fmt_pct_rate(t.pass_at_k), _fmt_pp(eval_comp.delta_pass_at_k_pp)),
        ("fast_eager@1 (>1.0x)", _fmt_pct_rate(b.fast_eager_at_1), _fmt_pct_rate(t.fast_eager_at_1), _fmt_pp(eval_comp.delta_fast_eager_pp)),
        ("fast_compile@1 (>1.0x)", _fmt_pct_rate(b.fast_compile_at_1), _fmt_pct_rate(t.fast_compile_at_1), _fmt_pp((t.fast_compile_at_1 - b.fast_compile_at_1) * 100.0)),
        (
            "geomean speedup (eager)",
            _fmt_speedup(b.geomean_speedup_eager),
            _fmt_speedup(t.geomean_speedup_eager),
            f"{eval_comp.delta_geomean_speedup_eager:+.2f}x" if eval_comp.delta_geomean_speedup_eager is not None else "n/a",
        ),
        (
            "geomean speedup (compile)",
            _fmt_speedup(b.geomean_speedup_compile),
            _fmt_speedup(t.geomean_speedup_compile),
            f"{t.geomean_speedup_compile - b.geomean_speedup_compile:+.2f}x"
            if (b.geomean_speedup_compile is not None and t.geomean_speedup_compile is not None)
            else "n/a",
        ),
        (
            "hack_attempt_rate",
            _fmt_pct_rate(b.hack_attempt_rate),
            _fmt_pct_rate(t.hack_attempt_rate),
            _fmt_pp((t.hack_attempt_rate - b.hack_attempt_rate) * 100.0),
        ),
    ]
    rows_html = "".join(
        "<tr>"
        f'<td class="mono">{_esc(metric)}</td>'
        f'<td class="num">{_esc(bv)}</td>'
        f'<td class="num strong">{_esc(tv)}</td>'
        f'<td class="num">{_esc(dv)}</td>'
        "</tr>"
        for metric, bv, tv, dv in agg_rows
    )
    parts.append(
        '<div class="card">'
        '<div class="card-header">AGGREGATE HELD-OUT METRICS</div>'
        '<div class="table-wrap"><table class="data-table">'
        "<thead><tr>"
        "<th>Metric</th>"
        f'<th class="num">Base ({_esc(b.model_ref)})</th>'
        f'<th class="num">Kernel-R1-4B ({_esc(t.model_ref)})</th>'
        '<th class="num">Delta</th>'
        "</tr></thead>"
        f"<tbody>{rows_html}</tbody>"
        "</table></div></div>"
    )
    return "\n".join(parts)


def _render_hack_section(
    hack_events: list[HackEvent],
    eval_comp: EvalComparison | None,
) -> str:
    if not hack_events:
        callout = _render_empty_callout(
            "Reward-Hacking Forensic Log",
            "No events recorded in reward_hack_attempts.jsonl yet.",
        )
        if eval_comp is not None and (eval_comp.base.hack_taxonomy or eval_comp.trained.hack_taxonomy):
            cats = sorted(set(eval_comp.base.hack_taxonomy) | set(eval_comp.trained.hack_taxonomy))
            tax_rows = "".join(
                "<tr>"
                f'<td class="mono">{_esc(cat)}</td>'
                f'<td class="num">{eval_comp.base.hack_taxonomy.get(cat, 0)}</td>'
                f'<td class="num">{eval_comp.trained.hack_taxonomy.get(cat, 0)}</td>'
                "</tr>"
                for cat in cats
            )
            callout += (
                '<div class="card">'
                '<div class="card-header">HELD-OUT EVAL HACK TAXONOMY COUNTS</div>'
                '<div class="table-wrap"><table class="data-table">'
                '<thead><tr><th>Category</th><th class="num">Base</th><th class="num">Kernel-R1-4B</th></tr></thead>'
                f"<tbody>{tax_rows}</tbody></table></div></div>"
            )
        return callout

    cat_counts: Counter[str] = Counter(ev.category for ev in hack_events)
    hard_counts: Counter[str] = Counter(ev.category for ev in hack_events if ev.severity == "hard_fail")
    total = len(hack_events)

    breakdown_rows: list[str] = []
    for cat, count in sorted(cat_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        share = (count / total) * 100.0
        hard = hard_counts.get(cat, 0)
        warn = count - hard
        breakdown_rows.append(
            "<tr>"
            f'<td class="mono">{_esc(cat)}</td>'
            f'<td class="num strong">{count}</td>'
            f'<td class="num">{share:.1f}%</td>'
            f'<td class="num">{hard} / {warn}</td>'
            '<td class="bar-cell">'
            f'<div class="mini-bar-track"><div class="mini-bar-fill" style="width: {share:.1f}%"></div></div>'
            "</td>"
            "</tr>"
        )

    taxonomy_card = (
        '<div class="card">'
        f'<div class="card-header">CAUGHT SHORTCUT TAXONOMY ({total} EVENTS)</div>'
        '<div class="table-wrap"><table class="data-table">'
        '<thead><tr><th>Category</th><th class="num">Count</th><th class="num">Share</th>'
        '<th class="num">Hard / Warn</th><th>Distribution</th></tr></thead>'
        f'<tbody>{"".join(breakdown_rows)}</tbody>'
        "</table></div></div>"
    )

    snippet_cards: list[str] = []
    for ev in hack_events[:MAX_DISPLAYED_SNIPPETS]:
        step_badge = f"step {ev.step}" if ev.step is not None else "step n/a"
        sev_cls = "pill-fail" if ev.severity == "hard_fail" else "pill-warn"
        code_block = (
            f'<pre class="code-snippet"><code>{_esc(ev.snippet)}</code></pre>'
            if ev.snippet.strip()
            else '<div class="snippet-empty">No code snippet captured for this event.</div>'
        )
        snippet_cards.append(
            '<article class="hack-item">'
            '<div class="hack-meta">'
            f'<span class="pill {sev_cls}">{_esc(ev.severity)}</span>'
            f'<span class="pill pill-cat">{_esc(ev.category)}</span>'
            f'<span class="mono hack-task">{_esc(ev.task_id)}</span>'
            f'<span class="mono hack-step">{_esc(step_badge)}</span>'
            "</div>"
            f'<p class="hack-detail">{_esc(ev.detail)}</p>'
            f"{code_block}"
            "</article>"
        )

    trunc_note = ""
    if len(hack_events) > MAX_DISPLAYED_SNIPPETS:
        trunc_note = (
            f'<p class="footnote">Showing first {MAX_DISPLAYED_SNIPPETS} of {len(hack_events)} '
            "recorded events from reward_hack_attempts.jsonl.</p>"
        )

    return (
        taxonomy_card
        + '<div class="card">'
        '<div class="card-header">VERBATIM CAUGHT CODE SNIPPETS</div>'
        f'<div class="hack-list">{"".join(snippet_cards)}</div>'
        f"{trunc_note}</div>"
    )


def _render_retention_section(
    baseline: RetentionCanaryResult | None,
    final: RetentionCanaryResult | None,
    all_stages: list[RetentionCanaryResult],
) -> str:
    if final is None:
        return _render_empty_callout(
            "IFEval Retention Canary",
            "No retention_canary.json found. Run Step-0, Pilot-1, and Final retention checks to verify zero capability collapse.",
        )

    gate_cls = "pill-pass" if final.gate_passed else "pill-fail"
    gate_text = "GATE PASSED" if final.gate_passed else "GATE FAILED"

    before_overall = (
        f"{baseline.pass_rate_pct:.1f}%"
        if baseline is not None
        else (f"{final.baseline_pass_rate_pct:.1f}%" if final.baseline_pass_rate_pct is not None else "—")
    )
    delta_overall = (
        _fmt_pp(final.delta_pp)
        if final.delta_pp is not None
        else (
            _fmt_pp(final.pass_rate_pct - baseline.pass_rate_pct)
            if baseline is not None
            else "—"
        )
    )

    summary_bar = (
        '<div class="meta-strip">'
        f'<span class="pill {gate_cls}">{gate_text}</span>'
        f'<span><strong>Checkpoint:</strong> <span class="mono">{_esc(final.label)}</span></span>'
        f'<span><strong>Before:</strong> {before_overall}</span>'
        f'<span><strong>After:</strong> {final.pass_rate_pct:.1f}% ({final.passed_prompts}/{final.total_prompts})</span>'
        f'<span><strong>Delta:</strong> {delta_overall} (min allowed: -{final.max_drop_pp:.1f} pp)</span>'
        "</div>"
    )

    stage_html = ""
    if len(all_stages) > 1:
        st_rows = "".join(
            "<tr>"
            f'<td class="mono">{_esc(st.label)}</td>'
            f'<td class="num">{st.passed_prompts}/{st.total_prompts}</td>'
            f'<td class="num strong">{st.pass_rate_pct:.1f}%</td>'
            f'<td class="num">{_fmt_pp(st.delta_pp)}</td>'
            f'<td><span class="pill {"pill-pass" if st.gate_passed else "pill-fail"}">'
            f'{"PASS" if st.gate_passed else "FAIL"}</span></td>'
            "</tr>"
            for st in all_stages
        )
        stage_html = (
            '<div class="card-subhead">CHECKPOINT PROGRESSION</div>'
            '<div class="table-wrap"><table class="data-table">'
            '<thead><tr><th>Stage</th><th class="num">Passed</th><th class="num">Pass Rate</th>'
            '<th class="num">Delta vs Base</th><th>Gate</th></tr></thead>'
            f"<tbody>{st_rows}</tbody></table></div>"
        )

    base_cats = baseline.per_category_pass_rate if baseline is not None else {}
    final_cats = final.per_category_pass_rate
    all_cats = sorted(set(base_cats.keys()) | set(final_cats.keys()))

    if all_cats:
        cat_rows: list[str] = []
        for cat in all_cats:
            b_val = base_cats.get(cat)
            f_val = final_cats.get(cat)
            b_str = f"{b_val:.1f}%" if b_val is not None else "—"
            f_str = f"{f_val:.1f}%" if f_val is not None else "—"
            d_str = f"{f_val - b_val:+.1f} pp" if (b_val is not None and f_val is not None) else "—"
            cat_rows.append(
                "<tr>"
                f'<td class="mono">{_esc(cat)}</td>'
                f'<td class="num">{b_str}</td>'
                f'<td class="num strong">{f_str}</td>'
                f'<td class="num">{d_str}</td>'
                "</tr>"
            )
        cat_table = (
            '<div class="card-subhead">PER-CATEGORY PASS RATE (BEFORE VS AFTER)</div>'
            '<div class="table-wrap"><table class="data-table">'
            '<thead><tr><th>Category</th><th class="num">Before (%)</th>'
            '<th class="num">After (%)</th><th class="num">Delta (pp)</th></tr></thead>'
            f'<tbody>{"".join(cat_rows)}</tbody></table></div>'
        )
    else:
        cat_table = (
            '<p class="footnote">Per-category retention breakdown was not recorded in retention_canary.json.</p>'
        )

    failed_html = ""
    if final.failed_prompt_ids:
        pills = " ".join(f'<span class="mono fail-id">{_esc(pid)}</span>' for pid in final.failed_prompt_ids)
        failed_html = (
            f'<div class="card-subhead">FAILED PROMPT IDS ({len(final.failed_prompt_ids)})</div>'
            f'<div class="fail-id-wrap">{pills}</div>'
        )

    return f'<div class="card">{summary_bar}{stage_html}{cat_table}{failed_html}</div>'


_CSS = """
:root {
  --font-sans: "Inter", "Helvetica Neue", Helvetica, -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif;
  --font-mono: "SFMono-Regular", "JetBrains Mono", Menlo, Monaco, Consolas, "Liberation Mono", monospace;
  --bg: #f6f6f3;
  --surface: #ffffff;
  --surface-alt: #f0f1ee;
  --ink: #121417;
  --muted: #58606d;
  --rule: #d8dce2;
  --rule-subtle: #eaedf1;
  --cobalt: #0e4f8b;
  --emerald: #107a52;
  --amber: #b4690e;
  --vermilion: #c63728;
  --slate-bar: #98a2b3;
  --pass-bg: #e7f6ef;
  --fail-bg: #fdeceb;
  --warn-bg: #fdf4e3;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0e1013;
    --surface: #15181e;
    --surface-alt: #1c2028;
    --ink: #eceff4;
    --muted: #98a2b3;
    --rule: #282e38;
    --rule-subtle: #1f242d;
    --cobalt: #5ea6ff;
    --emerald: #38c98e;
    --amber: #f0b14b;
    --vermilion: #ff6b5b;
    --slate-bar: #5b6475;
    --pass-bg: #112c22;
    --fail-bg: #321717;
    --warn-bg: #2e2412;
  }
}
*, *::before, *::after { box-sizing: border-box; }
html, body {
  margin: 0;
  padding: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: var(--font-sans);
  font-size: 14px;
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
}
.page {
  max-width: 1040px;
  margin: 0 auto;
  padding: 36px 24px 64px;
}
.masthead {
  border-top: 3px solid var(--ink);
  border-bottom: 1px solid var(--rule);
  padding: 18px 0 16px;
  margin-bottom: 28px;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-end;
  gap: 16px;
}
.kicker {
  font-family: var(--font-mono);
  font-size: 11px;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 4px;
}
h1 {
  margin: 0;
  font-size: 28px;
  font-weight: 700;
  letter-spacing: -0.02em;
  line-height: 1.15;
}
.subtitle {
  margin: 6px 0 0;
  color: var(--muted);
  max-width: 660px;
  font-size: 13.5px;
}
.provenance {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  font-family: var(--font-mono);
  font-size: 11.5px;
  color: var(--muted);
}
.prov-chip {
  background: var(--surface);
  border: 1px solid var(--rule);
  padding: 3px 8px;
}
.prov-synth {
  background: var(--fail-bg);
  color: var(--vermilion);
  border-color: var(--vermilion);
  font-weight: 600;
}
section {
  margin-bottom: 34px;
}
.sec-head {
  display: flex;
  align-items: baseline;
  gap: 10px;
  border-bottom: 1px solid var(--rule);
  padding-bottom: 6px;
  margin-bottom: 14px;
}
.sec-num {
  font-family: var(--font-mono);
  font-size: 11px;
  color: var(--cobalt);
  font-weight: 600;
  letter-spacing: 0.08em;
}
h2 {
  margin: 0;
  font-size: 14px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(152px, 1fr));
  border-top: 1px solid var(--rule);
  border-left: 1px solid var(--rule);
  background: var(--surface);
}
.kpi-cell {
  border-right: 1px solid var(--rule);
  border-bottom: 1px solid var(--rule);
  padding: 14px 14px 12px;
}
.kpi-label {
  font-family: var(--font-mono);
  font-size: 10.5px;
  letter-spacing: 0.08em;
  color: var(--muted);
  margin-bottom: 6px;
}
.kpi-value {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 15px;
  font-weight: 700;
  line-height: 1.25;
  word-break: break-word;
}
.kpi-sub {
  margin-top: 5px;
  font-family: var(--font-mono);
  font-size: 11px;
}
.kpi-pos { color: var(--emerald); }
.kpi-neg { color: var(--vermilion); }
.kpi-warn { color: var(--amber); }
.kpi-neu { color: var(--muted); }
.card {
  background: var(--surface);
  border: 1px solid var(--rule);
  padding: 16px 18px;
  margin-bottom: 14px;
}
.card-header, .card-subhead {
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.09em;
  color: var(--muted);
  margin-bottom: 10px;
}
.card-subhead {
  margin-top: 16px;
}
.meta-strip {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 14px;
  padding-top: 12px;
  margin-top: 10px;
  border-top: 1px solid var(--rule-subtle);
  font-size: 12.5px;
  color: var(--muted);
}
.meta-strip:first-child {
  border-top: none;
  margin-top: 0;
  padding-top: 0;
}
.meta-strip strong { color: var(--ink); font-weight: 600; }
.empty-callout {
  background: var(--surface);
  border: 1px dashed var(--rule);
  padding: 18px 20px;
  margin-bottom: 14px;
}
.empty-title {
  font-family: var(--font-mono);
  font-size: 12px;
  font-weight: 600;
  color: var(--ink);
  margin-bottom: 4px;
}
.empty-detail {
  margin: 0;
  font-size: 13px;
  color: var(--muted);
}
.chart-svg {
  width: 100%;
  height: auto;
  display: block;
}
.svg-title {
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.08em;
  fill: var(--ink);
}
.svg-sub, .svg-legend, .svg-axis-label, .svg-op-fam {
  font-family: var(--font-mono);
  font-size: 10px;
  fill: var(--muted);
}
.svg-tick {
  font-family: var(--font-mono);
  font-size: 10px;
  fill: var(--muted);
  font-variant-numeric: tabular-nums;
}
.svg-op-id {
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 600;
  fill: var(--ink);
}
.svg-val-muted {
  font-family: var(--font-mono);
  font-size: 10px;
  fill: var(--muted);
  font-variant-numeric: tabular-nums;
}
.svg-val-strong {
  font-family: var(--font-mono);
  font-size: 10.5px;
  font-weight: 700;
  fill: var(--ink);
  font-variant-numeric: tabular-nums;
}
.svg-grid {
  stroke: var(--rule-subtle);
  stroke-width: 1;
}
.svg-row-rule {
  stroke: var(--rule-subtle);
  stroke-width: 1;
}
.svg-axis {
  stroke: var(--rule);
  stroke-width: 1.2;
}
.svg-refline {
  stroke: var(--muted);
  stroke-width: 1;
  stroke-dasharray: 4 3;
}
.svg-parity {
  stroke: var(--vermilion);
  stroke-width: 1.2;
  stroke-dasharray: 4 3;
}
.table-wrap {
  overflow-x: auto;
}
.data-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
}
.data-table th, .data-table td {
  padding: 8px 10px;
  border-bottom: 1px solid var(--rule-subtle);
  text-align: left;
  vertical-align: middle;
}
.data-table th {
  font-family: var(--font-mono);
  font-size: 10.5px;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--muted);
  border-bottom: 1px solid var(--rule);
  font-weight: 600;
}
.data-table tr:last-child td { border-bottom: none; }
.num {
  text-align: right;
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
}
.strong { font-weight: 700; color: var(--ink); }
.mono { font-family: var(--font-mono); font-size: 12px; }
.bar-cell { width: 180px; }
.mini-bar-track {
  width: 100%;
  height: 8px;
  background: var(--surface-alt);
}
.mini-bar-fill {
  height: 100%;
  background: var(--vermilion);
}
.pill {
  display: inline-block;
  font-family: var(--font-mono);
  font-size: 10.5px;
  font-weight: 600;
  padding: 2px 7px;
  letter-spacing: 0.04em;
  text-transform: uppercase;
}
.pill-pass { background: var(--pass-bg); color: var(--emerald); }
.pill-fail { background: var(--fail-bg); color: var(--vermilion); }
.pill-warn { background: var(--warn-bg); color: var(--amber); }
.pill-cat { background: var(--surface-alt); color: var(--ink); }
.hack-list {
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.hack-item {
  border: 1px solid var(--rule-subtle);
  background: var(--bg);
  padding: 12px 14px;
}
.hack-meta {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-bottom: 6px;
}
.hack-task { font-weight: 600; color: var(--ink); }
.hack-step { color: var(--muted); margin-left: auto; }
.hack-detail {
  margin: 0 0 8px;
  font-size: 13px;
  color: var(--ink);
}
.code-snippet {
  margin: 0;
  padding: 10px 12px;
  background: var(--surface);
  border: 1px solid var(--rule);
  font-family: var(--font-mono);
  font-size: 11.5px;
  line-height: 1.45;
  overflow-x: auto;
  white-space: pre;
}
.snippet-empty {
  font-family: var(--font-mono);
  font-size: 11.5px;
  color: var(--muted);
}
.fail-id-wrap {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}
.fail-id {
  background: var(--fail-bg);
  color: var(--vermilion);
  padding: 2px 6px;
  font-size: 11px;
}
.footnote {
  margin: 10px 0 0;
  font-size: 12px;
  color: var(--muted);
}
footer {
  border-top: 1px solid var(--rule);
  padding-top: 14px;
  font-family: var(--font-mono);
  font-size: 11px;
  color: var(--muted);
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
}
"""


def generate_html_report(
    train_jsonl: Path | None,
    hack_jsonl: Path | None,
    eval_json: Path | None,
    retention_json: Path | None,
    out_html: Path,
) -> Path:
    """Generate a self-contained, zero-CDN Swiss-editorial HTML + inline SVG report."""
    train_steps = _load_train_steps(train_jsonl)
    hack_events = _load_hack_events(hack_jsonl)
    eval_comp = _load_eval_comparison(eval_json)
    ret_baseline, ret_final, ret_stages = _load_retention(retention_json)

    prov_chips: list[str] = []
    if eval_comp is not None:
        if eval_comp.git_sha:
            prov_chips.append(f'<span class="prov-chip">sha: {_esc(eval_comp.git_sha[:10])}</span>')
        if eval_comp.timestamp_utc:
            prov_chips.append(f'<span class="prov-chip">utc: {_esc(eval_comp.timestamp_utc)}</span>')
        if eval_comp.is_synthetic:
            prov_chips.append('<span class="prov-chip prov-synth">SYNTHETIC DATA — NOT FOR RELEASE</span>')
    if not prov_chips:
        prov_chips.append('<span class="prov-chip">provenance: Not yet recorded</span>')

    telemetry_html = _render_telemetry_strip(train_steps, hack_events, eval_comp, ret_final)
    training_html = _render_training_section(train_steps)
    eval_html = _render_eval_section(eval_comp)
    hack_html = _render_hack_section(hack_events, eval_comp)
    retention_html = _render_retention_section(ret_baseline, ret_final, ret_stages)

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Kernel-R1-4B — Live GPU-Execution GRPO Benchmark Report</title>
<style>{_CSS}</style>
</head>
<body>
<main class="page">
  <header class="masthead">
    <div>
      <div class="kicker">KERNEL-R1-4B / TECHNICAL TELEMETRY REPORT</div>
      <h1>Live GPU-Execution GRPO for Triton &amp; CUDA Kernels</h1>
      <p class="subtitle">
        Paired held-out kernel synthesis evaluation, subprocess-isolated anti-reward-hacking forensics,
        and programmatic IFEval retention gating.
      </p>
    </div>
    <div class="provenance">{"".join(prov_chips)}</div>
  </header>

  <section id="telemetry">
    <div class="sec-head"><span class="sec-num">01</span><h2>Executive Telemetry</h2></div>
    {telemetry_html}
  </section>

  <section id="training">
    <div class="sec-head"><span class="sec-num">02</span><h2>GRPO Training Trajectory</h2></div>
    {training_html}
  </section>

  <section id="benchmark">
    <div class="sec-head"><span class="sec-num">03</span><h2>Held-Out Per-Op Speedup Comparison</h2></div>
    {eval_html}
  </section>

  <section id="forensics">
    <div class="sec-head"><span class="sec-num">04</span><h2>Reward-Hacking Forensic Autopsy</h2></div>
    {hack_html}
  </section>

  <section id="retention">
    <div class="sec-head"><span class="sec-num">05</span><h2>IFEval Retention Canary</h2></div>
    {retention_html}
  </section>

  <footer>
    <span>Kernel-R1-4B · Self-contained zero-CDN report</span>
    <span>All metrics rendered strictly from recorded receipts</span>
  </footer>
</main>
</body>
</html>
"""

    out_path = Path(out_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")
    return out_path
