"""Interactive inspection of saved and in-memory CKGE experiments."""
from math import isfinite

from .results import ALIASES, _report, metric_pyramid


def _grid(frame):
    """Render a full matrix with a shared scale and explicit unevaluated cells."""
    values = [v for v in frame.values.flat if isfinite(v)]
    low, high = min(values, default=0), max(values, default=0)
    labels = "".join(f'<th scope="col">S{i}</th>' for i in frame.columns)
    rows = []
    for i, row in frame.iterrows():
        cells = []
        for j, value in row.items():
            if j > i or not isfinite(value):
                reason = "Future test" if j > i else "Undefined"
                cells.append(f'<td class="missing" title="{reason}">—</td>')
                continue
            t = (value - low) / (high - low) if high > low else .5
            color = tuple(round(a + (b-a)*t) for a,b in zip((233,249,246), (9,77,97)))
            ink = "#fff" if t >= .62 else "#092638"
            cells.append(f'<td title="Train S{i} · Test S{j} · {value:.10g}" '
                         f'style="background:rgb{color};color:{ink}">{value:.5g}</td>')
        rows.append(f'<tr><th scope="row">S{i}</th>{"".join(cells)}</tr>')
    scale = f"{low:.5g} to {high:.5g}" if high != low else f"{low:.5g}"
    return f"""<div class="matrix"><table aria-label="Training snapshots by test snapshot">
    <thead><tr><th rowspan="2">Train</th><th colspan="{len(frame)}">Test snapshot</th></tr>
    <tr>{labels}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>
    <div class="scale"><span></span>{scale} &nbsp; · &nbsp; Darker means larger</div>"""


def _trend(frame, metric, tested):
    import plotly.graph_objects as go

    series = frame.loc[tested:, tested]
    chart = go.Figure(go.Scatter(
        x=[f"S{i}" for i in series.index], y=series.values, mode="lines+markers",
        line=dict(color="#087e83", width=3), marker=dict(size=10),
        hovertemplate=f"Test S{tested} · Train %{{x}}<br>%{{y:.8g}}<extra></extra>"))
    chart.update_layout(template="plotly_white", height=330, showlegend=False,
                        margin=dict(t=18, b=58, l=85, r=22))
    chart.update_xaxes(title="Training snapshot", type="category", showgrid=False)
    chart.update_yaxes(title=metric.upper() if metric in ALIASES else metric.replace("_", " ").title(),
                       automargin=True, gridcolor="#e2e8f0", rangemode="tozero")
    # Keep signed metrics visible. Give a flat zero series a non-degenerate axis.
    valid = [float(v) for v in series if isfinite(v)]
    if valid and min(valid) >= 0:
        chart.update_yaxes(range=[0, max(valid) * 1.08 or 1])
    return chart


CSS = """
.matrix {overflow-x:auto; border:1px solid #cbd5e1; border-radius:10px}
.matrix table {width:100%;border-collapse:separate;border-spacing:0;font-variant-numeric:tabular-nums}
.matrix td,.matrix th {padding:0 6px;text-align:center;border-right:1px solid #cbd5e1;
                       border-bottom:1px solid #cbd5e1;white-space:nowrap}
.matrix th {background:#f1f5f9;color:#334155;height:36px;font-size:14px}
.matrix td {height:54px;min-width:78px;font-size:14px;font-weight:550}
.matrix tr > :last-child {border-right:none}
.matrix tbody tr:last-child > * {border-bottom:none}
.matrix .missing {background:#fbfcfe;color:#94a3b8}
.scale {display:flex;align-items:center;gap:10px;font-size:13px;margin-top:12px}
.scale span {width:80px;height:10px;border-radius:4px;background:linear-gradient(90deg,#e9f9f6,#094d61)}
"""


def build_dashboard(source):
    """Build a Gradio app without starting a server."""
    import gradio as gr

    report = _report(source)
    rows = report["total_results"]
    cell = rows.get(0, rows.get("0"))[0]
    keys = cell["tail"]["realistic"]
    choices = [(name.upper(), name) for name, key in ALIASES.items() if key in keys]
    choices += [(k.replace("_", " ").title(), k) for k in sorted(keys) if k not in ALIASES.values()]
    steps = [(f"S{i}", i) for i in range(len(rows))]

    def grid(metric, side, rank_type):
        return _grid(metric_pyramid(report, metric, side=side, rank_type=rank_type))

    def trend(metric, side, rank_type, tested):
        return _trend(metric_pyramid(report, metric, side=side, rank_type=rank_type), metric, tested)

    with gr.Blocks(title="CKGE • Snapshot explorer", analytics_enabled=False, css=CSS) as app:
        gr.Markdown("# Snapshot explorer")
        gr.Markdown(f"**{report.get('model', 'Model')}** · {report.get('dataset', '')} · "
                    f"{len(rows)} snapshots · Seed {report.get('seed', '—')}")
        with gr.Row():
            metric = gr.Dropdown(choices, value="mrr", label="Metric")
            side = gr.Dropdown(list(cell), value="tail", label="Prediction side")
            rank_type = gr.Dropdown(list(cell["tail"]), value="realistic", label="Tie handling")
        with gr.Row():
            with gr.Column(scale=6, min_width=360):
                gr.Markdown("### Metric pyramid")
                table = gr.HTML(grid("mrr", "tail", "realistic"))
            with gr.Column(scale=5, min_width=320):
                gr.Markdown("### Performance over time")
                tested = gr.Radio(steps, value=0, label="Test snapshot")
                plot = gr.Plot(trend("mrr", "tail", "realistic", 0), show_label=False)
        shared = [metric, side, rank_type]
        gr.on(triggers=[control.change for control in shared], fn=grid, inputs=shared,
              outputs=table, api_name="metric_grid", show_progress="hidden")
        controls = shared + [tested]
        gr.on(triggers=[control.change for control in controls], fn=trend, inputs=controls,
              outputs=plot, api_name="test_history", show_progress="hidden")
    return app


def launch_dashboard(source, **kwargs):
    """Launch locally from a training summary, report dictionary or saved JSON path."""
    app = build_dashboard(source)
    app.launch(**kwargs)
    return app
