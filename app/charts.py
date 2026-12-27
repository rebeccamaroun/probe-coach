"""Plotly figures of the app. Colours: one blue for magnitude, reserved colours for states."""

import plotly.graph_objects as go

BLUE, PALE_BLUE = "#257de0", "#b6d5f8"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
FONT = {"family": "Source Sans Pro, sans-serif", "color": INK, "size": 14}


def _finish(figure: go.Figure, height: int) -> go.Figure:
    figure.update_layout(
        height=height,
        margin={"l": 8, "r": 40, "t": 8, "b": 8},
        font=FONT,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        hoverlabel={"bgcolor": "white", "font": FONT},
    )
    return figure


def topic_bars(values: dict[str, float], threshold: float, threshold_label: str) -> go.Figure:
    """One horizontal bar per topic, with a reference line."""
    names = list(values)[::-1]
    percents = [round(100 * values[name]) for name in names]
    figure = go.Figure(
        go.Bar(
            x=percents,
            y=names,
            orientation="h",
            width=0.42,
            marker={"color": BLUE, "cornerradius": 4},
            hovertemplate="%{y}: %{x}%<extra></extra>",
        )
    )
    # The values stay in their own column, so that the reference line never crosses them.
    for name, value in zip(names, percents, strict=True):
        figure.add_annotation(x=103, y=name, text=f"{value}%", showarrow=False, xanchor="left")
    figure.add_vline(x=100 * threshold, line={"color": MUTED, "width": 1.5, "dash": "6px,4px"})
    figure.add_annotation(
        x=100 * threshold, y=1, yref="paper", yanchor="bottom", showarrow=False,
        text=f"{threshold_label} {100 * threshold:.0f}%", font={"color": MUTED, "size": 12},
    )  # fmt: skip
    figure.update_xaxes(range=[0, 120], tickvals=[0, 25, 50, 75, 100], ticksuffix="%",
                        gridcolor=GRID, zeroline=False, tickfont={"color": MUTED})  # fmt: skip
    figure.update_yaxes(showgrid=False, ticksuffix="  ")
    _finish(figure, 60 + 44 * len(names))
    return figure.update_layout(margin={"t": 26})


def score_timeline(labels: list[str], scores: list[float], exercises: list[bool]) -> go.Figure:
    """Score of each graded answer in order. Hollow markers are exercises."""
    steps = list(range(1, len(scores) + 1))
    percents = [round(100 * score) for score in scores]
    figure = go.Figure(
        go.Scatter(
            x=steps,
            y=percents,
            mode="lines+markers",
            line={"color": BLUE, "width": 2},
            marker={
                "size": 11,
                "color": ["white" if is_exercise else BLUE for is_exercise in exercises],
                "line": {"color": BLUE, "width": 2},
            },
            text=labels,
            hovertemplate="%{text}<br>%{y}%<extra></extra>",
        )
    )
    figure.update_xaxes(
        title="Graded answers, in order", dtick=1, range=[0.6, max(len(steps), 5) + 0.4],
        showgrid=False, zeroline=False, tickfont={"color": MUTED},
    )  # fmt: skip
    figure.update_yaxes(range=[-6, 108], tickvals=[0, 25, 50, 75, 100], ticksuffix="%",
                        gridcolor=GRID, zeroline=False, tickfont={"color": MUTED})  # fmt: skip
    return _finish(figure, 260)
