"""Plotly figures of the app, in the colours of the current theme."""

from dataclasses import dataclass

import plotly.graph_objects as go
import streamlit as st


@dataclass(frozen=True)
class Palette:
    accent: str
    ink: str
    muted: str
    grid: str
    background: str


def _palette() -> Palette:
    """Reads the colours of `.streamlit/config.toml` for the version that the user sees."""
    mode = st.context.theme.type or "light"
    names = ("primaryColor", "textColor", "grayColor", "borderColor", "backgroundColor")
    return Palette(*(st.get_option(f"theme.{mode}.{name}") for name in names))


def _finish(figure: go.Figure, height: int, palette: Palette) -> go.Figure:
    font = {"family": "Instrument Sans, sans-serif", "color": palette.ink, "size": 14}
    figure.update_layout(
        height=height,
        margin={"l": 8, "r": 40, "t": 8, "b": 8},
        font=font,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        hoverlabel={"bgcolor": palette.background, "font": font},
    )
    return figure


def topic_bars(values: dict[str, float], threshold: float, threshold_label: str) -> go.Figure:
    """One horizontal bar per topic, with a reference line."""
    palette = _palette()
    names = list(values)[::-1]
    percents = [round(100 * values[name]) for name in names]
    figure = go.Figure(
        go.Bar(
            x=percents,
            y=names,
            orientation="h",
            width=0.42,
            marker={"color": palette.accent, "cornerradius": 4},
            hovertemplate="%{y}: %{x}%<extra></extra>",
        )
    )
    # The values stay in their own column, so that the reference line never crosses them.
    for name, value in zip(names, percents, strict=True):
        figure.add_annotation(x=103, y=name, text=f"{value}%", showarrow=False, xanchor="left")
    figure.add_vline(
        x=100 * threshold, line={"color": palette.muted, "width": 1.5, "dash": "6px,4px"}
    )
    figure.add_annotation(
        x=100 * threshold, y=1, yref="paper", yanchor="bottom", showarrow=False,
        text=f"{threshold_label} {100 * threshold:.0f}%", font={"color": palette.muted, "size": 12},
    )  # fmt: skip
    figure.update_xaxes(
        range=[0, 120],
        tickvals=[0, 25, 50, 75, 100],
        ticksuffix="%",
        gridcolor=palette.grid,
        zeroline=False,
        tickfont={"color": palette.muted},
    )
    figure.update_yaxes(showgrid=False, ticksuffix="  ")
    _finish(figure, 60 + 44 * len(names), palette)
    return figure.update_layout(margin={"t": 26})


def score_timeline(labels: list[str], scores: list[float], exercises: list[bool]) -> go.Figure:
    """Score of each graded answer in order. Hollow markers are exercises."""
    palette = _palette()
    steps = list(range(1, len(scores) + 1))
    percents = [round(100 * score) for score in scores]
    figure = go.Figure(
        go.Scatter(
            x=steps,
            y=percents,
            mode="lines+markers",
            line={"color": palette.accent, "width": 2},
            marker={
                "size": 11,
                "color": [
                    palette.background if is_exercise else palette.accent
                    for is_exercise in exercises
                ],
                "line": {"color": palette.accent, "width": 2},
            },
            text=labels,
            hovertemplate="%{text}<br>%{y}%<extra></extra>",
        )
    )
    figure.update_xaxes(
        title="Graded answers, in order", dtick=1, range=[0.6, max(len(steps), 5) + 0.4],
        showgrid=False, zeroline=False, tickfont={"color": palette.muted},
    )  # fmt: skip
    figure.update_yaxes(
        range=[-6, 108],
        tickvals=[0, 25, 50, 75, 100],
        ticksuffix="%",
        gridcolor=palette.grid,
        zeroline=False,
        tickfont={"color": palette.muted},
    )
    return _finish(figure, 260, palette)
