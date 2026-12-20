"""Plotly charts with one consistent, colour-blind-safe style."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Fixed categorical order, validated for colour-vision deficiency.
_LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
_DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23"]
_BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def is_dark() -> bool:
    """Whether the viewer is using the dark theme."""
    return getattr(getattr(st.context, "theme", None), "type", None) == "dark"


def palette() -> list[str]:
    """Categorical colours for the current theme."""
    return _DARK if is_dark() else _LIGHT


def ink() -> str:
    """Main text colour."""
    return "#efefef" if is_dark() else "#191919"


def surface() -> str:
    """Chart background colour."""
    return "#191919" if is_dark() else "#ffffff"


def layout(fig: go.Figure, title: str, x_title: str, y_title: str, height: int) -> go.Figure:
    """Apply the shared title, margin, legend and axis style."""
    grid = "#303030" if is_dark() else "#e7e7e7"
    fig.update_layout(
        title=dict(text=title, font_size=16, x=0, xanchor="left", y=0.97, yanchor="top"),
        height=height,
        margin=dict(l=10, r=20, t=80, b=10),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title_text=""),
    )
    fig.update_xaxes(title_text=x_title, showgrid=False, zeroline=False)
    fig.update_yaxes(title_text=y_title, gridcolor=grid, zeroline=False)
    return fig


def legend_below(fig: go.Figure) -> None:
    """Move the legend under the plot."""
    fig.update_layout(legend=dict(y=-0.2, yanchor="top"), margin_t=50)


def with_alpha(color: str, alpha: float) -> str:
    """Hex colour -> rgba() string."""
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


def log_ticks(values: np.ndarray) -> list[float]:
    """Fully written ticks at 1, 2, 5 per decade, or decades only for wide ranges."""
    positive = values[values > 0]
    if positive.size == 0:
        return []
    low, high = np.floor(np.log10(positive.min())), np.ceil(np.log10(positive.max()))
    steps = (1, 2, 5) if high - low <= 3 else (1,)
    return [float(f"{s * 10.0**e:.3g}") for e in np.arange(low, high + 1) for s in steps]


def lines(
    df: pd.DataFrame,
    x: str,
    series: dict[str, str],
    *,
    title: str,
    x_title: str,
    y_title: str,
    colors: list[str] | None = None,
    point: tuple[float, float] | None = None,
    log_y: bool = False,
    height: int = 380,
) -> go.Figure:
    """Line chart. ``series`` maps column -> name; ``point`` marks the current design."""
    colors = colors or palette()
    fig = go.Figure()
    for (column, name), color in zip(series.items(), colors):
        fig.add_scatter(
            x=df[x], y=df[column], name=name, mode="lines", line=dict(color=color, width=2),
            hovertemplate="%{y:.4g}", showlegend=len(series) > 1,
        )
    if point is not None:
        fig.add_scatter(
            x=[point[0]], y=[point[1]], name="Current design", mode="markers",
            marker=dict(size=12, color=ink(), line=dict(width=2, color=surface())),
            hovertemplate="%{y:.4g}",
        )
    layout(fig, title, x_title, y_title, height)
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(hoverformat=".4g")
    if log_y:
        ticks = log_ticks(df[list(series)].to_numpy(dtype=float))
        fig.update_yaxes(type="log", tickvals=ticks, ticktext=[f"{t:g}" for t in ticks])
    else:
        fig.update_yaxes(rangemode="tozero")
    if len(series) > 4:  # a wrapped legend would run into the title
        legend_below(fig)
    return fig


def bars(names: list[str], values: list[float], *, title: str, x_title: str,
         value_format: str = ".3g", height: int = 260) -> go.Figure:
    """Horizontal single-series bars, with values printed at the ends."""
    fig = go.Figure(go.Bar(
        x=values, y=names, orientation="h", marker=dict(color=palette()[0], cornerradius=4),
        text=[format(v, value_format) for v in values], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.4g}<extra></extra>", width=0.55,
    ))
    layout(fig, title, x_title, "", height)
    top = max(values) if max(values) > 0 else 1.0
    fig.update_layout(margin_t=50)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(range=[0, top * 1.18])
    return fig


def histogram(samples: np.ndarray, low: float, high: float, nominal: float, *,
              title: str, x_title: str, height: int = 320) -> go.Figure:
    """Distribution of Monte Carlo samples with the 95 % range shaded."""
    spread = float(np.ptp(samples))
    if spread <= 1e-9 * max(abs(nominal), 1e-12):
        counts, edges = np.array([samples.size]), np.array([nominal * 0.99, nominal * 1.01])
    else:
        counts, edges = np.histogram(samples, bins=30)
    fig = go.Figure(go.Bar(
        x=(edges[:-1] + edges[1:]) / 2, y=counts, width=np.diff(edges) * 0.92,
        marker_color=palette()[0], hovertemplate="%{x:.4g}: %{y} samples<extra></extra>",
    ))
    fig.add_vrect(x0=low, x1=high, fillcolor=ink(), opacity=0.07, line_width=0, layer="below")
    fig.add_vline(x=nominal, line=dict(color=ink(), width=2, dash="dot"),
                  annotation_text="Current design", annotation_position="top")
    layout(fig, title, x_title, "Samples", height)
    return fig


def heatmap(table: pd.DataFrame, *, title: str, x_title: str, y_title: str, z_title: str,
            log_color: bool, point: tuple[float, float] | None) -> go.Figure:
    """Map of one output over two inputs, in a single-hue scale."""
    z = table.to_numpy(dtype=float)
    ramp = _BLUES[::-1] if is_dark() else _BLUES
    colorbar = dict(title=dict(text=z_title, side="right"))
    shown = z
    if log_color and z.min() > 0:
        shown = np.log10(z)
        ticks = np.linspace(shown.min(), shown.max(), 6)
        colorbar |= dict(tickvals=ticks, ticktext=[f"{10**t:.2g}" for t in ticks])
    fig = go.Figure(go.Heatmap(
        x=table.columns, y=table.index, z=shown, customdata=z, colorscale=ramp, colorbar=colorbar,
        hovertemplate=f"{x_title}: %{{x:.3g}}<br>{y_title}: %{{y:.3g}}<br>{z_title}: %{{customdata:.4g}}<extra></extra>",
    ))
    if point is not None:
        fig.add_scatter(
            x=[point[0]], y=[point[1]], mode="markers", name="Current design", showlegend=True,
            marker=dict(size=13, color=ink(), line=dict(width=2, color=surface())),
            hovertemplate="Current design<extra></extra>",
        )
    layout(fig, title, x_title, y_title, 520)
    return fig


def show(fig: go.Figure, key: str) -> None:
    """Draw a chart; its toolbar has a camera button that saves a PNG."""
    st.plotly_chart(
        fig, key=key, width="stretch",
        config={
            "displaylogo": False,
            "toImageButtonOptions": {"format": "png", "filename": key, "scale": 3},
        },
    )


def table(df: pd.DataFrame, filename: str, *, label: str = "Data table") -> None:
    """Collapsible data table with a CSV download."""
    with st.expander(label):
        st.dataframe(df, hide_index=True, width="stretch")
        st.download_button(
            "Download CSV", df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{filename}.csv", mime="text/csv", key=f"csv_{filename}",
        )
