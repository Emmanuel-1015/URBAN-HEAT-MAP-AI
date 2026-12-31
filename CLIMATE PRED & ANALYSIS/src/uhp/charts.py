"""Plotly figures for the weather, forecast, and relationship views."""

import plotly.graph_objects as go

from uhp.analysis import LABELS, MONTH_NAMES


def temperature_series_figure(weather):
    """Daily minimum, mean, and maximum temperature."""
    dates = weather["date"]
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=dates,
            y=weather["temperature_max"],
            name="Maximum",
            line={"width": 1, "color": "#e07a5f"},
        )
    )
    figure.add_trace(
        go.Scatter(
            x=dates,
            y=weather["temperature_min"],
            name="Minimum",
            line={"width": 1, "color": "#457b9d"},
        )
    )
    figure.add_trace(
        go.Scatter(
            x=dates,
            y=weather["temperature_mean"],
            name="Mean",
            line={"width": 2.4, "color": "#1d3557"},
        )
    )
    figure.update_layout(
        template="plotly_white",
        height=380,
        margin={"l": 20, "r": 20, "t": 20, "b": 20},
        yaxis_title="Temperature (°C)",
        legend={"orientation": "h", "y": 1.12},
    )
    return figure


def correlation_figure(correlation):
    """Correlation heatmap scaled from -1 to 1."""
    labels = [LABELS[column] for column in correlation.columns]
    figure = go.Figure(
        data=go.Heatmap(
            z=correlation.to_numpy(),
            x=labels,
            y=labels,
            zmin=-1,
            zmax=1,
            colorscale=[[0.0, "#2166ac"], [0.5, "#f7f7f7"], [1.0, "#b2182b"]],
            colorbar={"title": "r"},
            hovertemplate="%{y} and %{x}: %{z:.2f}<extra></extra>",
        )
    )
    figure.update_layout(
        template="plotly_white",
        height=460,
        margin={"l": 80, "r": 20, "t": 20, "b": 40},
    )
    return figure


def humidity_scatter_figure(weather):
    """Mean temperature against relative humidity, colored by month."""
    months = weather["date"].dt.month
    figure = go.Figure(
        go.Scatter(
            x=weather["humidity"],
            y=weather["temperature_mean"],
            mode="markers",
            marker={
                "size": 8,
                "color": months,
                "colorscale": "Turbo",
                "showscale": True,
                "colorbar": {"title": "Month"},
            },
            hovertemplate="Humidity %{x:.0f}%<br>Temperature %{y:.1f}°C<extra></extra>",
        )
    )
    figure.update_layout(
        template="plotly_white",
        height=420,
        margin={"l": 20, "r": 20, "t": 20, "b": 40},
        xaxis_title="Relative humidity (%)",
        yaxis_title="Mean temperature (°C)",
    )
    return figure


def monthly_figure(profile):
    """Bar chart of mean temperature by month."""
    labels = [MONTH_NAMES[int(month) - 1] for month in profile.index]
    figure = go.Figure(
        go.Bar(x=labels, y=profile.to_numpy(), marker_color="#e07a5f", name="Mean temperature")
    )
    figure.update_layout(
        template="plotly_white",
        height=360,
        margin={"l": 20, "r": 20, "t": 20, "b": 40},
        yaxis_title="Mean temperature (°C)",
    )
    return figure


def holdout_figure(holdout):
    """Actual temperature, the model, and the persistence baseline."""
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(x=holdout["date"], y=holdout["actual"], name="Actual", line={"color": "#1d3557", "width": 2})
    )
    figure.add_trace(
        go.Scatter(
            x=holdout["date"],
            y=holdout["predicted"],
            name="XGBoost",
            line={"color": "#e07a5f", "width": 2},
        )
    )
    figure.add_trace(
        go.Scatter(
            x=holdout["date"],
            y=holdout["baseline"],
            name="Persistence",
            line={"color": "#6d6875", "width": 1.5, "dash": "dot"},
        )
    )
    figure.update_layout(
        template="plotly_white",
        height=400,
        margin={"l": 20, "r": 20, "t": 20, "b": 20},
        yaxis_title="Temperature (°C)",
        legend={"orientation": "h", "y": 1.12},
    )
    return figure


def importance_figure(rows: list[dict]):
    """Horizontal bar of model feature importance, largest at the top."""
    ordered = sorted(rows, key=lambda item: item["importance"])
    figure = go.Figure(
        go.Bar(
            x=[item["importance"] for item in ordered],
            y=[item["feature"] for item in ordered],
            orientation="h",
            marker_color="#1d3557",
        )
    )
    figure.update_layout(
        template="plotly_white",
        height=420,
        margin={"l": 20, "r": 20, "t": 20, "b": 40},
        xaxis_title="Importance",
    )
    return figure


def forecast_figure(forecast):
    """Seven-day temperature forecast."""
    figure = go.Figure(
        go.Scatter(
            x=forecast["date"],
            y=forecast["temperature"],
            mode="lines+markers",
            name="Forecast",
            line={"color": "#e07a5f", "width": 2},
            marker={"size": 8},
        )
    )
    figure.update_layout(
        template="plotly_white",
        height=360,
        margin={"l": 20, "r": 20, "t": 20, "b": 20},
        yaxis_title="Temperature (°C)",
    )
    return figure
