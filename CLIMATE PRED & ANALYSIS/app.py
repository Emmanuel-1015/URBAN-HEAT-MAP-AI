"""Urban heat pattern explorer."""

import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import pydeck as pdk
import streamlit as st

from uhp.analysis import correlation_table, monthly_profile, strongest_temperature_link
from uhp.charts import (
    correlation_figure,
    forecast_figure,
    holdout_figure,
    humidity_scatter_figure,
    importance_figure,
    monthly_figure,
    temperature_series_figure,
)
from uhp.config import SAMPLE_LAT, SAMPLE_LON
from uhp.geocode import search_places
from uhp.hotspots import cell_summary
from uhp.interventions import recommendations_for_hot_cells, summarize_recommendations
from uhp.mapping import heat_surface, zoom_for_radius
from uhp.model import run_temperature_forecast
from uhp.pipeline import load_city
from uhp.sample import load_sample
from uhp.weather import get_forecast_exog

URBAN_SOURCE_TEXT = {
    "sample": "Urban form in this example is bundled so the app runs offline. It is not an OpenStreetMap extract.",
    "overpass": "Green cover, water, and building counts come from OpenStreetMap.",
    "fallback": (
        "OpenStreetMap did not respond. Building density falls off with distance from the center, "
        "and the elevation adjustment still applies."
    ),
    "overpass+fallback": (
        "Green cover and water come from OpenStreetMap. Building counts did not load, "
        "so building density falls off with distance from the center."
    ),
}


def main() -> None:
    st.set_page_config(page_title="Urban heat patterns", layout="wide")
    if "bundle" not in st.session_state:
        st.session_state.bundle = load_sample()
    if "places" not in st.session_state:
        st.session_state.places = []

    action = render_sidebar()
    apply_action(action)
    bundle = st.session_state.bundle
    meta = bundle.meta

    st.title("Urban heat patterns")
    st.caption(_dataset_caption(meta))

    forecast_result, forecast_error = _forecast_for(bundle)

    data_tab, relationship_tab, forecast_tab, map_tab, hot_tab = st.tabs(
        ["Data", "Relationships", "Forecast", "Heat map", "Hot areas"]
    )
    with data_tab:
        render_data(bundle)
    with relationship_tab:
        render_relationships(bundle)
    with forecast_tab:
        render_forecast(forecast_result, forecast_error)
    with map_tab:
        render_map(bundle, forecast_result, forecast_error)
    with hot_tab:
        render_hot_areas(bundle)


def render_sidebar():
    st.sidebar.header("Place")
    mode = st.sidebar.radio("Locate by", ["City name", "Coordinates"])
    location = None
    if mode == "City name":
        query = st.sidebar.text_input("City", placeholder="Type a city name")
        if st.sidebar.button("Search"):
            if not query.strip():
                st.sidebar.warning("Enter a city name.")
            else:
                try:
                    st.session_state.places = search_places(query.strip())
                    if not st.session_state.places:
                        st.sidebar.info("No places matched that name.")
                except Exception as exc:
                    st.session_state.places = []
                    st.sidebar.error(f"Search failed. {exc}")
        places = st.session_state.places
        if places:
            labels = [place["label"] for place in places]
            choice = st.sidebar.selectbox("Matching places", labels)
            location = places[labels.index(choice)]
    else:
        st.sidebar.caption("These coordinates are sent only when you click Fetch.")
        latitude = st.sidebar.number_input("Latitude", min_value=-90.0, max_value=90.0, value=SAMPLE_LAT, format="%.4f")
        longitude = st.sidebar.number_input(
            "Longitude", min_value=-180.0, max_value=180.0, value=SAMPLE_LON, format="%.4f"
        )
        location = {
            "name": "Custom location",
            "label": f"Custom location ({latitude:.3f}, {longitude:.3f})",
            "latitude": float(latitude),
            "longitude": float(longitude),
            "country": "",
            "admin1": "",
        }

    st.sidebar.header("History and grid")
    years = st.sidebar.slider("Years of history", min_value=1, max_value=5, value=2)
    grid_label = st.sidebar.selectbox("Grid", ["3 × 3", "4 × 4", "5 × 5"], index=1)
    radius = st.sidebar.slider("Radius (km)", min_value=2, max_value=20, value=8)
    refresh = st.sidebar.checkbox("Refresh even if cached")
    fetch = st.sidebar.button("Fetch Open-Meteo", type="primary")
    sample = st.sidebar.button("Load bundled sample")

    if sample:
        return {"type": "sample"}
    if fetch:
        if location is None:
            return {"type": "message", "text": "Search for a city and choose a match before fetching."}
        return {
            "type": "fetch",
            "location": location,
            "years": int(years),
            "grid_n": int(grid_label[0]),
            "radius_km": float(radius),
            "refresh": bool(refresh),
        }
    return None


def apply_action(action) -> None:
    if not action:
        return
    if action["type"] == "sample":
        st.session_state.bundle = load_sample()
        return
    if action["type"] == "message":
        st.error(action["text"])
        return
    location = action["location"]
    start, end = history_window(action["years"])
    try:
        with st.spinner("Fetching weather, elevation, and urban form..."):
            st.session_state.bundle = load_city(
                name=location["name"],
                label=location["label"],
                latitude=location["latitude"],
                longitude=location["longitude"],
                country=location.get("country", ""),
                admin1=location.get("admin1", ""),
                start=start,
                end=end,
                grid_n=action["grid_n"],
                radius_km=action["radius_km"],
                use_cache=not action["refresh"],
            )
    except Exception as exc:
        st.error(f"Could not fetch that place. The dataset already on screen is unchanged. {exc}")


def history_window(years: int):
    end = date.today() - timedelta(days=5)
    try:
        start = end.replace(year=end.year - years)
    except ValueError:
        start = end.replace(year=end.year - years, day=28)
    return start, end


def render_data(bundle) -> None:
    weather = bundle.weather
    meta = bundle.meta
    st.write(
        "The series is city weather from the bundled example or from Open-Meteo. "
        "The grid is the neighborhood layer used by the map."
    )
    mean_temp = float(weather["temperature_mean"].mean())
    hottest = float(weather["temperature_mean"].max())
    wet_days = int((weather["precipitation"] > 0).sum())
    first, second, third, fourth = st.columns(4)
    first.metric("Days", f"{len(weather)}")
    second.metric("Mean temperature", f"{mean_temp:.1f} °C")
    third.metric("Hottest daily mean", f"{hottest:.1f} °C")
    fourth.metric("Wet days", f"{wet_days}")
    st.caption(_urban_note(meta))
    st.plotly_chart(temperature_series_figure(weather), width="stretch")
    preview = weather.copy()
    preview["date"] = pd.to_datetime(preview["date"]).dt.date
    preview = preview.rename(
        columns={
            "date": "Date",
            "temperature_mean": "Temp mean (°C)",
            "temperature_max": "Temp max (°C)",
            "temperature_min": "Temp min (°C)",
            "humidity": "Humidity (%)",
            "precipitation": "Rain (mm)",
            "wind_speed": "Wind (km/h)",
            "radiation": "Radiation (MJ/m²)",
        }
    )
    st.dataframe(preview.round(2), width="stretch", hide_index=True)
    st.subheader("Neighborhood grid")
    grid_columns = [
        "cell_id",
        "latitude",
        "longitude",
        "green_fraction",
        "building_density",
        "water_fraction",
        "dist_norm",
        "elevation_m",
        "elev_delta_m",
        "heat_offset",
    ]
    if meta.get("urban_source") == "overpass" and "building_count" in bundle.grid.columns:
        grid_columns.insert(6, "building_count")
    grid_table = pd.DataFrame(bundle.grid.drop(columns="geometry"))
    st.dataframe(grid_table[grid_columns].round(3), width="stretch", hide_index=True)


def render_relationships(bundle) -> None:
    weather = bundle.weather
    correlation = correlation_table(weather)
    name, value = strongest_temperature_link(correlation)
    label = {
        "humidity": "humidity",
        "precipitation": "rain",
        "wind_speed": "wind",
        "radiation": "radiation",
    }[name]
    st.write(f"The strongest link with mean temperature is {label} (correlation {value:+.2f}).")
    st.plotly_chart(correlation_figure(correlation), width="stretch")
    left, right = st.columns(2)
    with left:
        st.subheader("Temperature and humidity")
        st.plotly_chart(humidity_scatter_figure(weather), width="stretch")
    with right:
        st.subheader("Monthly mean")
        st.plotly_chart(monthly_figure(monthly_profile(weather)), width="stretch")


def render_forecast(forecast_result, forecast_error) -> None:
    st.write(
        "The model predicts the next day's mean temperature from earlier days only. "
        "Error metrics use the last 20% of days, held out in time. "
        "The 7-day forecast is fit on the full history."
    )
    if forecast_error:
        st.error(forecast_error)
        return
    result = forecast_result
    model = result["metrics"]
    baseline = result["baseline_metrics"]
    st.caption(
        f"Trained on {result['n_train']} days and scored on the next {result['n_test']} days. "
        "Persistence predicts each day with the day before."
    )
    st.subheader("Held-out error")
    columns = st.columns(3)
    columns[0].metric("XGBoost MAE", f"{model['mae']:.2f} °C")
    columns[1].metric("XGBoost RMSE", f"{model['rmse']:.2f} °C")
    columns[2].metric("XGBoost R²", f"{model['r2']:.2f}")
    base_cols = st.columns(3)
    base_cols[0].metric("Persistence MAE", f"{baseline['mae']:.2f} °C")
    base_cols[1].metric("Persistence RMSE", f"{baseline['rmse']:.2f} °C")
    base_cols[2].metric("Persistence R²", f"{baseline['r2']:.2f}")
    st.plotly_chart(holdout_figure(result["holdout"]), width="stretch")
    st.subheader("What the model uses")
    st.plotly_chart(importance_figure(result["importance"]), width="stretch")
    st.subheader("Next 7 days")
    st.caption(_exog_caption(result["exog_source"]))
    st.plotly_chart(forecast_figure(result["forecast"]), width="stretch")
    table = result["forecast"].copy()
    table["date"] = pd.to_datetime(table["date"]).dt.date
    table = table.rename(
        columns={
            "date": "Date",
            "temperature": "Forecast °C",
            "humidity": "Humidity %",
            "precipitation": "Rain mm",
            "wind_speed": "Wind km/h",
            "radiation": "Radiation MJ/m²",
        }
    )
    st.dataframe(table.round(2), width="stretch", hide_index=True)


def render_map(bundle, forecast_result, forecast_error) -> None:
    meta = bundle.meta
    st.write(
        "The color field is an inverse-distance raster of the neighborhood estimates, "
        "clipped to the grid box. Dark blue is cooler and dark red is hotter. "
        "Each estimate is the city temperature plus an urban-form offset, capped at ±4°C, "
        "not a weather-station reading."
    )
    st.caption(_urban_note(meta))
    if meta.get("elevation_source") == "unavailable":
        st.caption("Elevation was unavailable, so the lapse-rate term is zero.")
    options = _day_options(bundle.weather, forecast_result)
    labels = [
        f"{item['date'].date().isoformat()} · {item['kind']} · {item['temperature']:.1f} °C" for item in options
    ]
    default_index = max(0, len(bundle.weather) - 1)
    choice = st.selectbox("Day", labels, index=min(default_index, len(labels) - 1))
    selected = options[labels.index(choice)]
    if selected["kind"] == "forecast":
        st.caption("This day uses the city forecast plus each cell's urban-form offset.")
    else:
        st.caption("This day uses the observed city temperature plus each cell's urban-form offset.")
    surface = heat_surface(bundle.grid, selected["temperature"])
    deck = pdk.Deck(
        layers=[
            pdk.Layer(
                "BitmapLayer",
                image=surface.image_uri,
                bounds=surface.bounds,
                opacity=0.9,
            ),
            pdk.Layer(
                "ScatterplotLayer",
                surface.points,
                get_position="position",
                get_radius=90,
                radius_min_pixels=3,
                radius_max_pixels=6,
                get_fill_color=[255, 255, 255, 40],
                get_line_color=[255, 255, 255, 200],
                stroked=True,
                filled=True,
                line_width_min_pixels=1,
                pickable=True,
                auto_highlight=True,
            ),
        ],
        initial_view_state=pdk.ViewState(
            latitude=float(meta["latitude"]),
            longitude=float(meta["longitude"]),
            zoom=zoom_for_radius(float(meta["radius_km"])),
            pitch=0,
        ),
        map_provider="carto",
        map_style=_carto_style(),
        tooltip={
            "html": (
                "<b>{cell_id}</b><br/>Estimated temperature: {temperature}"
                "<br/>Green cover: {green_pct}<br/>Building density: {building_pct}"
                "<br/>Offset: {offset}"
            ),
            "style": {"backgroundColor": "#111827", "color": "white", "fontSize": "13px"},
        },
    )
    map_column, legend_column = st.columns([0.94, 0.06], gap="small")
    with map_column:
        st.pydeck_chart(deck, width="stretch", height=640)
    with legend_column:
        st.markdown(_temperature_legend(surface.coolest, surface.hottest), unsafe_allow_html=True)
    st.caption(
        f"Jet ramp from {surface.coolest:.1f} °C (blue) to {surface.hottest:.1f} °C (red). "
        "The hard edge is the bounding box. Bright spots are the hottest cell centers."
    )
    warmest = max(surface.points, key=lambda record: record["temperature_value"])
    st.caption(f"Warmest cell on this day: {warmest['cell_id']} at {warmest['temperature']}.")
    if forecast_error:
        st.caption(f"Forecast days are hidden because the model did not run. {forecast_error}")


def render_hot_areas(bundle) -> None:
    summary, info = cell_summary(bundle.weather, bundle.grid)
    hot_cells = recommendations_for_hot_cells(summary)
    st.write(summarize_recommendations(hot_cells))
    st.caption(
        "A cell is unusually hot when its robust z-score, from the median and median absolute deviation "
        "of mean estimated temperature, is above 1.5."
    )
    display = summary.copy()
    show = pd.DataFrame(
        {
            "Cell": display["cell_id"],
            "Mean °C": display["mean_temperature"].round(2),
            "Offset °C": display["heat_offset"].round(2),
            "Robust z": display["robust_z"].round(2),
            "Unusually hot": ["Yes" if flag else "No" for flag in display["is_hot"]],
            "Green %": (display["green_fraction"] * 100).round(1),
            "Building %": (display["building_density"] * 100).round(1),
            "Water %": (display["water_fraction"] * 100).round(1),
        }
    )
    st.dataframe(show, width="stretch", hide_index=True)
    st.subheader("Cooling recommendations")
    if not hot_cells:
        st.info("No cell is unusually hot relative to the rest of this grid.")
    for item in hot_cells:
        st.markdown(
            f"**{item['cell_id']}** — mean estimated {item['mean_temperature']:.1f} °C, "
            f"offset {item['heat_offset']:+.1f} °C, robust z {item['robust_z']:.1f}"
        )
        if not item["recommendations"]:
            st.write("None of the cooling rules matched this cell's land cover.")
            continue
        for recommendation in item["recommendations"]:
            st.markdown(
                f"- **{recommendation['action']}.** {recommendation['rationale']} "
                f"Indicative cooling: {recommendation['cooling']}. {recommendation['note']}"
            )
    st.subheader("Hottest cells on the hottest days")
    st.write(
        f"City temperature was at or above {info['threshold']:.1f} °C on {info['n_days']} days "
        "(the 95th percentile)."
    )
    heat_days = summary.sort_values("heat_day_temperature", ascending=False)
    heat_table = pd.DataFrame(
        {
            "Cell": heat_days["cell_id"],
            "Estimated °C on hot days": heat_days["heat_day_temperature"].round(2),
            "Offset °C": heat_days["heat_offset"].round(2),
        }
    )
    st.dataframe(heat_table, width="stretch", hide_index=True)


def _forecast_for(bundle):
    exog = None
    if bundle.meta.get("source") == "open-meteo":
        exog = get_forecast_exog(float(bundle.meta["latitude"]), float(bundle.meta["longitude"]))
    try:
        with st.spinner("Training the temperature model..."):
            return run_temperature_forecast(bundle.weather, exog), None
    except Exception as exc:
        return None, str(exc)


def _day_options(weather, forecast_result):
    options = []
    for _, row in weather.iterrows():
        options.append(
            {
                "date": pd.Timestamp(row["date"]).normalize(),
                "temperature": float(row["temperature_mean"]),
                "kind": "observed",
            }
        )
    if forecast_result is not None:
        for _, row in forecast_result["forecast"].iterrows():
            options.append(
                {
                    "date": pd.Timestamp(row["date"]).normalize(),
                    "temperature": float(row["temperature"]),
                    "kind": "forecast",
                }
            )
    return options


def _dataset_caption(meta: dict) -> str:
    if meta.get("source") == "sample":
        return (
            "Showing the bundled example (a grid over central Doha), not a city you selected. "
            "Search a city and fetch Open-Meteo to replace it."
        )
    return (
        f"{meta.get('label', 'Selected place')} · Open-Meteo · {meta.get('start')} to {meta.get('end')} · "
        f"{meta.get('grid_n')}×{meta.get('grid_n')} grid, {float(meta.get('radius_km', 0)):.0f} km"
    )


def _urban_note(meta: dict) -> str:
    return URBAN_SOURCE_TEXT.get(meta.get("urban_source", ""), "Urban form source is not recorded.")


def _exog_caption(source: str) -> str:
    if source == "open-meteo-forecast":
        drivers = "Humidity, rain, wind, and radiation for these days come from the Open-Meteo forecast."
    else:
        drivers = (
            "Humidity, rain, wind, and radiation for these days are averages for that day of the year "
            "in the loaded history."
        )
    return drivers + " Temperature is the model's 7-day forecast."


def _temperature_legend(coolest: float, hottest: float) -> str:
    midpoint = (coolest + hottest) / 2.0
    return f"""
    <div style="display:flex; gap:6px; height:620px; margin-top:8px;">
      <div style="width:16px; border:1px solid #94a3b8; background: linear-gradient(to top,
        rgb(0,0,128) 0%, rgb(0,255,255) 35%, rgb(0,255,0) 50%,
        rgb(255,255,0) 65%, rgb(255,0,0) 85%, rgb(128,0,0) 100%);"></div>
      <div style="display:flex; flex-direction:column; justify-content:space-between;
        font-size:12px; line-height:1.1; color:#334155;">
        <span>{hottest:.0f}</span>
        <span>{midpoint:.0f}</span>
        <span>{coolest:.0f}</span>
      </div>
    </div>
    """


def _carto_style():
    styles = getattr(pdk, "map_styles", None)
    if styles is not None and hasattr(styles, "CARTO_LIGHT"):
        return styles.CARTO_LIGHT
    return "light"


main()
