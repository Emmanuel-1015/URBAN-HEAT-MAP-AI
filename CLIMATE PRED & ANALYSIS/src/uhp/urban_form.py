"""Green cover, water, and building density for each grid cell."""

import geopandas as gpd
import numpy as np
import requests
from shapely import make_valid
from shapely.geometry import Point, Polygon

from uhp.config import HTTP_HEADERS

OVERPASS_URL = "https://overpass-api.de/api/interpreter"


class UrbanFormError(RuntimeError):
    """OpenStreetMap land cover could not be read."""


def attach_urban_form(grid: gpd.GeoDataFrame):
    """Add green, water, and building columns.

    Returns the grid and a source label: overpass, overpass+fallback, or fallback.
    A failed OpenStreetMap request uses distance from the center for density.
    """
    try:
        land = _fetch_landcover(grid)
    except (UrbanFormError, requests.RequestException, ValueError):
        land = None
    try:
        buildings = _fetch_building_points(grid)
    except (UrbanFormError, requests.RequestException, ValueError):
        buildings = None
    if land is None:
        return _distance_fallback(grid), "fallback"
    out = grid.copy()
    out["green_fraction"] = _cover_fraction(out, land["green"])
    out["water_fraction"] = _cover_fraction(out, land["water"])
    if buildings is None or buildings.empty:
        distance = out["dist_norm"].to_numpy(dtype=float)
        out["building_density"] = np.clip(1.0 - distance, 0.0, 1.0)
        out["building_count"] = np.zeros(len(out), dtype=int)
        return out, "overpass+fallback"
    counts = _count_points(out, buildings)
    out["building_count"] = np.rint(counts).astype(int)
    peak = float(np.max(counts)) if len(counts) else 0.0
    if peak <= 0:
        distance = out["dist_norm"].to_numpy(dtype=float)
        out["building_density"] = np.clip(1.0 - distance, 0.0, 1.0)
        return out, "overpass+fallback"
    out["building_density"] = np.clip(counts / peak, 0.0, 1.0)
    return out, "overpass"


def _distance_fallback(grid: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Denser and less green toward the city center. Water is left at zero."""
    out = grid.copy()
    distance = out["dist_norm"].to_numpy(dtype=float)
    out["green_fraction"] = np.clip(0.08 + 0.50 * distance, 0.0, 1.0)
    out["building_density"] = np.clip(1.0 - distance, 0.0, 1.0)
    out["water_fraction"] = np.zeros(len(out), dtype=float)
    out["building_count"] = np.zeros(len(out), dtype=int)
    return out


def _bbox(grid: gpd.GeoDataFrame) -> tuple[float, float, float, float]:
    minx, miny, maxx, maxy = grid.total_bounds
    return float(miny), float(minx), float(maxy), float(maxx)


def _overpass(query: str, timeout: int) -> dict:
    response = requests.post(
        OVERPASS_URL,
        data={"data": query},
        headers=HTTP_HEADERS,
        timeout=timeout,
    )
    response.raise_for_status()
    if len(response.content) > 30_000_000:
        raise UrbanFormError("OpenStreetMap response was too large.")
    payload = response.json()
    remark = str(payload.get("remark") or "")
    lowered = remark.lower()
    if "error" in lowered or "timed out" in lowered:
        raise UrbanFormError(remark[:300])
    return payload


def _fetch_landcover(grid: gpd.GeoDataFrame) -> dict:
    south, west, north, east = _bbox(grid)
    query = f"""
    [out:json][timeout:25];
    (
      way["leisure"~"^(park|garden)$"]({south},{west},{north},{east});
      way["landuse"~"^(forest|grass|meadow|recreation_ground|reservoir)$"]({south},{west},{north},{east});
      way["natural"~"^(wood|water)$"]({south},{west},{north},{east});
      way["waterway"="riverbank"]({south},{west},{north},{east});
    );
    out geom;
    """
    payload = _overpass(query, timeout=40)
    green = []
    water = []
    for element in payload.get("elements") or []:
        polygon = _way_polygon(element)
        if polygon is None:
            continue
        if _is_water(element.get("tags") or {}):
            water.append(polygon)
        else:
            green.append(polygon)
    return {"green": _polygon_frame(green), "water": _polygon_frame(water)}


def _fetch_building_points(grid: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    south, west, north, east = _bbox(grid)
    query = f"""
    [out:json][timeout:20];
    (
      way["building"]({south},{west},{north},{east});
    );
    out center;
    """
    payload = _overpass(query, timeout=35)
    points = []
    for element in payload.get("elements") or []:
        center = element.get("center")
        if not center:
            continue
        points.append(Point(float(center["lon"]), float(center["lat"])))
    if not points:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    return gpd.GeoDataFrame(geometry=points, crs="EPSG:4326")


def _is_water(tags: dict) -> bool:
    if tags.get("natural") == "water":
        return True
    if tags.get("landuse") == "reservoir":
        return True
    if tags.get("waterway") in {"riverbank", "dock"}:
        return True
    return False


def _way_polygon(element: dict):
    if element.get("type") != "way":
        return None
    geometry = element.get("geometry")
    if not geometry or len(geometry) < 4:
        return None
    coordinates = [(float(point["lon"]), float(point["lat"])) for point in geometry]
    if coordinates[0] != coordinates[-1]:
        return None
    try:
        polygon = make_valid(Polygon(coordinates))
    except (TypeError, ValueError):
        return None
    if polygon.is_empty:
        return None
    if polygon.geom_type in {"Polygon", "MultiPolygon"}:
        return polygon
    if polygon.geom_type == "GeometryCollection":
        parts = [
            part
            for part in polygon.geoms
            if part.geom_type in {"Polygon", "MultiPolygon"} and not part.is_empty
        ]
        if not parts:
            return None
        if len(parts) == 1:
            return parts[0]
        merged = parts[0]
        for part in parts[1:]:
            merged = merged.union(part)
        return merged
    return None


def _polygon_frame(geometries) -> gpd.GeoDataFrame:
    if not geometries:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    return gpd.GeoDataFrame(geometry=geometries, crs="EPSG:4326")


def _cover_fraction(cells: gpd.GeoDataFrame, cover: gpd.GeoDataFrame) -> np.ndarray:
    if cover is None or cover.empty:
        return np.zeros(len(cells), dtype=float)
    projected_crs = cells.estimate_utm_crs()
    cells_projected = cells.to_crs(projected_crs)
    cover_projected = cover.to_crs(projected_crs)
    try:
        union = cover_projected.geometry.union_all()
    except AttributeError:
        union = cover_projected.unary_union
    if union is None or union.is_empty:
        return np.zeros(len(cells), dtype=float)
    cell_area = cells_projected.geometry.area.to_numpy(dtype=float)
    overlap = cells_projected.geometry.intersection(union).area.to_numpy(dtype=float)
    fraction = np.divide(overlap, cell_area, out=np.zeros(len(cells), dtype=float), where=cell_area > 0)
    return np.clip(fraction, 0.0, 1.0)


def _count_points(cells: gpd.GeoDataFrame, points: gpd.GeoDataFrame) -> np.ndarray:
    if points is None or points.empty:
        return np.zeros(len(cells), dtype=float)
    projected_crs = cells.estimate_utm_crs()
    cells_projected = cells.to_crs(projected_crs)
    points_projected = points.to_crs(projected_crs)
    counts = np.zeros(len(cells_projected), dtype=float)
    point_geometry = points_projected.geometry
    for index, cell in enumerate(cells_projected.geometry):
        counts[index] = float(point_geometry.within(cell).sum())
    return counts
