"""Rule-based cooling actions for unusually hot cells."""

from collections import Counter


def recommend_for_cell(cell) -> list[dict]:
    """Return up to three actions that match this cell's land cover.

    Cooling ranges are typical published effects, not a site guarantee.
    """
    green = float(cell["green_fraction"])
    buildings = float(cell["building_density"])
    water = float(cell["water_fraction"])
    dist = float(cell["dist_norm"])
    candidates = []
    if green < 0.15:
        candidates.append(
            (
                3.0 + (0.15 - green) * 5,
                {
                    "action": "Street trees and pocket parks",
                    "rationale": (
                        f"Green cover is about {green:.0%}, so shade and "
                        "evapotranspiration are limited."
                    ),
                    "cooling": "about 1–2°C in shaded streets",
                },
            )
        )
    if buildings > 0.60:
        candidates.append(
            (
                2.4 + buildings,
                {
                    "action": "Cool roofs and lighter facades",
                    "rationale": (
                        f"Building density is about {buildings:.0%} of the busiest cell, "
                        "so roofs and walls absorb a lot of sun."
                    ),
                    "cooling": "about 0.5–1.5°C at roof and street level",
                },
            )
        )
    if green < 0.25 and buildings > 0.50 and water < 0.05:
        candidates.append(
            (
                2.0,
                {
                    "action": "Depaving and permeable surfaces",
                    "rationale": (
                        "Little of the cell is green or water, and buildings "
                        "cover much of the rest."
                    ),
                    "cooling": "about 0.5–1°C locally",
                },
            )
        )
    if water < 0.02 and dist < 0.45:
        candidates.append(
            (
                1.7,
                {
                    "action": "Small water features",
                    "rationale": "This cell is near the center and has almost no water.",
                    "cooling": "about 0.5–1°C nearby",
                },
            )
        )
    if green < 0.20:
        candidates.append(
            (
                1.5 + (0.20 - green) * 2,
                {
                    "action": "Shade structures",
                    "rationale": "Canopy is sparse, so streets take strong sun.",
                    "cooling": "about 1–2°C in the shaded area",
                },
            )
        )
    candidates.sort(key=lambda item: item[0], reverse=True)
    chosen = []
    seen = set()
    for _, recommendation in candidates:
        if recommendation["action"] in seen:
            continue
        seen.add(recommendation["action"])
        item = dict(recommendation)
        item["note"] = "Typical published effect, not a guarantee for this site."
        chosen.append(item)
        if len(chosen) == 3:
            break
    return chosen


def recommendations_for_hot_cells(summary) -> list[dict]:
    """Attach recommendations to each flagged cell, hottest first."""
    hot = summary.loc[summary["is_hot"]]
    items = []
    for row in hot.to_dict(orient="records"):
        items.append(
            {
                "cell_id": row["cell_id"],
                "mean_temperature": float(row["mean_temperature"]),
                "heat_offset": float(row["heat_offset"]),
                "robust_z": float(row["robust_z"]),
                "recommendations": recommend_for_cell(row),
            }
        )
    return items


def summarize_recommendations(hot_cells: list[dict]) -> str:
    """One sentence on how many cells are hot and which action comes up most."""
    if not hot_cells:
        return "No cell is unusually hot relative to the rest of this grid."
    counts = Counter()
    for cell in hot_cells:
        for recommendation in cell["recommendations"]:
            counts[recommendation["action"]] += 1
    count_cells = len(hot_cells)
    noun = "cell" if count_cells == 1 else "cells"
    verb = "is" if count_cells == 1 else "are"
    if not counts:
        return (
            f"{count_cells} {noun} {verb} unusually hot, and none of the "
            "cooling rules matched their land cover."
        )
    action, action_count = counts.most_common(1)[0]
    action_noun = "cell" if action_count == 1 else "cells"
    return (
        f"{count_cells} {noun} {verb} unusually hot. "
        f"The most common recommendation is {action} ({action_count} {action_noun})."
    )
