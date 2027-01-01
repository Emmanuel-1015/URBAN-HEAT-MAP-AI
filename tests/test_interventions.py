from uhp.interventions import recommend_for_cell


def test_low_green_cell_recommends_trees():
    recommendations = recommend_for_cell(
        {
            "green_fraction": 0.05,
            "building_density": 0.4,
            "water_fraction": 0.0,
            "dist_norm": 0.2,
        }
    )
    actions = [item["action"] for item in recommendations]
    assert "Street trees and pocket parks" in actions
    assert len(recommendations) <= 3


def test_extreme_cell_keeps_trees_first_and_caps_the_list():
    recommendations = recommend_for_cell(
        {
            "green_fraction": 0.02,
            "building_density": 0.99,
            "water_fraction": 0.0,
            "dist_norm": 0.05,
        }
    )
    assert len(recommendations) == 3
    assert recommendations[0]["action"] == "Street trees and pocket parks"
    assert all("note" in item for item in recommendations)


def test_greener_cell_skips_trees():
    recommendations = recommend_for_cell(
        {
            "green_fraction": 0.5,
            "building_density": 0.3,
            "water_fraction": 0.1,
            "dist_norm": 0.8,
        }
    )
    assert all("tree" not in item["action"].lower() for item in recommendations)
