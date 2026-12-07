import pandas as pd

from exmarket.brazil_map import STATE_CENTROIDS, brazil_scattergeo, normalize_category_keys, portfolio_hotspots
from exmarket.loaders import hotspots


def test_category_normalization_matches_title_case_and_snake_case() -> None:
    values = pd.Series(["  Bed Bath Table ", "Health_Beauty"])
    assert normalize_category_keys(values).tolist() == ["bed_bath_table", "health_beauty"]


def test_brazil_centroids_cover_all_27_ufs() -> None:
    expected = set("AC AL AP AM BA CE DF ES GO MA MT MS MG PA PB PR PE PI RJ RN RS RO RR SC SP SE TO".split())
    assert set(STATE_CENTROIDS) == expected
    assert all(-34 <= lat <= 6 and -75 <= lon <= -33 for lat, lon in STATE_CENTROIDS.values())


def test_portfolio_aggregation_and_scattergeo_render() -> None:
    portfolio = portfolio_hotspots(hotspots())
    assert not portfolio.empty
    assert portfolio.units_recent12.sum() > 0
    figure = brazil_scattergeo(portfolio.head(8), "Test Brazil")
    assert len(figure.data) == 1
    assert figure.data[0].type == "scattergeo"
    assert figure.layout.geo.lataxis.range == (-34, 6)
    assert figure.layout.geo.lonaxis.range == (-75, -33)
    assert figure.layout.margin.l == 0 and figure.layout.margin.r == 0
