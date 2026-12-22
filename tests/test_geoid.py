"""Height above sea level ↔ above the ellipsoid (geoid.py, EGM96)."""

import numpy as np
import pytest

from gnsslab import geoid


@pytest.mark.parametrize("lat, lon, n, tol", [
    (42.4, -71.0, -28.37, 0.05),              # MathWorks, geoidheight (EGM96)
    (16.775833, -3.009444, 28.7068, 0.05),    # GeographicLib, GeoidEval (egm96-5)
    (39.3, -77.2, -33.01, 0.10),              # MathWorks, example with an EGM96 grid
    (33.4, 36.5, 25.55, 0.10),
])
def test_published_values(lat, lon, n, tol):
    assert geoid.geoid_height(lat, lon) == pytest.approx(n, abs=tol)


def test_whole_earth():
    g = geoid._grid()
    assert g.shape == (721, 1440)
    assert g.min() == -10699 and g.max() == 8539
    # continuous across 180° and at the poles, no index error at the edges
    for lat in (-90.0, -89.99, -33.3, 0.0, 51.2, 89.99, 90.0):
        a, b = geoid.geoid_height(lat, 179.9999), geoid.geoid_height(lat, -179.9999)
        assert abs(a - b) < 0.01
        assert geoid.geoid_height(lat, 180.0) == geoid.geoid_height(lat, -180.0)
        assert geoid.geoid_height(lat, 270.0) == pytest.approx(geoid.geoid_height(lat, -90.0))
    assert np.ptp([geoid.geoid_height(90.0, x) for x in range(-180, 180, 7)]) == 0


def test_there_and_back():
    h = geoid.above_ellipsoid(50.5, 7.25, 40.0)
    assert 80.0 < h < 95.0
    assert geoid.above_sea_level(50.5, 7.25, h) == pytest.approx(40.0)
