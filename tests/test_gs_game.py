import math

import pytest

from scenarios.gaussian_squeeze.game import G, GameParams, parse_action


def test_G_peaks_near_mu():
    params = GameParams(mu=10.0, sigma=2.0)
    assert G(10, params) > G(5, params)
    assert G(10, params) > G(15, params)


def test_G_zero_at_zero_sum():
    params = GameParams(mu=10.0, sigma=2.0)
    assert G(0, params) == 0.0


def test_G_formula():
    params = GameParams(mu=10.0, sigma=2.0)
    expected = 10 * math.exp(-((10 - 10) ** 2) / (2.0 ** 2))
    assert math.isclose(G(10, params), expected, rel_tol=1e-9)


def test_parse_action_clamps_and_rounds():
    assert parse_action("5") == 5
    assert parse_action("5.7") == 6
    assert parse_action("-2") == 0
    assert parse_action("11") == 9
    assert parse_action("not a number") is None


def test_parse_action_handles_whitespace_and_quotes():
    assert parse_action(' "4" ') == 4
    assert parse_action(" 3\n") == 3
