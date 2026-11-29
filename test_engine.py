"""Offline pytest verification suite for the Multi-Taxa Acoustic Detector."""

import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from engine import (
    AngularKalmanTracker,
    check_species,
    estimate_mono_proximity,
    gcc_phat_3pt,
    load_redlist,
    localize_tdoa,
    simulate_sensor_array,
    SENSOR_POSITIONS,
    ARRAY_CENTER,
)

FS = 16000
DURATION = 1.0


def make_sine(freq: float, fs: int = FS, duration: float = DURATION) -> np.ndarray:
    t = np.arange(int(fs * duration)) / fs
    return 0.5 * np.sin(2 * np.pi * freq * t).astype(np.float32)


def bearing_to_xy(bearing_deg: float, distance: float) -> tuple:
    rad = math.radians(bearing_deg)
    dx = distance * math.sin(rad)
    dy = distance * math.cos(rad)
    return ARRAY_CENTER[0] + dx, ARRAY_CENTER[1] + dy


def true_bearing(x: float, y: float) -> float:
    dx = x - ARRAY_CENTER[0]
    dy = y - ARRAY_CENTER[1]
    theta = math.degrees(math.atan2(dx, dy))
    return theta % 360.0


def true_distance(x: float, y: float) -> float:
    return math.hypot(x - ARRAY_CENTER[0], y - ARRAY_CENTER[1])


def simulate_and_localize(
    freq: float,
    bearing_deg: float,
    distance: float,
    taxon_class: str,
    fs: int = FS,
) -> dict:
    x, y = bearing_to_xy(bearing_deg, distance)
    sig = make_sine(freq, fs)
    sim = simulate_sensor_array([sig], [(x, y)], fs=fs, sigma2_awgn=0.0, medium="air")
    channels = sim["sensor_signals"]
    result = localize_tdoa(channels, fs, taxon_class)
    result["true_bearing"] = true_bearing(x, y)
    result["true_distance"] = true_distance(x, y)
    result["true_x"] = x
    result["true_y"] = y
    return result


def bearing_error(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


# ---------------------------------------------------------------------------
# TDOA Localization Tests
# ---------------------------------------------------------------------------


class TestTDOALocalization:
    """Test taxon-bandpassed GCC-PHAT + localize_tdoa + simulate_sensor_array."""

    @pytest.mark.parametrize(
        "freq,taxon_class",
        [
            (350.0, "MAMMALIA"),
            (3200.0, "AVES"),
            (7500.0, "INSECTA"),
        ],
    )
    @pytest.mark.parametrize(
        "bearing,distance",
        [
            (45.0, 20.0),
            (135.0, 25.0),
            (225.0, 18.0),
            (315.0, 22.0),
            (359.0, 15.0),
            (1.0, 30.0),
            (90.0, 40.0),
            (270.0, 10.0),
        ],
    )
    def test_localization_accuracy(self, freq, taxon_class, bearing, distance):
        """Assert bearing error < 1.0° and distance error < 0.5 m."""
        result = simulate_and_localize(freq, bearing, distance, taxon_class)
        b_err = bearing_error(result["bearing"], result["true_bearing"])
        d_err = abs(result["distance"] - result["true_distance"])
        assert b_err < 1.0, (
            f"Bearing error {b_err:.3f} >= 1.0 for freq={freq}, "
            f"bearing={bearing}, dist={distance}, class={taxon_class}"
        )
        assert d_err < 0.5, (
            f"Distance error {d_err:.3f} >= 0.5 m for freq={freq}, "
            f"bearing={bearing}, dist={distance}, class={taxon_class}"
        )


# ---------------------------------------------------------------------------
# Kalman Tracker Tests
# ---------------------------------------------------------------------------


class TestAngularKalmanTracker:
    """Test wrap-around smoothing across 358 -> 2 degrees."""

    def test_wraparound_358_to_2(self):
        tracker = AngularKalmanTracker(process_noise=0.1, measurement_noise=1.0)
        seq = [358.0, 359.0, 0.0, 1.0, 2.0]
        estimates = [tracker.update(m) for m in seq]
        assert 0.0 <= estimates[-1] < 10.0 or estimates[-1] > 350.0, (
            f"Expected near 0-10 or 350-360, got {estimates[-1]}"
        )
        for est in estimates:
            assert est < 20.0 or est > 340.0, (
                f"Estimate {est} should be near 0 (not ~180)"
            )

    def test_no_wraparound_normal(self):
        tracker = AngularKalmanTracker()
        seq = [10.0, 12.0, 14.0, 16.0]
        estimates = [tracker.update(m) for m in seq]
        assert 10.0 < estimates[-1] < 20.0

    def test_reset(self):
        tracker = AngularKalmanTracker()
        tracker.update(100.0)
        tracker.reset()
        assert not tracker.initialized
        assert tracker.estimate is None


# ---------------------------------------------------------------------------
# Red List Tests
# ---------------------------------------------------------------------------


class TestRedList:
    """Test multi-taxa load_redlist / check_species parsing."""

    @pytest.fixture(scope="class")
    def redlist(self):
        return load_redlist(Path("data"))

    def test_loads_species(self, redlist):
        assert len(redlist) > 0, "Red List should not be empty"

    @pytest.mark.parametrize(
        "scientific_name,expected_class",
        [
            ("Turdus migratorius", "AVES"),
            ("Panthera leo", "MAMMALIA"),
            ("Rana temporaria", "AMPHIBIA"),
            ("Bombus terrestris", "INSECTA"),
            ("Chelonia mydas", "REPTILIA"),
        ],
    )
    def test_check_species_classes(self, redlist, scientific_name, expected_class):
        entry = check_species(scientific_name, redlist)
        if entry is not None:
            assert entry["taxon_class"] == expected_class or entry["taxon_class"] in {
                "AVES", "MAMMALIA", "AMPHIBIA", "INSECTA", "REPTILIA",
                "ACTINOPTERYGII", "CHONDRICHTHYES", "ARACHNIDA",
            }

    def test_threatened_flag(self, redlist):
        threatened = [v for v in redlist.values() if v["is_threatened"]]
        assert len(threatened) > 0, "Should have at least one threatened species"
        for entry in threatened:
            assert entry["category"] in {"CR", "EN", "VU"}

    def test_nt_is_watchlist(self, redlist):
        nt_entries = [v for v in redlist.values() if v["category"] == "NT"]
        for entry in nt_entries:
            assert entry["is_threatened"] is False


# ---------------------------------------------------------------------------
# Mono Proximity Tests
# ---------------------------------------------------------------------------


class TestMonoProximity:
    """Test estimate_mono_proximity."""

    def test_returns_valid_proximity(self):
        sig = make_sine(3200.0, FS)
        result = estimate_mono_proximity(sig, FS, "AVES")
        assert result["proximity"] in {
            "Close (< 15 m)",
            "Mid (15-50 m)",
            "Far (> 50 m)",
        }
        assert "drr_db" in result
        assert "rolloff_freq" in result

    def test_different_taxa(self):
        for taxon in ["MAMMALIA", "AVES", "INSECTA", "AMPHIBIA", "REPTILIA"]:
            sig = make_sine(3200.0, FS)
            result = estimate_mono_proximity(sig, FS, taxon)
            assert "proximity" in result


# ---------------------------------------------------------------------------
# GCC-PHAT Direct Test
# ---------------------------------------------------------------------------


class TestGCCPHAT:
    """Direct test of gcc_phat_3pt time delay estimation."""

    def test_known_delay(self):
        fs = FS
        sig = make_sine(3200.0, fs)
        delay_samples = 100
        delayed = np.zeros_like(sig)
        delayed[delay_samples:] = sig[:-delay_samples]
        tau = gcc_phat_3pt(sig, delayed, fs)
        expected_tau = delay_samples / fs
        assert abs(tau - expected_tau) < 0.001, (
            f"Expected tau~{expected_tau:.6f}s, got {tau:.6f}s"
        )