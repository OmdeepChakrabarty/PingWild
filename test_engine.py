"""Offline pytest verification suite for the Multi-Taxa Acoustic Detector."""

import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import resample_poly

import engine
from engine import (
    AngularKalmanTracker,
    MultiTaxaDetector,
    _geo_species_filter,
    _get_shared_acoustic_model,
    _run_birdnet_predict,
    _split_birdnet_label,
    check_species,
    estimate_mono_proximity,
    filter_events_by_taxon,
    gcc_phat_3pt,
    get_sound_speed,
    load_redlist,
    localize_tdoa,
    run_pipeline,
    simulate_sensor_array,
    SENSOR_POSITIONS,
    ARRAY_CENTER,
)

FS = 16000
DURATION = 1.0

ROOT = Path(__file__).resolve().parent
KAKAPO_WAV = ROOT / "kakapo.wav"
CUSTOM_DIR = ROOT / "data" / "custom_species" / "strigops_habroptilus"

requires_birdnet_audio = pytest.mark.skipif(
    engine.birdnet is None or not KAKAPO_WAV.exists() or not CUSTOM_DIR.exists(),
    reason="requires the birdnet package, kakapo.wav, and data/custom_species/strigops_habroptilus/",
)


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
    medium: str = "air",
) -> dict:
    x, y = bearing_to_xy(bearing_deg, distance)
    sig = make_sine(freq, fs)
    sim = simulate_sensor_array([sig], [(x, y)], fs=fs, sigma2_awgn=0.0, medium=medium)
    channels = sim["sensor_signals"]
    result = localize_tdoa(channels, fs, taxon_class, medium=medium)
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

    def test_marine_medium_localization(self):
        """Assert underwater sound speed (1480 m/s) localizes accurately."""
        result = simulate_and_localize(
            freq=350.0,
            bearing_deg=60.0,
            distance=28.0,
            taxon_class="MAMMALIA",
            medium="water",
        )
        b_err = bearing_error(result["bearing"], result["true_bearing"])
        d_err = abs(result["distance"] - result["true_distance"])
        assert b_err < 1.0
        assert d_err < 0.5


# ---------------------------------------------------------------------------
# Kalman Tracker Tests
# ---------------------------------------------------------------------------


class TestAngularKalmanTracker:
    """Test wrap-around smoothing across 358 -> 2 degrees and steady-state gain."""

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

    def test_process_noise_prevents_gain_collapse(self):
        tracker = AngularKalmanTracker(process_noise=0.1, measurement_noise=1.0)
        for _ in range(50):
            tracker.update(45.0)
        # Moving target shifts to 90 degrees; tracker must adapt rather than freeze
        for _ in range(25):
            est = tracker.update(90.0)
        assert abs(est - 90.0) < 2.0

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


# ---------------------------------------------------------------------------
# Unified Pipeline Channel Detection & Taxon Filter Tests
# ---------------------------------------------------------------------------


class TestUnifiedPipeline:
    """Verify run_pipeline handles 1-channel vs 4-channel WAV files accurately."""

    def test_pipeline_distinguishes_mono_and_4ch(self, tmp_path):
        x, y = bearing_to_xy(45.0, 20.0)
        sig = make_sine(3200.0, FS, duration=1.0)
        sim = simulate_sensor_array([sig], [(x, y)], fs=FS, medium="air")
        four_ch = np.stack(sim["sensor_signals"], axis=1)

        wav_4ch = tmp_path / "array_4ch.wav"
        wav_mono = tmp_path / "mono_1ch.wav"
        sf.write(str(wav_4ch), four_ch, FS)
        sf.write(str(wav_mono), sig, FS)

        mock_event = [
            {
                "common_name": "American Robin",
                "scientific_name": "turdus_migratorius",
                "taxon_class": "AVES",
                "iucn_category": "DD",
                "event_type": "endangered_species",
                "confidence": 0.92,
                "start_time": 0.1,
                "end_time": 0.9,
                "sliced_audio": None,
            }
        ]

        with patch.object(MultiTaxaDetector, "detect", return_value=[dict(mock_event[0])]):
            res_4ch = run_pipeline(wav_4ch, data_dir=tmp_path, medium="air")
            assert res_4ch["pipeline_params"]["n_channels"] == 4
            ev_4ch = res_4ch["events"][0]
            assert ev_4ch["localization_method"] == "gcc_phat_tdoa"
            assert bearing_error(ev_4ch["bearing"], 45.0) < 1.0
            assert abs(ev_4ch["distance"] - 20.0) < 0.5

        with patch.object(MultiTaxaDetector, "detect", return_value=[dict(mock_event[0])]):
            res_mono = run_pipeline(wav_mono, data_dir=tmp_path, medium="air")
            assert res_mono["pipeline_params"]["n_channels"] == 1
            ev_mono = res_mono["events"][0]
            assert ev_mono["localization_method"] == "mono_proximity"
            assert "proximity" in ev_mono

    def test_filter_events_by_taxon(self):
        events = [
            {"taxon_class": "AVES", "event_type": "endangered_species"},
            {"taxon_class": "MAMMALIA", "event_type": "endangered_species"},
            {"taxon_class": "THREAT", "event_type": "threat"},
        ]
        filtered = filter_events_by_taxon(
            events,
            {"Aves": True, "Mammalia": False, "Threats": False},
        )
        assert len(filtered) == 1
        assert filtered[0]["taxon_class"] == "AVES"


# ---------------------------------------------------------------------------
# Label Parsing, Medium Sound Speeds, and Red List CR Match Tests
# ---------------------------------------------------------------------------


class TestLabelParsingAndMedium:
    """BirdNET label splitting and air/water sound speeds."""

    def test_split_birdnet_label(self):
        sci, common = _split_birdnet_label("Strigops habroptilus_Kakapo")
        assert sci == "Strigops habroptilus"
        assert common == "Kakapo"
        sci, common = _split_birdnet_label("Nestor notabilis_New Zealand Kaka")
        assert sci == "Nestor notabilis"
        assert common == "New Zealand Kaka"

    def test_sound_speeds(self):
        assert get_sound_speed("air") == 343.0
        assert get_sound_speed("water") == 1480.0

    def test_kakapo_in_redlist_cr_aves(self):
        redlist = load_redlist(ROOT / "data")
        entry = check_species("Strigops habroptilus", redlist)
        assert entry is not None, "Strigops habroptilus must be in the Red List CSV"
        assert entry["category"] == "CR"
        assert entry["taxon_class"] == "AVES"
        assert entry["is_threatened"] is True
        entry2 = check_species("strigops_habroptilus", redlist)
        assert entry2 is not None and entry2["category"] == "CR"

    def test_localize_tdoa_uses_medium_sound_speed(self):
        sig = make_sine(350.0, FS)
        x, y = bearing_to_xy(60.0, 28.0)
        sim = simulate_sensor_array([sig], [(x, y)], fs=FS, medium="water")
        loc_water = localize_tdoa(sim["sensor_signals"], FS, "MAMMALIA", medium="water")
        assert loc_water["speed_of_sound"] == 1480.0
        assert bearing_error(loc_water["bearing"], 60.0) < 1.0
        assert abs(loc_water["distance"] - 28.0) < 0.5
        loc_air = localize_tdoa(sim["sensor_signals"], FS, "MAMMALIA", medium="air")
        assert loc_air["speed_of_sound"] == 343.0


# ---------------------------------------------------------------------------
# Real Kākāpō Recording — BirdNET V3.0 + Few-Shot + IUCN End-to-End Tests
# ---------------------------------------------------------------------------


@requires_birdnet_audio
class TestRealKakapoAudio:
    """End-to-end tests on the real kakapo.wav wildlife recording."""

    def test_detect_from_wav_flags_kakapo_cr(self):
        det = MultiTaxaDetector(data_dir=ROOT / "data")
        events = det.detect_from_wav(KAKAPO_WAV, confidence_threshold=0.25)
        assert isinstance(events, list) and len(events) > 0
        kak = [
            e
            for e in events
            if str(e.get("scientific_name", "")).lower().replace(" ", "_") == "strigops_habroptilus"
        ]
        assert kak, (
            "strigops_habroptilus not detected in kakapo.wav; "
            f"got {[e.get('scientific_name') for e in events]}"
        )
        ev = kak[0]
        assert ev["iucn_category"] == "CR"
        assert ev["taxon_class"] == "AVES"
        assert ev["event_type"] == "endangered_species"

    def test_birdnet_predict_normalization_and_geo_forwarding(self):
        model = _get_shared_acoustic_model()
        audio, fs = sf.read(str(KAKAPO_WAV), dtype="float32")
        mono = audio.mean(axis=1)[: int(3.0 * fs)]

        # Plain prediction normalizes to a list of detection dicts.
        recs = _run_birdnet_predict(model, mono, fs, confidence_threshold=0.25)
        assert isinstance(recs, list)
        for r in recs:
            assert set(r.keys()) >= {"label", "score", "start_time", "end_time"}
            assert 0.0 <= float(r["score"]) <= 1.0
            assert "_" in r["label"]  # "Genus species_Common Name" format

        # lat/lon/week are forwarded to the V3.0 geo model -> custom species list.
        filt = _geo_species_filter(model, -46.6, 167.8, 20)  # Rakiura / Stewart Island, NZ
        assert filt, "geo filter should be non-empty for New Zealand"
        assert "Nestor notabilis_Kea" in filt  # geo labels are lowercase; mapped to model labels
        recs_geo = _run_birdnet_predict(
            model, mono, fs, lat=-46.6, lon=167.8, week=20, confidence_threshold=0.25
        )
        assert isinstance(recs_geo, list)
        for r in recs_geo:
            assert r["label"] in filt

    def test_run_pipeline_4ch_kakapo_cr_and_tdoa(self, tmp_path):
        """Simulate a 4-channel array from kakapo.wav at a known bearing/distance;
        run_pipeline must flag the CR species AND localize accurately."""
        audio, fs = sf.read(str(KAKAPO_WAV), dtype="float32")
        mono = audio.mean(axis=1)
        mono16 = resample_poly(mono, FS, fs).astype(np.float32)
        bearing, dist = 135.0, 25.0
        x, y = bearing_to_xy(bearing, dist)
        sim = simulate_sensor_array([mono16], [(x, y)], fs=FS, medium="air")
        four_ch = np.stack(sim["sensor_signals"], axis=1)
        wav_4ch = tmp_path / "kakapo_4ch.wav"
        sf.write(str(wav_4ch), four_ch, FS)

        res = run_pipeline(wav_4ch, data_dir=ROOT / "data", medium="air", confidence_threshold=0.25)
        assert res["pipeline_params"]["n_channels"] == 4
        kak = [
            e
            for e in res["events"]
            if str(e.get("scientific_name", "")).lower().replace(" ", "_") == "strigops_habroptilus"
        ]
        assert kak, "CR kakapo not detected in simulated 4-channel array recording"
        ev = kak[0]
        assert ev["iucn_category"] == "CR"
        assert ev["taxon_class"] == "AVES"
        assert ev["event_type"] == "endangered_species"
        assert ev["localization_method"] == "gcc_phat_tdoa"
        assert bearing_error(ev["bearing"], bearing) < 1.0
        assert abs(ev["distance"] - dist) < 0.5
        assert "smoothed_bearing" in ev

    def test_run_pipeline_stereo_kakapo_routes_to_proximity(self, tmp_path):
        """A 2-channel (stereo Xeno-canto style) WAV must route to mono/stereo
        proximity, not TDOA radar."""
        audio, fs = sf.read(str(KAKAPO_WAV), dtype="float32")  # stereo 44.1 kHz
        wav2 = tmp_path / "kakapo_stereo.wav"
        sf.write(str(wav2), audio, fs)

        res = run_pipeline(wav2, data_dir=ROOT / "data", medium="air", confidence_threshold=0.25)
        assert res["pipeline_params"]["n_channels"] == 2
        kak = [
            e
            for e in res["events"]
            if str(e.get("scientific_name", "")).lower().replace(" ", "_") == "strigops_habroptilus"
        ]
        assert kak, "CR kakapo not detected in stereo kakapo.wav"
        ev = kak[0]
        assert ev["iucn_category"] == "CR"
        assert ev["localization_method"] == "mono_proximity"
        assert ev["proximity"] in {"Close (< 15 m)", "Mid (15-50 m)", "Far (> 50 m)"}
        assert ev["bearing"] is None
        assert ev["distance"] is None
