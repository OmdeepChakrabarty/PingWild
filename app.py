"""FastAPI backend for the Multi-Taxa conservation radar."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from scipy.signal import butter, sosfilt

from engine import (
    AngularKalmanTracker, MultiTaxaDetector, estimate_mono_proximity,
    filter_events_by_taxon, get_sound_speed, localize_tdoa,
    simulate_sensor_array, SENSOR_POSITIONS, ARRAY_CENTER,
)

FS = 16000
DURATION = 2.0
ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
app = FastAPI(title="Multi-Taxa Conservation Radar", version="2.0.0")
_detector: Optional[MultiTaxaDetector] = None
_trackers: Dict[str, AngularKalmanTracker] = {}


def get_detector() -> MultiTaxaDetector:
    global _detector
    if _detector is None:
        _detector = MultiTaxaDetector(ROOT / "data", ROOT / "data" / "custom_species")
    return _detector


def get_tracker(key: str) -> AngularKalmanTracker:
    if key not in _trackers:
        _trackers[key] = AngularKalmanTracker(process_noise=0.1, measurement_noise=1.0)
    return _trackers[key]


def synth_mammal_call(fs: int = FS, duration: float = DURATION) -> np.ndarray:
    """Low-frequency mammal call at 350 Hz with harmonics."""
    t = np.arange(int(fs * duration)) / fs
    sig = 0.6 * np.sin(2 * np.pi * 350 * t) + 0.3 * np.sin(2 * np.pi * 700 * t)
    sig += 0.1 * np.sin(2 * np.pi * 1050 * t)
    return (sig * np.sin(2 * np.pi * 3 * t) ** 2).astype(np.float32)


def synth_bird_frog_call(fs: int = FS, duration: float = DURATION) -> np.ndarray:
    """Avian/amphibian call at 3.2 kHz with frequency sweep."""
    t = np.arange(int(fs * duration)) / fs
    freq = 3200 + 400 * np.sin(2 * np.pi * 5 * t)
    sig = 0.5 * np.sin(2 * np.pi * np.cumsum(freq) / fs)
    return (sig * np.sin(2 * np.pi * 4 * t) ** 2).astype(np.float32)


def synth_insect_stridulation(fs: int = FS, duration: float = DURATION) -> np.ndarray:
    """Insect stridulation at 7.5 kHz with rapid pulses."""
    t = np.arange(int(fs * duration)) / fs
    carrier = np.sin(2 * np.pi * 7500 * t)
    pulse = (np.sin(2 * np.pi * 50 * t) > 0).astype(float)
    return (0.4 * carrier * pulse).astype(np.float32)


def synth_threat_noise(fs: int = FS, duration: float = DURATION) -> np.ndarray:
    """Chainsaw/gunshot-like broadband noise burst."""
    t = np.arange(int(fs * duration)) / fs
    noise = np.random.randn(len(t)).astype(np.float32)
    noise = sosfilt(butter(4, 2000, btype="low", fs=fs, output="sos"), noise)
    env = np.exp(-((t - 0.3) ** 2) / 0.02)
    return (0.8 * noise * env).astype(np.float32)


def bearing_to_xy(bearing_deg: float, distance: float) -> Tuple[float, float]:
    rad = math.radians(bearing_deg)
    return float(ARRAY_CENTER[0] + distance * math.sin(rad)), float(ARRAY_CENTER[1] + distance * math.cos(rad))


def true_bearing(x: float, y: float) -> float:
    return math.degrees(math.atan2(x - ARRAY_CENTER[0], y - ARRAY_CENTER[1])) % 360.0


def true_distance(x: float, y: float) -> float:
    return math.hypot(x - ARRAY_CENTER[0], y - ARRAY_CENTER[1])


def bearing_error(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


class TaxonFilters(BaseModel):
    Aves: bool = True
    Mammalia: bool = True
    Amphibia: bool = True
    Insecta: bool = True
    Reptilia: bool = True
    Fish: bool = True
    Threats: bool = True


class SimulationRequest(BaseModel):
    medium: str = Field(pattern="^(air|water)$")
    taxon_filters: TaxonFilters = Field(default_factory=TaxonFilters)
    target_bearing: float = Field(ge=0, le=360)
    target_distance: float = Field(ge=5, le=100)
    inject_threat: bool = False
    threat_bearing: float = Field(default=200, ge=0, le=360)
    threat_distance: float = Field(default=40, ge=5, le=100)
    noise_level: float = Field(default=0.0, ge=0.0, le=0.1)
    call_type: str


def _event(event: Dict[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in event.items() if key != "sliced_audio"}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/reset-tracker")
def reset_tracker() -> Dict[str, Any]:
    _trackers.clear()
    return {"status": "ok", "message": "Kalman trackers reset.", "tracker_count": 0}


@app.post("/api/simulate")
def simulate(req: SimulationRequest) -> Dict[str, Any]:
    if req.call_type not in {"Mammal (350 Hz)", "Bird/Frog (3.2 kHz)", "Insect (7.5 kHz)"}:
        raise HTTPException(422, "Unsupported synthetic call type")
    if "Mammal" in req.call_type:
        call_sig, taxon = synth_mammal_call(FS), "MAMMALIA"
    elif "Insect" in req.call_type:
        call_sig, taxon = synth_insect_stridulation(FS), "INSECTA"
    else:
        call_sig, taxon = synth_bird_frog_call(FS), "AVES"
    if req.noise_level > 0:
        call_sig = call_sig + req.noise_level * np.random.randn(len(call_sig)).astype(np.float32)

    tx, ty = bearing_to_xy(req.target_bearing, req.target_distance)
    slices: List[np.ndarray] = [call_sig]
    positions: List[Tuple[float, float]] = [(tx, ty)]
    true_targets = [{"x": tx, "y": ty, "label": req.call_type}]
    threat_sig: Optional[np.ndarray] = None
    threat_position: Optional[Tuple[float, float]] = None
    if req.inject_threat:
        thx, thy = bearing_to_xy(req.threat_bearing, req.threat_distance)
        threat_sig = synth_threat_noise(FS)
        threat_position = (thx, thy)
        slices.append(threat_sig)
        positions.append((thx, thy))
        true_targets.append({"x": thx, "y": thy, "label": "Threat"})

    sim = simulate_sensor_array(slices, positions, fs=FS, sigma2_awgn=req.noise_level ** 2, medium=req.medium)
    # When two sources share the array, localize each from its own source-only
    # room simulation. The combined simulation still models the requested
    # simultaneous acoustic scene, but avoids cross-source TDOA contamination.
    species_sim = sim
    if req.inject_threat:
        species_sim = simulate_sensor_array([call_sig], [(tx, ty)], fs=FS,
                                             sigma2_awgn=req.noise_level ** 2,
                                             medium=req.medium)
    loc = localize_tdoa(species_sim["sensor_signals"], FS, taxon, medium=req.medium)
    smoothed = get_tracker(f"virtual_{taxon}").update(loc["bearing"])
    raw_species = [{
        "common_name": req.call_type, "scientific_name": req.call_type,
        "taxon_class": taxon, "iucn_category": "EN", "event_type": "endangered_species",
        "confidence": 0.95, "bearing": loc["bearing"], "distance": loc["distance"],
        "est_x": loc["est_x"], "est_y": loc["est_y"], "smoothed_bearing": smoothed,
    }]
    species = filter_events_by_taxon(raw_species, req.taxon_filters.model_dump())
    raw_threats: List[Dict[str, Any]] = []
    if req.inject_threat:
        threat_sim = simulate_sensor_array([threat_sig], [threat_position], fs=FS,
                                           sigma2_awgn=req.noise_level ** 2,
                                           medium=req.medium)
        th_loc = localize_tdoa(threat_sim["sensor_signals"], FS, "THREAT", medium=req.medium)
        th_smoothed = get_tracker("virtual_THREAT").update(th_loc["bearing"])
        raw_threats.append({
            "common_name": "Chainsaw/Gunshot", "scientific_name": "anthropogenic_threat",
            "taxon_class": "THREAT", "iucn_category": "-", "event_type": "threat",
            "confidence": 0.90, "bearing": th_loc["bearing"], "distance": th_loc["distance"],
            "smoothed_bearing": th_smoothed,
        })
    threats = filter_events_by_taxon(raw_threats, req.taxon_filters.model_dump())

    tb, td = true_bearing(tx, ty), true_distance(tx, ty)
    b_err, d_err = bearing_error(loc["bearing"], tb), abs(loc["distance"] - td)
    max_range = max(60.0, td + 15.0, loc["distance"] + 15.0,
                    max([t["distance"] + 15.0 for t in threats] + [0.0]),
                    req.threat_distance + 15.0 if req.inject_threat else 0.0)
    rows = []
    for ev in species:
        rows.append({"Common Name": ev["common_name"], "Scientific Name": ev["scientific_name"],
                     "Taxon Class": ev["taxon_class"], "IUCN": ev["iucn_category"],
                     "Event Type": ev["event_type"], "Confidence": ev["confidence"],
                     "Start (s)": 0.0, "End (s)": DURATION, "Bearing (°)": round(ev["bearing"], 2),
                     "Smoothed (°)": round(ev["smoothed_bearing"], 2), "Distance (m)": round(ev["distance"], 2),
                     "Bearing Err (°)": round(b_err, 3), "Dist Err (m)": round(d_err, 3)})
    for ev in threats:
        rows.append({"Common Name": ev["common_name"], "Scientific Name": ev["scientific_name"],
                     "Taxon Class": "THREAT", "IUCN": "-", "Event Type": "threat",
                     "Confidence": ev["confidence"], "Start (s)": 0.0, "End (s)": DURATION,
                     "Bearing (°)": round(ev["bearing"], 2), "Smoothed (°)": round(ev["smoothed_bearing"], 2),
                     "Distance (m)": round(ev["distance"], 2), "Bearing Err (°)": "-", "Dist Err (m)": "-"})
    mono = estimate_mono_proximity(call_sig, FS, taxon)
    return {
        "sensor_positions": SENSOR_POSITIONS.tolist(), "true_targets": true_targets,
        "species_events": species, "threat_events": threats,
        "metrics": {"true_bearing": tb, "est_bearing": loc["bearing"], "bearing_error": b_err,
                    "true_distance": td, "est_distance": loc["distance"], "distance_error": d_err,
                    "smoothed_bearing": smoothed, "speed_of_sound": get_sound_speed(req.medium)},
        "detection_rows": rows, "mono_proximity": mono, "max_range": max_range,
    }


def _parse_taxon_filters(raw: str) -> Dict[str, bool]:
    try:
        parsed = json.loads(raw or "{}")
    except json.JSONDecodeError as exc:
        raise HTTPException(422, f"Invalid taxon_filters JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise HTTPException(422, "taxon_filters must be a JSON object")
    return {str(k): bool(v) for k, v in parsed.items()}


@app.post("/api/upload")
async def upload(
    file: UploadFile = File(...),
    medium: str = Form("air"),
    use_gps: bool = Form(False),
    lat: float = Form(0.0),
    lon: float = Form(0.0),
    use_week: bool = Form(False),
    week: int = Form(20),
    confidence_threshold: float = Form(0.25),
    taxon_filters: str = Form("{}"),
) -> Dict[str, Any]:
    if medium not in {"air", "water"}:
        raise HTTPException(422, "medium must be 'air' or 'water'")
    if not 0.10 <= confidence_threshold <= 0.95:
        raise HTTPException(422, "confidence_threshold must be between 0.10 and 0.95")
    if not 1 <= week <= 52:
        raise HTTPException(422, "week must be between 1 and 52")
    filters = _parse_taxon_filters(taxon_filters)
    if not file.filename or not file.filename.lower().endswith(".wav"):
        raise HTTPException(422, "A .wav file is required")
    try:
        raw_audio, fs = sf.read(file.file, dtype="float32")
    except Exception as exc:
        raise HTTPException(422, f"Could not read WAV file: {exc}") from exc
    if raw_audio.ndim == 1:
        n_channels = 1
        channel_arrays = [raw_audio]
        mono_audio = raw_audio
    else:
        n_channels = int(raw_audio.shape[1])
        channel_arrays = [raw_audio[:, c] for c in range(n_channels)]
        mono_audio = raw_audio.mean(axis=1)
    if len(mono_audio) == 0:
        raise HTTPException(422, "The uploaded WAV is empty")

    duration = len(mono_audio) / float(fs)
    try:
        raw_events = get_detector().detect(
            mono_audio, int(fs), lat=lat if use_gps else None,
            lon=lon if use_gps else None, week=week if use_gps and use_week else None,
            confidence_threshold=confidence_threshold,
        )
    except Exception as exc:
        raise HTTPException(500, f"Detection failed: {exc}") from exc
    events = filter_events_by_taxon(raw_events, filters)
    recording = {"n_channels": n_channels, "fs": int(fs), "duration_sec": duration,
                 "speed_of_sound": get_sound_speed(medium)}
    if not events:
        return {"mode": "localized" if n_channels >= 3 else "proximity",
                "recording": recording, "species_events": [], "threat_events": [],
                "detection_rows": [], "mono_proximity": None, "max_range": 60.0,
                "message": "No detections matched the confidence threshold and taxon filters."}

    if n_channels >= 3:
        species, threats, rows = [], [], []
        array_channels = channel_arrays[:len(SENSOR_POSITIONS)]
        for ev in events:
            loc = localize_tdoa(array_channels, float(fs), ev["taxon_class"], medium=medium)
            smoothed = get_tracker(ev["scientific_name"]).update(loc["bearing"])
            ev.update({"bearing": loc["bearing"], "distance": loc["distance"],
                       "est_x": loc["est_x"], "est_y": loc["est_y"], "smoothed_bearing": smoothed})
            is_threat = ev["event_type"] == "threat" or ev["taxon_class"] == "THREAT"
            (threats if is_threat else species).append(ev)
            rows.append({"Common Name": ev["common_name"], "Scientific Name": ev["scientific_name"],
                         "Taxon Class": ev["taxon_class"], "IUCN": ev["iucn_category"],
                         "Event Type": ev["event_type"], "Confidence": ev["confidence"],
                         "Start (s)": ev["start_time"], "End (s)": ev["end_time"],
                         "Bearing (°)": round(loc["bearing"], 2), "Smoothed (°)": round(smoothed, 2),
                         "Distance (m)": round(loc["distance"], 2)})
        max_range = max([60.0] + [e["distance"] + 15.0 for e in species + threats])
        return {"mode": "localized", "recording": recording, "species_events": species,
                "threat_events": threats, "detection_rows": rows, "mono_proximity": None,
                "max_range": max_range}

    rows = []
    for ev in events:
        start = max(0, int(ev["start_time"] * fs) - int(0.05 * fs))
        end = min(len(mono_audio), int(ev["end_time"] * fs) + int(0.05 * fs))
        if end <= start:
            start, end = 0, len(mono_audio)
        prox = estimate_mono_proximity(mono_audio[start:end], int(fs), ev["taxon_class"])
        ev.update({"proximity": prox["proximity"], "drr_db": prox["drr_db"], "rolloff_freq": prox["rolloff_freq"]})
        rows.append({"Common Name": ev["common_name"], "Scientific Name": ev["scientific_name"],
                     "Taxon Class": ev["taxon_class"], "IUCN": ev["iucn_category"],
                     "Event Type": ev["event_type"], "Confidence": ev["confidence"],
                     "Start (s)": ev["start_time"], "End (s)": ev["end_time"],
                     "Proximity": prox["proximity"], "DRR (dB)": round(prox["drr_db"], 2),
                     "Roll-off (Hz)": round(prox["rolloff_freq"], 1)})
    first_proximity = {
        "proximity": rows[0]["Proximity"],
        "drr_db": rows[0]["DRR (dB)"],
        "rolloff_freq": rows[0]["Roll-off (Hz)"],
    } if rows else None
    return {"mode": "proximity", "recording": recording, "species_events": [],
            "threat_events": [], "detection_rows": rows, "mono_proximity": first_proximity,
            "sensor_positions": SENSOR_POSITIONS.tolist(), "max_range": 60.0,
            "message": f"{n_channels}-channel recording: DRR and spectral roll-off proximity used."}


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
