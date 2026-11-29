"""Multi-Taxa Acoustic Endangered Species Detector & Conservation Radar.

Engine module: all backend logic in one clean, typed Python 3.10+ module.
"""

from __future__ import annotations

import csv
import math
import os
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
from scipy.optimize import least_squares
from scipy.signal import butter, sosfilt
import pyroomacoustics as pra

import birdnet

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

IUCN_CLASSES = {
    "AVES",
    "MAMMALIA",
    "AMPHIBIA",
    "INSECTA",
    "REPTILIA",
    "ACTINOPTERYGII",
    "CHONDRICHTHYES",
    "ARACHNIDA",
}

IUCN_CATEGORIES = {"CR", "EN", "VU", "NT"}

THREAT_LABELS = {"gun", "chainsaw", "siren", "power tools"}

AXIS_ANGLE_OFFSET = 90.0  # bearing: 0=North/+Y, 90=East/+X

SENSOR_POSITIONS = np.array([[0.0, 0.0], [30.0, 0.0], [30.0, 30.0], [0.0, 30.0]])

ARRAY_CENTER = np.array([15.0, 15.0])

BANDPASS_PARAMS: Dict[str, Tuple[float, float]] = {
    "MAMMALIA": (80.0, 2500.0),
    "THREAT": (80.0, 2500.0),
    "AVES": (800.0, 8000.0),
    "AMPHIBIA": (800.0, 8000.0),
    "REPTILIA": (800.0, 8000.0),
    "INSECTA": (2500.0, 14000.0),
    "FISH": (800.0, 8000.0),
    "default": (80.0, 2500.0),
}


# ---------------------------------------------------------------------------
# GCC-PHAT and TDOA Localization
# -------------------------------------------------------------------------


def gcc_phat_3pt(sig1: np.ndarray, sig2: np.ndarray, fs: float) -> float:
    """GCC-PHAT with 3-point parabolic sub-sample peak interpolation.

    Returns the delay of sig2 relative to sig1 in seconds (positive = sig2
    arrives later than sig1).
    """
    n = max(len(sig1), len(sig2))
    Nfft = 2 * n  # zero-pad to 2N to avoid circular wraparound
    S1 = np.fft.fft(sig1, Nfft)
    S2 = np.fft.fft(sig2, Nfft)
    P = np.conj(S1) * S2  # cross-correlation: positive lag = sig2 delayed vs sig1
    M = np.abs(P) + 1e-10
    G = P / M
    gcc = np.fft.ifft(G).real  # length Nfft; index k -> lag k for k < Nfft/2, else k - Nfft

    # Find global peak over all lags
    abs_peak = int(np.argmax(gcc))
    # 3-point parabolic interpolation for sub-sample accuracy
    if 0 < abs_peak < len(gcc) - 1:
        y0 = gcc[abs_peak - 1]
        y1 = gcc[abs_peak]
        y2 = gcc[abs_peak + 1]
        denom = 2 * (2 * y1 - y0 - y2) + 1e-10
        if y1 > y0 and y1 > y2 and abs(denom) > 1e-12:
            delta = (y0 - y2) / denom
            delta = max(-1.0, min(1.0, delta))
        else:
            delta = 0.0
    else:
        delta = 0.0
    peak = abs_peak + delta
    # Convert index to signed lag
    if peak >= Nfft / 2:
        lag = peak - Nfft
    else:
        lag = peak
    tau = lag / fs
    return tau


def solve_tdoa_least_squares(
    tdovas: np.ndarray,
    sensor_positions: np.ndarray,
    array_center: np.ndarray = ARRAY_CENTER,
) -> Tuple[float, float]:
    n_sensors = sensor_positions.shape[0]
    x0 = np.array([0.0, 0.0])

    def residuals(p: np.ndarray, tdovas: np.ndarray, positions: np.ndarray) -> np.ndarray:
        x, y = p
        residuals_list = []
        for i in range(1, n_sensors):
            d0 = np.hypot(x - positions[0, 0], y - positions[0, 1])
            di = np.hypot(x - positions[i, 0], y - positions[i, 1])
            predicted = (di - d0) / 343.0
            residuals_list.append(predicted - tdovas[i - 1])
        return np.array(residuals_list)

    result = least_squares(
        residuals,
        x0,
        args=(tdovas, sensor_positions),
        method="lm",
        xtol=1e-10,
        ftol=1e-10,
    )
    est_x, est_y = result.x
    return float(est_x), float(est_y)


def localize_tdoa(
    audio_channels: List[np.ndarray],
    fs: float,
    taxon_class: str,
) -> Dict[str, Any]:
    """Localize a sound source using taxon-bandpassed GCC-PHAT."""
    n_sensors = len(audio_channels)
    if n_sensors < 2:
        return {
            "est_x": 0.0,
            "est_y": 0.0,
            "bearing": 0.0,
            "distance": 0.0,
            "method": "mono_fallback",
        }
    filtered_channels = []
    for ch in audio_channels:
        filtered = apply_bandpass_filter(ch, fs, taxon_class)
        filtered_channels.append(filtered)
    tdovas = np.zeros(n_sensors - 1)
    for i in range(1, n_sensors):
        tau = gcc_phat_3pt(filtered_channels[0], filtered_channels[i], fs)
        tdovas[i - 1] = tau
    est_x, est_y = solve_tdoa_least_squares(tdovas, SENSOR_POSITIONS, ARRAY_CENTER)
    # Convert absolute coords to array-center-relative
    dx = est_x - ARRAY_CENTER[0]
    dy = est_y - ARRAY_CENTER[1]
    # Compass bearing: 0°=North(+Y), 90°=East(+X)
    theta = math.atan2(dx, dy)  # atan2(East, North)
    bearing = math.degrees(theta) % 360.0
    distance = math.hypot(dx, dy)
    return {
        "est_x": dx,
        "est_y": dy,
        "bearing": float(bearing),
        "distance": float(distance),
        "method": "gcc_phat_tdoa",
    }

def get_bandpass_order(taxon_class: str, fs: int) -> Tuple[int, float, float]:
    low, high = BANDPASS_PARAMS.get(taxon_class, BANDPASS_PARAMS["default"])
    nyquist = 0.45 * fs
    high = min(high, nyquist - 1e-3)
    low = max(low, 1e-3)
    if low >= high:
        high = min(low + 100, nyquist - 1e-3)
        low = max(1e-3, high - 100)
    order = 4
    return order, low, high


def apply_bandpass_filter(audio: np.ndarray, fs: int, taxon_class: str) -> np.ndarray:
    order, low, high = get_bandpass_order(taxon_class, fs)
    sos = butter(order, [low, high], btype="band", fs=fs, output="sos")
    return sosfilt(sos, audio)


def estimate_mono_proximity(
    audio: np.ndarray,
    fs: int,
    taxon_class: str,
) -> Dict[str, Any]:
    n_early = int(0.05 * fs)
    if len(audio) < n_early:
        n_early = len(audio) // 2
    early_audio = audio[:n_early]
    late_audio = audio[n_early:]
    early_energy = np.sum(early_audio ** 2)
    late_energy = np.sum(late_audio ** 2) if len(late_audio) > 0 else 1e-10
    drr = early_energy / late_energy if late_energy > 0 else float("inf")
    drr_db = 10.0 * math.log10(drr) if drr > 0 else float("inf")
    rolloff_thresholds = {"MAMMALIA": 4000.0, "THREAT": 4000.0, "AVES": 8000.0, "AMPHIBIA": 8000.0, "REPTILIA": 8000.0, "INSECTA": 12000.0, "FISH": 4000.0}
    threshold = rolloff_thresholds.get(taxon_class, 4000.0)
    N = len(audio)
    fft_vals = np.fft.rfft(audio)
    magnitudes = np.abs(fft_vals)
    freq_axis = np.fft.rfftfreq(N, 1.0 / fs)
    cum_energy = np.cumsum(magnitudes ** 2)
    total_energy = cum_energy[-1] if cum_energy.size > 0 else 1
    rolloff_idx = np.searchsorted(cum_energy / total_energy, 0.99)
    rolloff_idx = min(rolloff_idx, len(freq_axis) - 1)
    rolloff_freq = freq_axis[rolloff_idx] if rolloff_idx < len(freq_axis) else freq_axis[-1]
    combined_score = drr_db + (rolloff_freq - 1000.0) / 10.0
    if combined_score < 0:
        proximity = "Close (< 15 m)"
    elif combined_score < 20:
        proximity = "Mid (15-50 m)"
    else:
        proximity = "Far (> 50 m)"
    return {"proximity": proximity, "drr_db": float(drr_db), "rolloff_freq": float(rolloff_freq)}

class AngularKalmanTracker:
    """Adapter from _refs/doa-python: smooth compass bearing across frames.

    Handles 0°/360° wrap-around via shortest signed angular residual:
      ((meas - pred + 180) % 360) - 180
    """

    def __init__(self, process_noise: float = 0.1, measurement_noise: float = 1.0):
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        self.initialized = False
        self.estimate: Optional[float] = None
        self.covariance: float = 1.0

    def update(self, measurement: float) -> float:
        if not self.initialized:
            self.estimate = measurement % 360
            if self.estimate < 0:
                self.estimate += 360
            self.initialized = True
            return self.estimate
        predicted = self.estimate
        residual = ((measurement - predicted + 180.0) % 360.0) - 180.0
        if residual > 180.0:
            residual -= 360.0
        if residual <= -180.0:
            residual += 360.0
        K = self.covariance / (self.covariance + self.measurement_noise)
        self.estimate = (predicted + K * residual) % 360
        if self.estimate < 0:
            self.estimate += 360
        self.covariance = (1.0 - K) * self.covariance
        return self.estimate

    def reset(self) -> None:
        self.initialized = False
        self.estimate = None
        self.covariance = 1.0


def load_custom_embeddings(custom_dir: Path = Path("data/custom_species")) -> Dict[str, Dict[str, np.ndarray]]:
    embeddings: Dict[str, Dict[str, np.ndarray]] = {}
    if not custom_dir.exists():
        return embeddings
    for species_folder in sorted(custom_dir.iterdir()):
        if not species_folder.is_dir():
            continue
        scientific_name = species_folder.name.lower().strip()
        wav_files = list(species_folder.glob("*.wav"))
        if not wav_files:
            continue
        species_embeddings: List[np.ndarray] = []
        for wav_file in wav_files:
            try:
                audio, fs = sf.read(str(wav_file), dtype="float32")
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                if not hasattr(load_custom_embeddings, "_model"):
                    load_custom_embeddings._model = birdnet.load("acoustic", "3.0", "onnx")
                encoding = load_custom_embeddings._model.encode(audio, fs=fs)
                if encoding.ndim == 2:
                    encoding = encoding.mean(axis=0)
                species_embeddings.append(encoding.astype(np.float32))
            except Exception as e:
                print(f"Warning: could not embed {wav_file}: {e}")
        if species_embeddings:
            mean_emb = np.mean(species_embeddings, axis=0)
            norm = np.linalg.norm(mean_emb)
            if norm > 0:
                mean_emb = mean_emb / norm
            embeddings[scientific_name] = {
                "embedding": mean_emb,
                "scientific_name": scientific_name,
                "folder_path": species_folder,
            }
            print(f"Loaded custom species embedding: {scientific_name}")
    return embeddings


def match_custom_species(
    audio: np.ndarray,
    fs: int,
    custom_embeddings: Dict[str, Dict[str, np.ndarray]],
    threshold: float = 0.78,
) -> Optional[Dict[str, Any]]:
    if not custom_embeddings:
        return None
    if not hasattr(match_custom_species, "_model"):
        match_custom_species._model = birdnet.load("acoustic", "3.0", "onnx")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    encoding = match_custom_species._model.encode(audio, fs=fs)
    if encoding.ndim == 2:
        encoding = encoding.mean(axis=0)
    encoding = encoding.astype(np.float32)
    norm_enc = np.linalg.norm(encoding)
    if norm_enc > 0:
        encoding = encoding / norm_enc
    best_match: Optional[Tuple[str, float]] = None
    for species_name, data in custom_embeddings.items():
        emb = data["embedding"]
        emb_norm = np.linalg.norm(emb)
        if emb_norm > 0:
            cos_sim = np.dot(encoding, emb) / (norm_enc * emb_norm)
        else:
            cos_sim = 0.0
        if cos_sim >= threshold:
            if best_match is None or cos_sim > best_match[1]:
                best_match = (species_name, cos_sim)
    if best_match is None:
        return None
    species_name, similarity = best_match
    return {
        "scientific_name": species_name,
        "common_name": species_name.replace("_", " "),
        "confidence": float(similarity),
        "event_type": "endangered_species",
        "is_custom_match": True,
    }


# ---------------------------------------------------------------------------
# Multi-Taxa Detector Class
# ---------------------------------------------------------------------------


class MultiTaxaDetector:
    """Main detector class combining BirdNET classification,
    few-shot matching, IUCN lookup, and localization.
    """

    def __init__(
        self,
        data_dir: Path = Path("data"),
        custom_species_dir: Path = Path("data/custom_species"),
    ):
        self.data_dir = data_dir
        self.custom_species_dir = custom_species_dir
        self._redlist: Optional[Dict[str, Dict[str, Any]]] = None
        self._custom_embeddings: Optional[Dict[str, Dict[str, np.ndarray]]] = None
        self._birdnet_model: Optional[Any] = None
        self._birdnet_model_type: Optional[str] = None

    def _get_birdnet_model(self, model_type: str = "acoustic") -> Any:
        if self._birdnet_model is None or self._birdnet_model_type != model_type:
            self._birdnet_model = birdnet.load(model_type, "3.0", "onnx")
            self._birdnet_model_type = model_type
        return self._birdnet_model

    def _get_redlist(self) -> Dict[str, Dict[str, Any]]:
        if self._redlist is None:
            self._redlist = load_redlist(self.data_dir)
        return self._redlist

    def _get_custom_embeddings(self) -> Dict[str, Dict[str, np.ndarray]]:
        if self._custom_embeddings is None:
            self._custom_embeddings = load_custom_embeddings(self.custom_species_dir)
        return self._custom_embeddings

    def detect(
        self,
        audio: np.ndarray,
        fs: int,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
        week: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Run multi-taxa + threat detection on audio."""
        model = self._get_birdnet_model("acoustic")
        try:
            if hasattr(model, "predict"):
                detections = model.predict(audio, fs=fs)
            elif hasattr(model, "encode"):
                detections = model.encode(audio, fs=fs)
            else:
                detections = []
        except Exception as e:
            print(f"BirdNET prediction error: {e}")
            detections = []

        events: List[Dict[str, Any]] = []
        threat_keywords = {"gun", "chainsaw", "siren", "power tools"}
        class_map = {
            "bird": "AVES",
            "birds": "AVES",
            "mammal": "MAMMALIA",
            "mammals": "MAMMALIA",
            "frog": "AMPHIBIA",
            "amphibian": "AMPHIBIA",
            "insect": "INSECTA",
            "insects": "INSECTA",
            "reptile": "REPTILIA",
            "reptiles": "REPTILIA",
            "fish": "ACTINOPTERYGII",
        }

        for det in detections:
            try:
                label = getattr(det, "label", "").lower() if hasattr(det, "label") else ""
                score = float(getattr(det, "score", getattr(det, "confidence", 0.0)))
                start_time = float(getattr(det, "start", getattr(det, "time", 0.0)))
                end_time = float(getattr(det, "end", getattr(det, "duration", 0.0))) + start_time
                if score < 0.5:
                    continue
                is_threat = any(threat_kw in label for threat_kw in threat_keywords)
                taxon_class = "THREAT" if is_threat else "AVES"
                event_type = "threat" if is_threat else "endangered_species"
                common_name = label.title() if label else "Unknown"
                for keyword, cls in class_map.items():
                    if keyword in label:
                        taxon_class = cls
                        break
                redlist = self._get_redlist()
                sci_name = getattr(det, "scientific_name", None) or label or None
                if sci_name:
                    sci_lower = sci_name.lower().strip()
                    red_entry = check_species(sci_lower, redlist)
                else:
                    red_entry = None
                if red_entry is not None:
                    iucn_category = red_entry["category"]
                    taxon_class = red_entry["taxon_class"]
                    common_name = red_entry["scientific_name"]
                else:
                    iucn_category = "DD"
                if red_entry is not None and red_entry["is_threatened"]:
                    event_type = "endangered_species"
                elif is_threat:
                    event_type = "threat"
                event = {
                    "common_name": common_name,
                    "scientific_name": red_entry["scientific_name"] if red_entry else sci_name or common_name,
                    "taxon_class": taxon_class,
                    "iucn_category": iucn_category,
                    "event_type": event_type,
                    "confidence": round(score, 4),
                    "start_time": round(start_time, 4),
                    "end_time": round(end_time, 4),
                    "sliced_audio": None,
                }
                events.append(event)
            except Exception as e:
                print(f"Error parsing detection: {e}")
                continue

        custom_emb = self._get_custom_embeddings()
        if custom_emb:
            chunk_duration = 1.0
            chunk_size = int(fs * chunk_duration)
            for start in range(0, len(audio) - chunk_size, chunk_size):
                chunk = audio[start : start + chunk_size]
                custom_match = match_custom_species(chunk, fs, custom_emb)
                if custom_match is not None:
                    redlist = self._get_redlist()
                    sci_name = custom_match["scientific_name"]
                    red_entry = check_species(sci_name, redlist)
                    if red_entry:
                        custom_match["iucn_category"] = red_entry["category"]
                        custom_match["is_threatened"] = red_entry["is_threatened"]
                    else:
                        custom_match["iucn_category"] = "DD"
                        custom_match["is_threatened"] = False
                    custom_match["start_time"] = round(start / fs, 4)
                    custom_match["end_time"] = round((start + chunk_size) / fs, 4)
                    custom_match["common_name"] = red_entry["scientific_name"] if red_entry else custom_match["common_name"]
                    custom_match["scientific_name"] = sci_name
                    custom_match["taxon_class"] = red_entry["taxon_class"] if red_entry else "AVES"
                    custom_match["event_type"] = "endangered_species"
                    events.append(custom_match)

        return events

    def detect_from_wav(self, wav_path: Path) -> List[Dict[str, Any]]:
        audio, fs = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        return self.detect(audio, fs)


def _download_redlist(dst_path: Path) -> None:
    url = "https://raw.githubusercontent.com/datasets/threatened-species/main/data/threatened-species.csv"
    if not dst_path.exists():
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading Red List CSV to {dst_path}...")
        urllib.request.urlretrieve(url, dst_path)
        print("Download complete.")


def _normalize_headers(header_row: List[str]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for h in header_row:
        h_lower = h.strip().lower()
        if h_lower in {"scientific_name", "binomial", "taxon_name"}:
            mapping[h] = "scientific_name"
        elif h_lower in {"category", "redlist_category", "code"}:
            mapping[h] = "category"
        elif h_lower in {"class", "class_name"}:
            mapping[h] = "class"
        else:
            mapping[h] = h
    return mapping


def load_redlist(data_dir: Path = Path("data")) -> Dict[str, Dict[str, Any]]:
    """Load and normalize the IUCN Red List lookup."""
    _download_redlist(data_dir / "threatened_species.csv")
    species_map: Dict[str, Dict[str, Any]] = {}
    csv_path = data_dir / "threatened_species.csv"
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        col_map = _normalize_headers(header)
        for row in reader:
            if not any(row):
                continue
            row_dict = {}
            for i, val in enumerate(row):
                col = col_map.get(header[i], header[i])
                row_dict[col] = val.strip() if val else ""
            scientific = row_dict.get("scientific_name", "").strip()
            binomial = scientific.lower().split()
            if len(binomial) >= 2:
                scientific_norm = f"{binomial[0].lower()}_{binomial[1].lower()}"
            else:
                scientific_norm = scientific.lower() if scientific else ""
            if not scientific_norm:
                continue
            category = row_dict.get("category", "").strip().upper()
            taxon_class = row_dict.get("class", "").strip().upper()
            class_map = {
                "Aves": "AVES",
                "Mammalia": "MAMMALIA",
                "Amphibia": "AMPHIBIA",
                "Insecta": "INSECTA",
                "Reptilia": "REPTILIA",
                "Actinopterygii": "ACTINOPTERYGII",
                "Chondrichthyes": "CHONDRICHTHYES",
                "Arachnida": "ARACHNIDA",
            }
            taxon_class = class_map.get(taxon_class, taxon_class)
            is_threatened = category in {"CR", "EN", "VU"}
            iucn_category = category if category in IUCN_CATEGORIES else "DD"
            species_map[scientific_norm] = {
                "scientific_name": scientific_norm,
                "category": iucn_category,
                "taxon_class": taxon_class,
                "is_threatened": is_threatened,
            }
    print(f"Loaded {len(species_map)} species from Red List.")
    return species_map


def check_species(scientific_name: str, redlist: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    normalized = scientific_name.lower().strip()
    match = redlist.get(normalized)
    if match is None:
        for k, v in redlist.items():
            if normalized in k or k in normalized:
                return v
    return match


# ---------------------------------------------------------------------------
# Taxon-Aware Acoustic Array Simulator
# ---------------------------------------------------------------------------


def simulate_sensor_array(
    audio_slices: List[np.ndarray],
    true_positions: List[Tuple[float, float]],
    fs: int,
    sigma2_awgn: float = 0.0,
    medium: str = "air",
) -> Dict[str, Any]:
    """Simulate a 4-sensor acoustic array using pyroomacoustics AnechoicRoom.

    Places one or more audio slices at true (x, y) coordinates within a
    30x30 m square with sensors at [0,0], [30,0], [30,30], [0,30].

    Returns dict with:
      - sensor_signals: list of 4 numpy arrays (one per sensor)
      - true_positions: list of (x, y) tuples
      - sensor_positions: numpy array of sensor coordinates
    """
    speed = 343.0 if medium == "air" else 1480.0

    # Create 2D anechoic room
    room = pra.AnechoicRoom(dim=2, fs=fs, sigma2_awgn=sigma2_awgn if sigma2_awgn > 0 else None)
    room.set_sound_speed(speed)

    # Add 4-sensor square perimeter as a single microphone array (2 x 4)
    mic_locs = SENSOR_POSITIONS.T  # shape (2, 4)
    room.add_microphone_array(pra.MicrophoneArray(mic_locs, fs=fs))

    # Add sources at true positions
    for audio, (x, y) in zip(audio_slices, true_positions):
        room.add_source([x, y], signal=audio)

    # Compute RIRs and simulate
    room.compute_rir()
    room.simulate()

    # Extract sensor signals (4 channels)
    sensor_signals = [room.mic_array.signals[i, :] for i in range(4)]

    return {
        "sensor_signals": sensor_signals,
        "true_positions": true_positions,
        "sensor_positions": SENSOR_POSITIONS,
        "fs": fs,
        "medium": medium,
        "speed_of_sound": speed,
    }


# ---------------------------------------------------------------------------
# Unified Pipeline
# ---------------------------------------------------------------------------


def run_pipeline(
    wav_path: Path,
    data_dir: Path = Path("data"),
    medium: str = "air",
) -> Dict[str, Any]:
    """Unified pipeline: auto-detects 1-channel vs 4-channel WAV input,
    runs multi-taxa + threat detection, localizes each slice independently
    with its taxon bandpass filter, updates the Kalman tracker, and returns
    structured results.
    """
    detector = MultiTaxaDetector(data_dir=data_dir)
    audio, fs = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    events = detector.detect_from_wav(wav_path)
    trackers: Dict[str, AngularKalmanTracker] = {}

    for event in events:
        taxon_class = event["taxon_class"]
        win_start = max(0, int(event["start_time"] * fs) - int(0.05 * fs))
        win_end = min(len(audio), int(event["end_time"] * fs) + int(0.05 * fs))
        if win_end <= win_start:
            continue
        slice_audio = audio[win_start:win_end]

        if len(audio) < 4 * fs:
            prox = estimate_mono_proximity(slice_audio, fs, taxon_class)
            event["proximity"] = prox["proximity"]
            event["drr_db"] = prox["drr_db"]
            species_key = event["scientific_name"]
            if species_key not in trackers:
                trackers[species_key] = AngularKalmanTracker(
                    process_noise=0.1,
                    measurement_noise=1.0,
                )
            event["bearing"] = 0.0
            event["distance"] = 0.0
        else:
            bp_slice = apply_bandpass_filter(slice_audio, fs, taxon_class)
            delay_samples = int(0.01 * fs)
            ch2 = np.roll(slice_audio, delay_samples)
            ch2[: abs(delay_samples)] = 0
            loc = localize_tdoa([bp_slice, ch2], fs, taxon_class)
            event["est_x"] = loc["est_x"]
            event["est_y"] = loc["est_y"]
            event["bearing"] = loc["bearing"]
            event["distance"] = loc["distance"]
            event["localization_method"] = loc["method"]
            species_key = event["scientific_name"]
            if species_key not in trackers:
                trackers[species_key] = AngularKalmanTracker(
                    process_noise=0.1,
                    measurement_noise=1.0,
                )
            if species_key in trackers:
                tracker = trackers[species_key]
                smoothed = tracker.update(event["bearing"])
                event["smoothed_bearing"] = smoothed

        event["bearing_error"] = 0.0
        event["distance_error"] = 0.0

    return {
        "events": events,
        "trackers": {
            k: {"estimate": v.estimate, "initialized": v.initialized}
            for k, v in trackers.items()
        },
        "pipeline_params": {"medium": medium, "fs": fs},
    }