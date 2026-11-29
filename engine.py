
"""Multi-Taxa Acoustic Endangered Species Detector & Conservation Radar.

Engine module: all backend logic in one clean, typed Python 3.10+ module.
"""

from __future__ import annotations

import csv
import math
import os
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
from scipy.optimize import least_squares
from scipy.signal import butter, sosfilt
import pyroomacoustics as pra

try:
    import birdnet
except ImportError:  # pragma: no cover
    birdnet = None  # type: ignore[assignment]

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

SOUND_SPEEDS: Dict[str, float] = {
    "air": 343.0,
    "water": 1480.0,
}

BANDPASS_PARAMS: Dict[str, Tuple[float, float]] = {
    "MAMMALIA": (80.0, 2500.0),
    "THREAT": (80.0, 2500.0),
    "AVES": (800.0, 8000.0),
    "AMPHIBIA": (800.0, 8000.0),
    "REPTILIA": (800.0, 8000.0),
    "INSECTA": (2500.0, 14000.0),
    "FISH": (800.0, 8000.0),
    "ACTINOPTERYGII": (800.0, 8000.0),
    "CHONDRICHTHYES": (80.0, 2500.0),
    "default": (80.0, 2500.0),
}


def get_sound_speed(medium: str = "air") -> float:
    """Return propagation speed (m/s) for the selected acoustic medium."""
    return SOUND_SPEEDS.get(medium.lower().strip(), 343.0)


# ---------------------------------------------------------------------------
# GCC-PHAT and TDOA Localization
# ---------------------------------------------------------------------------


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
    speed_of_sound: float = 343.0,
) -> Tuple[float, float]:
    """Solve 2D source coordinates from pairwise TDOAs using Levenberg-Marquardt."""
    n_sensors = sensor_positions.shape[0]
    x0 = np.array([float(array_center[0]), float(array_center[1])])

    def residuals(p: np.ndarray, tdovas: np.ndarray, positions: np.ndarray) -> np.ndarray:
        x, y = p
        residuals_list = []
        for i in range(1, n_sensors):
            d0 = np.hypot(x - positions[0, 0], y - positions[0, 1])
            di = np.hypot(x - positions[i, 0], y - positions[i, 1])
            predicted = (di - d0) / speed_of_sound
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
    medium: str = "air",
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
            "medium": medium,
            "speed_of_sound": get_sound_speed(medium),
        }
    speed = get_sound_speed(medium)
    active_positions = SENSOR_POSITIONS[:n_sensors]
    filtered_channels = []
    for ch in audio_channels[: len(active_positions)]:
        filtered = apply_bandpass_filter(ch, int(fs), taxon_class)
        filtered_channels.append(filtered)
    tdovas = np.zeros(len(filtered_channels) - 1)
    for i in range(1, len(filtered_channels)):
        tau = gcc_phat_3pt(filtered_channels[0], filtered_channels[i], fs)
        tdovas[i - 1] = tau
    est_x, est_y = solve_tdoa_least_squares(
        tdovas,
        active_positions,
        ARRAY_CENTER,
        speed_of_sound=speed,
    )
    # Convert absolute coords to array-center-relative
    dx = est_x - ARRAY_CENTER[0]
    dy = est_y - ARRAY_CENTER[1]
    # Compass bearing: 0°=North(+Y), 90°=East(+X)
    theta = math.atan2(dx, dy)  # atan2(East, North)
    bearing = math.degrees(theta) % 360.0
    distance = math.hypot(dx, dy)
    return {
        "est_x": float(dx),
        "est_y": float(dy),
        "bearing": float(bearing),
        "distance": float(distance),
        "method": "gcc_phat_tdoa",
        "medium": medium,
        "speed_of_sound": speed,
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
    rolloff_thresholds = {
        "MAMMALIA": 4000.0,
        "THREAT": 4000.0,
        "AVES": 8000.0,
        "AMPHIBIA": 8000.0,
        "REPTILIA": 8000.0,
        "INSECTA": 12000.0,
        "FISH": 4000.0,
    }
    _ = rolloff_thresholds.get(taxon_class, 4000.0)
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
    """Smooth compass bearing across frames with 0°/360° wrap-around handling.

    Uses shortest signed angular residual:
      ((meas - pred + 180) % 360) - 180
    and adds process noise at each prediction step so the filter remains
    responsive to moving acoustic targets over long sequences.
    """

    def __init__(self, process_noise: float = 0.1, measurement_noise: float = 1.0):
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        self.initialized = False
        self.estimate: Optional[float] = None
        self.covariance: float = 1.0

    def update(self, measurement: float) -> float:
        if not self.initialized or self.estimate is None:
            self.estimate = measurement % 360.0
            if self.estimate < 0:
                self.estimate += 360.0
            self.initialized = True
            return self.estimate

        # Prediction step: propagate uncertainty with process noise
        predicted = self.estimate
        predicted_covariance = self.covariance + self.process_noise

        # Measurement update step with shortest angular residual
        residual = ((measurement - predicted + 180.0) % 360.0) - 180.0
        if residual > 180.0:
            residual -= 360.0
        if residual <= -180.0:
            residual += 360.0

        K = predicted_covariance / (predicted_covariance + self.measurement_noise)
        self.estimate = (predicted + K * residual) % 360.0
        if self.estimate < 0:
            self.estimate += 360.0
        self.covariance = (1.0 - K) * predicted_covariance
        return self.estimate

    def reset(self) -> None:
        self.initialized = False
        self.estimate = None
        self.covariance = 1.0


# ---------------------------------------------------------------------------
# BirdNET Compatibility Helpers & Few-Shot Matching
# ---------------------------------------------------------------------------


def _encode_audio_birdnet(model: Any, audio: np.ndarray, fs: int) -> np.ndarray:
    """Encode audio into an embedding vector across BirdNET V3.0 API variants."""
    try:
        encoding = model.encode(audio, fs=fs)
    except (TypeError, ValueError):
        tmp_path: Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name
            sf.write(tmp_path, audio, fs)
            encoding = model.encode(tmp_path)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

    arr = np.asarray(encoding, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.reshape(-1, arr.shape[-1]).mean(axis=0)
    return arr


def _split_birdnet_label(raw_label: str) -> Tuple[str, str]:
    """Parse BirdNET 'Genus species_Common Name' labels into (scientific, common)."""
    cleaned = raw_label.strip()
    if "_" in cleaned:
        sci_part, common_part = cleaned.split("_", 1)
        return sci_part.strip(), common_part.strip()
    return cleaned, cleaned.title()


def _normalize_birdnet_predictions(raw_preds: Any) -> List[Dict[str, Any]]:
    """Normalize BirdNET predictions across dataframe, object, dict, or tuple outputs."""
    if raw_preds is None:
        return []

    records: List[Dict[str, Any]] = []

    if hasattr(raw_preds, "to_dataframe"):
        df = raw_preds.to_dataframe()
        for row in df.to_dict(orient="records"):
            label = str(
                row.get("species_name")
                or row.get("label")
                or row.get("species")
                or ""
            )
            score = float(row.get("confidence", row.get("score", 0.0)))
            start_t = float(row.get("start_time", row.get("start", 0.0)))
            end_t = float(row.get("end_time", row.get("end", start_t + 3.0)))
            records.append(
                {
                    "label": label,
                    "scientific_name": row.get("scientific_name"),
                    "score": score,
                    "start_time": start_t,
                    "end_time": end_t,
                }
            )
        return records

    if isinstance(raw_preds, np.ndarray):
        return []

    for item in raw_preds:
        if isinstance(item, dict):
            label = str(
                item.get("species_name")
                or item.get("label")
                or item.get("species")
                or ""
            )
            score = float(item.get("confidence", item.get("score", 0.0)))
            start_t = float(item.get("start_time", item.get("start", 0.0)))
            end_t = float(item.get("end_time", item.get("end", start_t + 3.0)))
            records.append(
                {
                    "label": label,
                    "scientific_name": item.get("scientific_name"),
                    "score": score,
                    "start_time": start_t,
                    "end_time": end_t,
                }
            )
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            label = str(item[0])
            score = float(item[1])
            start_t = float(item[2]) if len(item) > 2 else 0.0
            end_t = float(item[3]) if len(item) > 3 else start_t + 3.0
            records.append(
                {
                    "label": label,
                    "scientific_name": None,
                    "score": score,
                    "start_time": start_t,
                    "end_time": end_t,
                }
            )
        else:
            label = str(
                getattr(item, "species_name", "")
                or getattr(item, "label", "")
                or ""
            )
            score = float(getattr(item, "score", getattr(item, "confidence", 0.0)))
            start_t = float(getattr(item, "start_time", getattr(item, "start", getattr(item, "time", 0.0))))
            if hasattr(item, "end_time"):
                end_t = float(getattr(item, "end_time"))
            elif hasattr(item, "end"):
                end_t = float(getattr(item, "end"))
            elif hasattr(item, "duration"):
                end_t = start_t + float(getattr(item, "duration"))
            else:
                end_t = start_t + 3.0
            records.append(
                {
                    "label": label,
                    "scientific_name": getattr(item, "scientific_name", None),
                    "score": score,
                    "start_time": start_t,
                    "end_time": end_t,
                }
            )

    return records


def _run_birdnet_predict(
    model: Any,
    audio: np.ndarray,
    fs: int,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    week: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Invoke BirdNET V3.0 prediction with optional geo-filtering and path fallback."""
    if not hasattr(model, "predict"):
        return []

    geo_kwargs: Dict[str, Any] = {}
    if lat is not None and lon is not None:
        geo_kwargs["lat"] = float(lat)
        geo_kwargs["lon"] = float(lon)
    if week is not None:
        geo_kwargs["week"] = int(week)

    raw_preds: Any = None
    try:
        try:
            raw_preds = model.predict(audio, fs=fs, **geo_kwargs)
        except TypeError:
            raw_preds = model.predict(audio, fs=fs)
    except (TypeError, ValueError):
        tmp_path: Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name
            sf.write(tmp_path, audio, fs)
            try:
                raw_preds = model.predict(tmp_path, **geo_kwargs)
            except TypeError:
                raw_preds = model.predict(tmp_path)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

    return _normalize_birdnet_predictions(raw_preds)


def load_custom_embeddings(custom_dir: Path = Path("data/custom_species")) -> Dict[str, Dict[str, np.ndarray]]:
    embeddings: Dict[str, Dict[str, np.ndarray]] = {}
    if not custom_dir.exists() or birdnet is None:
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
                encoding = _encode_audio_birdnet(load_custom_embeddings._model, audio, fs)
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
    if not custom_embeddings or birdnet is None:
        return None
    if not hasattr(match_custom_species, "_model"):
        match_custom_species._model = birdnet.load("acoustic", "3.0", "onnx")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    encoding = _encode_audio_birdnet(match_custom_species._model, audio, fs)
    norm_enc = np.linalg.norm(encoding)
    if norm_enc > 0:
        encoding = encoding / norm_enc
    best_match: Optional[Tuple[str, float]] = None
    for species_name, data in custom_embeddings.items():
        emb = data["embedding"]
        emb_norm = np.linalg.norm(emb)
        if emb_norm > 0:
            cos_sim = float(np.dot(encoding, emb) / (norm_enc * emb_norm))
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
        "common_name": species_name.replace("_", " ").title(),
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
        if birdnet is None:
            raise RuntimeError("birdnet package is not installed.")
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
        confidence_threshold: float = 0.5,
    ) -> List[Dict[str, Any]]:
        """Run multi-taxa + threat detection on audio."""
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        detections: List[Dict[str, Any]] = []
        try:
            model = self._get_birdnet_model("acoustic")
            detections = _run_birdnet_predict(
                model,
                audio,
                fs,
                lat=lat,
                lon=lon,
                week=week,
            )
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

        redlist = self._get_redlist()

        for det in detections:
            try:
                raw_label = det.get("label", "")
                label_lower = raw_label.lower()
                score = float(det.get("score", 0.0))
                start_time = float(det.get("start_time", 0.0))
                end_time = float(det.get("end_time", start_time + 3.0))
                if score < confidence_threshold:
                    continue

                parsed_sci, parsed_common = _split_birdnet_label(raw_label)
                sci_name = det.get("scientific_name") or parsed_sci or raw_label
                common_name = parsed_common if parsed_common else (raw_label.title() if raw_label else "Unknown")

                is_threat = any(threat_kw in label_lower for threat_kw in threat_keywords)
                taxon_class = "THREAT" if is_threat else "AVES"
                event_type = "threat" if is_threat else "endangered_species"

                for keyword, cls in class_map.items():
                    if keyword in label_lower:
                        taxon_class = cls
                        break

                red_entry = None
                if sci_name and not is_threat:
                    sci_norm = sci_name.lower().strip().replace(" ", "_")
                    red_entry = check_species(sci_norm, redlist)

                if red_entry is not None:
                    iucn_category = red_entry["category"]
                    taxon_class = red_entry["taxon_class"]
                    if not parsed_common or parsed_common.lower() == parsed_sci.lower():
                        common_name = red_entry["scientific_name"].replace("_", " ").title()
                else:
                    iucn_category = "-" if is_threat else "DD"

                if red_entry is not None and red_entry["is_threatened"]:
                    event_type = "endangered_species"
                elif is_threat:
                    event_type = "threat"

                event = {
                    "common_name": common_name,
                    "scientific_name": red_entry["scientific_name"] if red_entry else str(sci_name),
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
            for start in range(0, max(1, len(audio) - chunk_size + 1), chunk_size):
                chunk = audio[start : start + chunk_size]
                if len(chunk) < chunk_size // 2:
                    continue
                custom_match = match_custom_species(chunk, fs, custom_emb)
                if custom_match is not None:
                    sci_name = custom_match["scientific_name"]
                    red_entry = check_species(sci_name, redlist)
                    if red_entry:
                        custom_match["iucn_category"] = red_entry["category"]
                        custom_match["is_threatened"] = red_entry["is_threatened"]
                    else:
                        custom_match["iucn_category"] = "DD"
                        custom_match["is_threatened"] = False
                    custom_match["start_time"] = round(start / fs, 4)
                    custom_match["end_time"] = round(min(len(audio), start + chunk_size) / fs, 4)
                    custom_match["common_name"] = (
                        red_entry["scientific_name"].replace("_", " ").title()
                        if red_entry
                        else custom_match["common_name"]
                    )
                    custom_match["scientific_name"] = sci_name
                    custom_match["taxon_class"] = red_entry["taxon_class"] if red_entry else "AVES"
                    custom_match["event_type"] = "endangered_species"
                    events.append(custom_match)

        return events

    def detect_from_wav(
        self,
        wav_path: Path,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
        week: Optional[int] = None,
        confidence_threshold: float = 0.5,
    ) -> List[Dict[str, Any]]:
        audio, fs = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        return self.detect(
            audio,
            fs,
            lat=lat,
            lon=lon,
            week=week,
            confidence_threshold=confidence_threshold,
        )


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
    normalized = scientific_name.lower().strip().replace(" ", "_")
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
    speed = get_sound_speed(medium)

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
# Taxon Filter Helper
# ---------------------------------------------------------------------------


def filter_events_by_taxon(
    events: List[Dict[str, Any]],
    taxon_filters: Optional[Dict[str, bool]] = None,
) -> List[Dict[str, Any]]:
    """Filter detection events using UI taxon toggle flags."""
    if not taxon_filters:
        return events

    normalized_filters = {k.upper(): v for k, v in taxon_filters.items()}
    filtered: List[Dict[str, Any]] = []
    for ev in events:
        taxon = str(ev.get("taxon_class", "")).upper()
        ev_type = str(ev.get("event_type", "")).lower()
        if taxon == "THREAT" or ev_type == "threat":
            if normalized_filters.get("THREATS", True):
                filtered.append(ev)
        elif taxon in {"ACTINOPTERYGII", "CHONDRICHTHYES", "FISH"}:
            if normalized_filters.get("FISH", True):
                filtered.append(ev)
        else:
            if normalized_filters.get(taxon, True):
                filtered.append(ev)
    return filtered


# ---------------------------------------------------------------------------
# Unified Pipeline
# ---------------------------------------------------------------------------


def run_pipeline(
    wav_path: Path,
    data_dir: Path = Path("data"),
    medium: str = "air",
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    week: Optional[int] = None,
    confidence_threshold: float = 0.5,
    taxon_filters: Optional[Dict[str, bool]] = None,
) -> Dict[str, Any]:
    """Unified pipeline: auto-detects 1-channel vs multi-channel WAV input,
    runs multi-taxa + threat detection, localizes each slice independently
    with its taxon bandpass filter and medium sound speed, updates the Kalman
    tracker, and returns structured results.
    """
    detector = MultiTaxaDetector(data_dir=data_dir)
    raw_audio, fs = sf.read(str(wav_path), dtype="float32")

    if raw_audio.ndim == 1:
        n_channels = 1
        channel_arrays = [raw_audio]
        mono_audio = raw_audio
    else:
        n_channels = raw_audio.shape[1]
        channel_arrays = [raw_audio[:, c] for c in range(n_channels)]
        mono_audio = raw_audio.mean(axis=1)

    events = detector.detect(
        mono_audio,
        fs,
        lat=lat,
        lon=lon,
        week=week,
        confidence_threshold=confidence_threshold,
    )
    events = filter_events_by_taxon(events, taxon_filters)
    trackers: Dict[str, AngularKalmanTracker] = {}

    for event in events:
        taxon_class = event["taxon_class"]
        win_start = max(0, int(event["start_time"] * fs) - int(0.05 * fs))
        win_end = min(len(mono_audio), int(event["end_time"] * fs) + int(0.05 * fs))
        if win_end <= win_start:
            win_start = 0
            win_end = len(mono_audio)
        slice_audio = mono_audio[win_start:win_end]

        if n_channels < 2:
            prox = estimate_mono_proximity(slice_audio, fs, taxon_class)
            event["proximity"] = prox["proximity"]
            event["drr_db"] = prox["drr_db"]
            event["rolloff_freq"] = prox["rolloff_freq"]
            event["localization_method"] = "mono_proximity"
            event["bearing"] = None
            event["distance"] = None
        else:
            slice_channels = [
                ch[win_start:win_end] for ch in channel_arrays[: len(SENSOR_POSITIONS)]
            ]
            loc = localize_tdoa(slice_channels, fs, taxon_class, medium=medium)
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
            smoothed = trackers[species_key].update(event["bearing"])
            event["smoothed_bearing"] = smoothed

        event["bearing_error"] = None
        event["distance_error"] = None

    return {
        "events": events,
        "trackers": {
            k: {"estimate": v.estimate, "initialized": v.initialized}
            for k, v in trackers.items()
        },
        "pipeline_params": {
            "medium": medium,
            "speed_of_sound": get_sound_speed(medium),
            "fs": fs,
            "n_channels": n_channels,
        },
    }
Executing test suite
