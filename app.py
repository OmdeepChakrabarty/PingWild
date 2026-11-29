"""Interactive Streamlit + Plotly Radar UI for the Multi-Taxa Detector."""

import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st
import plotly.graph_objects as go

from engine import (
    AngularKalmanTracker,
    MultiTaxaDetector,
    estimate_mono_proximity,
    filter_events_by_taxon,
    get_sound_speed,
    localize_tdoa,
    simulate_sensor_array,
    SENSOR_POSITIONS,
    ARRAY_CENTER,
)

FS = 16000
DURATION = 2.0

st.set_page_config(
    page_title="Multi-Taxa Conservation Radar",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_detector() -> MultiTaxaDetector:
    """Lazy-initialize and cache the MultiTaxaDetector across UI reruns."""
    return MultiTaxaDetector(
        data_dir=Path("data"),
        custom_species_dir=Path("data/custom_species"),
    )


def get_tracker(key: str) -> AngularKalmanTracker:
    """Retrieve or create a persistent AngularKalmanTracker in session state."""
    if "kalman_trackers" not in st.session_state:
        st.session_state["kalman_trackers"] = {}
    trackers: Dict[str, AngularKalmanTracker] = st.session_state["kalman_trackers"]
    if key not in trackers:
        trackers[key] = AngularKalmanTracker(process_noise=0.1, measurement_noise=1.0)
    return trackers[key]


# ---------------------------------------------------------------------------
# Synthetic Call Generators
# ---------------------------------------------------------------------------


def synth_mammal_call(fs: int = FS, duration: float = DURATION) -> np.ndarray:
    """Low-frequency mammal call at 350 Hz with harmonics."""
    t = np.arange(int(fs * duration)) / fs
    sig = 0.6 * np.sin(2 * np.pi * 350 * t)
    sig += 0.3 * np.sin(2 * np.pi * 700 * t)
    sig += 0.1 * np.sin(2 * np.pi * 1050 * t)
    # Amplitude modulation (call envelope)
    env = np.sin(2 * np.pi * 3 * t) ** 2
    return (sig * env).astype(np.float32)


def synth_bird_frog_call(fs: int = FS, duration: float = DURATION) -> np.ndarray:
    """Avian/amphibian call at 3.2 kHz with frequency sweep."""
    t = np.arange(int(fs * duration)) / fs
    freq = 3200 + 400 * np.sin(2 * np.pi * 5 * t)
    phase = 2 * np.pi * np.cumsum(freq) / fs
    sig = 0.5 * np.sin(phase)
    env = np.sin(2 * np.pi * 4 * t) ** 2
    return (sig * env).astype(np.float32)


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
    # Low-pass shaped noise for chainsaw
    from scipy.signal import butter, sosfilt
    sos = butter(4, 2000, btype="low", fs=fs, output="sos")
    noise = sosfilt(sos, noise)
    env = np.exp(-((t - 0.3) ** 2) / 0.02)  # burst envelope
    return (0.8 * noise * env).astype(np.float32)


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------

st.sidebar.title("Conservation Radar Settings")

mode = st.sidebar.radio(
    "Mode",
    ["Virtual 4-Sensor Conservation Radar", "Upload WAV Recording"],
)

medium = st.sidebar.radio(
    "Medium",
    ["Terrestrial Air (343 m/s)", "Marine Hydrophone (1480 m/s)"],
)
medium_key = "air" if "Air" in medium else "water"

lat = st.sidebar.number_input("Latitude (optional)", value=0.0, format="%.6f")
lon = st.sidebar.number_input("Longitude (optional)", value=0.0, format="%.6f")
use_gps = st.sidebar.checkbox("Use GPS geo-filter", value=False)
use_week = st.sidebar.checkbox("Filter by week of year", value=False) if use_gps else False
week_val = st.sidebar.slider("Week of year (1-52)", 1, 52, 20) if use_week else None

conf_threshold = st.sidebar.slider(
    "Detection confidence threshold",
    min_value=0.10,
    max_value=0.95,
    value=0.50,
    step=0.05,
)

st.sidebar.markdown("---")
st.sidebar.subheader("Taxon Filters")
taxon_filters = {
    "Aves": st.sidebar.checkbox("Aves (Birds)", value=True),
    "Mammalia": st.sidebar.checkbox("Mammalia", value=True),
    "Amphibia": st.sidebar.checkbox("Amphibia (Frogs)", value=True),
    "Insecta": st.sidebar.checkbox("Insecta", value=True),
    "Reptilia": st.sidebar.checkbox("Reptilia", value=True),
    "Fish": st.sidebar.checkbox("Fish", value=True),
    "Threats": st.sidebar.checkbox("Threats (gun/chainsaw)", value=True),
}

if mode == "Virtual 4-Sensor Conservation Radar":
    st.sidebar.markdown("---")
    st.sidebar.subheader("Virtual Target")
    target_bearing = st.sidebar.slider("Target compass bearing (deg)", 0, 360, 45)
    target_distance = st.sidebar.slider("Target distance (m)", 5, 100, 25)

    inject_threat = st.sidebar.checkbox("Inject chainsaw/gunshot threat", value=False)
    threat_bearing = st.sidebar.slider("Threat bearing (deg)", 0, 360, 200) if inject_threat else 200
    threat_distance = st.sidebar.slider("Threat distance (m)", 5, 100, 40) if inject_threat else 40

    noise_level = st.sidebar.slider("AWGN noise level", 0.0, 0.1, 0.0, step=0.01)

    st.sidebar.markdown("---")
    call_type = st.sidebar.selectbox(
        "Synthetic call type",
        ["Mammal (350 Hz)", "Bird/Frog (3.2 kHz)", "Insect (7.5 kHz)"],
    )
else:
    target_bearing = 45
    target_distance = 25
    inject_threat = False
    threat_bearing = 200
    threat_distance = 40
    noise_level = 0.0
    call_type = "Bird/Frog (3.2 kHz)"

st.sidebar.markdown("---")
if st.sidebar.button("Reset Kalman Tracker"):
    st.session_state["kalman_trackers"] = {}
    st.sidebar.success("Kalman trackers reset.")

run_button = st.sidebar.button("Run Detection", type="primary")


# ---------------------------------------------------------------------------
# Main View
# ---------------------------------------------------------------------------

st.title("Multi-Taxa Acoustic Endangered Species Detector & Conservation Radar")
st.markdown(
    "Detect endangered species and anthropogenic threats from acoustic recordings, "
    "then localize them on a virtual or recorded 4-sensor radar array."
)


def bearing_to_xy(bearing_deg: float, distance: float) -> tuple:
    rad = math.radians(bearing_deg)
    dx = distance * math.sin(rad)
    dy = distance * math.cos(rad)
    return ARRAY_CENTER[0] + dx, ARRAY_CENTER[1] + dy


def true_bearing(x: float, y: float) -> float:
    dx = x - ARRAY_CENTER[0]
    dy = y - ARRAY_CENTER[1]
    return math.degrees(math.atan2(dx, dy)) % 360.0


def true_distance(x: float, y: float) -> float:
    return math.hypot(x - ARRAY_CENTER[0], y - ARRAY_CENTER[1])


def bearing_error(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def build_radar_figure(
    sensor_positions,
    true_targets,
    estimated_events,
    threat_events,
    max_range: float = 60.0,
):
    """Build interactive Plotly polar radar figure."""
    fig = go.Figure()

    # Sensor ring (square perimeter)
    sx = list(sensor_positions[:, 0]) + [sensor_positions[0, 0]]
    sy = list(sensor_positions[:, 1]) + [sensor_positions[0, 1]]
    fig.add_trace(
        go.Scatterpolar(
            r=[true_distance(x, y) for x, y in zip(sx, sy)],
            theta=[true_bearing(x, y) for x, y in zip(sx, sy)],
            mode="lines+markers",
            name="Sensor Array",
            line=dict(color="gray", width=2, dash="dash"),
            marker=dict(size=10, symbol="square"),
        )
    )

    # True target pins
    for tgt in true_targets:
        x, y, label = tgt
        fig.add_trace(
            go.Scatterpolar(
                r=[true_distance(x, y)],
                theta=[true_bearing(x, y)],
                mode="markers",
                name=f"True: {label}",
                marker=dict(size=18, symbol="diamond", color="green"),
            )
        )

    # IUCN color map
    iucn_colors = {"CR": "darkred", "EN": "red", "VU": "orange", "NT": "yellow", "DD": "gray"}

    # Estimated animal pins
    for ev in estimated_events:
        color = iucn_colors.get(ev.get("iucn_category", "DD"), "blue")
        fig.add_trace(
            go.Scatterpolar(
                r=[ev.get("distance", 0)],
                theta=[ev.get("bearing", 0)],
                mode="markers+text",
                name=f"{ev.get('iucn_category', '?')} {ev.get('common_name', '?')}",
                text=[f"{ev.get('taxon_class', '?')[:3]}"],
                marker=dict(size=16, symbol="circle", color=color),
            )
        )

    # Threat pins
    for th in threat_events:
        fig.add_trace(
            go.Scatterpolar(
                r=[th.get("distance", 0)],
                theta=[th.get("bearing", 0)],
                mode="markers",
                name=th.get("common_name", "THREAT"),
                marker=dict(size=20, symbol="x", color="black"),
            )
        )

    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, max_range]),
            angularaxis=dict(
                direction="clockwise",
                rotation=90,
                tickvals=[0, 45, 90, 135, 180, 225, 270, 315],
                ticktext=["N", "NE", "E", "SE", "S", "SW", "W", "NW"],
            ),
        ),
        showlegend=True,
        title="Conservation Radar (0=North, clockwise)",
        height=700,
    )
    return fig


# ---------------------------------------------------------------------------
# Execution: Mode 1 — Virtual 4-Sensor Conservation Radar
# ---------------------------------------------------------------------------

if mode == "Virtual 4-Sensor Conservation Radar":
    if run_button:
        with st.spinner("Running simulation and TDOA localization..."):
            # Generate synthetic call
            if "Mammal" in call_type:
                call_sig = synth_mammal_call(FS)
                taxon = "MAMMALIA"
            elif "Insect" in call_type:
                call_sig = synth_insect_stridulation(FS)
                taxon = "INSECTA"
            else:
                call_sig = synth_bird_frog_call(FS)
                taxon = "AVES"

            # Add noise
            if noise_level > 0:
                call_sig = call_sig + noise_level * np.random.randn(len(call_sig)).astype(np.float32)

            # Compute true target position
            tx, ty = bearing_to_xy(target_bearing, target_distance)

            # Build audio slices and true positions
            slices = [call_sig]
            positions = [(tx, ty)]
            true_targets = [(tx, ty, call_type)]

            if inject_threat:
                threat_sig = synth_threat_noise(FS)
                thx, thy = bearing_to_xy(threat_bearing, threat_distance)
                slices.append(threat_sig)
                positions.append((thx, thy))
                true_targets.append((thx, thy, "Threat"))

            # Simulate 4-sensor array
            sim = simulate_sensor_array(
                slices,
                positions,
                fs=FS,
                sigma2_awgn=noise_level ** 2,
                medium=medium_key,
            )
            channels = sim["sensor_signals"]

            # Localize the primary target using selected medium sound speed
            loc = localize_tdoa(channels, FS, taxon, medium=medium_key)

            tracker = get_tracker(f"virtual_{taxon}")
            smoothed = tracker.update(loc["bearing"])

            raw_species_events = [
                {
                    "common_name": call_type,
                    "scientific_name": call_type,
                    "taxon_class": taxon,
                    "iucn_category": "EN",  # demo
                    "event_type": "endangered_species",
                    "confidence": 0.95,
                    "bearing": loc["bearing"],
                    "distance": loc["distance"],
                    "est_x": loc["est_x"],
                    "est_y": loc["est_y"],
                    "smoothed_bearing": smoothed,
                }
            ]
            filtered_species_events = filter_events_by_taxon(raw_species_events, taxon_filters)

            # Threat event
            raw_threat_events: List[Dict[str, Any]] = []
            if inject_threat:
                th_loc = localize_tdoa(channels, FS, "THREAT", medium=medium_key)
                th_tracker = get_tracker("virtual_THREAT")
                th_smoothed = th_tracker.update(th_loc["bearing"])
                raw_threat_events.append(
                    {
                        "common_name": "Chainsaw/Gunshot",
                        "scientific_name": "anthropogenic_threat",
                        "taxon_class": "THREAT",
                        "iucn_category": "-",
                        "event_type": "threat",
                        "confidence": 0.90,
                        "bearing": th_loc["bearing"],
                        "distance": th_loc["distance"],
                        "smoothed_bearing": th_smoothed,
                    }
                )
            filtered_threat_events = filter_events_by_taxon(raw_threat_events, taxon_filters)

            # Compute errors
            tb = true_bearing(tx, ty)
            td = true_distance(tx, ty)
            b_err = bearing_error(loc["bearing"], tb)
            d_err = abs(loc["distance"] - td)

            max_dist = max(
                60.0,
                td + 15.0,
                loc["distance"] + 15.0,
                max([t["distance"] + 15.0 for t in filtered_threat_events] + [0.0]),
                (threat_distance + 15.0) if inject_threat else 0.0,
            )

            # Display radar
            col1, col2 = st.columns([2, 1])
            with col1:
                fig = build_radar_figure(
                    SENSOR_POSITIONS,
                    true_targets,
                    filtered_species_events,
                    filtered_threat_events,
                    max_range=max_dist,
                )
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                st.subheader("Localization Metrics")
                st.caption(f"Medium: {medium_key} ({get_sound_speed(medium_key):.0f} m/s)")
                st.metric("True Bearing", f"{tb:.1f}°")
                st.metric("Est. Bearing", f"{loc['bearing']:.1f}°")
                st.metric("Bearing Error", f"{b_err:.3f}°")
                st.metric("True Distance", f"{td:.2f} m")
                st.metric("Est. Distance", f"{loc['distance']:.2f} m")
                st.metric("Distance Error", f"{d_err:.3f} m")
                st.metric("Smoothed Bearing (Kalman)", f"{smoothed:.2f}°")

            # Detection table
            st.subheader("Detection Table")
            rows: List[Dict[str, Any]] = []
            for ev in filtered_species_events:
                rows.append(
                    {
                        "Common Name": ev["common_name"],
                        "Taxon Class": ev["taxon_class"],
                        "IUCN": ev["iucn_category"],
                        "Event Type": ev["event_type"],
                        "Confidence": ev["confidence"],
                        "Bearing (°)": round(ev["bearing"], 2),
                        "Smoothed (°)": round(ev["smoothed_bearing"], 2),
                        "Distance (m)": round(ev["distance"], 2),
                        "Bearing Err (°)": round(b_err, 3),
                        "Dist Err (m)": round(d_err, 3),
                    }
                )
            for th in filtered_threat_events:
                rows.append(
                    {
                        "Common Name": th["common_name"],
                        "Taxon Class": "THREAT",
                        "IUCN": "-",
                        "Event Type": "threat",
                        "Confidence": th["confidence"],
                        "Bearing (°)": round(th["bearing"], 2),
                        "Smoothed (°)": round(th["smoothed_bearing"], 2),
                        "Distance (m)": round(th["distance"], 2),
                        "Bearing Err (°)": "-",
                        "Dist Err (m)": "-",
                    }
                )
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True)
            else:
                st.warning("All simulated events are hidden by the current sidebar Taxon Filters.")

            # Mono proximity demo
            st.subheader("Mono Proximity Estimate")
            mono_result = estimate_mono_proximity(call_sig, FS, taxon)
            st.write(f"Proximity: **{mono_result['proximity']}**")
            st.write(f"DRR: {mono_result['drr_db']:.2f} dB, Roll-off: {mono_result['rolloff_freq']:.0f} Hz")
    else:
        st.info("Configure settings in the sidebar and click 'Run Detection' to start.")


# ---------------------------------------------------------------------------
# Execution: Mode 2 — Upload WAV Recording
# ---------------------------------------------------------------------------

else:
    uploaded_file = st.file_uploader(
        "Upload a mono (1-channel) or multi-channel array WAV recording",
        type=["wav"],
    )

    if uploaded_file is not None:
        st.audio(uploaded_file, format="audio/wav")

    if run_button:
        if uploaded_file is None:
            st.warning("Please upload a .wav file before clicking 'Run Detection'.")
        else:
            with st.spinner("Running Multi-Taxa BirdNET detection and acoustic localization..."):
                uploaded_file.seek(0)
                raw_audio, fs = sf.read(uploaded_file, dtype="float32")

                if raw_audio.ndim == 1:
                    n_channels = 1
                    channel_arrays = [raw_audio]
                    mono_audio = raw_audio
                else:
                    n_channels = raw_audio.shape[1]
                    channel_arrays = [raw_audio[:, c] for c in range(n_channels)]
                    mono_audio = raw_audio.mean(axis=1)

                duration_sec = len(mono_audio) / float(fs)
                st.caption(
                    f"Recording info: **{n_channels} channel(s)** | "
                    f"**{fs} Hz** | **{duration_sec:.2f} s** | "
                    f"Medium: **{medium_key}** ({get_sound_speed(medium_key):.0f} m/s)"
                )

                detector = get_detector()
                active_lat: Optional[float] = float(lat) if use_gps else None
                active_lon: Optional[float] = float(lon) if use_gps else None

                try:
                    raw_events = detector.detect(
                        mono_audio,
                        int(fs),
                        lat=active_lat,
                        lon=active_lon,
                        week=week_val,
                        confidence_threshold=conf_threshold,
                    )
                except Exception as exc:
                    st.error(f"Detection failed: {exc}")
                    raw_events = []

                events = filter_events_by_taxon(raw_events, taxon_filters)

                if not events:
                    st.info(
                        "No species or threat detections matched your confidence threshold "
                        "and active taxon filters."
                    )
                elif n_channels >= 2:
                    species_radar_events: List[Dict[str, Any]] = []
                    threat_radar_events: List[Dict[str, Any]] = []
                    table_rows: List[Dict[str, Any]] = []

                    for ev in events:
                        taxon_class = ev["taxon_class"]
                        win_start = max(0, int(ev["start_time"] * fs) - int(0.05 * fs))
                        win_end = min(len(mono_audio), int(ev["end_time"] * fs) + int(0.05 * fs))
                        if win_end <= win_start:
                            win_start = 0
                            win_end = len(mono_audio)

                        slice_channels = [
                            ch[win_start:win_end]
                            for ch in channel_arrays[: len(SENSOR_POSITIONS)]
                        ]
                        loc = localize_tdoa(
                            slice_channels,
                            float(fs),
                            taxon_class,
                            medium=medium_key,
                        )
                        tracker = get_tracker(ev["scientific_name"])
                        smoothed = tracker.update(loc["bearing"])

                        ev["bearing"] = loc["bearing"]
                        ev["distance"] = loc["distance"]
                        ev["est_x"] = loc["est_x"]
                        ev["est_y"] = loc["est_y"]
                        ev["smoothed_bearing"] = smoothed

                        if ev["event_type"] == "threat" or taxon_class == "THREAT":
                            threat_radar_events.append(ev)
                        else:
                            species_radar_events.append(ev)

                        table_rows.append(
                            {
                                "Common Name": ev["common_name"],
                                "Scientific Name": ev["scientific_name"],
                                "Taxon Class": taxon_class,
                                "IUCN": ev["iucn_category"],
                                "Event Type": ev["event_type"],
                                "Confidence": ev["confidence"],
                                "Start (s)": ev["start_time"],
                                "End (s)": ev["end_time"],
                                "Bearing (°)": round(loc["bearing"], 2),
                                "Smoothed (°)": round(smoothed, 2),
                                "Distance (m)": round(loc["distance"], 2),
                            }
                        )

                    max_r = max(
                        [60.0]
                        + [e["distance"] + 15.0 for e in species_radar_events]
                        + [t["distance"] + 15.0 for t in threat_radar_events]
                    )
                    fig = build_radar_figure(
                        SENSOR_POSITIONS,
                        [],
                        species_radar_events,
                        threat_radar_events,
                        max_range=max_r,
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    st.subheader("Localized Detections")
                    st.dataframe(pd.DataFrame(table_rows), use_container_width=True)
                else:
                    st.info(
                        "Mono (1-channel) WAV detected: estimating range via Direct-to-Reverberant "
                        "Ratio (DRR) and spectral roll-off. Upload a 4-channel array WAV for 2D radar bearings."
                    )
                    mono_rows: List[Dict[str, Any]] = []
                    for ev in events:
                        taxon_class = ev["taxon_class"]
                        win_start = max(0, int(ev["start_time"] * fs) - int(0.05 * fs))
                        win_end = min(len(mono_audio), int(ev["end_time"] * fs) + int(0.05 * fs))
                        if win_end <= win_start:
                            win_start = 0
                            win_end = len(mono_audio)
                        slice_audio = mono_audio[win_start:win_end]
                        prox = estimate_mono_proximity(slice_audio, int(fs), taxon_class)
                        mono_rows.append(
                            {
                                "Common Name": ev["common_name"],
                                "Scientific Name": ev["scientific_name"],
                                "Taxon Class": taxon_class,
                                "IUCN": ev["iucn_category"],
                                "Event Type": ev["event_type"],
                                "Confidence": ev["confidence"],
                                "Start (s)": ev["start_time"],
                                "End (s)": ev["end_time"],
                                "Proximity": prox["proximity"],
                                "DRR (dB)": round(prox["drr_db"], 2),
                                "Roll-off (Hz)": round(prox["rolloff_freq"], 1),
                            }
                        )
                    st.subheader("Mono Detection & Proximity Table")
                    st.dataframe(pd.DataFrame(mono_rows), use_container_width=True)
    elif uploaded_file is None:
        st.info("Upload a WAV file above and click 'Run Detection' in the sidebar.")
