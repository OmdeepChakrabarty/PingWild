"""Interactive Streamlit + Plotly Radar UI for the Multi-Taxa Detector."""

import math
from pathlib import Path

import numpy as np
import soundfile as sf
import streamlit as st
import plotly.graph_objects as go

from engine import (
    AngularKalmanTracker,
    MultiTaxaDetector,
    estimate_mono_proximity,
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

run_button = st.sidebar.button("Run Detection", type="primary")


# ---------------------------------------------------------------------------
# Main View
# ---------------------------------------------------------------------------

st.title("Multi-Taxa Acoustic Endangered Species Detector & Conservation Radar")
st.markdown(
    "Detect endangered species and anthropogenic threats from acoustic recordings, "
    "then localize them on a virtual 4-sensor radar array."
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
                name="THREAT",
                marker=dict(size=20, symbol="x", color="black"),
            )
        )

    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 60]),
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
# Execution
# ---------------------------------------------------------------------------

if run_button:
    with st.spinner("Running detection and localization..."):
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

        # Localize the primary target
        loc = localize_tdoa(channels, FS, taxon)

        # Build estimated event
        est_event = {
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
        }

        # Kalman tracker update
        tracker = AngularKalmanTracker()
        smoothed = tracker.update(loc["bearing"])
        est_event["smoothed_bearing"] = smoothed

        # Threat event
        threat_events = []
        if inject_threat:
            th_loc = localize_tdoa(channels, FS, "THREAT")
            threat_events.append({
                "bearing": th_loc["bearing"],
                "distance": th_loc["distance"],
            })

        # Compute errors
        tb = true_bearing(tx, ty)
        td = true_distance(tx, ty)
        b_err = bearing_error(loc["bearing"], tb)
        d_err = abs(loc["distance"] - td)

        # Display radar
        col1, col2 = st.columns([2, 1])
        with col1:
            fig = build_radar_figure(
                SENSOR_POSITIONS,
                true_targets,
                [est_event],
                threat_events,
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Localization Metrics")
            st.metric("True Bearing", f"{tb:.1f}°")
            st.metric("Est. Bearing", f"{loc['bearing']:.1f}°")
            st.metric("Bearing Error", f"{b_err:.3f}°")
            st.metric("True Distance", f"{td:.2f} m")
            st.metric("Est. Distance", f"{loc['distance']:.2f} m")
            st.metric("Distance Error", f"{d_err:.3f} m")
            st.metric("Smoothed Bearing (Kalman)", f"{smoothed:.2f}°")

        # Detection table
        st.subheader("Detection Table")
        import pandas as pd
        df = pd.DataFrame([
            {
                "Common Name": est_event["common_name"],
                "Taxon Class": est_event["taxon_class"],
                "IUCN": est_event["iucn_category"],
                "Event Type": est_event["event_type"],
                "Confidence": est_event["confidence"],
                "Bearing (°)": round(loc["bearing"], 2),
                "Distance (m)": round(loc["distance"], 2),
                "Bearing Err (°)": round(b_err, 3),
                "Dist Err (m)": round(d_err, 3),
            }
        ])
        for th in threat_events:
            df = pd.concat([df, pd.DataFrame([{
                "Common Name": "Chainsaw/Gunshot",
                "Taxon Class": "THREAT",
                "IUCN": "-",
                "Event Type": "threat",
                "Confidence": 0.9,
                "Bearing (°)": round(th["bearing"], 2),
                "Distance (m)": round(th["distance"], 2),
                "Bearing Err (°)": "-",
                "Dist Err (m)": "-",
            }])], ignore_index=True)
        st.dataframe(df, use_container_width=True)

        # Mono proximity demo
        st.subheader("Mono Proximity Estimate")
        mono_result = estimate_mono_proximity(call_sig, FS, taxon)
        st.write(f"Proximity: **{mono_result['proximity']}**")
        st.write(f"DRR: {mono_result['drr_db']:.2f} dB, Roll-off: {mono_result['rolloff_freq']:.0f} Hz")

else:
    st.info("Configure settings in the sidebar and click 'Run Detection' to start.")