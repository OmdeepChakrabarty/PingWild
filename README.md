<img width="480" height="270" alt="readme (1)" src="https://github.com/user-attachments/assets/ea67c30b-b93b-4942-9261-8c659e9620e4" />

# Multi-Taxa Acoustic Endangered Species Detector & Conservation Radar

A production-clean FastAPI + zero-build web application for detecting endangered species and anthropogenic threats from acoustic recordings, with TDOA-based localization on a virtual 4-sensor array.

## Files

| File | Purpose |
|------|---------|
| `requirements.txt` | Python dependencies |
| `engine.py` | All backend logic: Red List lookup, BirdNET classifier, few-shot matcher, GCC-PHAT TDOA localizer, Kalman tracker, array simulator, unified pipeline |
| `app.py` | FastAPI JSON/multipart API and static-file server |
| `static/index.html` | Neobrutalist semantic application shell |
| `static/styles.css` | Responsive Neobrutalism visual system |
| `static/app.js` | Mode handling, tables, API integration, and canvas radar |
| `test_engine.py` | Offline pytest verification suite |
| `README.md` | This file |

## Setup

```bash
pip install -r requirements.txt
```

## Run Tests

```bash
pytest -v
```

Tests cover:
- Taxon-bandpassed GCC-PHAT + TDOA localization across mammal (350 Hz), bird/frog (3.2 kHz), and insect (7.5 kHz) signals in multiple quadrants (including 359°/1° boundary), asserting bearing error < 1.0° and distance error < 0.5 m
- Angular Kalman tracker wrap-around smoothing (358° → 2°)
- Multi-taxa IUCN Red List parsing (AVES, MAMMALIA, AMPHIBIA, INSECTA, REPTILIA)
- Mono proximity estimation (DRR + spectral roll-off)

## Run the App

```bash
uvicorn app:app --reload
```

Open the URL shown in the terminal (default: http://localhost:8000).

### Sidebar Controls
- **Mode**: Virtual 4-Sensor Conservation Radar or Upload WAV Recording
- **Medium**: Terrestrial Air (343 m/s) or Marine Hydrophone (1480 m/s)
- **GPS**: optional lat/lon for BirdNET geo-filtering
- **Taxon Filters**: Aves, Mammalia, Amphibia, Insecta, Reptilia, Fish, Threats
- **Virtual target**: compass bearing (0–360°) and distance (5–100 m)
- **Threat injection**: toggle to add a simultaneous chainsaw/gunshot at a second angle
- **Noise slider**: AWGN level
- **Synthetic call type**: Mammal (350 Hz), Bird/Frog (3.2 kHz), Insect (7.5 kHz)

The app works offline immediately using built-in synthetic call generators.

## Custom Few-Shot Species

To add your own species for few-shot detection:

```bash
mkdir -p data/custom_species/Genus_species
# Place one or more .wav files of the species' calls in the folder
cp my_recordings/*.wav data/custom_species/Genus_species/
```

The engine computes mean 1280-d embeddings via `birdnet` model `encode()` and matches incoming audio via cosine similarity (threshold >= 0.78), cross-referencing the folder name against the IUCN Red List.

## Architecture

```
WAV input ──► MultiTaxaDetector (BirdNET V3.0 ONNX + few-shot)
                  │
                  ▼
           Structured events (species/threat, IUCN, confidence, time)
                  │
           ┌──────┴──────┐
           ▼             ▼
    4-channel WAV   1-channel mono
           │             │
           ▼             ▼
    GCC-PHAT TDOA   DRR proximity
    (taxon-bandpassed)  (Close/Mid/Far)
           │
           ▼
    AngularKalmanTracker (0°/360° wrap-around)
           │
           ▼
    HTML canvas polar radar + detection table
```

## Notes

- BirdNET model is lazy-loaded on first use and cached.
- The IUCN Red List CSV is downloaded once to `data/threatened_species.csv`.
- Zero runtime imports from any reference directory.
- Python 3.10+ required.
