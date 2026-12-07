# Flight Log Copilot

**Find and explain what went wrong across a drone fleet, by asking.**

Flight Log Copilot is a fleet-level analysis tool for real PX4 flight logs:

- It cuts every airborne second into 46 telemetry channels.
- It flags sustained anomalies per flight.
- It explains each anomaly through the channels, the autopilot's own warnings, and *telemetry signatures* learned across the fleet.
- A chat agent answers questions by calling the analysis engine and drives the dashboard as it goes: it opens flights, zooms to events and plots the right signals.

It runs on 51 public flights from 23 different flight controllers, downloaded from [PX4 Flight Review](https://review.px4.io).

![dashboard](docs/screenshot.png)

## Why I built it

Robotics teams sit on mountains of logs, and most of them are never looked at unless something crashes. The questions people actually ask are fleet-level:

- Which flights look wrong?
- Is this vibration problem new?
- Have we seen this before on another airframe?

Answering them means going through logs one by one in a plot viewer. This project is my attempt at the layer above: index every flight once, then make the whole fleet searchable and explainable.

The core method comes from my genomics work. In cancer genomics, *mutational signatures* are found by non-negative matrix factorisation (NMF) of mutation counts across many tumours. Each tumour is explained as a non-negative mix of a few recurring processes, such as defective DNA repair, smoking or UV light. I have used that approach to score homologous-recombination deficiency.

Telemetry has the same shape. Each 2-second window is a non-negative vector: vibration band power, tracking errors, motor load, battery sag, GNSS accuracy. A fleet's windows decompose into a few recurring "processes", for example:

- low-frequency yaw vibration
- high-frequency frame vibration
- GNSS degradation
- battery load
- aggressive manoeuvring

These signatures give a vocabulary for what a flight was doing and how one drone differs from another.

## What it does

| | |
|---|---|
| **Fleet** | Every flight with hardware, firmware, airborne time, events and worst score. Events by subsystem. |
| **Flight** | Local-frame path with events marked, anomaly score over time, signature mix over time, events, PX4's own warnings, and every signal group, zoomable. |
| **Event explanation** | Top channels with their value during the event against the same flight's typical value and the fleet's typical value; signature shift; PX4 messages logged nearby; similar events on other drones. |
| **Signatures** | The K NMF signatures, their channel weights, and how K was chosen. |
| **Benchmark** | The fault-injection evaluation below, live from `engine/results/benchmark.json`. |
| **Copilot** | Chat agent with 9 server tools (fleet summary, flight search, event search, explain, similar events, signal statistics, signatures, benchmark) and 5 client tools that drive the UI (open flight, focus event, set time window, show signals, switch view). Answers render as cards with charts. |

Example questions:

- *"What is the most severe event in the fleet, and what probably caused it?"* The agent finds flight 3097aaa3 losing every satellite in Position mode. PX4 logged `Failsafe: blind land` in the same seconds.
- *"Show me vibration events and find similar ones on other drones."*
- *"Which flight's battery sagged the most? Plot the battery for it."*

## Method

1. **Extract** (`engine/ulog_extract.py`). Parse ULog with `pyulog` into a standard set of topics: IMU, attitude and setpoints, position and setpoints, motors, battery, GNSS quality, EKF test ratios, land detector, vehicle status. The extractor also keeps PX4 log messages at WARNING level and above. Logs with less than 60 s airborne or an IMU below 90 Hz are rejected.
2. **Window** (`engine/features.py`). 2 s windows with a 1 s hop, airborne only, with 3 s trimmed at take-off and landing. Each window gets 46 non-negative channels in 7 subsystems:
   - vibration: accel/gyro RMS in 5 frequency bands
   - attitude: angle and rate tracking error
   - position: position and velocity tracking error
   - motion
   - propulsion: thrust, motor imbalance, activity, saturation
   - power: current, and voltage sag from a per-flight fit V ≈ a + b·t + c·I
   - navigation: GNSS accuracy, satellites, GNSS data dropouts, EKF test ratios
3. **Signatures** (`engine/signatures.py`). Channels are scaled by the fleet 95th percentile and log1p-transformed. NMF is fit on all windows. K is chosen by bootstrap stability, using the method common in mutational-signature work: refit on resampled data, match signatures by cosine with the Hungarian algorithm, and keep the largest K whose worst match is ≥ 0.85. Each window's exposures are then refit with NNLS.
4. **Detect** (`engine/detect.py`). For each channel:
   - compute a robust z-score against the same flight's median and MAD, with fleet-level floors on the MAD;
   - apply a 5-window rolling median, because a fault lasts and a mode-switch spike does not;
   - rescale so every channel alarms equally often.

   The threshold is set so 1% of fleet windows exceed it. Consecutive windows above it merge into events.
5. **Explain** (`engine/engine.py`). For each event: top channels with flight and fleet context, the signature shift, nearby PX4 messages, and cosine similarity of event profiles across the fleet.

## Benchmark

Real logs have no labels, so I injected faults into clean flights and asked each detector to find them. The faults were injected into the raw sensor and actuator streams *before* feature extraction, so the windowing sees them the way it would see a real fault. There were five kinds:

- prop damage (added vibration at blade-pass frequency)
- motor degradation (one motor working harder)
- GNSS degradation (accuracy loss and satellite drop)
- battery sag
- control oscillation (added attitude oscillation)

Evaluation used 5-fold leave-flights-out, so detectors are fit on other flights only.

| Fault (window AUC) | NMF signatures | **Per-channel z** | Isolation Forest | PCA residual |
|---|---|---|---|---|
| prop_damage | 0.739 | 0.860 | 0.846 | **0.871** |
| motor_degradation | 0.634 | **0.694** | 0.578 | 0.628 |
| gnss_degradation | 0.940 | **0.975** | 0.847 | 0.950 |
| battery_sag | **0.916** | 0.904 | 0.774 | 0.762 |
| control_oscillation | 0.836 | 0.895 | 0.750 | **0.898** |
| **Mean AUC** | 0.813 | **0.865** | 0.759 | 0.822 |
| Detection rate (event overlaps fault) | 0.378 | **0.409** | 0.026 | 0.345 |
| Diagnosis accuracy (right subsystem) | 0.690 | **0.746** | 0.669 | 0.672 |
| False alarms per clean flight hour | 8.7 | 9.0 | **2.5** | 7.8 |

**The simple per-channel detector won.** It has the best mean AUC, the best detection rate and the best diagnosis, so it raises the alarms in the app. The NMF signatures were better only on battery sag. They also proved more useful for description than for detection: what regime a flight was in, how two drones differ, and which recurring process an event pulled away from.

I kept the honest result rather than tune NMF until it looked best.

Limitations:

- Injected faults are cleaner than real ones. Real faults also change the controller's response, which a post-hoc injection cannot do.
- Motor degradation is subtle at the injected severities, and every method finds it hard.
- 51 flights is small. The fleet spans many airframes, so "normal" is broad.
- Roughly 9 alarms per flight hour is still too many for production. A real deployment would calibrate per airframe once there are enough flights of each.

## Architecture

```
PX4 Flight Review ──► fleet.py fetch ──► data/flights/*.npz (standardised topics, no GPS coordinates)
                                               │
                         features ─ signatures ─ detect ─ engine  (Python, FastAPI :8002)
                                               │
                         Next.js 16 ── /api/engine/* proxy ── dashboard (React 19, recharts)
                                    └─ /api/chat ── Vercel AI SDK agent ── server tools → engine
                                                                        └─ client tools → dashboard
```

- `engine/`: Python analysis engine with numpy, scipy, scikit-learn, pyulog and FastAPI.
- `app/api/chat/route.ts`: the agent (`streamText` with tools, up to 8 steps). Server tools call the engine and return compact summaries for the model, while the UI cards fetch the full data themselves. Client tools have no `execute`: the browser runs them against the dashboard state and returns the result, so the agent can see what changed.
- `components/`: the dashboard, the charts, and the chat with tool cards.
- The model is Claude via `ANTHROPIC_API_KEY`, or any local Ollama model (default `qwen3-flight`, a qwen3:4b build in `ollama/Modelfile`).

**Privacy:** the extractor never reads GPS latitude and longitude. Paths are drawn in each flight's local frame only.

## Running it

Requirements: Python 3.10+, Node 20+.

```bash
# 1. engine + data (~15 min, downloads ~2 GB of logs and keeps ~60 MB of extracted features)
pip install -r engine/requirements.txt
cd engine
python fleet.py fetch          # flights listed in fleet_manifest.json -> data/flights/
python benchmark.py            # optional: re-run the evaluation (~10 min)
python -m pytest -q            # unit tests (synthetic flights, no data needed)
cd ..

# 2. app
npm install
cp .env.example .env.local     # choose a model (below)
npm run engine                 # terminal 1: FastAPI on :8002 (first start builds the index, ~4 min)
npm run dev                    # terminal 2: http://localhost:3000
```

Models, set in `.env.local`:

- **Claude:** set `ANTHROPIC_API_KEY`. The default model is `anthropic/claude-sonnet-5-5`.
- **Local:** `ollama pull qwen3:4b && ollama create qwen3-flight -f ollama/Modelfile`, then leave `ANTHROPIC_API_KEY` unset. Any tool-calling Ollama model works through `COPILOT_MODEL=ollama/<name>`.

`python fleet.py select` rebuilds the manifest from the Flight Review browse API. It looks for quadrotors on firmware v1.14 or later, 2–15 min flights in assisted modes, and at most 5 flights per hardware type. Because the public uploads keep changing, it will produce a different fleet.

## Data

All logs are public uploads to PX4 Flight Review. Only IDs are committed (`engine/fleet_manifest.json`); the logs are downloaded from the source. Each flight in the app links back to its Flight Review page.
