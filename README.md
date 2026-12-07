```markdown
# Flight Log Copilot

A dashboard and chat agent for exploring a fleet of PX4 drone logs. Ask something like "which flight had the worst vibration?" and the agent finds the flight, opens it, jumps to the right moment and plots the relevant signals.

It runs on 51 public flights from 23 flight controllers, pulled from [PX4 Flight Review](https://review.px4.io).

![dashboard](docs/screenshot.png)

## Why I built this

Robotics teams record far more logs than anyone reads. A log usually gets opened only after a crash, one flight at a time. I wanted to process every flight once so you can ask questions about the whole fleet: which flights look off, whether a problem is new, whether it has happened on another airframe.

The approach comes from my cancer genomics research, where non-negative matrix factorisation (NMF) breaks each tumour's mutations into a mix of a few recurring processes. Drone telemetry has the same shape. Each 2-second window is a set of non-negative numbers such as vibration, tracking error, motor load, battery sag and GPS accuracy. Across a fleet, those windows break down into a few recurring patterns, like frame vibration, poor GPS or aggressive flying.

## What it does

- **Fleet view:** lists every flight with its hardware, firmware, events and worst anomaly score.
- **Flight view:** shows the flight path with events marked, the anomaly score and signature mix over time, PX4 warnings, and zoomable plots of every signal.
- **Event explanations:** for each event, shows which channels moved, compared with the flight's normal and the fleet's normal. It also shows nearby PX4 messages and similar events on other drones.
- **Chat:** an agent that queries the analysis engine and controls the dashboard (opens flights, zooms to events, plots signals).

Example: ask "What's the most severe event in the fleet?" It finds flight 3097aaa3 losing every satellite in Position mode, right when PX4 logged `Failsafe: blind land`.

## How it works

1. **Extract:** parse each ULog file with `pyulog`. Skip flights with less than 60 seconds airborne.
2. **Window:** cut each flight into 2-second windows with 46 channels across 7 subsystems.
3. **Signatures:** fit NMF across the fleet. The number of signatures is chosen by bootstrap stability.
4. **Detect:** compute a robust per-channel z-score against the flight's own baseline, smooth it, and threshold it so 1% of fleet windows alarm.
5. **Explain:** rank the top channels for each event and add the signature shift, nearby log messages and similar events across the fleet.

## Benchmark

Real logs have no labels, so I injected five kinds of fault into clean flights and tested four detectors. Each detector was scored only on flights it hadn't been fit on (5-fold, split by flight).

| | NMF | **Per-channel z** | Isolation Forest | PCA |
|---|---|---|---|---|
| Mean AUC | 0.813 | **0.865** | 0.759 | 0.822 |
| Detection rate | 0.378 | **0.409** | 0.026 | 0.345 |
| Diagnosis accuracy | 0.690 | **0.746** | 0.669 | 0.672 |
| False alarms / hour | 8.7 | 9.0 | **2.5** | 7.8 |

The simplest detector won, so it raises the alarms in the app. NMF was more useful for describing flights than for catching faults.

Limitations: injected faults are cleaner than real ones, 51 flights is a small fleet, and about 9 false alarms per hour is too many for production use.

## Stack

- **Engine:** Python with numpy, scikit-learn, pyulog and FastAPI.
- **App:** Next.js 16 and React 19, with recharts for the plots.
- **Agent:** Vercel AI SDK, running OpenAI, Claude or a local Ollama model.

## Running it

You need Python 3.10+ and Node 20+.

```bash
pip install -r engine/requirements.txt
cd engine && python fleet.py fetch && cd ..   # downloads ~2 GB of logs (~15 min)

npm install
cp .env.example .env.local    # set OPENAI_API_KEY or ANTHROPIC_API_KEY, or use Ollama
npm run engine                # terminal 1
npm run dev                   # terminal 2 → http://localhost:3000
```

### Deploying to Vercel

The deployment is two Vercel projects:

- **Engine.** Run `bash scripts/deploy-engine.sh`. It bundles the engine code, the extracted flight data and the prebuilt index into the `flight-log-engine` project. The data isn't in git, so it's deployed from a machine that has fetched it. Re-run the script only when the Python changes.
- **Website.** This repo, imported as a Next.js project. Set `FLIGHT_ENGINE_URL` to the engine's URL, and set `OPENAI_API_KEY` (or `ANTHROPIC_API_KEY`) to enable the chat. Without the key, the dashboard still works and the chat says it isn't configured.

## Data and privacy

All logs are public PX4 Flight Review uploads. The repo stores only flight IDs, and each flight links back to its source page. The extractor never reads GPS latitude or longitude, so paths are drawn only in each flight's local frame.
```