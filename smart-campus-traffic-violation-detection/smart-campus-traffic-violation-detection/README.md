# Smart Campus Traffic Violation Detection

A computer-vision system that watches campus road video and automatically
flags two of the most common two-wheeler violations — **helmetless riding**
and **triple riding** — logging every incident with a captured frame so
campus security can review the evidence instead of scrubbing through hours
of CCTV footage.

Built by **Gautham Krishna S** (final-year B.Tech CSE, SRM Institute of
Science and Technology) — June 2026.
Portfolio: [gaaautams.github.io](https://gaaautams.github.io) ·
GitHub: [github.com/gaaautams](https://github.com/gaaautams)

> **Honest note on this codebase:** the original project files were lost.
> This repository is a clean recreation of the project — same problem,
> architecture, and approach (YOLO detection + rule-based violation logic +
> frame-capture logging), rewritten from scratch. It is fully runnable:
> the synthetic demo and test suite work with no GPU, no model weights, and
> no video file, and the real pipeline runs on any video/webcam once
> dependencies and weights are in place. No accuracy metrics are claimed
> here, because the original trained model and evaluation data were lost
> with the files.

---

## Problem

Campus security teams cannot manually monitor every camera feed for traffic
violations. Helmetless riding and triple riding are frequent, visible, and
safety-critical, which makes them good candidates for automated detection:
the system watches the feed, and humans only review flagged incidents with
photographic evidence attached.

## Features

- **YOLO object detection** (Ultralytics/PyTorch) for people, motorcycles,
  and — with suitable weights — helmets.
- **Model-agnostic rules engine** that turns raw detections into violations:
  - *Helmetless riding* — a rider with an explicit "no helmet" detection at
    the head, or no helmet detected in the head region.
  - *Triple riding* — three or more riders associated with one motorcycle.
- **Rider–motorcycle association** via bounding-box overlap and geometry,
  so pedestrians standing near a bike are not counted as riders.
- **Incident de-duplication** with a cooldown window: one incident seen in
  50 consecutive frames becomes one log entry, not fifty.
- **Evidence logging** — every violation saves an annotated captured frame
  plus a row in `violations.csv` and a record in `violations.jsonl`.
- **Run reports** — `summary.json` / `summary.txt` with frames processed,
  detection counts, and violations by type.
- **Graceful fallbacks** — missing weights, missing libraries, or an
  unopenable video produce clear, actionable errors, never raw stack traces.
- **Synthetic demo mode** — scripted scenes run through the entire pipeline
  (rules → tracking → logging → reports) with zero setup.
- **Test suite** covering the rules engine, tracker, logger, demo, and
  detector error handling — all runnable without a GPU.

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| Object detection | YOLO via Ultralytics (PyTorch) |
| Video I/O & annotation | OpenCV |
| Rules engine, logging, reports | Pure Python standard library |
| Tests | `unittest` (standard library) |

## Architecture

```mermaid
flowchart LR
    A[Video file / webcam] --> B[OpenCV frame capture]
    B --> C[YOLO detector<br/>person · motorcycle · helmet]
    C --> D[Rules engine<br/>rider association<br/>helmetless · triple riding]
    D --> E[Violation tracker<br/>cooldown de-duplication]
    E --> F[Logger<br/>annotated frame capture<br/>violations.csv · violations.jsonl]
    F --> G[Run report<br/>summary.json · summary.txt]
    H[Synthetic demo<br/>scripted detections] -.-> D
```

```
campus video ──► frame capture ──► YOLO detection ──► rules engine
                                                          │
                              ┌───────────────────────────┘
                              ▼
                     cooldown tracker ──► evidence logger ──► reports
                     (one log per        (frame + CSV/JSONL)  (JSON + text)
                      incident)
```

The key design decision is the split between **detection** and **judgement**:
the detector only answers "what objects are where?", while
`src/violations.py` decides "is this a violation?" using plain geometry.
That makes the safety-critical logic unit-testable without a model, and lets
the detector be swapped (stock weights, custom weights, synthetic scenes)
without touching the rules.

### How the rules work

1. **Association** — a person counts as a rider of a motorcycle when their
   bounding box overlaps the bike's box sufficiently, or their centre falls
   inside the expanded bike box with their lower body reaching it. Each
   person is assigned to at most one bike (best overlap wins).
2. **Triple riding** — a bike with ≥ 3 associated riders.
3. **Helmetless riding** — for each rider, the head region (top 30% of the
   rider's box) is checked for a helmet detection; an explicit
   `no_helmet` detection there, or the absence of any helmet, raises a
   violation.
4. **De-duplication** — repeat violations of the same type in the same area
   within the cooldown window (default 5 s) are suppressed.

These are heuristics over detector output, not proof: occlusion, camera
angle, and detector errors can produce false positives. That is exactly why
every log entry carries a captured frame for human review before any action
is taken.

## Project Structure

```
smart-campus-traffic-violation-detection/
├── main.py                  # CLI entry point (argparse, options below)
├── requirements.txt
├── README.md
├── src/
│   ├── __init__.py
│   ├── config.py            # All tunable thresholds & label sets
│   ├── detections.py        # Detection / Violation data types
│   ├── detector.py          # YOLO backend + synthetic detector + fallbacks
│   ├── violations.py        # Rules engine + cooldown tracker
│   ├── logger.py            # Frame capture + CSV/JSONL logging
│   ├── report.py            # Run summary (JSON + text)
│   └── pipeline.py          # Video processing + synthetic demo
├── tests/
│   ├── test_violations.py   # Rules-engine tests (no GPU/weights needed)
│   └── test_pipeline.py     # Demo, logger, report, fallback tests
├── models/                  # Place custom .pt weights here
└── outputs/                 # Generated logs, frames, reports (gitignored)
```

## Setup

```bash
git clone <this-repo>
cd smart-campus-traffic-violation-detection
python -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install -r requirements.txt
```

Requirements: Python 3.10+. A GPU is optional — YOLO nano models run on CPU
for offline clip processing; use `--frame-skip` on slower machines.

> The demo and tests need **none** of the dependencies — they run on the
> Python standard library alone.

## Usage

### 1. Synthetic demo (zero setup)

```bash
python main.py --demo
```

Runs scripted scenes (compliant rider → helmetless rider → triple riding →
pedestrian) through the full pipeline and writes logs/reports to `outputs/`.

### 2. Process a video file

```bash
python main.py --source campus_gate.mp4 --model yolov8n.pt
```

### 3. Webcam with live preview

```bash
python main.py --source 0 --model models/helmet_yolo.pt --show
```

### CLI options

| Option | Default | Meaning |
|---|---|---|
| `--source` | `0` | Video file path or webcam index |
| `--model` | `yolov8n.pt` | Stock model name or path to custom weights |
| `--output-dir` | `outputs` | Where logs, frames, and reports go |
| `--conf` | `0.35` | Detection confidence threshold |
| `--device` | auto | `cpu`, `cuda:0`, `mps`, … |
| `--cooldown` | `5.0` | Seconds before the same violation re-logs |
| `--max-frames` | — | Stop after N processed frames |
| `--frame-skip` | `0` | Process 1 of every N+1 frames |
| `--show` | off | Live annotated preview (press `q` to quit) |
| `--no-helmet-check` | off | Triple-riding detection only |
| `--demo` | off | Synthetic demo mode |
| `--demo-frames` | `120` | Frames to simulate in demo mode |

### Outputs

```
outputs/
├── violations.csv      # one row per incident (spreadsheet-friendly)
├── violations.jsonl    # one JSON record per incident
├── frames/             # annotated evidence frames (JPG)
├── summary.json        # machine-readable run report
└── summary.txt         # human-readable run report
```

## About the Model & Helmet Detection

Stock COCO-pretrained YOLO weights (`yolov8n.pt`, etc.) detect `person` and
`motorcycle` but have **no helmet class**. With stock weights this system
therefore:

- ✅ detects **triple riding** fully;
- ⚠️ automatically **disables helmetless checks** and prints a warning,
  rather than flagging every rider.

To enable helmetless detection, supply weights trained with helmet classes
(e.g. `helmet` / `no_helmet`) via `--model models/your_weights.pt`. The
label sets the rules engine recognises are configurable in `src/config.py`,
so custom class names can be mapped without code changes elsewhere.

Training such a model (the original project approach): collect campus-road
frames, label `person`, `motorcycle`, `helmet`, `no_helmet`, fine-tune a
YOLO nano/small model with Ultralytics, and evaluate on a held-out split
before trusting the helmet rule in production.

## Testing

```bash
python -m unittest discover -s tests -v
```

Covers: compliant vs helmetless riders, explicit `no_helmet` labels,
pedestrian exclusion, low-confidence filtering, two-vs-three rider boundary,
bystander exclusion, tracker cooldown, end-to-end synthetic demo with
CSV/JSONL/report verification, logger behaviour without frames, and clear
errors for missing weights.

## Limitations & Responsible Use

- Heuristic rules over detector output can false-positive (occlusion, odd
  camera angles, missed helmet detections). **Always human-review the
  captured frame** before acting on a log entry.
- No number-plate recognition or identity tracking is included; the system
  flags incidents, it does not identify people.
- Camera placement matters: a side/oblique view of a single lane works far
  better than a high, wide shot of a junction.
- If deployed on real campus footage, follow your institution's CCTV/privacy
  policy for retention and access to captured frames.

## Possible Extensions

- Object tracking (e.g. ByteTrack via Ultralytics) for per-vehicle incident
  identity instead of grid-cell cooldowns.
- Number-plate OCR on flagged frames for enforcement workflows.
- A small dashboard over `violations.jsonl` (counts by gate/hour/type).
- Edge deployment (ONNX/TensorRT export) for camera-side inference.

---

*Recreated June-2026 project — see the honest note at the top. Questions:
via [gaaautams.github.io](https://gaaautams.github.io).*
