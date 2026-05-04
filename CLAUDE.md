# CLAUDE.md — Seismic Interpretation Agent

This file provides Claude Code with all context needed to understand, run, extend,
and debug the Seismic Interpretation Agent. Read this before touching any code.

---

## Project Overview

This is an **agentic AI system** that autonomously interprets 3D seismic volumes
and well log data to identify and rank drillable hydrocarbon prospects. It runs
entirely in Python — no Petrel or other GUI software is required.

The agent ingests raw SEG-Y seismic data and LAS well logs, runs a multi-phase
geophysical interpretation pipeline, quantifies uncertainty at every step, and
produces a ranked prospect inventory with supporting maps and a written report.
Human review is triggered only when uncertainty exceeds a defined threshold.

**Primary goal:** Given a 3D seismic volume and well data, identify and rank
drillable prospects with volumetric estimates and geological risk assessments.

---

## Repository Structure

```
seismic_agent/
│
├── CLAUDE.md                    ← you are here
├── main.py                      ← entry point; run this to start the agent
├── config.yaml                  ← all project parameters (paths, thresholds, etc.)
├── requirements.txt             ← Python dependencies
│
├── agent/
│   ├── core.py                  ← main agent loop (LLM + tool orchestration)
│   ├── state.py                 ← InterpretationState class; tracks all results
│   ├── planner.py               ← decides next action based on current state
│   └── reporter.py              ← LLM-powered report generation (Claude API)
│
├── tools/
│   ├── ingest.py                ← SEG-Y + LAS reading, header audit, QC
│   ├── preprocess.py            ← noise attenuation, bandpass, deconvolution
│   ├── well_tie.py              ← synthetic seismogram, wavelet extraction, xcorr
│   ├── horizon_pick.py          ← CNN-based horizon tracker (seed-and-propagate)
│   ├── fault_detect.py          ← FaultSeg3D wrapper + fault classification
│   ├── attributes.py            ← amplitude, coherence, sweetness, curvature
│   ├── avo.py                   ← angle stacks, AVO intercept/gradient, DHI detection
│   ├── volumetrics.py           ← Monte Carlo STOIIP/GIIP estimation
│   └── visualize.py             ← maps, cross-sections, 3D surfaces (matplotlib/pyvista)
│
├── models/
│   ├── faultseg3d/              ← pre-trained FaultSeg3D weights (.pth)
│   ├── horizon_tracker/         ← pre-trained horizon CNN weights (.pth)
│   └── facies_classifier/       ← pre-trained seismic facies model weights (.pth)
│
├── data/
│   ├── seismic/                 ← input SEG-Y files go here
│   ├── wells/                   ← input LAS files + headers.csv go here
│   └── outputs/                 ← all agent results written here
│
└── dashboard/
    ├── app.py                   ← Streamlit review dashboard for human QC
    └── components/              ← reusable dashboard UI components
```

---

## How to Run

### Minimum requirements
- Python 3.10+
- CUDA-capable GPU (8GB+ VRAM recommended for FaultSeg3D and horizon tracker)
- 32GB RAM minimum; 64GB recommended for large surveys
- ~50GB free disk space per survey

### Setup

```bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate          # Linux/Mac
venv\Scripts\activate             # Windows

# Install dependencies
pip install -r requirements.txt

# Download pre-trained model weights
python scripts/download_models.py

# Set your Anthropic API key (required for LLM reasoning and report generation)
export ANTHROPIC_API_KEY=your_key_here
```

### Configure the project

Edit `config.yaml` before running. The critical fields are:

```yaml
goal: "identify drillable hydrocarbon prospects"

data:
  seismic_file: "data/seismic/survey_3d.segy"
  well_files:
    - "data/wells/well_A.las"
    - "data/wells/well_B.las"
    - "data/wells/well_C.las"
  well_headers: "data/wells/headers.csv"

interpretation:
  target_formation: "Upper Cretaceous sands"
  depth_range_ms: [1500, 3000]       # TWT window of interest
  uncertainty_threshold: 0.70        # escalate to human above this score
  min_prospect_area_km2: 0.5         # ignore smaller closures

llm:
  model: "claude-sonnet-4-6"
  max_tokens: 4096

output:
  dir: "data/outputs/"
  formats: ["tif", "segy", "csv", "pdf"]  # output map formats
```

### Run the agent

```bash
python main.py
```

The agent runs all phases automatically. When it needs human input (uncertainty
escalations), it pauses and launches the review dashboard:

```bash
# Dashboard also launchable independently to review completed runs
streamlit run dashboard/app.py -- --state data/outputs/latest/state.json
```

---

## Agent Phases

The agent executes these phases in order. Each phase checks its own output
quality before proceeding. If quality is below threshold, it retries with
adjusted parameters before escalating.

| Phase | Description | Key Tools |
|-------|-------------|-----------|
| 0 | Project init, state setup | `state.py` |
| 1 | Data ingestion & QC | `ingest.py` |
| 2 | Preprocessing (noise, decon) | `preprocess.py` |
| 3 | Well-to-seismic tie | `well_tie.py` |
| 4 | Horizon picking | `horizon_pick.py` |
| 5 | Fault detection & classification | `fault_detect.py` |
| 6 | Seismic attribute extraction | `attributes.py` |
| 7 | AVO analysis & DHI detection | `avo.py` |
| 8 | Closure & volumetric estimation | `volumetrics.py` |
| 9 | Prospect ranking & report | `reporter.py` |

---

## Key Design Decisions

**Why pure Python, not Petrel:**
Petrel is not required. All geophysical processing, interpretation, and
visualization runs in Python. Outputs can be exported to Petrel-compatible
formats (IRAP grids, SEG-Y) at the end if needed for delivery, but the agent
never opens or controls any GUI application.

**Why Claude API for reasoning:**
The LLM (Claude) is used for three specific tasks only: (1) deciding the next
action based on current state, (2) evaluating result quality and framing
uncertainty, and (3) writing the final interpretive report. It does NOT run
numerical algorithms — those are all pure Python/PyTorch. Keep this separation
clean.

**Uncertainty-first design:**
Every tool function must return both a result and an uncertainty score (0–1).
The agent uses this score to decide whether to accept, retry, or escalate.
Never silently accept a low-quality result. If a tool doesn't return uncertainty,
fix the tool — don't work around it.

**Stateful interpretation:**
The `InterpretationState` object in `state.py` is the single source of truth.
All tools read from and write to this object. Never pass raw data between tools
directly — always go through state. This makes the workflow auditable and
resumable if interrupted.

**Human-in-the-loop, not human-out-of-the-loop:**
The agent is designed to escalate, not guess, when uncertain. The
`uncertainty_threshold` in config controls this. Default is 0.70 — meaning
if the agent's confidence in a result is below 70%, it flags for human review
rather than proceeding autonomously.

---

## Input Data Requirements

### SEG-Y seismic file
- Format: SEG-Y Rev 1 or Rev 2
- Must have correct inline/crossline byte locations in trace headers
  (default: bytes 189/193 per SEG-Y standard; configure in `config.yaml` if different)
- Coordinate scalar must be set in trace header byte 71
- Preferred: pre-stack time migrated (PSTM) or pre-stack depth migrated (PSDM)
- Minimum recommended: post-stack time migrated

### LAS well files
- Format: LAS 2.0 or 3.0
- Required curves: GR (gamma ray), DT (sonic), RHOB (bulk density)
- Strongly recommended: RT (deep resistivity), NPHI (neutron porosity)
- Depth reference: MD (measured depth); deviation survey required for deviated wells

### Well headers CSV
Required columns:
```
well_name, x_coordinate, y_coordinate, kb_elevation_m,
total_depth_m, crs_epsg
```
Optional but important columns:
```
checkshot_file, formation_tops_file, deviation_survey_file
```

---

## Output Files

All outputs written to `data/outputs/{run_timestamp}/`:

```
outputs/
├── report/
│   ├── prospect_evaluation_report.pdf   ← main deliverable
│   ├── executive_summary.pdf
│   └── risk_register.csv
│
├── maps/                                ← all as GeoTIFF + CSV
│   ├── time_structure_top_[formation].tif
│   ├── fault_map.tif
│   ├── amplitude_map.tif
│   ├── avo_class_map.tif
│   ├── confidence_map.tif
│   └── prospect_outlines.shp
│
├── volumes/                             ← SEG-Y format
│   ├── fault_probability.segy
│   ├── acoustic_impedance.segy
│   └── coherence.segy
│
├── well_ties/
│   ├── {well_name}_synthetic.las
│   └── tie_quality_summary.csv
│
└── agent_log/
    ├── state.json                       ← full interpretation state (resumable)
    ├── decisions_log.json               ← every agent decision with reasoning
    ├── uncertainty_flags.json           ← escalations and their resolutions
    └── pipeline_metrics.json           ← runtime, QC scores, model versions
```

---

## Adding a New Tool

When adding a new geophysical processing step:

1. Create the function in the appropriate file under `tools/`
2. It **must** return a result object with both `result` and `uncertainty` fields:

```python
# tools/my_new_tool.py

def run_my_analysis(state: InterpretationState, params: dict) -> dict:
    """
    One-line description of what this does geophysically.

    Args:
        state: current interpretation state (read inputs from here)
        params: tool-specific parameters from config

    Returns:
        dict with keys:
            result        - the actual computed output
            uncertainty   - float 0-1 (0=certain, 1=completely uncertain)
            summary       - one-sentence human-readable description of result
            quality_score - float 0-1 for QC logging
    """
    # ... implementation ...

    return {
        "result": output,
        "uncertainty": 0.15,
        "summary": "Computed X across Y% of survey area with mean quality Z",
        "quality_score": 0.88
    }
```

3. Register the tool in `agent/core.py` in the `TOOL_REGISTRY` dict
4. Add tool parameters to `config.yaml` under the tool name
5. Update `agent/planner.py` so the agent knows when to call it
6. Add a unit test in `tests/tools/test_my_new_tool.py`

---

## Common Issues & Fixes

**SEG-Y reads wrong geometry (traces out of order)**
```yaml
# config.yaml — override default byte locations
seismic:
  inline_byte: 9       # try 9, 189, 17
  crossline_byte: 21   # try 21, 193, 13
```

**GPU out of memory on FaultSeg3D**
```yaml
# config.yaml — process in sub-volumes
fault_detection:
  chunk_size_inlines: 64    # reduce from default 128
  overlap_inlines: 16
```

**Well tie correlation below 0.5**
Check these in order:
1. Is the depth-to-time conversion correct? Verify checkshot coverage.
2. Is the sonic log in μs/ft (not μs/m)? Check `DT` curve units in LAS header.
3. Try phase rotation: set `well_tie.phase_search: true` in config to scan 0–360°.
4. If still failing, flag the well and continue — the agent will note reduced
   calibration confidence in the report.

**Agent loops on the same phase repeatedly**
The agent retries a phase up to `max_retries` (default: 3) before escalating.
If it's stuck in a loop, check `agent_log/decisions_log.json` for the reasoning.
Most common cause: quality threshold set too high for data quality available.
Adjust `interpretation.phase_quality_threshold` in config (default: 0.65).

**Streamlit dashboard won't load large volumes**
The dashboard loads downsampled versions of seismic volumes for display.
If it's slow, reduce `dashboard.display_decimation_factor` in config (default: 4,
meaning every 4th inline/crossline is loaded for display).

---

## Testing

```bash
# Run all tests
pytest tests/

# Run with a small synthetic dataset (fast, no GPU needed)
pytest tests/ --dataset synthetic

# Run a specific tool test
pytest tests/tools/test_fault_detect.py -v

# Full integration test (requires GPU + sample data in data/test/)
pytest tests/integration/ -v
```

Synthetic test datasets (small SEG-Y + LAS files) are in `data/test/`. These
are sufficient for testing all tool functions without real survey data.

---

## Dependencies

Core scientific stack:
- `segyio` — SEG-Y I/O
- `lasio`, `welly` — well log I/O
- `numpy`, `scipy` — numerical computing
- `pytorch` — deep learning (fault detection, horizon picking)
- `bruges` — rock physics, wavelet tools, seismic attributes
- `segysak` — SEG-Y processing utilities
- `devito` — finite-difference seismic modeling (FWI, migration)
- `geopandas`, `rasterio` — spatial data and map export
- `pyvista` — 3D visualization
- `matplotlib`, `plotly` — 2D visualization and maps

Agent framework:
- `anthropic` — Claude API (LLM core)
- `langgraph` — agent loop orchestration

Dashboard:
- `streamlit` — human review UI

See `requirements.txt` for pinned versions.

---

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `ANTHROPIC_API_KEY` | Yes | Claude API key for LLM reasoning and report generation |
| `CUDA_VISIBLE_DEVICES` | No | GPU device index (default: 0) |
| `SEISMIC_AGENT_LOG_LEVEL` | No | Logging verbosity: DEBUG, INFO, WARNING (default: INFO) |
| `SEISMIC_AGENT_CACHE_DIR` | No | Cache directory for intermediate results (default: `.cache/`) |

---

## Contact & Ownership

For questions about the geophysical methodology, contact the geophysics team.
For questions about the agent framework and Python code, contact the AI engineering team.
