# RoyalUr Cheat Detection

Statistical cheat detection, behavioral analysis, and gameplay metrics pipeline for the [Royal Game of Ur](https://royalur.net).

This repository contains an end-to-end analytical framework to detect automated players (bots) and assist tools by analyzing public match histories, per-move equity swings, timing quantization tightness, decision speeds, game phase dynamics, and move-choice error distribution shapes.

---

## 🎯 Overview & Key Findings

1. **Luck vs Skill**: `mean_roll_delta` (luck metric) is uncorrelated with player rating ($r \approx 0.01$). Luck dominates single-game win/loss outcomes far more than pre-game rating gap or accuracy.
2. **Accuracy Signal**: `mean_move_delta` (accuracy loss) correlates strongly with rating ($r \approx -0.30$ to $-0.50$). An always-optimal solved bot is detected in **5–8 games** via a rating-conditioned z-test.
3. **Partial Cheat Blind Spot**: Single-signal accuracy detection loses power rapidly when a cheater trims errors by 10–20% (alpha = 0.8–0.9), staying statistically hidden over normal game horizons.
4. **Timing Quantization Tightness**: Automated/scripted input drivers leave severe timing quantization signatures. Real human players cluster around $0.530 \pm 0.029$ tightness, while automated bots score between $0.170$ and $0.470$ ($z \approx -6\sigma$ to $-13\sigma$).
5. **Sequential Quantization Detector**: A lower-tail sequential monitoring window on quantization tightness flags scripted input automation with $\sim 99\%$ power within 3 games while controlling account-level false positive rates ($\alpha \le 0.001$).
6. **Move-Choice Error Shape**: Solved lookup table replays reveal that disguised partial bots exhibit an unnaturally lumpy residual shape (high proportion of solved-optimal moves mixed with occasional severe errors) compared to human error distributions.

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or higher
- [royalur-python](https://github.com/RosetteGames/royalur-python) for official solved table replays and game rules.

### Installation

1. Clone this repository:
   ```bash
   git clone https://github.com/your-username/royalur-cheat-detection.git
   cd royalur-cheat-detection
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -e .
   ```

4. Configure your API key:
   ```bash
   cp .env.example .env
   # Edit .env and insert your ROYALUR_API_KEY
   ```

---

## 📁 Repository Structure

```
royalur-cheat-detection/
├── src/
│   ├── api_client.py                     # API client wrapper with exponential backoff & rate limiting
│   ├── fetch_data.py                     # Paginating game history fetcher (caches to raw JSONL)
│   ├── build_dataset.py                  # Parquet dataset compiler (player-game granularity)
│   ├── game_cache.py                     # DuckDB-backed game cache manager (data/royalur.duckdb)
│   ├── viz_common.py                     # Matplotlib / Seaborn visualization helpers & captions
│   ├── analyze.py                        # Core distributions & accuracy leaderboard
│   ├── analyze_luck_vs_skill.py          # Win-rate heatmaps & luck vs skill deciles
│   ├── detect_perfect_player.py          # Solved-optimal bot power test (Item 1)
│   ├── detect_partial_cheater.py          # Partial cheater Monte Carlo power test (Item 2)
│   ├── extract_timing_baseline.py        # Move decision time & quantization extractor
│   ├── analyze_timing.py                 # Timing speed & consistency analysis
│   ├── detect_joint_signal.py            # Combined accuracy + timing CV test (Item 4)
│   ├── analyze_quantization.py           # Timing quantization tightness analysis (Item 5-9)
│   ├── detect_joint_quantization.py      # Accuracy + tightness joint detector (Item 7-9)
│   ├── extract_crossgame_consistency.py  # Within-player baseline extractor (Item 10)
│   ├── analyze_crossgame_consistency.py  # Cross-game variance decomposition
│   ├── extract_phase_data.py             # Early/mid/late game phase move extractor (Item 11)
│   ├── analyze_phase.py                  # Phase occupancy & forced pass rate analysis
│   ├── engineer_features.py              # Sequence features (capture rate, extra turn rate)
│   ├── analyze_engineered_features.py    # Feature correlation & bot loss-aversion check
│   ├── engineer_risk_feature.py          # Geometry-free hazard table & risk exposure
│   ├── analyze_risk_feature.py           # Risk score vs captured rate evaluation
│   ├── detect_sequential_quantization.py # Sequential window quantization detector (Item 14-15)
│   ├── expand_timing_baseline.py         # Expanded 5,450 player-game timing baseline
│   ├── extract_move_error_features.py    # Replay engine & solved table error shape scorer
│   ├── analyze_move_error_shape.py       # Error residual distribution shape analysis (Item 16-17)
│   └── confirmed_cheaters.py             # Registry of confirmed non-human accounts (excluded from human baselines)
├── tests/                                # Unit & integration test suite
├── notebooks/                            # Interactive PMD notebooks (see below)
│   ├── paddy_handoff.pmd                 # Developer-facing handoff & summary
│   ├── 02_game_phase_dynamics.pmd        # Early/mid/late-game structural analysis
│   ├── 03_risk_and_loss_aversion.pmd     # Hazard table & loss-aversion fingerprints
│   └── 04_confirmed_cheater_case_study.pmd  # Externally-confirmed cheater account profile
├── NOTES.md                              # Chronological research log & detailed technical notes
└── pyproject.toml                        # Build configuration & dependencies
```

### Browsing the notebooks

All `.pmd` notebooks live under [`notebooks/`](notebooks/). Each is a
self-contained, re-runnable notebook — narrative, code, and results in one
plain-text document. To read one without executing anything, open it directly
(it's valid Markdown). To recompute every number and chart from the
underlying data, run from the repo root:

```bash
pmd run notebooks/paddy_handoff.pmd --fresh   # or any notebooks/*.pmd
pmd render notebooks/paddy_handoff.pmd --to html --out output/paddy_handoff.html
```

Or launch the interactive workbench to browse and re-run cells in the browser:

```bash
pmd workbench notebooks
```

---

## 📊 Data Pipeline Workflow

1. **Fetch Match History**:
   ```bash
   python src/fetch_data.py
   ```
   Paginates ranked games via `/api/v1/games` and saves raw JSON records to `data/raw/`.

2. **Build Parquet Dataset**:
   ```bash
   python src/build_dataset.py
   ```
   Generates `data/games.parquet` with per-player-game metrics.

3. **Extract & Cache Timing / Replay Data**:
   ```bash
   python src/expand_timing_baseline.py
   python src/extract_move_error_features.py
   ```
   Caches full move sequences and solved-table evaluations in `data/royalur.duckdb`.

4. **Run Analysis & Generate Charts**:
   ```bash
   python src/analyze.py
   python src/detect_sequential_quantization.py
   python src/analyze_move_error_shape.py
   ```
   Plots are rendered to `output/*.png`.

---

## 🎨 Visualization Standards

All visualization scripts follow strict dataviz standards enforced via `src/viz_common.py`:
- **Descriptive Titles**: Titles describe the exact variables plotted, free of subjective claims.
- **Two-Part Captions**: Each chart includes a muted *"How to read"* explanation and a bold, dynamically computed *"Takeaway"* caption.
- **Accessible Palettes**: Fixed color mappings (Finkel = Blue, Blitz = Orange, Masters = Aqua) with high-contrast diverging scales.

---

## 🧪 Running Tests

```bash
pytest
```

---

## 📜 Documentation & References

- See [`NOTES.md`](NOTES.md) for the complete step-by-step progress history, empirical benchmarks, and developer handoff details.
- See [`notebooks/`](notebooks/) — [`paddy_handoff.pmd`](notebooks/paddy_handoff.pmd), [`02_game_phase_dynamics.pmd`](notebooks/02_game_phase_dynamics.pmd), [`03_risk_and_loss_aversion.pmd`](notebooks/03_risk_and_loss_aversion.pmd), and [`04_confirmed_cheater_case_study.pmd`](notebooks/04_confirmed_cheater_case_study.pmd) — for interactive, re-runnable notebook evaluation.

---

## ⚖️ License

Distributed under the MIT License.
