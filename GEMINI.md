# 🤖 PokerSense ML — Bluff Detection Module

This module is the "behavioral brain" of PokerSense AI. It focuses on detecting bluffing behavior by identifying inconsistencies between betting patterns, board texture, and player history.

## 🛠 Execution & Planning
Development follows a **Production-Grade Dynamic Execution System** defined in `PLAN.md`.
- **Atomic Tasks**: All work is broken into <60 min subtasks.
- **Logging & Tracking**: Every completed task is logged in `DEVELOPMENT_LOG.md`. Model training sessions include comprehensive experiment tracking (versioning, params, metrics).
- **Data Contracts**: Strict schemas are enforced between parsing, feature engineering, and training stages.
- **Validation**: Heuristic soft-labels are validated against ground-truth showdown data before model training.
- **Dependencies**: Tasks are strictly blocked by their `depends_on` requirements and `[BLOCKED BY VERIFICATION]` markers.

## 1. Methodology: Probabilistic Weak Supervision

Since real-world poker data lacks explicit "bluff" labels, this module uses a **Hybrid Heuristic-ML approach**:

1.  **Data Source**: Training relies on the **Zenodo Poker Hand Histories Dataset (2009-2023)**. This provides modern meta-game data (WSOP 2023, Pluribus AI) in the standardized **PHH (Poker Hand History)** format.
2.  **Heuristic Engine**: Generates **Probabilistic Labels** (0.0 to 1.0) using a weighted scoring system calibrated against data-derived boundary surfaces.
3.  **Hand Strength Proxy**: Uses **3D Range Modeling**. It calculates the mathematical probability that an opponent's range "missed" the board based on position, board texture, and **narrative consistency** (sequential bet sizing patterns).
4.  **Stability & Safety**: Employs robust Z-scoring, Laplace smoothing for sparse data, and stratified execution guardrails to ensure mathematical integrity across massive, heterogeneous datasets.
5.  **Machine Learning**: Uses **XGBoost** with weighted training samples, aligned with weighted evaluation metrics (F1/Precision/Recall).

## 2. Feature Set

The module analyzes four primary data streams:

*   **Betting Narrative**: Bet-to-pot ratios, raise frequencies, and sudden "bet spikes" on later streets.
*   **Opponent Profiling**: VPIP, PFR, and Aggression Factor pulled from the core SQL database.
*   **Board Texture**: Analysis of community cards (Wet vs. Dry, Paired, Flush-draw potential).
*   **Range Density**: The mathematical likelihood of a player holding a "Value" hand vs. "Air" based on their position and previous actions.

## 3. Tech Stack

| Component | Technology |
|-----------|------------|
| Core Engine | XGBoost (Gradient Boosting) |
| Data Processing | Pandas, NumPy |
| Preprocessing | Scikit-Learn |
| Serialization | Joblib |
| Environment | Python 3.12+ |

## 4. Training Roadmap

1.  **Phase 1: Ingestion**: Parse Zenodo PHH files and filter for NLHE hands.
2.  **Phase 2: Labeling**: Apply the range-based heuristic engine to generate soft targets.
3.  **Phase 3: Optimization**: Train XGBoost to minimize Log-Loss between behavioral features and heuristic labels.
4.  **Phase 4: Calibration**: Validate predictions against known showdown outcomes in the test set.
