# PokerSense ML — Dynamic Execution Plan (v2.0)

This is a **production-grade execution system**. It is designed to be executed step-by-step by an AI agent, dynamically expand as complexity is uncovered, and maintain strict synchronization with `DEVELOPMENT_LOG.md`.

---

## 🔄 System Rules & Workflows

### 1. Dynamic Task Expansion & Evolution
*   **Expansion:** Any task taking longer than 60 minutes or containing hidden complexity MUST be broken down into smaller subtasks.
*   **Plan Evolution:** Update this `PLAN.md` file immediately when architecture changes or assumptions are invalidated.
*   **State Tracking:** Keep all `status` fields strictly updated (`pending` ➡️ `in-progress` ➡️ `done`).

### 2. Execution Logging & Experiment Tracking
*   **Mandatory Logging:** Upon completion of *any* task, a corresponding entry MUST be written to `DEVELOPMENT_LOG.md`.
*   **Experiment Tracking Layer:** For every model training run (Phase 5), the log entry MUST include:
    *   `dataset_version`: Timestamp/Hash of the training CSV.
    *   `feature_version`: List of active features used.
    *   `parameters`: XGBoost hyper-parameters.
    *   `metrics`: LogLoss, MSE, and Ground-Truth Accuracy (from Phase 4).

### 3. Dependency & Verification Enforcement
*   **Strict Blocking:** A task cannot start unless `depends_on` tasks are `done`.
*   **Verification:** Tasks marked `[BLOCKED BY VERIFICATION]` require a successful validation script run before proceeding.

### 4. Anti-Hallucination & Failure Handling
*   **No Fabrication:** Do not assume dataset fields exist. Tag unknowns with `[ASSUMPTION]` or `[NEEDS VERIFICATION]`.
*   **Failure Handling Rules:**
    *   **Parsing Failure:** If a `.phh` file is corrupt or `pokerkit` fails, log the filename to `failed_parses.log`, increment a skip counter, and continue. Do NOT crash the pipeline.
    *   **Missing Fields:** If a required field (e.g., `bet_amount`) is missing in a row, drop the specific row, not the entire hand.
    *   **Schema Mismatch:** If incoming data violates the **Data Contract (Section 2)**, the pipeline must halt and raise a `ContractViolationError`.

---

## 1. System Overview

**Data Flow:** 
Raw PHH ➡️ **[Phase 1]** Parsed Actions ➡️ **[Phase 2]** Feature Vector ➡️ **[Phase 3]** Soft Labels ➡️ **[Phase 4]** Ground Truth Validation ➡️ **[Phase 5]** Iterative Model Training ➡️ **[Phase 6]** Inference API.

---

## 2. Data Contract Layer (Schemas)

### 2.1 Parsed Data Schema (Intermediate Parquet)
| Field | Type | Description |
| :--- | :--- | :--- |
| `hand_id` | String | Unique identifier (Filename + Hand Index) |
| `player_id` | String | Verified consistent identity |
| `street` | Int | 0:Pre, 1:Flop, 2:Turn, 3:River |
| `pot_before` | Float | Total chips in pot before the current action |
| `bet_amount` | Float | The value of the current aggressive action |
| `board_cards` | List[Str] | Public cards on the table (max 5) |
| `is_showdown` | Boolean | True if hand reached showdown |
| `hole_cards` | List[Str] | Revealed cards (if is_showdown=True), else Empty |

### 2.2 Feature Dataset Schema
| Field | Type | Formula / Source |
| :--- | :--- | :--- |
| `is_aggressive` | Bool | `action_type ∈ {BET, RAISE}` |
| `rel_bet_size` | Float | `bet_amount / pot_before` |
| `bet_spike` | Float | `bet_amount / prev_street_max_bet` |
| `dryness` | Float | Heuristic score (0.0 wet to 1.0 dry) |
| `vpip` | Float | Player lifetime VPIP |
| `pfr` | Float | Player lifetime PFR |
| [MODIFIED] `range_miss` | Float | `vpip * dryness * position_weight * action_consistency_factor` |
| [ADDED] `action_consistency_factor` | Float | `1.0 + α * narrative_break_score` |

[ADDED]
#### Narrative Definitions
*   `narrative_break_score = zscore(rel_bet_size | street) + zscore(bet_spike) - consistency_with_line`
*   `consistency_with_line = 1` if monotonic action sequence (e.g., bet-bet-bet), else `0`.
*   `α` (alpha): Scaling factor (initially 0.3).

### 2.3 Training Dataset Schema
| Field | Type | Description |
| :--- | :--- | :--- |
| `features` | Vector | All fields from 2.2 |
| `soft_label` | Float | Heuristic Bluff Probability (0.0 - 1.0) |
| `true_label` | Int | [Showdown Only] 1 if Bluff, 0 if Value (via Calibration) |
| `confidence_weight` | Float | 1.0 for high-signal, 0.3 for borderline |
| [ADDED] `sample_weight` | Float | Map directly to `confidence_weight` for training. |

---

## 3. Execution Plan

### Phase 1: Data Pipeline Initialization
*   **Task 1.1: Environment & Parser Setup** (`status: done`)
*   **Task 1.2: Cross-File Identity Verification** (`status: done`)
*   **Task 1.3: Batch Parsing & Feature Extraction**
    *   `status`: pending
    *   `priority`: high
    *   `depends_on`: [1.1, 1.2]
[ADDED]
    *   **Execution Guardrail:** Run on 1–5% stratified subset first.
    *   **Stratified Sampling:** Must include dataset source (ACPC, WSOP, HandHQ), stakes, showdown vs non-showdown, and street completeness.
    *   [ ] Subtask 1.3.1: Implement generator with `failed_parses.log` error handling.
    *   [ ] Subtask 1.3.2: Filter `variant = "NT"` and extract `is_showdown` / `hole_cards`.
    *   [ ] Subtask 1.3.3: Extract actions and board state per Data Contract 2.1.
    *   [ ] Subtask 1.3.4: **[BLOCKED BY VERIFICATION]** Validate across strata: pot_before monotonicity, valid street transitions, action sequence integrity.

[ADDED]
## Phase 1.5: Heuristic Design & Calibration
Purpose:
* Design heuristics based on observed dataset patterns
* **Analyze distribution of Hand Strength vs Aggression for Threshold Calibration**

[ ] Subtask: Analyze Joint Distributions
- `hand_strength` vs `aggression` (scatter/density)
- `bet_size` vs `outcome`
- `street` vs `bluff_frequency`

[ADDED]
[ ] Subtask: Numerical Boundary Extraction (v1)
- Bin (rel_bet_size × street)
- Compute `P(weak_hand | bin)`
- Use as `mismatch_score` surface (lookup table approach)

[ ] Subtask: Identify bluff-indicative patterns
- large bets on dry boards
- aggression on later streets
- inconsistent betting sequences

[ ] Subtask: Define initial heuristic components (no fixed weights yet)

### Phase 2: Feature Engineering
*   **Task 2.1: Opponent Profiling Aggregation**
*   **Task 2.2: Board Texture & Betting Features**
*   **Task 2.3: Range Density Estimation**
*   **Task 2.4: Temporal Feature Dependency**
    * Require: `previous_action_type`, `previous_bet_size`, `cumulative_bet_ratio`, `aggression_sequence_score`
[ADDED]
*   **Task 2.5: Data Leakage Guard**
    * [ ] Verify features use ONLY past/current info.
    * [ ] Ensure NO `hole_cards` or future street data in features.

### Phase 3: Heuristic Labeling Engine
[MODIFIED]
*   **Task 3.1: Construct the Weighted Scoring Labeler**
    * [MODIFIED] Replace rule-based logic with:
      `bluff_score = Σ (feature_i × weight_i)`
      `bluff_probability = sigmoid(bluff_score)`
    * [ ] Subtask 3.1.2: Normalize `rel_bet_size` to prevent stake-based bias.

### Phase 4: Ground Truth & Threshold Calibration
*   **Task 4.1: Showdown Accuracy & Calibration**
    * `status`: pending
    * `depends_on`: [3.1]
[MODIFIED]
    * `notes`: Compute **precision, recall, F1-score, and confusion matrix** for the bluff class.
    * [ ] Subtask 4.1.1: Filter for Showdown rows where `is_aggressive == True`.
    * [ ] Subtask 4.1.2: **[Threshold Calibration]** Determine `low_strength_threshold` and `high_strength_threshold` by optimizing F1-score.
[ADDED]
    * [ ] Subtask 4.1.3: **Weighted Evaluation Protocol.** 
        - Compute Precision, Recall, F1 with `sample_weight`.
        - Report unweighted PR curve on high-confidence subset (weight=1.0) as sanity check.
    * [ ] Subtask 4.1.4: Validation metric check. If weighted F1 < 0.4, halt and refine Task 3.1.

[ADDED]
## Statistical Stability Guardrails
* **Robust Z-Score:** Use `(x - median) / IQR` OR clip standard z-scores to `[-3, 3]`.
* **Binning Stability:** Enforce minimum bin size (≥ 50 samples). Use Laplace smoothing `P = (count + 1) / (total + 2)` or fallback to global estimate for sparse bins.

[ADDED]
## Heuristic Refinement Loop
[ ] Compare weighted metrics vs ground truth
[ ] Adjust weights based on validation metrics
[ ] Regenerate labels
[ ] Retrain model

### Phase 5: Model Training & Iterative Improvement
*   **Task 5.1: XGBoost Pipeline & Experiment Tracking**
    *   `status`: pending
    *   `depends_on`: [4.1]
[ADDED]
    *   **Weighted Training:** Use `sample_weight = confidence_weight` in XGBoost `DMatrix`.
    *   **Imbalance Strategy:** Rely on `confidence_weight` primarily; evaluate if `scale_pos_weight` is needed.
    *   [ ] Subtask 5.1.1: Train initial model with `GroupKFold` by `player_id`.
    *   [ ] Subtask 5.1.2: Log metrics to `DEVELOPMENT_LOG.md` per Rule #2.

[ADDED]
## Observability & Early Warning System
Track per batch during ingestion/feature engineering:
* `rel_bet_size` / `bet_spike` distributions
* % aggressive actions
* **Alerts:** `pot_before` decreases (parser bug), extreme z-score frequency (scaling issue), sparse bins (instability), high row drop rate (schema issue).

[ADDED]
## Edge Case Handling
- **Semi-Bluffs:** Borderline hands (20-50%) labeled with lower confidence weight; model learns uncertainty rather than discarding data.
- **Narrative Break:** If a player has strong history (PFR/VPIP) but takes a low-probability line, weight the "Narrative" feature higher.

### Phase 6: Inference System
*   **Task 6.1: FastAPI / Predictor Service**

---

## ⚠️ Known Risks & Action Items
1.  **Stake Variance:** Dataset contains both $0.01/$0.02 and High Stakes. **Action:** Features must be pot-relative (Data Contract 2.2).
2.  **Label Echoing:** The model only learns what the heuristic knows. **Action:** Phase 4 is critical to ensure the heuristic isn't hallucinating poker theory.
3.  **Memory:** 20GB PHH dataset. **Action:** Task 1.3 must use chunked Parquet writing.
