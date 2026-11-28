# Plan: Log-Return Risk/Return Scatter + `docs/agents.md` Strategy Reference

## Goal Description

1. **Scatter plot** (`sharpe_scatter.png` in [main.py](file:///home/antonio/Codes/QuantSearch/cpp/src/plots/main.py#L488-L562)): today each agent is plotted at (annualized std of *simple* returns, annualized mean of *simple* returns). Change it so each agent's full equity series is collapsed into **one number pair** computed from **daily log returns** `r_t = ln(V_t / V_{t-1})`:
   - x = `std(r_t)` (daily log-return std dev)
   - y = `mean(r_t)` (daily mean log return)
   - The single scalar ranking number = `mean(r_t) / std(r_t)` (log-return Sharpe), shown in the legend/annotations and used for sorting.
2. **New doc** `docs/agents.md`: one file describing the strategy of every agent in `Config::ENABLED_AGENTS` (23 agents), derived from the actual C++ source.

## User Review Required

> [!IMPORTANT]
> The plan file is also saved as `docs/plans/20261125_133851_000_log-return-scatter-and-agents-doc.md` (per AGENTS.md). Its `Results` section will be filled in after execution.

## Open Questions

> [!IMPORTANT]
> **Q1 – Units of the scatter.** Default: **daily, non-annualized** (`mean(log r)` and `std(log r)` in % per day; ratio is the daily log-Sharpe, e.g. ~0.05). Alternative: annualize (`×252` for mean, `×√252` for std) so the ratio is the familiar annual Sharpe scale. Which do you prefer? DO TWO SCATTER FOR ME, one for annualized and one for just the calculation of mean / std, withouth changing anything nor putting any unit

> [!IMPORTANT]
> **Q2 – Scope of the metric.** Default: only the scatter changes, plus three new columns (`mean_log_return`, `std_log_return`, `log_sharpe`) added to `metrics_summary.csv`, `analysis_metrics.json` and `_results/experiments.csv`. The existing `sharpe` (simple-return, annualized) column is kept untouched for backward comparability. Should `sharpe` itself be replaced instead? Create another column please

> [!NOTE]
> **Q3 – Language/location of the doc.** Default: `docs/agents.md`, written in **Portuguese** (your request language). Existing `_agents_descriptions/*.md` (English, only 8 agents, partly stale) stay untouched. Prefer English, or should `_agents_descriptions/` be removed/merged? em portuges

## Proposed Changes

### Python plotting (`src/plots/`)

#### [MODIFY] [main.py](file:///home/antonio/Codes/QuantSearch/cpp/src/plots/main.py)

**`compute_metrics()`** – add log-return scalars:

```python
log_r = np.diff(np.log(np.where(money > 0, money, np.nan)))
log_r = log_r[np.isfinite(log_r)]
mean_log = float(np.mean(log_r)) if len(log_r) > 0 else 0.0
std_log = float(np.std(log_r, ddof=1)) if len(log_r) > 1 else 0.0
log_sharpe = mean_log / std_log if std_log > 1e-12 else 0.0
# returned as "mean_log_return", "std_log_return", "log_sharpe"
```

(Under Q1-annualized: multiply mean by 252, std by √252.)

**`metrics_rows` / JSON metric list** – include the 3 new keys.

**Scatter section (#5)** – rewrite axes:

```diff
-vols = [float(row["ann_volatility"]) * 100.0 for row in metrics_rows]
+xs = [float(row["std_log_return"]) * 100.0 for row in metrics_rows]
...
-key=lambda item: float(item[1]["sharpe"])
+key=lambda item: float(item[1]["log_sharpe"])
...
-xv = float(row["ann_volatility"]) * 100.0
-yv = float(row["ann_mean_return"]) * 100.0
+xv = float(row["std_log_return"]) * 100.0
+yv = float(row["mean_log_return"]) * 100.0
-label=f"{row['strategy_name']} ({float(row['sharpe']):.3f})"
+label=f"{row['strategy_name']} ({float(row['log_sharpe']):.4f})"
```

- Title: `Mean Daily Log Return vs. Std Dev ({run_id})`; x-label `Std Dev of Daily Log Return (%)`; y-label `Mean Daily Log Return (%)`; legend title `Agents (mean/std)`.
- Iso-ratio reference lines `y = k·x`: `SHARPE_LINE_STYLES` rescaled to the daily scale, i.e. `k ∈ {0.5, 1.0, 1.5}/√252 ≈ {0.0315, 0.063, 0.0945}` (labelled with both daily value and annual equivalent). Unchanged if Q1 = annualized.
- Fix annotation de-overlap thresholds to use the actual y-range (`max - min`), since daily log means are tiny and can be negative.
- Add `ax.axhline(0)` so negative-mean agents are visually clear.

---

### Documentation

#### [NEW] `docs/agents.md`

Structure:

1. **Common framework** – `Agent`/`TrainableAgent` interface (`agent.hpp`), `AgentInput` (price/volume matrices, `OBS_LEN` window from `FeatureExtractor`), output = long-only weight vector summing to 1, walk-forward train/test (`experiment_runner.cpp`), reward, trading/profit taxes.
2. **Summary table** – agent | family | inputs | trainable? | one-line strategy.
3. **One section per agent**, each with: *Idea/hypothesis*, *Inputs*, *Allocation rule or architecture* (formulas / layers), *Training* (if any), *Key hyperparameters*, *Source file*. Groups:
   - **Baselines** (`baseline_agents.cpp`): `same_percent`, `buy_and_hold`, `best_performing`, `inverse_volatility`, `momentum_top_k`, `sharpe_momentum`, `mean_reversion`, `min_variance`, `risk_parity`, `network_peripheral`
   - **PPO matrix family** (`ppo_matrix_agent.cpp`): `price_matrix`, `volume_matrix`, `dual_matrix`, `convolutional`, `convolutional_price`, `convolutional_volume`
   - **Other RL**: `a2c_matrix`, `td3_matrix`, `ppo_attention`, `ppo_graph_attention`, `ppo_dirichlet`
   - **Direct/online optimisation**: `online_linear`, `direct_sharpe`
4. Aliases from `agent_factory.cpp` (e.g. `convolutional_both`, `convolutional_close`).

Content will be extracted by reading every `src/agents/*.cpp` + `agent_utils.hpp` + `src/features/` (no performance numbers, to avoid going stale).

## Verification Plan

### Automated Tests

```bash
.venv/bin/python -m py_compile src/plots/main.py
.venv/bin/python src/plots/main.py 20261122_002652_666
.venv/bin/python -c "import pandas as pd; d=pd.read_csv('_plots/20261122_002652_666/metrics_summary.csv'); print(d[['strategy_name','mean_log_return','std_log_return','log_sharpe']].sort_values('log_sharpe'))"
```

- Cross-check one agent manually: `np.diff(np.log(money))` mean/std equals the CSV values.
- Visually inspect `_plots/20261122_002652_666/sharpe_scatter.png` (one point per agent, correct axes, iso lines visible).
- No C++ changes → no rebuild needed.

### Manual Verification

- Review `docs/agents.md` against the agent sources; confirm all 23 enabled agents are covered.
