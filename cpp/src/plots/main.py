import json
import math
import re
import sys
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update(
	{
		"figure.dpi": 300,
		"savefig.dpi": 300,
		"axes.grid": True,
		"grid.alpha": 0.3,
	}
)

PALETTE = [
	"#0072B2",
	"#D55E00",
	"#009E73",
	"#CC79A7",
	"#E69F00",
	"#56B4E9",
	"#F0E442",
	"#000000",
	"#882255",
	"#44AA99",
	"#332288",
	"#AA4499",
	"#117733",
	"#999933",
]

SHARPE_LINE_STYLES = [
	(0.5, "#E69F00"),
	(1.0, "#0072B2"),
	(1.5, "#009E73"),
]


def find_directories() -> tuple[Path, Path, Path]:
	current = Path.cwd()
	for base in [current, current.parent, current.parent.parent]:
		results_dir = base / "_results"
		plots_dir = base / "_plots"
		logs_dir = base / "_logs"
		if results_dir.is_dir():
			plots_dir.mkdir(parents=True, exist_ok=True)
			return results_dir, plots_dir, logs_dir
	raise RuntimeError("Could not find '_results' directory.")


def resolve_run_dir(results_dir: Path, run_arg: str | None = None) -> tuple[str, Path]:
	if run_arg:
		candidate = results_dir / run_arg
		if candidate.is_dir():
			return candidate.name, candidate
		raise FileNotFoundError(f"Specified run directory not found: {candidate}")
	run_dirs = [p for p in results_dir.iterdir() if p.is_dir()]
	if not run_dirs:
		raise FileNotFoundError(f"No run directories found in {results_dir}")
	latest_dir = max(run_dirs, key=lambda p: p.stat().st_mtime)
	return latest_dir.name, latest_dir


def compute_portfolio_stats(df: pd.DataFrame) -> dict[str, float | str]:
	weight_cols = [c for c in df.columns if c.startswith("percent_stock_")]
	if not weight_cols or len(df) < 1:
		return {
			"avg_daily_turnover": 0.0,
			"ann_turnover": 0.0,
			"avg_hhi": 0.0,
			"avg_max_weight": 0.0,
			"dominant_stock": "",
			"dominant_stock_pct": 0.0,
		}
	weights = df[weight_cols].astype(float).values / 100.0
	if len(weights) > 1:
		daily_turnover = 0.5 * np.sum(np.abs(np.diff(weights, axis=0)), axis=1)
		avg_daily_turnover = float(np.mean(daily_turnover))
	else:
		avg_daily_turnover = 0.0
	hhi = np.sum(weights**2, axis=1)
	max_w = np.max(weights, axis=1)
	top_idx = np.argmax(weights, axis=1)
	counts = np.bincount(top_idx, minlength=len(weight_cols))
	dom_col_idx = int(np.argmax(counts))
	dom_stock = weight_cols[dom_col_idx].removeprefix("percent_stock_")
	dom_pct = float(counts[dom_col_idx] / len(top_idx))
	return {
		"avg_daily_turnover": avg_daily_turnover,
		"ann_turnover": avg_daily_turnover * 252.0,
		"avg_hhi": float(np.mean(hhi)),
		"avg_max_weight": float(np.mean(max_w)),
		"dominant_stock": dom_stock,
		"dominant_stock_pct": dom_pct,
	}


def compute_metrics(money: np.ndarray, avg_daily_turnover: float = 0.0) -> dict[str, float]:
	r = np.diff(money) / np.where(money[:-1] > 0, money[:-1], np.nan)
	r = r[np.isfinite(r)]
	ann_mean = float(np.mean(r) * 252.0) if len(r) > 0 else 0.0
	ann_vol = float(np.std(r) * np.sqrt(252.0)) if len(r) > 1 else 0.0
	sharpe = float(ann_mean / ann_vol) if ann_vol > 0 else 0.0
	downside_dev = float(np.sqrt(np.mean(np.minimum(r, 0.0) ** 2)) * np.sqrt(252.0)) if len(r) > 0 else 0.0
	sortino = float(ann_mean / downside_dev) if downside_dev > 1e-12 else 0.0
	peak = np.maximum.accumulate(money)
	dd = (money - peak) / np.where(peak > 0, peak, 1.0)
	max_dd = float(np.min(dd))
	ulcer_index = float(np.sqrt(np.mean((dd * 100.0) ** 2))) if len(dd) > 0 else 0.0
	total_return = float((money[-1] / money[0]) - 1.0) if money[0] > 0 else 0.0
	years = max(len(money) / 252.0, 1e-6)
	cagr = float((money[-1] / money[0]) ** (1.0 / years) - 1.0) if money[0] > 0 and money[-1] > 0 else 0.0
	calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-8 else 0.0
	win_rate = float(np.mean(r > 0)) if len(r) > 0 else 0.0
	gains = float(np.sum(r[r > 0]))
	losses = float(np.abs(np.sum(r[r < 0])))
	profit_factor = float(gains / losses) if losses > 1e-12 else 0.0
	with np.errstate(divide="ignore", invalid="ignore"):
		log_r = np.diff(np.log(np.where(money > 0, money, np.nan)))
	log_r = log_r[np.isfinite(log_r)]
	mean_log = float(np.mean(log_r)) if len(log_r) > 0 else 0.0
	std_log = float(np.std(log_r, ddof=1)) if len(log_r) > 1 else 0.0
	log_sharpe = float(mean_log / std_log) if std_log > 1e-12 else 0.0
	return {
		"total_return": total_return,
		"cagr": cagr,
		"ann_mean_return": ann_mean,
		"ann_volatility": ann_vol,
		"sharpe": sharpe,
		"sortino": sortino,
		"calmar": calmar,
		"max_drawdown": max_dd,
		"win_rate": win_rate,
		"profit_factor": profit_factor,
		"ulcer_index": ulcer_index,
		"turnover": avg_daily_turnover * 252.0,
		"mean_log_return": mean_log,
		"std_log_return": std_log,
		"log_sharpe": log_sharpe,
		"ann_mean_log_return": mean_log * 252.0,
		"ann_std_log_return": std_log * float(np.sqrt(252.0)),
		"ann_log_sharpe": log_sharpe * float(np.sqrt(252.0)),
	}


LOG_METRIC_KEYS = [
	"mean_log_return",
	"std_log_return",
	"log_sharpe",
	"ann_mean_log_return",
	"ann_std_log_return",
	"ann_log_sharpe",
]


def save_risk_return_scatter(
	metrics_rows: list[dict[str, object]],
	x_key: str,
	y_key: str,
	ratio_key: str,
	scale: float,
	iso_slopes: list[tuple[float, str, str]],
	title: str,
	xlabel: str,
	ylabel: str,
	legend_title: str,
	ratio_fmt: str,
	out_path: Path,
) -> None:
	"""One point per agent: (x_key, y_key) * scale, ranked by ratio_key, with iso-ratio lines y = k*x."""
	markers = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h", "p", "d", "8"]
	fig, ax = plt.subplots(figsize=(12, 6.5))
	xs = [float(row[x_key]) * scale for row in metrics_rows]
	ys = [float(row[y_key]) * scale for row in metrics_rows]
	max_x = max(xs) * 1.15 if xs and max(xs) > 0 else 1.0
	x_grid = np.linspace(0.0, max_x, 100)
	line_handles = []
	for slope, line_color, label in iso_slopes:
		(line_h,) = ax.plot(
			x_grid, slope * x_grid, linestyle="--", linewidth=1.5, color=line_color, alpha=0.85, label=label
		)
		line_handles.append(line_h)
	ax.axhline(0.0, color="black", linewidth=0.8)

	sorted_rows = sorted(enumerate(metrics_rows), key=lambda item: float(item[1][ratio_key]), reverse=True)
	point_handles = []
	for idx, row in sorted_rows:
		sc = ax.scatter(
			float(row[x_key]) * scale,
			float(row[y_key]) * scale,
			color=PALETTE[idx % len(PALETTE)],
			marker=markers[idx % len(markers)],
			edgecolor="black",
			linewidth=0.6,
			s=95,
			zorder=5,
			label=f"{row['strategy_name']} ({float(row[ratio_key]):{ratio_fmt}})",
		)
		point_handles.append(sc)

	# Annotate only well-separated points directly; full ranked list lives in the right legend
	placed: list[tuple[float, float]] = []
	y_span = (max(ys) - min(ys)) if ys else 1.0
	x_thresh = max_x * 0.06
	y_thresh = max(y_span * 0.06, 1e-12)
	for idx, row in sorted_rows:
		xv = float(row[x_key]) * scale
		yv = float(row[y_key]) * scale
		if all(abs(xv - px) > x_thresh or abs(yv - py) > y_thresh for px, py in placed):
			ax.annotate(
				f"{row['strategy_name']} ({float(row[ratio_key]):{ratio_fmt}})",
				(xv, yv),
				xytext=(6, 4),
				textcoords="offset points",
				fontsize=7.5,
			)
			placed.append((xv, yv))

	ax.set_title(title)
	ax.set_xlabel(xlabel)
	ax.set_ylabel(ylabel)
	line_legend = ax.legend(handles=line_handles, loc="upper left", fontsize=8.5, title="Iso-ratio")
	ax.add_artist(line_legend)
	ax.legend(handles=point_handles, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, title=legend_title)
	fig.tight_layout()
	fig.savefig(out_path, bbox_inches="tight")
	plt.close(fig)


def compute_worst_drawdown(dates: pd.Series, money: np.ndarray) -> dict[str, object]:
	peak = np.maximum.accumulate(money)
	dd = (money - peak) / np.where(peak > 0, peak, 1.0)
	trough_idx = int(np.argmin(dd))
	peak_val = peak[trough_idx]
	peak_candidates = np.where(money[: trough_idx + 1] == peak_val)[0]
	peak_idx = int(peak_candidates[-1]) if len(peak_candidates) > 0 else 0
	recovery_candidates = np.where(money[trough_idx + 1 :] >= peak_val)[0]
	recovery_idx = int(trough_idx + 1 + recovery_candidates[0]) if len(recovery_candidates) > 0 else None
	return {
		"max_drawdown": float(dd[trough_idx]),
		"peak_date": dates.iloc[peak_idx].strftime("%Y-%m-%d"),
		"trough_date": dates.iloc[trough_idx].strftime("%Y-%m-%d"),
		"recovery_date": dates.iloc[recovery_idx].strftime("%Y-%m-%d") if recovery_idx is not None else None,
		"peak_to_trough_days": int(trough_idx - peak_idx),
		"total_underwater_days": int(
			(recovery_idx - peak_idx) if recovery_idx is not None else (len(money) - 1 - peak_idx)
		),
	}


def compute_regime_breakdown(
	agent_data: dict[str, pd.DataFrame],
) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, dict[str, float]]]:
	if not agent_data:
		return {}, {}
	benchmark_name = "same_percent" if "same_percent" in agent_data else next(iter(agent_data))
	bench_df = agent_data[benchmark_name]
	bench_ret = bench_df["money"].astype(float).pct_change().fillna(0.0)
	trailing_ret = bench_ret.rolling(63, min_periods=21).mean() * 252.0
	trailing_vol = bench_ret.rolling(63, min_periods=21).std() * np.sqrt(252.0)
	vol_threshold = float(trailing_vol.median()) * 1.25 if trailing_vol.notna().any() else 0.25

	regimes = pd.Series("sideways", index=bench_df.index)
	regimes[trailing_ret > 0.10] = "bull"
	regimes[trailing_ret < -0.10] = "bear"
	high_vol_mask = trailing_vol > vol_threshold

	regimes_by_date = pd.Series(regimes.values, index=bench_df["date"])
	hv_by_date = pd.Series(high_vol_mask.values, index=bench_df["date"])

	regime_metrics: dict[str, dict[str, dict[str, float]]] = {}
	return_series_map: dict[str, pd.Series] = {}

	for name, df in agent_data.items():
		ret = pd.Series(df["money"].astype(float).pct_change().values, index=df["date"]).dropna()
		return_series_map[name] = ret
		aligned_regimes = regimes_by_date.reindex(ret.index)
		aligned_hv = hv_by_date.reindex(ret.index, fill_value=False)
		agent_regimes: dict[str, dict[str, float]] = {}
		for label, mask in [
			("bull", aligned_regimes == "bull"),
			("bear", aligned_regimes == "bear"),
			("sideways", aligned_regimes == "sideways"),
			("high_vol", aligned_hv),
		]:
			sub = ret[mask]
			if len(sub) < 5:
				continue
			ann_r = float(sub.mean() * 252.0)
			ann_v = float(sub.std() * np.sqrt(252.0))
			sr = float(ann_r / ann_v) if ann_v > 1e-12 else 0.0
			agent_regimes[label] = {
				"days": len(sub),
				"ann_mean_return": ann_r,
				"ann_volatility": ann_v,
				"sharpe": sr,
				"win_rate": float((sub > 0).mean()),
			}
		regime_metrics[name] = agent_regimes

	ret_df = pd.DataFrame(return_series_map).dropna()
	corr_matrix: dict[str, dict[str, float]] = {}
	if not ret_df.empty:
		corr = ret_df.corr().round(4)
		corr_matrix = {row: {col: float(corr.loc[row, col]) for col in corr.columns} for row in corr.index}
	return regime_metrics, corr_matrix


def parse_tax_config(logs_dir: Path, run_id: str) -> dict[str, object]:
	log_path = logs_dir / f"{run_id}.txt"
	if not log_path.is_file():
		return {}
	pattern = re.compile(
		r"TaxConfig:\s*fixed_trading_tax_rate=([-+eE0-9.]+)\s+two_sided_trading_tax=(true|false)\s+"
		r"profit_tax_rate=([-+eE0-9.]+)\s+profit_tax_use_loss_carryforward=(true|false)"
	)
	with log_path.open("r", encoding="utf-8", errors="ignore") as f:
		for line in f:
			m = pattern.search(line)
			if m:
				return {
					"fixed_trading_tax_rate": float(m.group(1)),
					"two_sided_trading_tax": m.group(2) == "true",
					"profit_tax_rate": float(m.group(3)),
					"profit_tax_use_loss_carryforward": m.group(4) == "true",
				}
	return {}


def parse_training_log_summary(logs_dir: Path, run_id: str) -> dict[str, dict[str, float | int]]:
	log_path = logs_dir / f"{run_id}.txt"
	if not log_path.is_file():
		return {}
	pattern = re.compile(
		r"Training agent=(\S+) episode=(\d+) policy_loss=([-+eE0-9.naninf]+) value_loss=([-+eE0-9.naninf]+)"
	)
	summary: dict[str, dict[str, float | int]] = {}
	with log_path.open("r", encoding="utf-8", errors="ignore") as f:
		for line in f:
			m = pattern.search(line)
			if not m:
				continue
			agent = m.group(1)
			p_loss = float(m.group(3))
			v_loss = float(m.group(4))
			entry = summary.setdefault(agent, {"updates": 0, "last_policy_loss": 0.0, "last_value_loss": 0.0})
			entry["updates"] = int(entry["updates"]) + 1
			entry["last_policy_loss"] = p_loss
			entry["last_value_loss"] = v_loss
	return summary


def save_agent_grid(
	agent_data: dict[str, pd.DataFrame],
	plot_fn: Callable[[plt.Axes, int, str, pd.DataFrame], None],
	title: str,
	xlabel: str,
	ylabel: str,
	out_path: Path,
	sharex: bool = True,
	sharey: bool = False,
) -> None:
	n = len(agent_data)
	if n == 0:
		return
	ncols = min(4, max(1, math.ceil(math.sqrt(n))))
	nrows = math.ceil(n / ncols)
	fig, axes = plt.subplots(
		nrows,
		ncols,
		figsize=(4.2 * ncols, 3.0 * nrows),
		sharex=sharex,
		sharey=sharey,
		squeeze=False,
	)
	flat_axes = axes.ravel()
	for idx, (name, df) in enumerate(agent_data.items()):
		ax = flat_axes[idx]
		plot_fn(ax, idx, name, df)
		ax.tick_params(axis="both", labelsize=7)
		if idx // ncols == nrows - 1:
			ax.set_xlabel(xlabel, fontsize=8)
		if idx % ncols == 0:
			ax.set_ylabel(ylabel, fontsize=8)
	for extra_idx in range(n, len(flat_axes)):
		flat_axes[extra_idx].set_visible(False)
	fig.suptitle(title, fontsize=13, fontweight="bold")
	fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
	fig.savefig(out_path)
	plt.close(fig)


def generate_plots(run_id: str, run_dir: Path, plots_root: Path, results_dir: Path, logs_dir: Path) -> None:
	csv_files = sorted(run_dir.glob("*.csv"))
	if not csv_files:
		raise FileNotFoundError(f"No agent CSV files found in {run_dir}")

	out_dir = plots_root / run_id
	out_dir.mkdir(parents=True, exist_ok=True)
	for old_file in out_dir.glob("*.png"):
		old_file.unlink()
	for old_name in ("metrics_summary.csv", "analysis_metrics.json"):
		candidate = out_dir / old_name
		if candidate.is_file():
			candidate.unlink()

	agent_data: dict[str, pd.DataFrame] = {}
	metrics_rows: list[dict[str, object]] = []
	portfolio_stats_map: dict[str, dict[str, float | str]] = {}
	drawdown_details_map: dict[str, dict[str, object]] = {}

	for csv_path in csv_files:
		agent_name = csv_path.stem
		df = pd.read_csv(csv_path)
		if df.empty or "date" not in df.columns or "money" not in df.columns:
			continue
		df["date"] = pd.to_datetime(df["date"])
		agent_data[agent_name] = df
		p_stats = compute_portfolio_stats(df)
		portfolio_stats_map[agent_name] = p_stats
		money = df["money"].astype(float).values
		m = compute_metrics(money, avg_daily_turnover=float(p_stats["avg_daily_turnover"]))
		drawdown_details_map[agent_name] = compute_worst_drawdown(df["date"], money)
		metrics_rows.append(
			{
				"timestamp": run_id,
				"git_commit": "",
				"strategy_name": agent_name,
				"total_return": m["total_return"],
				"cagr": m["cagr"],
				"ann_mean_return": m["ann_mean_return"],
				"ann_volatility": m["ann_volatility"],
				"sharpe": m["sharpe"],
				"sortino": m["sortino"],
				"calmar": m["calmar"],
				"max_drawdown": m["max_drawdown"],
				"win_rate": m["win_rate"],
				"profit_factor": m["profit_factor"],
				"ulcer_index": m["ulcer_index"],
				"turnover": m["turnover"],
				**{k: m[k] for k in LOG_METRIC_KEYS},
				"notes": "",
			}
		)

	metrics_by_name = {str(r["strategy_name"]): r for r in metrics_rows}

	# 1. Equity Curve (combined + grid)
	fig, ax = plt.subplots(figsize=(12, 6))
	for idx, (name, df) in enumerate(agent_data.items()):
		ax.plot(df["date"], df["money"], label=name, color=PALETTE[idx % len(PALETTE)], linewidth=1.6)
	ax.set_title(f"Equity Curve ({run_id})")
	ax.set_xlabel("Date")
	ax.set_ylabel("Portfolio Value ($)")
	ax.legend(loc="upper left", fontsize=8, ncol=2)
	fig.tight_layout()
	fig.savefig(out_dir / "equity_curve.png")
	plt.close(fig)

	def plot_equity_cell(ax: plt.Axes, idx: int, name: str, df: pd.DataFrame) -> None:
		ax.plot(df["date"], df["money"], color=PALETTE[idx % len(PALETTE)], linewidth=1.3)
		m = metrics_by_name[name]
		ax.set_title(
			f"{name}\nRet {float(m['total_return']) * 100:.0f}% | CAGR {float(m['cagr']) * 100:.1f}%", fontsize=8.5
		)

	save_agent_grid(
		agent_data,
		plot_equity_cell,
		f"Equity Curve by Agent ({run_id})",
		"Date",
		"Portfolio Value ($)",
		out_dir / "equity_curve_grid.png",
		sharex=True,
		sharey=False,
	)

	# 2. Drawdown (combined + grid)
	fig, ax = plt.subplots(figsize=(12, 5))
	for idx, (name, df) in enumerate(agent_data.items()):
		m = df["money"].astype(float).values
		peak = np.maximum.accumulate(m)
		dd = (m - peak) / np.where(peak > 0, peak, 1.0) * 100.0
		ax.plot(df["date"], dd, label=name, color=PALETTE[idx % len(PALETTE)], linewidth=1.3)
	ax.set_title(f"Drawdown ({run_id})")
	ax.set_xlabel("Date")
	ax.set_ylabel("Drawdown (%)")
	ax.legend(loc="lower left", fontsize=8, ncol=2)
	fig.tight_layout()
	fig.savefig(out_dir / "drawdown.png")
	plt.close(fig)

	def plot_drawdown_cell(ax: plt.Axes, idx: int, name: str, df: pd.DataFrame) -> None:
		money = df["money"].astype(float).values
		peak = np.maximum.accumulate(money)
		dd = (money - peak) / np.where(peak > 0, peak, 1.0) * 100.0
		color = PALETTE[idx % len(PALETTE)]
		ax.plot(df["date"], dd, color=color, linewidth=1.1)
		ax.fill_between(df["date"], dd, 0.0, color=color, alpha=0.15)
		ax.set_title(f"{name}\nMaxDD {float(metrics_by_name[name]['max_drawdown']) * 100:.1f}%", fontsize=8.5)

	save_agent_grid(
		agent_data,
		plot_drawdown_cell,
		f"Drawdown by Agent ({run_id})",
		"Date",
		"Drawdown (%)",
		out_dir / "drawdown_grid.png",
		sharex=True,
		sharey=True,
	)

	# 3. Rolling Sharpe (252-day, combined + grid)
	fig, ax = plt.subplots(figsize=(12, 5))
	for idx, (name, df) in enumerate(agent_data.items()):
		ret = df["money"].astype(float).pct_change()
		rolling_sharpe = (ret.rolling(252).mean() / ret.rolling(252).std()) * np.sqrt(252)
		ax.plot(df["date"], rolling_sharpe, label=name, color=PALETTE[idx % len(PALETTE)], linewidth=1.3)
	ax.axhline(0.0, color="black", linestyle="--", linewidth=0.8)
	ax.set_title(f"252-Day Rolling Sharpe Ratio ({run_id})")
	ax.set_xlabel("Date")
	ax.set_ylabel("Sharpe Ratio")
	ax.legend(loc="upper left", fontsize=8, ncol=2)
	fig.tight_layout()
	fig.savefig(out_dir / "rolling_sharpe.png")
	plt.close(fig)

	def plot_rolling_sharpe_cell(ax: plt.Axes, idx: int, name: str, df: pd.DataFrame) -> None:
		ret = df["money"].astype(float).pct_change()
		rolling_sharpe = (ret.rolling(252).mean() / ret.rolling(252).std()) * np.sqrt(252)
		ax.plot(df["date"], rolling_sharpe, color=PALETTE[idx % len(PALETTE)], linewidth=1.1)
		ax.axhline(0.0, color="black", linestyle="--", linewidth=0.7)
		ax.set_title(f"{name}\nSharpe {float(metrics_by_name[name]['sharpe']):.2f}", fontsize=8.5)

	save_agent_grid(
		agent_data,
		plot_rolling_sharpe_cell,
		f"252-Day Rolling Sharpe by Agent ({run_id})",
		"Date",
		"Sharpe Ratio",
		out_dir / "rolling_sharpe_grid.png",
		sharex=True,
		sharey=True,
	)

	# 4. Return Distribution (combined + grid)
	fig, ax = plt.subplots(figsize=(10, 5))
	for idx, (name, df) in enumerate(agent_data.items()):
		ret = df["money"].astype(float).pct_change().dropna() * 100.0
		ax.hist(ret, bins=60, alpha=0.35, label=name, color=PALETTE[idx % len(PALETTE)], density=True)
	ax.set_title(f"Daily Return Distribution ({run_id})")
	ax.set_xlabel("Daily Return (%)")
	ax.set_ylabel("Density")
	ax.legend(loc="upper right", fontsize=8, ncol=2)
	fig.tight_layout()
	fig.savefig(out_dir / "return_distribution.png")
	plt.close(fig)

	def plot_return_dist_cell(ax: plt.Axes, idx: int, name: str, df: pd.DataFrame) -> None:
		ret = df["money"].astype(float).pct_change().dropna() * 100.0
		ax.hist(ret, bins=50, color=PALETTE[idx % len(PALETTE)], alpha=0.75, density=True)
		ax.axvline(0.0, color="black", linestyle="--", linewidth=0.7)
		ax.set_title(
			f"{name}\nVol {float(metrics_by_name[name]['ann_volatility']) * 100:.1f}% | Win {float(metrics_by_name[name]['win_rate']) * 100:.1f}%",
			fontsize=8.5,
		)

	save_agent_grid(
		agent_data,
		plot_return_dist_cell,
		f"Daily Return Distribution by Agent ({run_id})",
		"Daily Return (%)",
		"Density",
		out_dir / "return_distribution_grid.png",
		sharex=True,
		sharey=False,
	)

	# 5. Risk-Return Scatters on daily log returns: whole series -> one (std, mean) point per agent
	if metrics_rows:
		sqrt252 = float(np.sqrt(252.0))
		save_risk_return_scatter(
			metrics_rows,
			x_key="ann_std_log_return",
			y_key="ann_mean_log_return",
			ratio_key="ann_log_sharpe",
			scale=100.0,
			iso_slopes=[(sr, color, f"Sharpe = {sr}") for sr, color in SHARPE_LINE_STYLES],
			title=f"Annualized Mean Log Return vs. Std Dev ({run_id})",
			xlabel="Annualized Std Dev of Daily Log Return (%)",
			ylabel="Annualized Mean Daily Log Return (%)",
			legend_title="Agents (ann. mean/std)",
			ratio_fmt=".3f",
			out_path=out_dir / "sharpe_scatter.png",
		)
		save_risk_return_scatter(
			metrics_rows,
			x_key="std_log_return",
			y_key="mean_log_return",
			ratio_key="log_sharpe",
			scale=1.0,
			iso_slopes=[(sr / sqrt252, color, f"mean/std = {sr / sqrt252:.4f}") for sr, color in SHARPE_LINE_STYLES],
			title=f"Mean / Std of Daily Log Return ({run_id})",
			xlabel="std(daily log return)",
			ylabel="mean(daily log return)",
			legend_title="Agents (mean/std)",
			ratio_fmt=".4f",
			out_path=out_dir / "sharpe_scatter_daily.png",
		)

		summary_df = pd.DataFrame(metrics_rows)
		summary_df.to_csv(out_dir / "metrics_summary.csv", index=False)

		# 6. Export compact JSON metrics for AI report generation (zero raw daily rows)
		regime_metrics, corr_matrix = compute_regime_breakdown(agent_data)
		first_df = next(iter(agent_data.values()))
		analysis_payload = {
			"run_id": run_id,
			"date_range": {
				"start": first_df["date"].iloc[0].strftime("%Y-%m-%d"),
				"end": first_df["date"].iloc[-1].strftime("%Y-%m-%d"),
				"trading_days": len(first_df),
			},
			"agent_count": len(metrics_rows),
			"agents": {
				str(row["strategy_name"]): {
					"metrics": {
						k: float(row[k])
						for k in [
							"total_return",
							"cagr",
							"ann_mean_return",
							"ann_volatility",
							"sharpe",
							"sortino",
							"calmar",
							"max_drawdown",
							"win_rate",
							"profit_factor",
							"ulcer_index",
							"turnover",
							*LOG_METRIC_KEYS,
						]
					},
					"portfolio_structure": portfolio_stats_map[str(row["strategy_name"])],
					"worst_drawdown": drawdown_details_map[str(row["strategy_name"])],
					"regimes": regime_metrics.get(str(row["strategy_name"]), {}),
				}
				for row in metrics_rows
			},
			"return_correlation_matrix": corr_matrix,
			"training_convergence": parse_training_log_summary(logs_dir, run_id),
			"tax_config": parse_tax_config(logs_dir, run_id),
		}
		with (out_dir / "analysis_metrics.json").open("w", encoding="utf-8") as f:
			json.dump(analysis_payload, f, indent=2)

	# Update _results/experiments.csv
	exp_path = results_dir / "experiments.csv"
	if metrics_rows:
		new_df = pd.DataFrame(metrics_rows)
		if exp_path.is_file():
			existing = pd.read_csv(exp_path)
			existing = existing[existing["timestamp"].astype(str) != str(run_id)]
			combined = pd.concat([existing, new_df], ignore_index=True)
		else:
			combined = new_df
		combined.to_csv(exp_path, index=False)

	print(f"Saved standardized plots and metrics to {out_dir}")


def main() -> None:
	results_dir, plots_dir, logs_dir = find_directories()
	run_arg = sys.argv[1] if len(sys.argv) > 1 else None
	run_id, run_dir = resolve_run_dir(results_dir, run_arg)
	generate_plots(run_id, run_dir, plots_dir, results_dir, logs_dir)


if __name__ == "__main__":
	main()
