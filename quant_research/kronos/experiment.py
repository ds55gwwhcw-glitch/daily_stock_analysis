"""Bounded A/B/C research proxy; never writes account state or broker orders."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from quant_research.scripts import quant_walkforward_v1 as wf

CONFIG = Path(__file__).with_name("config.json")
OUT = Path("quant_research/results/kronos_pilot_v1")
FIELDS = ["open", "high", "low", "close", "volume", "amount"]
LABEL = "forward_return_proxy"


def prepare_history(raw, signal_date, lookback):
    """Strictly truncate the observed values before validation and inference."""
    dates = pd.to_datetime(raw["date"], errors="raise")
    past = raw.loc[dates <= signal_date, ["date", *FIELDS]].copy()
    past["date"] = pd.to_datetime(past["date"])
    past = past.sort_values("date").tail(lookback)
    if (len(past) != lookback or past["date"].duplicated().any()
            or past["date"].iloc[-1] != signal_date):
        return None
    values = past[FIELDS].apply(pd.to_numeric, errors="coerce")
    if (not np.isfinite(values.to_numpy()).all()
            or (values[FIELDS[:4]] <= 0).any().any()
            or (values[FIELDS[4:]] < 0).any().any()
            or (values["high"] < values[["open", "close", "low"]].max(axis=1)).any()
            or (values["low"] > values[["open", "close", "high"]].min(axis=1)).any()):
        return None
    return values.reset_index(drop=True), past["date"].reset_index(drop=True)


def cohort(group, read_history, signal_date, config):
    """Sample using only codes, eligibility and historical inputs; no future labels."""
    if group["code"].duplicated().any():
        raise RuntimeError("Duplicate eligible code")
    order = sorted(group["code"], key=lambda code: hashlib.sha256(
        f'{config["seed"]}:{code}'.encode()).hexdigest())
    picked, histories, skipped = [], {}, []
    for code in order:
        prepared = prepare_history(read_history(code), signal_date, config["lookback"])
        if prepared is None:
            skipped.append(code)
            continue
        picked.append(code)
        histories[code] = prepared
        if len(picked) == config["cohort_size"]:
            break
    if len(picked) != config["cohort_size"]:
        raise RuntimeError("Incomplete prespecified cohort")
    chosen = group.set_index("code").loc[picked].reset_index()
    return chosen, histories, skipped


def forecast_return(predictor, history, future_dates, sample_count):
    values, dates = history
    if (len(future_dates) < 2 or dates.iloc[-1] >= future_dates.iloc[0]
            or not future_dates.is_monotonic_increasing
            or future_dates.duplicated().any()):
        raise RuntimeError("Invalid forecast horizon")
    forecast = predictor.predict(
        df=values, x_timestamp=dates, y_timestamp=future_dates,
        pred_len=len(future_dates), sample_count=sample_count, verbose=False)
    opens = forecast["open"].to_numpy(float)
    if len(opens) != len(future_dates) or not np.isfinite(opens).all() or (opens <= 0).any():
        raise RuntimeError("Model returned invalid open path")
    # Same entrance/exit proxies as the original walk-forward labels.
    return float(opens[-1] / opens[0] - 1)


def compare_period(group, previous):
    if len(group) < wf.HOLDINGS or group["code"].duplicated().any():
        raise RuntimeError("Insufficient comparison universe")
    frame = group.copy()
    # Equal rank weighting frozen before observing results.
    frame["score_C"] = (frame["score_A"].rank(pct=True) + frame["score_B"].rank(pct=True)) / 2
    if not np.isfinite(frame[["score_A", "score_B", "score_C", LABEL]].to_numpy(float)).all():
        raise RuntimeError("Unknown score or outcomes; do not drop securities")
    rows, picks = [], {}
    for arm in "ABC":
        ranked = frame.sort_values([f"score_{arm}", "code"], ascending=[False, True])
        top = ranked.head(wf.HOLDINGS)
        codes = set(top["code"])
        previous_codes = previous.get(arm, set())
        turnover = 1.0 if not previous_codes else len(codes - previous_codes) / wf.HOLDINGS
        gross = float(top[LABEL].mean())
        score_rank = frame[f"score_{arm}"].rank()
        realized_rank = frame[LABEL].rank()
        rank_ic = (float(score_rank.corr(realized_rank))
                   if score_rank.nunique() > 1 and realized_rank.nunique() > 1 else np.nan)
        rows.append({
            "arm": arm, "gross_return_proxy": gross,
            "net_return_proxy": gross - turnover * (wf.BUY_COST + wf.SELL_COST),
            "turnover": turnover, "codes": ";".join(sorted(codes)),
            "rank_ic_proxy": rank_ic,
            "blocked_buys": int(top["blocked_buy_proxy"].sum()),
            "blocked_exit_marks": int(top["blocked_exit_mark_proxy"].sum()),
        })
        picks[arm] = codes
    return rows, picks, frame


def summarize(periods, initial_equity):
    result = {}
    for arm, group in periods.groupby("arm", sort=True):
        ret = group["net_return_proxy"].to_numpy(float)
        equity = np.r_[initial_equity, initial_equity * np.cumprod(1 + ret)]
        if not np.isfinite(equity).all() or (equity <= 0).any():
            raise RuntimeError("Invalid equity proxy")
        result[arm] = {
            "periods": len(ret), "ending_equity_proxy": float(equity[-1]),
            "net_cumulative_return_proxy": float(equity[-1] / equity[0] - 1),
            "max_month_end_drawdown_proxy": float((equity / np.maximum.accumulate(equity) - 1).min()),
            "annualized_sharpe_proxy": (float(ret.mean() / ret.std(ddof=1) * np.sqrt(12))
                                         if len(ret) > 1 and ret.std(ddof=1) > 0 else None),
            "mean_turnover": float(group["turnover"].mean()),
            "mean_rank_ic_proxy": (float(group["rank_ic_proxy"].mean())
                                    if group["rank_ic_proxy"].notna().any() else None),
        }
    return result


def load_model(upstream, config):
    from huggingface_hub import HfApi, snapshot_download
    import torch

    actual = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"],
                                     text=True).strip()
    if actual != config["upstream_sha"]:
        raise RuntimeError("Unexpected Kronos source revision")
    sys.path.insert(0, str(upstream.resolve()))
    from model import Kronos, KronosPredictor, KronosTokenizer

    def resolve(role):
        repo, rev = config[f"{role}_repo"], config[f"{role}_revision"]
        sha = HfApi().model_info(repo, revision=rev).sha
        if not sha or not sha.startswith(rev):
            raise RuntimeError(f"Unexpected {role} revision")
        directory = snapshot_download(repo, revision=sha,
                                      allow_patterns=["config.json", "model.safetensors"])
        for name in ("config.json", "model.safetensors"):
            if not (Path(directory) / name).is_file():
                raise RuntimeError(f"Missing {role} safetensors/config")
        return directory, sha

    torch.set_num_threads(2)
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    model_dir, model_sha = resolve("model")
    tokenizer_dir, tokenizer_sha = resolve("tokenizer")
    model = Kronos.from_pretrained(model_dir, local_files_only=True).eval()
    tokenizer = KronosTokenizer.from_pretrained(tokenizer_dir, local_files_only=True).eval()
    return KronosPredictor(model, tokenizer, device="cpu", max_context=512), {
        "upstream_sha": actual, "model_sha": model_sha, "tokenizer_sha": tokenizer_sha,
        "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__,
    }


def run(upstream):
    config = json.loads(CONFIG.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    # Redirect only the existing research audit outputs; never call wf.research,
    # paper publishers, trade matchers or account scripts.
    wf.OUT = OUT / "baseline_audit"
    permitted, gate, stats = wf.audit_universe()
    if gate.get("model_data_gate") != "PASS" or stats["broker_permitted_error_count"]:
        raise RuntimeError("Historical data quality gate blocked")
    panel, latest = wf.prepare_panel(permitted)
    sessions, monthly, _ = wf.market_calendar()
    selected = monthly[(monthly.to_period("M") >= pd.Period(config["first_signal_month"]))
                       & (monthly.to_period("M") <= pd.Period(config["last_signal_month"]))]
    expected = pd.period_range(config["first_signal_month"], config["last_signal_month"], freq="M")
    if list(selected.to_period("M")) != list(expected):
        raise RuntimeError("Missing pilot signal months")
    predictor, revisions = load_model(upstream, config)
    previous, results, predictions = {}, [], []
    for dt in selected:
        train = panel[(panel["exit_date"] < dt) & panel[LABEL].notna()]
        if len(train) < 15000 or train["signal_date"].nunique() < 24:
            raise RuntimeError("Insufficient strict walk-forward training data")
        intercept, coeff = wf.ridge(train)
        group = panel[panel["signal_date"] == dt].copy()
        group["score_A"] = intercept + group[wf.FACTORS].to_numpy(float) @ coeff

        def read_history(code):
            return pd.read_parquet(wf.CACHE / (code.replace(".", "_") + ".parquet"),
                                   columns=["date", *FIELDS])

        chosen, histories, skipped = cohort(group, read_history, dt, config)
        entry, exit_ = chosen["entry_date"].unique(), chosen["exit_date"].unique()
        if len(entry) != 1 or len(exit_) != 1 or pd.isna(entry[0]) or pd.isna(exit_[0]):
            raise RuntimeError("Incomplete monthly observation calendar")
        future = pd.Series(sessions[(sessions >= entry[0]) & (sessions <= exit_[0])])
        if not len(future) or future.iloc[0] != entry[0] or future.iloc[-1] != exit_[0]:
            raise RuntimeError("Entry or exit not found in calendar proxy")
        chosen["score_B"] = [forecast_return(predictor, histories[code], future,
                                               config["sample_count"]) for code in chosen["code"]]
        rows, previous, frame = compare_period(chosen, previous)
        for row in rows:
            row.update(signal_date=str(dt.date()), cohort=len(frame),
                       universe=len(group), skipped_invalid_input=len(skipped))
        results.extend(rows)
        predictions.append(frame[["signal_date", "code", "entry_date", "exit_date",
                                  "score_A", "score_B", "score_C", LABEL,
                                  "blocked_buy_proxy", "blocked_exit_mark_proxy"]])
        print(f"Completed {dt.date()} with {len(frame)} matched stocks", flush=True)
    periods = pd.DataFrame(results)
    periods.to_csv(OUT / "comparison.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(OUT / "scores_and_outcomes.csv", index=False)
    report = {
        "status": "HISTORICAL_PILOT_ONLY_NOT_PROMOTABLE",
        "config": config, "revisions": revisions, "data_through": str(latest.date()),
        "full_universe_inference": False, "broker_execution": False,
        "paper_account_changed": False, "point_in_time_adjustments_verified": False,
        "checkpoint_training_cutoff_verified": False,
        "metrics": summarize(periods, config["initial_equity"]),
        "limitations": [
            "Small deterministic sample; not the original full-universe strategy result.",
            "Adjusted data and observed anchor calendar are research proxies, not PIT verified.",
            "Blocked exits use marked close; no trapped-capital carry, limits, lots or corporate actions.",
            "Only three months; Sharpe and other performance statistics are exploratory.",
            "No current signals or synthetic fills; no account or order outputs.",
        ],
    }
    (OUT / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, required=True)
    args = parser.parse_args()
    run(args.upstream)
