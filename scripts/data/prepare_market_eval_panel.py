#!/usr/bin/env python3
"""Build calibration-ready market-evaluation input/output panels from market and benchmark CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_DELTA_ORDER = "-0.05,-0.1,-0.15,-0.25,-0.35,0.5,0.35,0.25,0.15,0.1,0.05"
PARAMETER_COLUMNS = ["kappa", "vbar", "sigma", "rho", "v0"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the market-evaluation input/output panel pair used by the "
            "calibration and real-market evaluation workflows."
        )
    )
    parser.add_argument("--market_csv", required=True, help="Cleaned market panel with Date/Maturity/Delta quotes.")
    parser.add_argument("--calibration_csv", required=True, help="Per-date Heston parameter benchmark file.")
    parser.add_argument("--input_out", required=True, help="Destination CSV for the parameter/rate panel.")
    parser.add_argument("--output_out", required=True, help="Destination CSV for the IV surface panel.")
    parser.add_argument(
        "--value_column",
        default="ImpliedVol",
        help="Surface value column to pivot. Use ImpliedVol for the packaged market-evaluation files.",
    )
    parser.add_argument(
        "--delta_order",
        default=DEFAULT_DELTA_ORDER,
        help="Comma-separated delta order to impose in the flattened output surface.",
    )
    parser.add_argument(
        "--stop_at_date",
        default="",
        help="Optional YYYY-MM-DD cutoff. Dates after this point are excluded.",
    )
    parser.add_argument(
        "--max_dates",
        type=int,
        default=None,
        help="Optional maximum number of dates to export after sorting ascending.",
    )
    return parser.parse_args()


def parse_delta_order(raw: str) -> np.ndarray:
    values = [float(token.strip()) for token in str(raw).split(",") if token.strip()]
    if not values:
        raise ValueError("delta_order must contain at least one numeric value.")
    return np.asarray(values, dtype=float)


def require_columns(df: pd.DataFrame, required: list[str], path: Path) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {path}: {missing}")


def build_panels(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    market_path = Path(args.market_csv).expanduser().resolve()
    calibration_path = Path(args.calibration_csv).expanduser().resolve()

    market = pd.read_csv(market_path)
    calibration = pd.read_csv(calibration_path)

    require_columns(
        market,
        ["Date", "Maturity", "Delta", args.value_column, "SpotRate", "DomesticInterestRate", "ForeignInterestRate"],
        market_path,
    )
    require_columns(calibration, ["Date", *PARAMETER_COLUMNS], calibration_path)

    market["Date"] = pd.to_datetime(market["Date"])
    calibration["Date"] = pd.to_datetime(calibration["Date"])

    if args.stop_at_date:
        stop_date = pd.to_datetime(args.stop_at_date)
        market = market.loc[market["Date"] <= stop_date].copy()
        calibration = calibration.loc[calibration["Date"] <= stop_date].copy()

    # Keep the maturity axis deterministic so the flattened IV panel matches
    # the column order expected by the training and calibration code.
    tau_axis = np.sort(pd.to_numeric(market["Maturity"], errors="raise").unique())
    delta_axis = parse_delta_order(args.delta_order)
    calibration_by_date = calibration.set_index("Date")[PARAMETER_COLUMNS]

    input_rows: list[list[object]] = []
    output_rows: list[list[object]] = []

    sorted_dates = sorted(market["Date"].drop_duplicates().tolist())
    if args.max_dates is not None:
        sorted_dates = sorted_dates[: int(args.max_dates)]

    for date in sorted_dates:
        group = market.loc[market["Date"] == date].copy()
        group = group.sort_values(["Maturity", "Delta"]).reset_index(drop=True)

        rates_by_tau = group.drop_duplicates(subset="Maturity").set_index("Maturity")
        domestic_rates = [rates_by_tau.loc[t, "DomesticInterestRate"] for t in tau_axis]
        foreign_rates = [rates_by_tau.loc[t, "ForeignInterestRate"] for t in tau_axis]

        if date in calibration_by_date.index:
            params = calibration_by_date.loc[date].tolist()
        else:
            params = [np.nan] * len(PARAMETER_COLUMNS)

        input_rows.append(
            [date, *params, group["SpotRate"].iloc[0], *domestic_rates, *foreign_rates]
        )

        # Flatten the surface tau-major so the output columns match the
        # surrogate grid conventions used elsewhere in the package.
        pivot = group.pivot(index="Maturity", columns="Delta", values=args.value_column)
        pivot = pivot.reindex(index=tau_axis, columns=delta_axis)
        output_rows.append([date, *pivot.to_numpy(dtype=float).reshape(-1).tolist()])

    input_cols = ["Date", *PARAMETER_COLUMNS, "SpotRate"]
    input_cols += [f"DomesticRate_tau_{tau}" for tau in tau_axis]
    input_cols += [f"ForeignRate_tau_{tau}" for tau in tau_axis]

    output_cols = ["Date"]
    for tau in tau_axis:
        for delta in delta_axis:
            output_cols.append(f"IV_tau_{tau}_delta_{delta}")

    df_input = pd.DataFrame(input_rows, columns=input_cols).sort_values("Date")
    df_output = pd.DataFrame(output_rows, columns=output_cols).sort_values("Date")
    df_input["Date"] = df_input["Date"].dt.strftime("%Y-%m-%d")
    df_output["Date"] = df_output["Date"].dt.strftime("%Y-%m-%d")
    return df_input, df_output


def main() -> None:
    args = parse_args()
    df_input, df_output = build_panels(args)

    input_out = Path(args.input_out).expanduser().resolve()
    output_out = Path(args.output_out).expanduser().resolve()
    input_out.parent.mkdir(parents=True, exist_ok=True)
    output_out.parent.mkdir(parents=True, exist_ok=True)

    df_input.to_csv(input_out, index=False)
    df_output.to_csv(output_out, index=False)

    print(f"Saved input panel : {input_out}")
    print(f"Saved output panel: {output_out}")
    print(f"Exported dates    : {len(df_input)}")


if __name__ == "__main__":
    main()
