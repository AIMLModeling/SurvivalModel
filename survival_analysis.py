from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from lifelines import CoxPHFitter, KaplanMeierFitter
except ImportError as exc:  # pragma: no cover - user environment dependency
    raise SystemExit(
        "Missing dependency: lifelines. Install with `pip install lifelines`."
    ) from exc


def _load_life_table(path: Path, sex_label: str) -> pd.DataFrame:
    """
    Load a life table CSV for a given sex and compute additional survival metrics.
    Args:
        path (Path): Path to the CSV file containing life table data.
        sex_label (str): "male" or "female" to select appropriate columns.
    Returns:
        pd.DataFrame: Life table with normalized survival (survival_lx),
                      age-specific death probabilities (qx), and numeric sex code.
    """
    df = pd.read_csv(path)
    if sex_label == "male":
        df = df.rename(
            columns={"lx_male": "lx", "dx_male": "dx", "Tx_male": "Tx"}
        )
    else:
        df = df.rename(
            columns={"lx_female": "lx", "dx_female": "dx", "Tx_female": "Tx"}
        )
    df["sex"] = sex_label
    df["sex_code"] = 1 if sex_label == "female" else 0
    df["survival_lx"] = df["lx"] / df["lx"].iloc[0]
    df["qx"] = df["dx"] / df["lx"].replace(0, np.nan)
    return df


def _build_km_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert a life table DataFrame into a format suitable for Kaplan-Meier fitting.
    Args:
        df (pd.DataFrame): Life table for one sex.
    Returns:
        pd.DataFrame: Dataset with columns 'duration', 'event', and 'weight' for Kaplan-Meier.
    """
    max_age = df["Age"].max()
    durations = df["Age"] + 1
    events = np.ones(len(df), dtype=int)
    weights = df["dx"].astype(float)
    km_df = pd.DataFrame(
        {
            "duration": durations,
            "event": events,
            "weight": weights,
        }
    )
    survivors_end = float(df.loc[df["Age"] == max_age, "lx"].iloc[0]) - float(
        df.loc[df["Age"] == max_age, "dx"].iloc[0]
    )
    if survivors_end > 0:
        km_df = pd.concat(
            [
                km_df,
                pd.DataFrame(
                    {
                        "duration": [max_age + 1],
                        "event": [0],
                        "weight": [survivors_end],
                    }
                ),
            ],
            ignore_index=True,
        )
    return km_df


def _build_cox_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare a dataset for Cox Proportional Hazards modeling from a life table.
    Args:
        df (pd.DataFrame): Life table for one sex.
    Returns:
        pd.DataFrame: Combined event and censored dataset with covariates 'sex_code' and 'age_at_entry'.
    """
    cox_df = pd.DataFrame(
        {
            "duration": np.ones(len(df)),
            "event": 1,
            "weight": df["dx"].astype(float),
            "sex_code": df["sex_code"],
            "age_at_entry": df["Age"].astype(float),
        }
    )
    censored_df = pd.DataFrame(
        {
            "duration": np.ones(len(df)),
            "event": 0,
            "weight": (df["lx"] - df["dx"]).astype(float),
            "sex_code": df["sex_code"],
            "age_at_entry": df["Age"].astype(float),
        }
    )
    combined = pd.concat([cox_df, censored_df], ignore_index=True)
    return combined.loc[combined["weight"] > 0].reset_index(drop=True)


def main() -> None:
    """
    Run the full survival analysis pipeline:
    1. Load male and female life tables.
    2. Save combined life table with survival metrics.
    3. Build Kaplan-Meier datasets and compute survival functions by sex.
    4. Build Cox model dataset, fit Cox Proportional Hazards model, and save summary.
    5. Plot and save:
       - Cox model hazard ratios
       - Cox model formula diagram
       - Kaplan-Meier survival curves
       - Kaplan-Meier formula diagram
    """
    base_dir = Path(__file__).resolve().parent
    output_dir = base_dir / "outputs"
    output_dir.mkdir(exist_ok=True)

    male = _load_life_table(base_dir / "life_expectancy_male.csv", "male")
    female = _load_life_table(base_dir / "life_expectancy_female.csv", "female")

    combined = pd.concat([male, female], ignore_index=True)
    combined.to_csv(output_dir / "life_table_with_survival.csv", index=False)

    km_results = []
    kmf = KaplanMeierFitter()
    for sex_label, df in combined.groupby("sex"):
        km_df = _build_km_dataset(df)
        kmf.fit(
            km_df["duration"],
            event_observed=km_df["event"],
            weights=km_df["weight"],
            label=sex_label,
        )
        survival = kmf.survival_function_.reset_index()
        survival.columns = ["age", "survival_km"]
        survival["sex"] = sex_label
        km_results.append(survival)
    km_out = pd.concat(km_results, ignore_index=True)
    km_out.to_csv(output_dir / "kaplan_meier_survival.csv", index=False)

    cox_df = pd.concat(
        [_build_cox_dataset(male), _build_cox_dataset(female)], ignore_index=True
    )
    cph = CoxPHFitter()
    cph.fit(
        cox_df,
        duration_col="duration",
        event_col="event",
        weights_col="weight",
        formula="sex_code + age_at_entry",
    )
    cph.summary.to_csv(output_dir / "cox_summary.csv")

    summary = cph.summary.reset_index().rename(columns={"index": "covariate"})
    summary = summary.sort_values("coef")
    y_positions = np.arange(len(summary))

    fig, ax = plt.subplots()
    ax.errorbar(
        summary["exp(coef)"],
        y_positions,
        xerr=[
            summary["exp(coef)"] - summary["exp(coef) lower 95%"],
            summary["exp(coef) upper 95%"] - summary["exp(coef)"],
        ],
        fmt="s",
        color="black",
        ecolor="black",
        capsize=3,
    )
    ax.axvline(1.0, linestyle="--", color="gray")
    ax.set_yticks(y_positions)
    ax.set_yticklabels(summary["covariate"])
    ax.set_xlabel("HR (95% CI)")
    ax.set_title("Cox Model Hazard Ratios")
    fig.tight_layout()
    plt.show()
    fig.savefig(output_dir / "cox_coefficients_hr.png", bbox_inches="tight")
    plt.close(fig)

    formula = (
        r"$h(t \mid x) = h_0(t)\,\exp(\beta_1\,\mathrm{sex\_code}"
        r" + \beta_2\,\mathrm{age\_at\_entry})$"
    )
    definitions = (
        r"$h(t \mid x)$: hazard at years since entry $t$ for covariates $x$" "\n"
        r"$h_0(t)$: baseline hazard over years since entry $t$" "\n"
        r"$\beta_1, \beta_2$: Cox coefficients" "\n"
        r"$\mathrm{sex\_code}$: 1=female, 0=male" "\n"
        r"$\mathrm{age\_at\_entry}$: age at interval start"
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axis("off")
    ax.text(0.5, 0.72, formula, ha="center", va="center", fontsize=16)
    ax.text(0.5, 0.32, definitions, ha="center", va="center", fontsize=11)
    fig.tight_layout()
    fig.savefig(output_dir / "cox_model_formula.png", bbox_inches="tight")
    plt.close(fig)

    km_plot = (
        km_out.pivot(index="age", columns="sex", values="survival_km")
        .sort_index()
        .plot(
            title="Kaplan-Meier Survival by Sex",
            xlabel="Age",
            ylabel="Survival Probability",
        )
    )
    km_plot.figure.savefig(output_dir / "kaplan_meier_survival.png", bbox_inches="tight")

    km_formula = (
        r"$\hat{S}(t) = \prod_{t_i \leq t} \left(1 - \frac{d_i}{n_i}\right)$"
    )
    km_definitions = (
        r"$\hat{S}(t)$: estimated survival probability by time $t$" "\n"
        r"$t_i$: ordered event times" "\n"
        r"$d_i$: number of events at $t_i$" "\n"
        r"$n_i$: number at risk just before $t_i$"
    )
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.axis("off")
    ax.text(0.5, 0.70, km_formula, ha="center", va="center", fontsize=16)
    ax.text(0.5, 0.30, km_definitions, ha="center", va="center", fontsize=11)
    fig.tight_layout()
    fig.savefig(output_dir / "kaplan_meier_formula.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()