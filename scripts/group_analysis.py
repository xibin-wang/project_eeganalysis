"""Combine completed participant results for group ERP and statistical analysis.

Tasks:
- Review weighted ICLabel Other shares, validate inputs and reuse ERN CSV files with epoch fallback.
- Export trial amplitudes, compact participant ERPs and comparison plots.
- Fit the random-intercept LMM and pooled Delta ERN-PSWQ correlation.
- Record exclusions, diagnostics and current group-output status.

Inputs: Participant table, group settings, active data root and path_result.

Outputs: Group TSV/NPZ tables, ERP figure, model and run-state JSON in
         path_result/group_analysis; participant inputs remain in path_result/<ID>.

Usage: Call main() from main.py or import individual analysis functions.
"""

from __future__ import annotations

from pipeline_logging import print
from analysis_validation import participant_paths, load_completed_epochs, validate_ern_summary, write_run_state, resolve_channel_names
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import mne
import statsmodels.formula.api as sm
import warnings
import json
import hashlib
import time
from scipy.stats import pearsonr
from dataclasses import asdict

from constants import *
from typing import Any, TypeAlias
from numpy.typing import NDArray
from matplotlib.figure import Figure
from statsmodels.regression.mixed_linear_model import MixedLMResultsWrapper

SubjectERPs: TypeAlias = dict[tuple[str, float, int], NDArray[np.float64]]
ConditionERPs: TypeAlias = dict[tuple[float, int], NDArray[np.float64]]


def group_output_dir(path_result: Path | str) -> Path:
    """Create the group-output directory beneath the shared project result root."""
    output = Path(path_result) / "group_analysis"
    output.mkdir(parents=True, exist_ok=True)
    return output


def review_group_iclabel(
    participant_info: pd.DataFrame,
    group_config: GroupParameters,
    path_result: Path | str,
) -> tuple[pd.DataFrame, str]:
    """Report weighted Other shares and request a group-entry decision when flagged.

    Use all fitted components, including rejected ones, and zero-based component
    indices: weight = N - component + 1. Unreadable reports are flagged for an
    explicit decision. This function never deletes individual outputs.
    """
    threshold = group_config.iclabel_weighted_other_threshold
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("iclabel_weighted_other_threshold must be between 0 and 1.")

    records = []
    for pid in participant_info["participant_id"].dropna().unique():
        path = Path(path_result) / pid / f"{pid}_iclabel.tsv"
        record = dict(
            participant_id=pid, n_components=0, other_components=0,
            other_fraction=np.nan, weighted_other_fraction=np.nan,
            threshold=threshold, flagged=False, included=True, decision="not_needed", reason="",
            recommendation="",
        )
        try:
            table = pd.read_csv(path, sep="\t")
            n_components = len(table)
            components = pd.to_numeric(table["component"], errors="raise").to_numpy()
            if not n_components or not np.array_equal(np.sort(components), np.arange(n_components)):
                raise ValueError("Component indices must be unique and cover 0 through N-1.")
            if table["label"].isna().any():
                raise ValueError("ICLabel categories are missing.")
            other = table["label"].astype(str).str.strip().str.casefold().eq("other").to_numpy()
            weights = n_components - components + 1
            fraction = float(weights[other].sum() / weights.sum())
            record.update(
                n_components=n_components, other_components=int(other.sum()),
                other_fraction=float(other.mean()), weighted_other_fraction=fraction,
                flagged=fraction > threshold,
                reason="Weighted Other exceeds threshold." if fraction > threshold else "",
            )
        except (OSError, ValueError, KeyError) as exc:
            record.update(flagged=True, reason=f"ICLabel report unavailable/invalid: {exc}")
        records.append(record)

    checks = pd.DataFrame(records, columns=[
        "participant_id", "n_components", "other_components", "other_fraction",
        "weighted_other_fraction", "threshold", "flagged", "included", "decision", "reason", "recommendation",
    ])
    if checks.empty:
        return checks, "not_needed"

    display = checks[["participant_id", "n_components", "other_components", "flagged"]].copy()
    display["Other_percent"] = checks.other_fraction * 100
    display["Weighted_Other_percent"] = checks.weighted_other_fraction * 100
    print("ICLabel group-entry check: weight = N - zero-based component + 1.")
    print(display.sort_values("Weighted_Other_percent", ascending=False).to_string(
        index=False, float_format=lambda value: f"{value:.2f}"
    ))
    if not checks.flagged.any():
        return checks, "not_needed"

    print(f"Weighted Other exceeds {threshold:.0%}, or could not be assessed, for:")
    print(checks.loc[checks.flagged, ["participant_id", "reason"]].to_string(index=False))
    high_other = checks.weighted_other_fraction.gt(threshold)
    if high_other.any():
        level = ICAPrep().artifact_rejection_level
        recommendation = "Rerunning preprocessing for these participants is recommended. "
        if level < 2:
            recommendation += (
                "Please try a stricter automatic artifact-rejection level "
                f"(current artifact_rejection_level={level})."
            )
        else:
            recommendation += (
                f"Given the current artifact_rejection_level={level}, "
                "please consider rerunning in manual mode (ModeConfiguration.semi_auto=True)."
            )
        checks.loc[high_other, "recommendation"] = recommendation
        print(f"WARNING: {recommendation}")
        print("Participants recommended for reprocessing: "
              + ", ".join(checks.loc[high_other, "participant_id"]))
    print("No result files will be deleted by this menu. Force inclusion only overrides this "
          "ICLabel check; normal input/configuration validation still applies.")
    while True:
        decision = input(
            "1. Left these participants out of this group analysis\n"
            "2. Forced using all participants in this group analysis\n"
            "3. Exit to rerun individual analysis\n"
        ).strip()
        if decision in ("1", "2", "3"):
            break
        print("Please enter 1, 2 or 3.")
    checks["decision"] = decision
    if decision == "1":
        checks["included"] = ~checks.flagged
    elif decision == "3":
        checks["included"] = False
    return checks, decision


def compute_roi_erps(subject_erps: SubjectERPs) -> ConditionERPs:
    """Group subject-level ROI means by Congruency and accuracy for plotting."""
    levels = sorted({key[1] for key in subject_erps})
    n_times = len(next(iter(subject_erps.values()))) if subject_erps else 0
    result = {}

    for level in levels:
        for acc in (0, 1):
            waves = [
                wave for (_, cong, accuracy),
                wave in subject_erps.items() if cong == level and accuracy == acc
            ]
            result[(level, acc)] = np.stack(waves) if waves else np.empty((0, n_times))

    return result


def plot_roi_erps(
    erp_data: ConditionERPs,
    times_ms: NDArray[np.float64],
    group_config: GroupParameters,
    path_result: Path | str,
) -> Figure:
    """Save descriptive ROI ERP curves with participant counts for each condition."""
    cong_levels = sorted({key[0] for key in erp_data})

    if not cong_levels:
        raise ValueError("No Congruency levels available for ERP plotting.")

    path_output = group_output_dir(path_result)

    fig, axes = plt.subplots(
        int(np.ceil(len(cong_levels) / 2)), 2,
        figsize=(12, 4 * int(np.ceil(len(cong_levels) / 2))),
        squeeze=False,
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )

    for ax, cong in zip(axes.flat, cong_levels):

        for acc, color, label in [
            (1, "tab:blue", "Correct"),
            (0, "tab:red", "Incorrect"),
        ]:
            waves = erp_data[(cong, acc)]
            if len(waves) == 0:
                continue
            mean_wave = waves.mean(axis=0)
            ax.plot(
                times_ms,
                mean_wave,
                color=color,
                linewidth=2,
                label=f"{label} (N={len(waves)})",
            )

        # LMM analysis window
        tmin, tmax = group_config.win_analysis_s

        ax.axvspan(tmin * 1000, tmax * 1000, color="gray", alpha=0.15)

        ax.axvline(0, color="gray", linestyle="--")
        ax.axhline(0, color="black", linewidth=0.7)
        ax.set_title(f"Congruency = {cong:g}")
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Amplitude (µV)")
        ax.legend()

    for ax in axes.flat[len(cong_levels):]:
        ax.set_visible(False)

    fig.suptitle(f"ROI ERP: {', '.join(group_config.roi_channels)}")

    try:
        fig.savefig(
            path_output / "ROI_ERP_comparison.png",
            dpi=300,
            bbox_inches="tight"
        )
    finally:
        plt.close(fig)

    return fig


def read_roi_based(
    group_config: GroupParameters,
    participant_info: pd.DataFrame,
    folder_data: Path | str,
    path_result: Path | str | None = None,
) -> tuple[pd.DataFrame, SubjectERPs, NDArray[np.float64]]:
    """Return condition-level model rows and compact subject-condition ERP means."""

    path_result = Path(path_result) if path_result is not None else PathConstants().FOLDER_RESULT
    path_output = group_output_dir(path_result)
    expected = dict(
        filters=asdict(FilterParameters()),
        period_qc=asdict(PeriodQCConfig()),
        artifact_detection=asdict(ICAPrep()),
        ica=asdict(ICAParameters()),
        epochs=dict(asdict(ICAParameters()), final_reference="average_after_ica_and_interpolation")
    )
    expected = json.loads(json.dumps(expected))

    config = dict(
        group=asdict(group_config),
        preprocessing_expected=expected,
        formula="ACC_diff ~ C(Congruency) + PSWQ + C(Sex)",
        units="uV",
        delta_direction="error-minus-correct",
        source_policy="validated personal CSV first; compatible epochs fallback",
        congruency_source="BIDS response events matched by Trial",
        epoch_fingerprint="size and mtime_ns; no full EEG hash",
        waveform_policy="one participant at a time; retain condition means only"
    )
    config_hash = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()
    (path_output / "group_analysis_config.json").write_text(
        json.dumps(
            dict(
                created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                config_sha256=config_hash,
                mne_version=mne.__version__,
                numpy_version=np.__version__,
                pandas_version=pd.__version__,
                **config
            ),
            indent=2
        ) + "\n",
        encoding="utf-8"
    )
    columns = [
        "participant",
        "Congruency",
        "n_error",
        "n_correct",
        "mean_ern_uv",
        "mean_crn_uv",
        "ACC_diff"
    ]
    cells, compact_erps, file_checks = [], {}, []
    times_ms = None
    trial_output = path_output / "ROI_based_trial_amplitudes.tsv"
    pd.DataFrame(columns=[
        "participant",
        "Trial",
        "Congruency",
        "ACC",
        "RT",
        "amplitude"
    ]).to_csv(trial_output, sep="\t", index=False)

    for participant_id in participant_info["participant_id"].dropna().unique():
        paths = participant_paths(folder_data, path_result, participant_id)
        inputs = {
            key: paths[key]
            for key in ("epochs", "events", "summary", "state", "ern")
        }
        record = dict(
            participant_id=participant_id,
            **{key: str(file.resolve()) for key, file in inputs.items()},
            config_sha256=config_hash,
            included=False,
            n_epochs=0,
            model_source="",
            cache_reason="",
            reason=""
        )
        epochs = data = roi_waveforms = None

        try:
            for label, file in inputs.items():
                record[f"{label}_exists"] = file.is_file()
                if file.is_file():
                    stat = file.stat()
                    record[f"{label}_size"] = stat.st_size
                    record[f"{label}_mtime_ns"] = str(stat.st_mtime_ns)
                    if label != "epochs":
                        record[f"{label}_sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
            epochs, md, levels = load_completed_epochs(paths, participant_id, expected)
            roi_channels = resolve_channel_names(group_config.roi_channels, epochs.ch_names)
            bad_roi = set(roi_channels) & set(epochs.info["bads"])
            record["roi_channels"] = ",".join(roi_channels)

            if bad_roi or not len(epochs):
                raise ValueError(f"Invalid ROI or empty epochs: bad={bad_roi}, n={len(epochs)}")

            try:
                condition_df = validate_ern_summary(
                    pd.read_csv(paths["ern"]),
                    participant_id,
                    group_config,
                    md,
                    levels
                )
                record["model_source"] = "personal_ern_csv"
            except Exception as exc:
                record["cache_reason"] = str(exc)
                condition_df = None
                record["model_source"] = "epochs_recomputed"
                print(f"{participant_id}: ERN CSV unavailable/incompatible ({exc}); recomputing this participant only.")
            tmin, tmax = group_config.win_analysis_s
            time_mask = (epochs.times >= tmin - 1e-9) & (epochs.times <= tmax + 1e-9)
            if (
                tmin > tmax
                or tmin < epochs.times[0] - 1e-9
                or tmax > epochs.times[-1] + 1e-9
                or not time_mask.any()
            ):
                raise ValueError("Analysis window is not fully covered by epochs.")
            current_times = epochs.times * 1000
            if (
                times_ms is not None
                and (
                    times_ms.shape != current_times.shape
                    or not np.allclose(times_ms, current_times)
                )
            ):
                raise ValueError("Epoch time axis differs from already included participants.")
            data = epochs.get_data(picks=roi_channels, units="uV")
            if not np.isfinite(data).all():
                raise ValueError("ROI waveforms contain non-finite samples.")

            roi_waveforms = data.mean(axis=1)
            md["participant"] = participant_id
            md["amplitude"] = roi_waveforms[:, time_mask].mean(axis=1)
            participant_erps = {
                (
                    participant_id,
                    float(level),
                    int(acc)
                ): roi_waveforms[rows.index].mean(axis=0)
                for (level, acc), rows in md.groupby(["Congruency", "ACC"])
            }
            if condition_df is None:
                grouped = md.groupby(["Congruency", "ACC"])["amplitude"]
                counts = grouped.size().unstack(
                    "ACC",
                    fill_value=0
                ).reindex(index=levels, columns=[0, 1], fill_value=0)
                means = grouped.mean().unstack("ACC").reindex(
                    index=levels,
                    columns=[0, 1]
                )
                condition_df = pd.DataFrame(dict(
                    participant=participant_id,
                    Congruency=levels,
                    n_error=counts[0].to_numpy(),
                    n_correct=counts[1].to_numpy(),
                    mean_ern_uv=means[0].to_numpy(),
                    mean_crn_uv=means[1].to_numpy(),
                    ACC_diff=(means[0] - means[1]).to_numpy()
                ))
            md[[
                "participant",
                "Trial",
                "Congruency",
                "ACC",
                "RT",
                "amplitude"
            ]].to_csv(
                trial_output,
                sep="\t",
                index=False,
                header=False,
                mode="a",
                na_rep="n/a"
            )
            cells.append(condition_df[columns])
            compact_erps.update(participant_erps)
            times_ms = current_times.copy()
            record.update(included=True, n_epochs=len(epochs))
        except Exception as exc:
            record["reason"] = str(exc)
            print(f"{participant_id}: group input excluded: {exc}")
        finally:
            del epochs, data, roi_waveforms
        file_checks.append(record)

    manifest = pd.DataFrame(file_checks)
    manifest.to_csv(
        path_output / "group_input_manifest.tsv",
        sep="\t",
        index=False,
        na_rep="n/a"
    )
    cell_df = pd.concat(
        cells,
        ignore_index=True
    ) if cells else pd.DataFrame(columns=columns)
    cell_df.to_csv(
        path_output / "ROI_ERN_condition_amplitudes.tsv",
        sep="\t",
        index=False,
        na_rep="n/a"
    )
    index = [
        dict(wave_key=f"erp_{i}", participant=pid, Congruency=level, ACC=acc) for i,
        (pid, level, acc) in enumerate(compact_erps)
    ]
    pd.DataFrame(
        index,
        columns=["wave_key", "participant", "Congruency", "ACC"]
    ).to_csv(path_output / "group_subject_condition_erps.tsv", sep="\t", index=False)
    np.savez_compressed(
        path_output / "group_subject_condition_erps.npz",
        times_ms=times_ms if times_ms is not None else np.array([]),
        **{f"erp_{i}": wave for i, wave in enumerate(compact_erps.values())}
    )

    return cell_df, compact_erps, times_ms if times_ms is not None else np.array([])


def roi_based_analysis(
    participant_info: pd.DataFrame,
    data_roi_df: pd.DataFrame,
    path_result: Path | str,
    group_config: GroupParameters,
) -> tuple[MixedLMResultsWrapper | None, pd.DataFrame]:
    """Fit the unchanged model using validated participant-condition scalar values."""

    path_output = group_output_dir(path_result)
    checks, diff_df, result = [], pd.DataFrame(), None
    output_files = []

    try:
        data_roi_df = validate_ern_summary(data_roi_df, participant_id=None)
        if (
            not {"participant_id", "PSWQ", "Sex"}.issubset(participant_info.columns)
            or not participant_info["participant_id"].is_unique
        ):
            raise ValueError("Participant metadata requires unique IDs, PSWQ and Sex.")
        participant_info = participant_info.rename(columns={"participant_id": "participant"}).copy()
        participant_info["PSWQ"] = pd.to_numeric(
            participant_info["PSWQ"],
            errors="coerce"
        )
        participant_info["Sex"] = participant_info["Sex"].astype("string").str.strip().replace(
            "",
            pd.NA
        )
        diff_df = data_roi_df.copy()
        diff_df = diff_df.merge(
            participant_info[["participant", "PSWQ", "Sex"]],
            on="participant",
            how="left",
            validate="many_to_one"
        )
        diff_df["exclusion_reason"] = ""
        diff_df.loc[diff_df.n_error.eq(0), "exclusion_reason"] += "no error trials; "
        diff_df.loc[
            diff_df.n_correct.eq(0),
            "exclusion_reason"
        ] += "no correct trials; "
        diff_df.loc[
            ~np.isfinite(diff_df["PSWQ"]),
            "exclusion_reason"
        ] += "missing/invalid PSWQ; "
        diff_df.loc[diff_df["Sex"].isna(), "exclusion_reason"] += "missing Sex; "
        diff_df["included"] = diff_df["exclusion_reason"].eq("") & np.isfinite(diff_df["ACC_diff"]) & diff_df["Congruency"].notna()
        diff_df.to_csv(
            path_output / "group_cell_checks.tsv",
            sep="\t",
            index=False,
            na_rep="n/a"
        )
        output_files.append("group_cell_checks.tsv")
        checks.append(dict(
            check="trial_and_cell_counts",
            passed=True,
            detail=f"trials={int(data_roi_df[['n_error', 'n_correct']].sum().sum())}, cells={len(diff_df)}, paired_complete_cells={int(diff_df.included.sum())}"
        ))

        if data_roi_df["n_error"].sum() == 0 or data_roi_df["n_correct"].sum() == 0:
            raise ValueError("Missing correct or error response level; Delta ERN model cannot be fitted.")
        diff_df = diff_df.loc[diff_df["included"]].copy()

        levels = sorted(diff_df["Congruency"].unique())
        checks.append(dict(
            check="observed_BIDS_congruency",
            passed=len(levels) >= 2,
            detail=str(levels)
        ))
        checks.append(dict(
            check="independent_participants",
            passed=diff_df["participant"].nunique() >= 2,
            detail=str(diff_df["participant"].nunique())
        ))
        checks.append(dict(
            check="PSWQ_variation",
            passed=diff_df["PSWQ"].nunique() >= 2,
            detail=str(diff_df["PSWQ"].nunique())
        ))
        checks.append(dict(
            check="Sex_levels",
            passed=diff_df["Sex"].nunique() >= 2,
            detail=str(diff_df["Sex"].value_counts().to_dict())
        ))
        checks.append(dict(
            check="repeated_measures",
            passed=bool((diff_df.groupby("participant").size() > 1).any()),
            detail=str(diff_df.groupby("participant").size().to_dict())
        ))

        if not all(row["passed"] for row in checks):
            raise ValueError("Pre-fit checks failed; see group_fit_checks.tsv.")

        diff_df["Congruency"] = pd.Categorical(diff_df["Congruency"], categories=levels)
        diff_df["Sex"] = diff_df["Sex"].astype("category").cat.remove_unused_categories()
        diff_df.to_csv(
            path_output / "LMM_input.tsv",
            sep="\t",
            index=False,
            na_rep="n/a"
        )

        output_files.append("LMM_input.tsv")
        model = sm.mixedlm(
            "ACC_diff ~ C(Congruency) + PSWQ + C(Sex)",
            data=diff_df,
            groups=diff_df["participant"],
            re_formula="1",
            missing="raise"
        )
        rank = np.linalg.matrix_rank(model.exog)
        checks.append(dict(
            check="design_matrix_rank",
            passed=rank == model.exog.shape[1] and len(diff_df) > rank,
            detail=f"rows={len(diff_df)}, columns={model.exog.shape[1]}, rank={rank}"
        ))
        if not checks[-1]["passed"]:
            raise ValueError("Rank-deficient design matrix or insufficient residual degrees of freedom.")
        with warnings.catch_warnings(record=True) as fit_warnings:
            warnings.simplefilter("always")
            result = model.fit(reml=True)
        for warning in fit_warnings:
            checks.append(dict(
                check="fit_warning",
                passed=False,
                detail=str(warning.message)
            ))
        if (
            not result.converged
            or not np.isfinite(result.fe_params).all()
            or not np.isfinite(result.bse_fe).all()
        ):
            raise ValueError("Model did not converge or fixed-effect estimates/SEs are invalid.")
        print(result.summary(alpha=group_config.alpha))

        fe_names = result.fe_params.index
        confidence = result.conf_int(alpha=group_config.alpha).loc[fe_names]
        result_df = pd.DataFrame({
            "Effect": fe_names,
            "Beta": result.fe_params.values,
            "SE": result.bse_fe.values,
            "z": result.tvalues.loc[fe_names].values,
            "p": result.pvalues.loc[fe_names].values,
            "CI_lower": confidence[0].values,
            "CI_upper": confidence[1].values,
        })

        result.save(path_output / "LMM_model.pickle")
        output_files.append("LMM_model.pickle")
        result_df.to_csv(path_output / "LMM_results.tsv", sep="\t", index=False)
        output_files.append("LMM_results.tsv")

        significant = result_df.loc[result_df["Effect"].ne("Intercept") & result_df["p"].lt(group_config.alpha) & np.isfinite(result_df["p"])]
        for row in significant.itertuples(index=False):
            print(f"Significant effect: {row.Effect}\nBeta = {row.Beta:.4f}\np = {row.p:.4g}")
        if significant.empty:
            print(f"No significant fixed effects (p < {group_config.alpha:g}).")
        checks.append(dict(
            check="fit_status",
            passed=True,
            detail="completed; inspect any recorded fit warnings"
        ))
    except Exception as exc:
        checks.append(dict(
            check="fit_status",
            passed=False,
            detail=f"{type(exc).__name__}: {exc}"
        ))
        print(f"Mixed-effects model failed: {exc}; inspect group_fit_checks.tsv. Other group stages retain their own status.")
        result = None
    finally:
        pd.DataFrame(checks, columns=["check", "passed", "detail"]).to_csv(
            path_output / "group_fit_checks.tsv",
            sep="\t",
            index=False,
            na_rep="n/a"
        )

        output_files.append("group_fit_checks.tsv")
        diff_df.attrs["output_files"] = output_files

    return result, diff_df


def export_pswq_correlation(
    participant_info: pd.DataFrame,
    condition_df: pd.DataFrame,
    path_result: Path | str,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Export unadjusted Pearson r using one pooled error-minus-correct value per person."""
    path_output = group_output_dir(path_result)
    summary = dict(
        method="Pearson",
        n=0,
        r=np.nan,
        p=np.nan,
        ci_lower=np.nan,
        ci_upper=np.nan,
        confidence_level=1-alpha,
        status="failed",
        reason="",
        aggregation="pooled retained trials; error minus correct; one row per participant"
    )
    pooled = pd.DataFrame(columns=[
        "participant",
        "n_error",
        "n_correct",
        "delta_ern_uv",
        "PSWQ",
        "included",
        "reason"
    ])

    try:
        if (
            not {"participant_id", "PSWQ"}.issubset(participant_info)
            or not participant_info.participant_id.is_unique
        ):
            raise ValueError("Correlation requires unique participant IDs and PSWQ.")
        table = validate_ern_summary(condition_df, None)
        for count, mean, total in (
            ("n_error", "mean_ern_uv", "error_sum"),
            ("n_correct", "mean_crn_uv", "correct_sum")
        ):
            table[mean] = pd.to_numeric(table[mean], errors="raise")
            if not np.isfinite(table.loc[table[count].gt(0), mean]).all():
                raise ValueError("Missing amplitude for observed correlation trials.")
            table[total] = table[count] * table[mean].fillna(0)
        pooled = table.groupby("participant")[[
            "n_error",
            "n_correct",
            "error_sum",
            "correct_sum"
        ]].sum().reset_index()
        pooled["delta_ern_uv"] = (pooled.error_sum / pooled.n_error.replace(
            0,
            np.nan
        ) - pooled.correct_sum / pooled.n_correct.replace( 0, np.nan ))
        metadata = participant_info[[
            "participant_id",
            "PSWQ"
        ]].rename(columns={"participant_id": "participant"}).copy()
        metadata["PSWQ"] = pd.to_numeric(metadata["PSWQ"], errors="coerce")
        pooled = pooled.merge(
            metadata,
            on="participant",
            how="left",
            validate="one_to_one"
        )
        pooled["reason"] = ""
        pooled.loc[pooled.n_error.eq(0), "reason"] += "no error trials; "
        pooled.loc[pooled.n_correct.eq(0), "reason"] += "no correct trials; "
        pooled.loc[~np.isfinite(pooled.PSWQ), "reason"] += "missing/invalid PSWQ; "
        pooled["included"] = pooled.reason.eq("") & np.isfinite(pooled.delta_ern_uv)
        selected = pooled.loc[pooled.included]
        summary["n"] = len(selected)
        if (
            len(selected) < 3
            or selected.PSWQ.nunique() < 2
            or selected.delta_ern_uv.nunique() < 2
        ):
            summary.update(
                status="insufficient_data",
                reason="Need at least three participants and variation in PSWQ/Delta ERN."
            )
        else:
            result = pearsonr(selected.PSWQ, selected.delta_ern_uv)
            interval = result.confidence_interval(confidence_level=1-alpha)
            if not np.isfinite([result.statistic, result.pvalue]).all():
                raise ValueError("Correlation estimate is not finite.")
            summary.update(
                status="completed",
                r=float(result.statistic),
                p=float(result.pvalue),
                ci_lower=float(interval.low),
                ci_upper=float(interval.high)
            )
    except Exception as exc:
        summary.update(status="failed", reason=f"{type(exc).__name__}: {exc}")

    pooled.to_csv(
        path_output / "PSWQ_correlation_input.tsv",
        sep="\t",
        index=False,
        na_rep="n/a"
    )
    pd.DataFrame([summary]).to_csv(
        path_output / "PSWQ_correlation.tsv",
        sep="\t",
        index=False,
        na_rep="n/a"
    )

    return summary


def write_group_summary(
    participant_info: pd.DataFrame,
    group_config: GroupParameters,
    folder_data: Path | str,
    path_result: Path | str,
    state: dict[str, Any],
    cells: pd.DataFrame | None,
    model: MixedLMResultsWrapper | None,
    correlation: dict[str, Any] | None,
) -> None:
    """Summarize this attempt's non-image operations, exclusions and statistical results."""
    output = group_output_dir(path_result)
    files = set(state["outputs"])
    analysis_status = (
        "cancelled" if state["status"] == "cancelled"
        else "failed" if state["error"] else "no_inputs" if cells is not None and cells.empty
        else "completed" if state["model_status"] == state["correlation_status"] == "completed"
        else "partial"
    )
    lines = [
        "GROUP ANALYSIS SUMMARY",
        f"Non-image analysis status: {analysis_status}",
        f"Started (UTC): {state['started_utc']}",
        f"Ended (UTC): {state['ended_utc']}",
        f"Error: {state['error'] or 'none'}",
        f"Active data: {Path(folder_data).resolve()}",
        f"Participant result root: {Path(path_result).resolve()}",
        f"Group output directory: {output.resolve()}",
        "",
        "SETTINGS AND OPERATIONS",
        f"ROI channels: {', '.join(group_config.roi_channels)}",
        f"Amplitude window (s): {group_config.win_analysis_s}",
        "Amplitude unit: uV; ROI channels and time samples are averaged.",
        "Delta ERN: incorrect minus correct.",
        f"Alpha: {group_config.alpha:g}; confidence level: {1-group_config.alpha:g}",
        "Input policy: validate completed epochs and source/configuration compatibility.",
        "Reuse compatible individual ERN CSVs; otherwise recompute condition amplitudes from epochs.",
        "CSV fallback does not create or overwrite individual submission CSVs.",
        "Extract trial ROI amplitudes and compact participant-condition ERP arrays from epochs.",
        f"Input/ROI extraction: {'completed' if cells is not None else 'not completed'}",
        f"Pearson correlation: {state['correlation_status']}",
        f"Mixed-effects model: {state['model_status']}",
        "",
        "PARTICIPANTS AND INPUT SOURCES",
        f"Participants presented to group analysis: {participant_info.get('participant_id', pd.Series(dtype=str)).nunique()}",
    ]

    def read_current_table(name: str) -> pd.DataFrame:
        """Read only a table registered as written during this attempt."""
        if name not in files:
            return pd.DataFrame()
        try:
            return pd.read_csv(output / name, sep="\t")
        except pd.errors.EmptyDataError:
            return pd.DataFrame()

    def append_table(title: str, table: pd.DataFrame) -> None:
        """Append a complete readable table without console truncation."""
        lines.extend(["", title, table.to_string(index=False, float_format=lambda x: f"{x:.6g}")
                      if not table.empty else "No rows available."])

    entry_path = output / "group_entry_checks.tsv"
    if entry_path.is_file():
        files.add("group_entry_checks.tsv")
        entry = pd.read_csv(entry_path, sep="\t")
        lines.append(f"Main entry screening: {len(entry)} checked; {int(entry.included.sum())} eligible.")
        append_table("ENTRY EXCLUSIONS", entry.loc[~entry.included, ["participant_id", "reason"]])
    iclabel_checks = read_current_table("group_iclabel_checks.tsv")
    if not iclabel_checks.empty:
        lines.extend([
            "",
            "ICLABEL GROUP-ENTRY CHECK",
            "Weights: N - zero-based component + 1; all fitted components, before rejection.",
            f"Weighted Other threshold: > {group_config.iclabel_weighted_other_threshold:.0%}",
            f"Decision: {state['iclabel_decision']} (1=exclude flagged, 2=force all, 3=return to individual analysis, not_needed=no flagged inputs)",
            f"Flagged: {int(iclabel_checks.flagged.sum())}; selected to proceed: {int(iclabel_checks.included.sum())}",
        ])
        append_table("ICLABEL PARTICIPANT STATISTICS AND DECISIONS", iclabel_checks)
    manifest = read_current_table("group_input_manifest.tsv")
    if not manifest.empty:
        included = manifest.loc[manifest.included]
        lines.extend([
            f"Inputs included: {len(included)}; excluded: {len(manifest)-len(included)}",
            f"Retained epochs across included inputs: {int(included.n_epochs.sum())}",
            f"Condition-amplitude sources: {included.model_source.value_counts().to_dict()}",
        ])
        append_table("INPUT EXCLUSIONS", manifest.loc[~manifest.included, ["participant_id", "reason"]])
        append_table("CSV FALLBACK DETAILS", included.loc[
            included.model_source.eq("epochs_recomputed"), ["participant_id", "cache_reason"]
        ])
    else:
        lines.append("Input manifest unavailable or contains no participants.")
    if cells is not None and not cells.empty:
        lines.extend([
            f"Condition cells: {len(cells)}",
            f"Incorrect trials: {int(cells.n_error.sum())}; correct trials: {int(cells.n_correct.sum())}",
        ])
        descriptive = cells.groupby("Congruency").agg(
            participants=("participant", "nunique"),
            valid_delta_cells=("ACC_diff", "count"),
            n_error=("n_error", "sum"), n_correct=("n_correct", "sum"),
            mean_ern_uv=("mean_ern_uv", "mean"), mean_crn_uv=("mean_crn_uv", "mean"),
            mean_delta_uv=("ACC_diff", "mean"), sd_delta_uv=("ACC_diff", "std"),
        ).reset_index()
        append_table("CONDITION DESCRIPTIVES (available participant means; unweighted)", descriptive)

    lines.extend(["", "POOLED DELTA ERN / PSWQ CORRELATION",
                  "One observation per participant; pool incorrect and correct trials separately across conditions.",
                  "Unadjusted two-sided Pearson correlation; Sex is not a covariate."])
    if correlation is not None:
        lines.extend(f"{key}: {correlation[key]}" for key in (
            "status", "n", "r", "p", "ci_lower", "ci_upper", "confidence_level", "reason"
        ))
        pooled = read_current_table("PSWQ_correlation_input.tsv")
        if not pooled.empty:
            append_table("CORRELATION EXCLUSIONS", pooled.loc[~pooled.included, ["participant", "reason"]])
    else:
        lines.append("Not reached.")

    lines.extend(["", "LINEAR MIXED-EFFECTS MODEL",
                  "Formula: ACC_diff ~ C(Congruency) + PSWQ + C(Sex)",
                  "Participant random intercept; estimation: REML."])
    cell_checks = read_current_table("group_cell_checks.tsv")
    if not cell_checks.empty:
        selected = cell_checks.loc[cell_checks.included]
        lines.append(f"Eligible model cells: {len(selected)}/{len(cell_checks)}; participants: {selected.participant.nunique()}")
        append_table("MODEL CELL EXCLUSIONS", cell_checks.loc[
            ~cell_checks.included, ["participant", "Congruency", "exclusion_reason"]
        ])
    if model is not None:
        lines.extend([
            f"Converged: {model.converged}; observations: {int(model.nobs)}",
            f"Random-intercept variance: {float(np.asarray(model.cov_re)[0, 0]):.6g}",
            f"Residual variance: {model.scale:.6g}; log likelihood: {model.llf:.6g}",
        ])
        effects = read_current_table("LMM_results.tsv")
        append_table("FIXED EFFECTS", effects)
        significant = effects.loc[effects.Effect.ne("Intercept") & effects.p.lt(group_config.alpha), "Effect"]
        lines.append("Significant non-intercept effects: " + (", ".join(significant) or "none"))
    else:
        lines.append("No successful model available for this attempt.")
    append_table("MODEL CHECKS AND WARNINGS", read_current_table("group_fit_checks.tsv"))
    lines.extend(["", "CURRENT NON-IMAGE OUTPUTS", "group_analysis_state.json"])
    lines.extend(sorted(name for name in files if Path(name).suffix.lower() not in {".png", ".jpg", ".jpeg", ".svg", ".pdf"}))
    (output / "group_analysis_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(
    participant_info: pd.DataFrame,
    group_config: GroupParameters,
    folder_data: Path | str,
    path_result: Path | str,
) -> dict[str, Any]:
    """Run group data loading, correlation, plotting and LMM with stage status tracking."""
    presented_info = participant_info.copy()
    path_output = group_output_dir(path_result)
    state_path = path_output / "group_analysis_state.json"
    state = dict(
        status="running",
        started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        model_status="not_run",
        correlation_status="not_run",
        plot_status="not_run",
        outputs=[],
        error=""
    )
    write_run_state(state_path, state)
    cells = model = correlation = None

    try:
        print("Group step 1: weighted ICLabel Other screening.")
        iclabel_checks, decision = review_group_iclabel(participant_info, group_config, path_result)
        iclabel_checks.to_csv(path_output / "group_iclabel_checks.tsv", sep="\t", index=False)
        state["outputs"].append("group_iclabel_checks.tsv")
        state["iclabel_decision"] = decision
        if decision == "3":
            state["status"] = "cancelled"
            print("Group analysis cancelled. Return to individual analysis; use Force rerun "
                  "to regenerate existing results. Edit constants.py and restart to change "
                  "the artifact level or manual mode.")
            return state
        selected_ids = iclabel_checks.loc[iclabel_checks.included, "participant_id"]
        participant_info = participant_info.loc[participant_info.participant_id.isin(selected_ids)].copy()
        print(f"Group step 2: ROI input validation/extraction for {len(participant_info)} selected participants.")
        cells, erps, times = read_roi_based(
            group_config,
            participant_info,
            folder_data,
            path_result
        )
        state["outputs"].extend([
            "group_input_manifest.tsv",
            "ROI_based_trial_amplitudes.tsv",
            "ROI_ERN_condition_amplitudes.tsv",
            "group_subject_condition_erps.tsv",
            "group_subject_condition_erps.npz",
            "group_analysis_config.json"
        ])
        print("Group step 3: pooled Delta ERN / PSWQ correlation.")
        correlation = export_pswq_correlation(
            participant_info,
            cells,
            path_result,
            group_config.alpha
        )
        state["correlation_status"] = correlation["status"]
        state["outputs"].extend(["PSWQ_correlation.tsv", "PSWQ_correlation_input.tsv"])
        if erps:
            try:
                print("Group step 4: descriptive ROI ERP plotting.")
                plot_roi_erps(compute_roi_erps(erps), times, group_config, path_result)
                state["plot_status"] = "completed"
                state["outputs"].append("ROI_ERP_comparison.png")
            except Exception as exc:
                state.update(plot_status="failed", plot_error=str(exc))
                print(f"ERP plotting failed: {exc}; continuing with model analysis.")
        else:
            print("Group step 4 skipped: no ROI ERP waveforms available.")
        print("Group step 5: random-intercept LMM (REML).")
        model, model_cells = roi_based_analysis(
            participant_info,
            cells,
            path_result,
            group_config
        )
        state["model_status"] = "completed" if model is not None else "failed"
        state["outputs"].extend(model_cells.attrs["output_files"])
        successful = model is not None and correlation["status"] == "completed"
        state["status"] = (
            "no_inputs"
            if cells.empty else "completed"
            if successful
            and state["plot_status"] == "completed" else "partial"
        )
    except BaseException as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        state["ended_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        state["outputs"].append("group_analysis_summary.txt")
        try:
            write_group_summary(presented_info, group_config, folder_data, path_result,
                                state, cells, model, correlation)
        except Exception as exc:
            state["outputs"].remove("group_analysis_summary.txt")
            state["summary_error"] = f"{type(exc).__name__}: {exc}"
            if state["status"] == "completed":
                state["status"] = "partial"
            print(f"Group summary could not be written: {exc}")
        write_run_state(state_path, state)
        print(f"Group analysis finished: {state['status']}; model={state['model_status']}, "
              f"correlation={state['correlation_status']}, plot={state['plot_status']}.")

    return state
