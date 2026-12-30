"""Perform individual ICA, response epoching and ERN extraction.

Tasks:
- Run continuous preprocessing and artifact preparation.
- Fit ICA, classify components and optionally repeat validated review.
- Apply ICA, optional interpolation, final reference and optional baseline to response epochs; calculate ERN.

Inputs: Participant ID, data/result paths and filter/ICA/epoch settings.

Outputs: Pre-ICA EEG, ICA model, cleaned epochs, ICLabel and ERN tables.

Usage: Call analysis_individual(); supply epoch_config for final epochs/ERN.
"""

from __future__ import annotations

from pipeline_logging import print, timed_step, timed_stage, participant_log, log_interpolation, log_ica_attempt
from analysis_validation import match_bids_responses, validate_ica_parameters, resolve_channel_names
import pandas as pd
import numpy as np
import mne
from mne.preprocessing import ICA
from mne_icalabel.iclabel import iclabel_label_components
from pathlib import Path

from constants import*
from preprocess import main as preprocess_local, ref_data, boundary_filtering
from ica_preparation import main as ica_preparation, review_for_ica
from typing import Literal
from contextlib import contextmanager
from contextvars import ContextVar
from collections.abc import Iterator
import logging


_ica_attempts: ContextVar[dict[str, int] | None] = ContextVar("ica_attempts", default=None)


@contextmanager
def ica_attempt_limit(limit: int) -> Iterator[None]:
    """Share one attempt budget across a participant's initial fit and requested refits."""
    if _ica_attempts.get() is not None:
        yield
        return
    token = _ica_attempts.set(dict(count=0, limit=limit))
    try:
        yield
    finally:
        _ica_attempts.reset(token)


def start_ica_attempt(reason: str) -> None:
    """Count a fit/restart and stop before starting an attempt beyond the budget."""
    state = _ica_attempts.get()
    if state is None:
        return
    if state["count"] >= state["limit"]:
        raise RuntimeError(
            f"ICA failed: maximum fitting attempts exceeded (limit={state['limit']}; "
            "initial fit, numerical restarts and requested refits counted)."
        )
    state["count"] += 1
    log_ica_attempt(state["count"], state["limit"], reason)


class InfomaxAttemptFilter(logging.Filter):
    """Bound native Infomax restarts using a context-local participant counter."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Intercept native restart notices; leave unrelated fits/logging unchanged."""
        if _ica_attempts.get() is None or record.module != "infomax_":
            return True
        message = record.getMessage()
        if "re-starting" in message:
            start_ica_attempt("Infomax numerical restart")
        # Verbose=True enables native restart notices without flooding every step.
        return not message.startswith("step ")


logging.getLogger("mne").addFilter(InfomaxAttemptFilter())


@timed_step("ICA fitting")
def run_ica(
    raw_bids: mne.io.BaseRaw,
    cfg: ICAParameters,
) -> tuple[mne.io.BaseRaw, ICA]:
    """Fit ICA on a separate training copy while preserving the analysis data."""
    validate_ica_parameters(cfg)
    raw_ica = raw_bids.copy().load_data()

    # Optional if you want to train ICA with another highpass threshold
    if cfg.if_transfer:
        with timed_stage("ICA training highpass"):
            with boundary_filtering(raw_ica):
                raw_ica.filter(
                    l_freq=cfg.highpass_train,
                    h_freq=None,
                    skip_by_annotation=("edge", "bad"),
                )

    else:
        print("ICA training highpass skipped (if_transfer=False); using the analysis filter band.")
    print(
        f"ICA training input: {raw_ica.info['sfreq']:g} Hz sampling; "
        f"{raw_ica.info['highpass']:g}-{raw_ica.info['lowpass']:g} Hz recorded filter band; "
        "BAD intervals omitted during fit; boundary alone does not omit samples."
    )

    excluded = {name.strip().casefold() for name in cfg.exclude_channels}
    picks = [
        pick for pick in mne.pick_types(raw_ica.info, eeg=True, eog=False, exclude="bads")
        if raw_ica.ch_names[pick].casefold() not in excluded
    ]
    if len(picks) < 2:
        raise ValueError("ICA requires at least two eligible EEG channels after exclusions.")
    print(f"ICA training channels ({len(picks)}): {', '.join(raw_ica.ch_names[p] for p in picks)}")
    print(f"ICA named channel exclusions: {', '.join(cfg.exclude_channels) or 'none'}; marked bad channels and EOG are also excluded.")

    ica = ICA(
        n_components=cfg.component_number,
        method="infomax",
        fit_params=dict(extended=True, verbose=True),
        random_state=cfg.ica_seed,
        max_iter=cfg.max_iterations,
    )

    with ica_attempt_limit(cfg.max_attempts):
        start_ica_attempt("initial fit or requested refit")
        ica.fit(raw_ica, picks=picks, reject_by_annotation=True)
        print(f"ICA final fit iterations: {ica.n_iter_}/{cfg.max_iterations}; fitted components: {ica.n_components_}.")
        if ica.n_iter_ >= cfg.max_iterations:
            print("ICA iteration limit reached: inspect the decomposition; this alone does not establish convergence or failure.")

    return raw_ica, ica


@timed_step("ICLabel evaluation")
def ica_eval(
    raw_ica: mne.io.BaseRaw,
    ica: ICA,
    cfg: ICAParameters,
    p_id: str,
    path_result: Path,
) -> tuple[bool, ICA]:
    """Classify ICA components, save probabilities and select components for removal."""

    data = raw_ica.get_data(reject_by_annotation="omit")
    raw_clean = mne.io.RawArray(data, raw_ica.info.copy())
    if_re_run = False

    probabilities = iclabel_label_components(
        raw_clean,
        ica,
        inplace=True,
        backend="onnx",
    )
    classes = [
        "brain",
        "muscle artifact",
        "eye blink",
        "heart beat",
        "line noise",
        "channel noise",
        "other",
    ]

    predicted = probabilities.argmax(axis=1)
    results = pd.DataFrame({
        "component": np.arange(ica.n_components_),
        "name": [f"ICA{i:03d}" for i in range(ica.n_components_)],
        "label": [classes[i] for i in predicted],
        "confidence": probabilities.max(axis=1),
        "reject":( (probabilities.max(axis=1) >= cfg.label_threshold) & ~np.isin(
            np.array(classes)[predicted],
            ["brain", "other"]
        ) ),
    })

    for index, label in enumerate(classes):
        results[f"p_{label.replace(' ', '_')}"] = probabilities[:, index]

    print(results[["name", "label", "confidence"]].to_string(index=False))
    n_other = int(results["label"].eq("other").sum())
    n_components = len(results)
    other_fraction = n_other / n_components
    print(f"ICLabel other: {n_other}/{n_components} ({other_fraction:.1%})")

    if other_fraction > cfg.n_other_threshold:
        if_re_run = True
        print(
            f"WARNING: ICLabel Other count share exceeds {cfg.n_other_threshold:.0%}. "
            "This is the unweighted share, not the group-entry weighted criterion."
        )
        print(
            "Manual mode: review/refit will be offered."
            if ModeConfiguration().semi_auto else
            "Automatic mode: keeping this fit and continuing; no automatic refit is triggered by Other share."
        )

    results.to_csv(
        path_result / p_id / f"{p_id}_iclabel.tsv",
        sep="\t",
        index=False,
    )

    ica.exclude = results.loc[results["reject"], "component"].astype(int).tolist()

    return if_re_run, ica


@participant_log
def analysis_individual(
    filter_config: FilterParameters,
    ica_config: ICAParameters,
    p_id: str,
    folder_data: Path,
    path_result: Path | str,
    epoch_config: ICAParameters | None = None,
    force: bool = False,
) -> tuple[mne.io.BaseRaw, mne.io.BaseRaw, ICA] | Literal["skipped"] | None:
    """Preprocess one participant, fit ICA and optionally export final epochs and ERN."""
    validate_ica_parameters(ica_config)
    if epoch_config is not None:
        validate_ica_parameters(epoch_config)

    path_result = Path(path_result)
    path_data = Path(folder_data) / p_id / "eeg"
    path_result.joinpath(p_id).mkdir(parents=True, exist_ok=True)

    # ----------------------- Data preparation  ---------------------------
    data = preprocess_local(p_id, filter_config, folder_data, path_result)
    data_before_ica = ica_preparation(
        data,
        p_id=p_id,
        path_data=path_data,
        path_result=path_result
    )

    # ------------------------- Run ICA -----------------------------------
    with ica_attempt_limit(ica_config.max_attempts):
        while True:
            data_ica, ica = run_ica(data_before_ica, ica_config)
            if_re_run, ica_exclude = ica_eval(
                data_ica,
                ica,
                ica_config,
                p_id=p_id,
                path_result=path_result
            )
            if not if_re_run or not ModeConfiguration().semi_auto:
                break

            while True:
                decision = input("Review artifacts and rerun ICA? (y/n): ").strip().lower()
                if decision in ("y", "n"):
                    break
                print("Please enter y or n.")
            if decision == "n":
                break
            data_before_ica = review_for_ica(data_before_ica, p_id, path_result)

    with timed_stage("Save pre-ICA data and ICA model"):
        data_before_ica.save(
            path_data / f"{p_id}_task_Flanker_eeg_before_ica.fif",
            overwrite=True,
        )
        ica.save(path_data / f"{p_id}_ica.fif", overwrite=True)

    if epoch_config is not None:
        make_epochs(data_before_ica, ica, epoch_config, p_id, path_data, path_result)
        return None

    return data_before_ica, data_ica, ica


@timed_step("Epoch creation and ERN")
def make_epochs(
    data_ica: mne.io.BaseRaw,
    ica: ICA,
    epoch_config: ICAParameters,
    p_id: str,
    path_data: Path,
    path_result: Path | str,
) -> mne.Epochs:
    """Create configured epochs, apply ICA, optional interpolation/baseline and export ERN."""
    validate_ica_parameters(epoch_config)
    response_idx = np.array(
        [
            i for i,
            extra in enumerate(data_ica.annotations.extras) if str(extra.get(
                "Event",
                ""
            )).strip().casefold() == "response"
        ],
        dtype=int
    )

    if response_idx.size == 0:
        raise ValueError(f"{p_id}: no response events available for epoch creation.")

    samples = np.round(
        data_ica.annotations.onset[response_idx] * data_ica.info["sfreq"]
    ).astype(int)
    events = np.column_stack([
        samples,
        np.zeros(len(samples), dtype=int),
        np.ones(len(samples), dtype=int),
    ])

    metadata = pd.DataFrame([
        dict(data_ica.annotations.extras[i])
        for i in response_idx
    ])
    metadata["annotation_description"] = data_ica.annotations.description[response_idx]
    metadata["annotation_index"] = response_idx

    for col in ["Trial", "Congruency", "RT", "ACC"]:
        metadata[col] = pd.to_numeric(
            metadata[col],
            errors="coerce"
        ) if col in metadata else np.nan

    metadata, levels = match_bids_responses(
        metadata,
        Path(path_data) / f"{p_id}_task-Flanker_events.tsv"
    )

    with timed_stage("Epoch construction and annotation rejection"):
        epochs = mne.Epochs(
            data_ica,
            events=events,
            event_id={"response": 1},
            tmin=epoch_config.epoch_window[0],
            tmax=epoch_config.epoch_window[1],
            baseline=None,
            metadata=metadata,
            reject_by_annotation=True,
            preload=True,
        )
        # Boundary events are not BAD intervals. Reject epochs containing their
        # onset explicitly, including the first and last epoch samples.
        boundary_samples = np.array([
            ann["onset"] * data_ica.info["sfreq"]
            for ann in data_ica.annotations
            if "boundary" in str(ann["description"]).casefold()
        ])
        offsets = np.round(epochs.times[[0, -1]] * data_ica.info["sfreq"]).astype(int)
        starts = epochs.events[:, 0] + offsets[0]
        stops = epochs.events[:, 0] + offsets[1]
        crosses_boundary = np.zeros(len(epochs), dtype=bool)
        for sample in boundary_samples:
            crosses_boundary |= (starts <= sample + 1e-7) & (stops >= sample - 1e-7)
        epochs.drop(np.flatnonzero(crosses_boundary), reason="boundary")

    with timed_stage("Apply ICA, interpolation, reference, optional baseline and save epochs"):
        with timed_stage("ICA application to epochs"):
            ica.apply(epochs)
        if epoch_config.bad_channel_interpolation and epochs.info["bads"]:
            with timed_stage("Bad-channel interpolation"):
                interpolated_channels = list(epochs.info["bads"])
                epochs.interpolate_bads(reset_bads=True)
                log_interpolation(interpolated_channels)
        else:
            print("Bad-channel interpolation skipped: disabled or no channels remain marked bad.")
        with timed_stage("Final average reference"):
            epochs = ref_data(epochs)
        if epoch_config.baseline_correction is not None:
            with timed_stage("Baseline correction"):
                epochs.apply_baseline(epoch_config.baseline_correction)
        else:
            print("Baseline correction disabled (baseline_correction=None).")
        with timed_stage("Save final epochs"):
            epochs.save(path_data / f"{p_id}_task_Flanker_eeg_epochs.fif", overwrite=True)

    with timed_stage("Calculate and save ERN"):
        cfg_ern = GroupParameters()
        roi_channels = resolve_channel_names(cfg_ern.roi_channels, epochs.ch_names)
        bad_roi = set(roi_channels) & set(epochs.info["bads"])

        if bad_roi or len(epochs) == 0:
            raise ValueError(f"{p_id}: cannot calculate ERN; bad ROI={bad_roi}, epochs={len(epochs)}")
        tmin, tmax = cfg_ern.win_analysis_s
        time_mask = (epochs.times >= tmin - 1e-9) & (epochs.times <= tmax + 1e-9)
        if (
            tmin > tmax
            or tmin < epochs.times[0] - 1e-9
            or tmax > epochs.times[-1] + 1e-9
            or not time_mask.any()
        ):
            raise ValueError(f"{p_id}: ERN window is not fully covered by epochs.")
        amplitudes = epochs.get_data(
            picks=roi_channels,
            units="uV"
        ).mean(axis=1)[:, time_mask].mean(axis=1)

        md = epochs.metadata.reset_index(drop=True).copy()
        if (
            not md["ACC"].isin([0, 1]).all()
            or not np.isfinite(md["Congruency"]).all()
            or not np.isfinite(amplitudes).all()
        ):
            raise ValueError(f"{p_id}: invalid ACC, Congruency or ERN amplitude.")

        rows = []
        for level in [None, *levels]:
            selected = np.ones(
                len(md),
                dtype=bool
            ) if level is None else md["Congruency"].eq(level).to_numpy()
            errors = amplitudes[selected & md["ACC"].eq(0).to_numpy()]
            correct = amplitudes[selected & md["ACC"].eq(1).to_numpy()]
            ern = errors.mean() if errors.size else np.nan
            crn = correct.mean() if correct.size else np.nan
            rows.append(dict(
                participant_id=p_id,
                condition="all" if level is None else f"congruency_{level:g}",
                Congruency=np.nan if level is None else level,
                n_error=errors.size,
                n_correct=correct.size,
                mean_ern_uv=ern,
                mean_crn_uv=crn,
                delta_ern_uv=ern-crn,
                roi=",".join(roi_channels),
                tmin_s=tmin,
                tmax_s=tmax
            ))

        output = Path(path_result) / p_id
        output.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(
            output / f"{p_id}_ern_summary.csv",
            index=False,
            na_rep="n/a"
        )

    return epochs
