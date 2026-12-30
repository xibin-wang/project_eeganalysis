"""Prepare continuous BIDS EEG for artifact classification and ICA.

Tasks:
- Load EEG while preserving boundary event labels.
- Restore FCz, then apply initial average reference and boundary-aware resampling/filtering.
- Detect bad channels on the filtered data and update the reference after new bad-channel decisions.
- Detect periods using only retained EEG channels and rebuilt neighbors.

Inputs: Participant ID, FilterParameters, active data root and path_result.

Outputs: Preprocessed MNE Raw plus separate bad-channel and period-QC reports.

Usage: Called by ica.py; direct execution preprocesses the first prepared subject.
"""

from __future__ import annotations

from pipeline_logging import print, timed_step, timed_stage
import pandas as pd
import mne
from pathlib import Path
from typing import TypeVar
from contextlib import contextmanager
from collections.abc import Iterator
from scipy.signal import welch

from mne_bids import BIDSPath, read_raw_bids
import numpy as np

from constants import PathConstants, FilterParameters, PeriodQCConfig
from analysis_validation import resolve_channel_names
from ica_preparation import detect_bad_channels, detect_period_artifacts, get_excluded_start_ranges

EEGData = TypeVar("EEGData", bound=mne.io.BaseRaw | mne.BaseEpochs)


@contextmanager
def boundary_filtering(raw: mne.io.BaseRaw) -> Iterator[None]:
    """Temporarily expose interior boundary points as EDGE cuts for MNE filtering."""
    annotations = raw.annotations
    descriptions = annotations.description.copy()
    durations = annotations.duration.copy()
    samples = raw.time_as_index(annotations.onset - raw.first_time, use_rounding=True)
    stops = raw.time_as_index(
        annotations.onset - raw.first_time + durations, use_rounding=True
    )
    boundary = np.array([
        "boundary" in str(description).casefold()
        for description in descriptions
    ], dtype=bool)
    excluded = [
        (start, stop)
        for start, stop, description, is_boundary in zip(samples, stops, descriptions, boundary)
        if not is_boundary and str(description).casefold().startswith(("edge", "bad"))
    ]
    cuts = set()
    try:
        for i in np.flatnonzero(boundary):
            sample = samples[i]
            # Endpoints/duplicate cuts create empty segments in spectrum_fit.
            if not 0 < sample < raw.n_times or sample in cuts:
                continue
            if any(start <= sample <= stop for start, stop in excluded):
                continue
            annotations.description[i] = "edge"
            annotations.duration[i] = 0.0
            cuts.add(sample)
        yield
    finally:
        # Preserve event labels, durations, ordering and metadata for ICA/epochs.
        annotations.description[:] = descriptions
        annotations.duration[:] = durations


@timed_step("Boundary-aware resampling")
def resample_data(
    raw_data: mne.io.BaseRaw,
    sfreq: float,
    *,
    method: str = "fft",
) -> mne.io.BaseRaw:
    """Resample boundary-separated segments and align annotations to the new joins.

    Return a new Raw, retaining channel information and annotation metadata.
    Boundary durations do not exclude samples. Each segment uses MNE's native
    resampling and padding; segment-length rounding can slightly change total
    duration. Annotation times follow these shifts, including interval endpoints.
    Events must subsequently be constructed from the returned annotations.
    Polyphase falls back to FFT for segments with unchanged rounded sample count.
    """
    if not np.isfinite(sfreq) or sfreq <= 0:
        raise ValueError("Resampling frequency must be finite and positive.")
    if method not in ("fft", "polyphase"):
        raise ValueError("Resampling method must be 'fft' or 'polyphase'.")
    if sfreq == raw_data.info["sfreq"]:
        return raw_data.copy()

    # Split at sample positions, retaining every original sample exactly once.
    old_sfreq = raw_data.info["sfreq"]
    annotations = raw_data.annotations.copy()
    is_boundary = ["boundary" in desc.casefold() for desc in annotations.description]
    boundary_samples = raw_data.time_as_index(
        annotations.onset[is_boundary] - raw_data.first_time, use_rounding=True
    )
    cuts = np.unique(np.r_[0, boundary_samples, raw_data.n_times])
    cuts = cuts[(cuts >= 0) & (cuts <= raw_data.n_times)]
    if np.any(np.round(np.diff(cuts) * sfreq / old_sfreq) < 1):
        raise ValueError("A boundary-separated segment is too short for the target sampling rate.")

    segments = []
    lengths = []
    for start, stop in zip(cuts[:-1], cuts[1:]):
        segment = raw_data.copy().set_annotations(None).crop(
            tmin=start / old_sfreq, tmax=(stop - 1) / old_sfreq
        )
        segment_method = method
        # MNE polyphase cannot design its FIR when rounded input/output lengths match.
        if method == "polyphase" and round(segment.n_times * sfreq / old_sfreq) == segment.n_times:
            segment_method = "fft"
            print("Using FFT for a short segment with unchanged rounded sample count.")
        segment.resample(sfreq, method=segment_method, n_jobs=1)
        segments.append(segment)
        lengths.append(segment.n_times)

    result = mne.concatenate_raws(segments, preload=True)
    old_starts = cuts[:-1] / old_sfreq
    new_edges = np.r_[0, np.cumsum(lengths)] / sfreq

    def map_times(times: np.ndarray) -> np.ndarray:
        """Shift times by the actual cumulative rounding of preceding segments."""
        indices = np.searchsorted(old_starts, times, side="right") - 1
        indices = np.clip(indices, 0, len(lengths) - 1)
        return np.minimum(
            new_edges[indices] + times - old_starts[indices],
            new_edges[indices + 1],
        )

    # Replace concatenate_raws' synthetic BAD/EDGE joins with original labels.
    old_onsets = annotations.onset - raw_data.first_time
    onsets = np.clip(map_times(old_onsets), 0, result.times[-1])
    stops = map_times(old_onsets + annotations.duration)
    result.set_annotations(mne.Annotations(
        onset=onsets,
        duration=np.maximum(0, stops - onsets),
        description=annotations.description,
        ch_names=annotations.ch_names,
        extras=annotations.extras,
    ))
    print(
        f"Resampled {len(segments)} continuous segment(s): {old_sfreq:g} -> {sfreq:g} Hz; "
        f"duration rounding shift {new_edges[-1] - raw_data.n_times / old_sfreq:+.6f} s."
    )
    return result


@timed_step("Read BIDS")
def read_data(
    file_path: Path,
    p_id: str,
) -> mne.io.BaseRaw:
    """Load one participant from BIDS without marking boundary events BAD."""
    # Check file path
    if not file_path.exists():
        raise FileNotFoundError(f"BIDS root does not exist: {file_path}")

    # Read data with BIDS
    bids_path = BIDSPath(
        subject=p_id.removeprefix("sub-"),
        task="Flanker",
        datatype="eeg",
        root=file_path,
        extension=".set"
    )
    raw_bids = read_raw_bids(bids_path, extra_params={"preload": True})

    raw_bids.annotations.description[:] = [
        desc.removeprefix("/") for desc in raw_bids.annotations.description
    ]

    return raw_bids


@timed_step("Line-noise detection")
def has_line_noise(
    raw_data: mne.io.BaseRaw,
    line_freq: float = 50,
    threshold_db: float = 8,
    min_fraction: float = 0.20,
    window_sec: float = 4,
    step_sec: float = 2,
) -> bool:
    """Detect persistent power-line peaks using valid EEG analysis windows."""

    sample_rate = raw_data.info['sfreq']
    picks = mne.pick_types(raw_data.info, eeg=True)

    if window_sec <= 0 or step_sec <= 0:
        raise ValueError("window_sec and step_sec must bigger than 0.")

    if not 0 < min_fraction <= 1:
        raise ValueError("min_fraction must in (0, 1].")

    win = round(sample_rate * window_sec)
    step = round(sample_rate * step_sec)

    if win < 2 or step < 1:
        raise ValueError("Detection requires at least two samples per window and one per step.")

    if sample_rate / 2 <= line_freq + 5:
        raise ValueError("Nyquist frequency is too low.")

    if len(picks) == 0 or raw_data.n_times < win:
        raise ValueError("Insufficient EEG channels or data.")

    results = []
    excluded_ranges = get_excluded_start_ranges(raw_data, win, include_periods=True)

    for start in range(0, raw_data.n_times - win + 1, step):
        if any(left < start < right for left, right in excluded_ranges):
            continue
        data = raw_data.get_data(picks=picks, start=start, stop=start + win)

        if not np.isfinite(data).all():
            continue
        freqs, psd = welch(
            data,
            fs=sample_rate,
            nperseg=min(int(2*sample_rate),win),
            axis=-1
        )

        line_band = (
            (freqs >= line_freq - 0.5) &
            (freqs <= line_freq + 0.5)
        )

        background = (
            ((freqs >= line_freq - 5) & (freqs <= line_freq -2)) |
            ((freqs >= line_freq + 2) & (freqs <= line_freq + 5))
        )

        if not line_band.any() or not background.any():
            raise ValueError("Window is too short to resolve line and background frequency bands.")
        peak = np.max(psd[:, line_band], axis=1)
        noise = np.median(psd[:, background], axis=1)

        eps = np.finfo(float).tiny
        ratio_db = 10 * np.log10((peak + eps) / (noise + eps))

        results.append(ratio_db > threshold_db)

    if not results:
        raise ValueError("No valid windows available for line-noise detection.")

    fractions = np.mean(results, axis=0)

    return bool(np.any(fractions >= min_fraction))


@timed_step("Bandpass and optional notch")
def power_filter(
    raw_data: mne.io.BaseRaw,
    config: FilterParameters,
) -> mne.io.BaseRaw:
    """Filter continuous segments separately at boundaries, with a conditional notch."""

    if not 0 < config.highpass_freq < config.lowpass_freq < raw_data.info["sfreq"] / 2:
        raise ValueError("Require 0 < highpass < lowpass < Nyquist.")

    data_filtered = raw_data.copy()

    with timed_stage("Bandpass filtering"):
        with boundary_filtering(data_filtered):
            data_filtered.filter(
                l_freq=config.highpass_freq,
                h_freq=config.lowpass_freq,
                picks="eeg",
                method="fir",
                phase="zero",
                fir_design="firwin",
                skip_by_annotation=("edge", "bad"),
                verbose=True
            )
    print(f"Data filtered to {config.highpass_freq}Hz and {config.lowpass_freq}Hz.")

    if config.highpass_freq < config.line_freq < config.lowpass_freq:
        if has_line_noise(
                data_filtered,
                line_freq=config.line_freq,
                threshold_db=config.threshold_db,
                min_fraction=config.min_fraction,
                window_sec=config.window_sec,
                step_sec=config.step_sec
        ):
            print(f"Found line noise at {config.line_freq}Hz.")
            with timed_stage("Notch filtering"):
                with boundary_filtering(data_filtered):
                    data_filtered.notch_filter(
                        freqs=config.line_freq,
                        picks="eeg",
                        method="spectrum_fit",
                        skip_by_annotation=("edge", "bad"),
                    )
        else:
            print(f"Found no line noise at {config.line_freq}Hz; notch skipped.")
    else:
        print(f"Line-noise screening/notch skipped: {config.line_freq:g} Hz is outside the open bandpass interval.")

    return data_filtered


@timed_step("Restore FCz")
def restore_fcz(raw_data: mne.io.BaseRaw) -> mne.io.BaseRaw:
    """Restore the missing FCz reference channel and its head-space location."""

    if any(ch.casefold() == "fcz" for ch in raw_data.ch_names):
        return raw_data

    montage = raw_data.get_montage()

    if montage is None or montage.get_positions()["coord_frame"] != "head":
        raise ValueError("Restoring FCz requires a montage in head coordinates.")

    positions = montage.get_positions()
    ch_pos = positions["ch_pos"].copy()

    raw_data = mne.add_reference_channels(raw_data, ref_channels=["FCz"], copy=False)

    ch_pos["FCz"] = np.array([ 0.0, 0.0388, 0.0922 ])

    new_montage = mne.channels.make_dig_montage(
        ch_pos=ch_pos,
        nasion=positions["nasion"],
        lpa=positions["lpa"],
        rpa=positions["rpa"],
        coord_frame="head"
    )

    raw_data.set_montage(new_montage)

    print(f"Restored FCz at {raw_data.get_montage().get_positions()['ch_pos']["FCz"]}.")

    return raw_data


def ref_data(
    raw_data: EEGData,
    mast_exclude: bool = True,
    ref_channel: str = "average",
) -> EEGData:
    """Re-reference continuous or epoched EEG using the same channel exclusion policy."""

    if mast_exclude:
      exclude = {"MASTl", "MASTr", "VOGbelow"}
    else:
      exclude = {"VOGbelow"}

    exclude |= set(raw_data.info["bads"])
    exclude = {name.casefold() for name in exclude}

    if ref_channel.strip().casefold() == "average":
        ref_channels = [
            ch for ch in raw_data.ch_names
            if raw_data.get_channel_types(picks=[ch])[0] == "eeg"
            and ch.casefold() not in exclude
        ]

        if not ref_channels:
            raise ValueError("No valid EEG reference channels.")
        raw_avg = raw_data.copy().set_eeg_reference(
            ref_channels=ref_channels,
            ch_type="eeg",
        )
    else:
        channel_name = resolve_channel_names([ref_channel], raw_data.ch_names)[0]
        if channel_name.casefold() in exclude:
            raise ValueError(f"Reference channel {channel_name} is excluded or marked bad.")
        raw_avg = raw_data.copy().set_eeg_reference(
            ref_channels=[channel_name],
            ch_type="eeg"
        )

    return raw_avg


@timed_step("Preprocessing")
def main(
    p_id: str,
    cfg_filter: FilterParameters,
    path_data: Path,
    path_result: Path | str,
) -> mne.io.BaseRaw:
    """Filter first, detect bad channels, update reference if needed, then detect periods."""
    raw = read_data(file_path=path_data, p_id=p_id)
    cfg_period = PeriodQCConfig()
    output = Path(path_result) / p_id
    output.mkdir(parents=True, exist_ok=True)

    raw_restored = restore_fcz(raw)
    with timed_stage("Initial average reference"):
        raw_ref = ref_data(raw_restored, mast_exclude=True, ref_channel="average")
    if cfg_filter.resample_enabled:
        raw_resamp = resample_data(raw_ref, sfreq=(cfg_filter.lowpass_freq + 10) * 2)
    else:
        raw_resamp = raw_ref
        print(f"Resampling disabled; retaining original sampling rate {raw_ref.info['sfreq']:g} Hz.")
    raw_filtered = power_filter(raw_resamp, cfg_filter)

    previous_bads = set(raw_filtered.info["bads"])
    raw_qc, channel_report = detect_bad_channels(raw_filtered, cfg_period)
    channel_report.to_csv(
        output / "bad_channel_results.tsv", sep="\t", index=False, na_rep="n/a"
    )
    # Excluded channels and their scoped annotations must not affect period QC.
    irrelevant = [
        i for i,
        scope in enumerate(raw_qc.annotations.ch_names) if scope and set(scope).issubset(raw_qc.info["bads"]) and raw_qc.annotations.description[i].casefold().startswith((
            "bad",
            "review"
        ))
    ]
    raw_qc.annotations.delete(irrelevant)

    if set(raw_qc.info["bads"]) != previous_bads:
        with timed_stage("Average reference after automatic bad-channel QC"):
            raw_qc = ref_data(raw_qc, mast_exclude=True, ref_channel="average")
    else:
        print("No new bad channels; retaining the initial average reference for period QC.")

    raw_detected, report_period = detect_period_artifacts(raw_qc, cfg_period)
    report_period.to_csv(
        output / "bad_period_results.tsv", sep="\t", index=False, na_rep="n/a"
    )
    if report_period["data_unusable"].any():
        raise ValueError(f"{p_id}: record failed period QC; see {output}")


    print("Continuous preprocessing complete: FCz, initial reference, optional resampling, filters, bad-channel QC, reference update when needed and retained-channel period QC; candidate detection follows.")

    return raw_detected

if __name__ == "__main__":
    path = PathConstants()
    filter_config = FilterParameters()
    from bids_correction import prepared_data
    folder_data = prepared_data(path.FOLDER_RESULT)
    if folder_data is None:
        raise FileNotFoundError("Prepare BIDS data with scripts/main.py first.")
    participant_info = pd.read_csv(folder_data / "participants.tsv", sep="\t")
    participant_id = participant_info["participant_id"][0]
    main(participant_id, filter_config, folder_data, path.FOLDER_RESULT)


