"""Define shared paths, execution modes and scientific settings.

Tasks:
- Configure the report root, concurrency, review and rerun options.
- Define period QC, filtering, artifact detection and ICA parameters.
- Define response epochs, ERN ROI/window and statistical alpha.

Inputs: Analyst-edited dataclass defaults or explicitly supplied values.

Outputs: Configuration objects consumed and recorded by other modules.

Usage: Import and instantiate the relevant dataclasses; no analysis is executed.
"""

from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass, field

@dataclass(frozen=True)
class ModeConfiguration:
    semi_auto: bool = False
    max_workers: int = 2
    rebuild_bids: bool = False
    force_reprocess: bool = False

@dataclass(frozen=True)
class PathConstants:
    SCRIPT_DIR: Path = Path(__file__).resolve().parent
    FOLDER_ROOT: Path = SCRIPT_DIR.parent
    FOLDER_RESULT: Path = FOLDER_ROOT / "results"

@dataclass(frozen=True)
class FilterParameters:
    # Keep the original sampling rate when disabled.
    resample_enabled: bool = False
    # --------- Band pass parameters --------------
    line_freq: float=50.0
    lowpass_freq: float=100
    highpass_freq: float=0.1
    # --------- Power line noise detection parameters --------
    threshold_db: int=8
    min_fraction: float=0.2
    window_sec: float=4
    step_sec: float=2

@dataclass
class PeriodQCConfig:
    # Pipeline provenance, not a configurable processing-order switch.
    qc_input_stage: str = field(default="filtered_after_initial_reference_and_resampling", init=False)

    # Flat-zero detection
    zero_tolerance_v: float = 0.0
    zero_min_sec: float = 2.0

    # Sustained extreme PTP detection
    ptp_threshold_uv: float = 200
    ptp_window_sec: float = 0.2
    ptp_step_sec: float = 0.1
    ptp_min_sec: float = 3.0

    # Spatial assessment
    n_neighbors: int = 8
    correlation_threshold: float = 0.8
    neighbor_overlap_threshold: float = 0.5

    # Classification
    bad_period_min_sec: float = 3.0
    bad_channel_fraction: float = 0.10
    shared_duration_threshold: float = 0.50

    # Intervals
    merge_gap_sec: float = 0.0

    # Excluded from screening
    exclude_channels: tuple = ("MASTl", "MASTr")

@dataclass(frozen=True)
class ICAPrep:
    # --------- Exclude channel ----------
    exclude_channels: tuple=("MASTl", "MASTr")

    # ---------- Detection windows ----------
    window_sec: float = 1.0
    step_sec: float = 0.10

    # ---------- Candidate detection ----------
    candidate_amp_uv: float = 200.0
    candidate_power_z: float = 4.0

    # ---------- Severe artifact detection ----------
    severe_amp_uv: float = 250.0
    severe_power_z: float = 5.0
    # At least this many channels must independently
    # satisfy BOTH amplitude and power conditions
    min_severe_channels: int = 1

    # ---------- High frequency ----------
    high_freq_band: tuple = ((30.0, 45.0), (55.0, 75.0))

    # ---------- Temporal filtering ----------
    min_duration: float = 0.20
    merge_gap: float = 0.0

    # ---------- Waveform similarity ----------
    # Do not change this section unless you know exactly what you are doing
    similarity_threshold: float = 0.80
    min_repetitions: int = 3
    max_duration_ratio: float = 1.5
    max_similarity_channels: int = 8
    waveform_points: int = 200
    long_candidate_sec: float = 2.0
    max_time_shift_sec: float = 0.08
    min_overlap_fraction: float = 0.80

    # ---------- Event protection ----------
    response_window: tuple[float, float] = (-0.5, 0.5)

    # ---------- Automatic labeling ----------
    # Automatic mode only; repetitive candidates remain REVIEW at every level.
    # 0=response protection; 1=reject nonrepetitive severe regardless of response overlap;
    # 2=level 1 + reject all period REVIEWs; 3=level 2 + reject all unique candidates.
    artifact_rejection_level: int = 2
    # Safer default: only severe candidates become BAD
    auto_reject_unique: bool = False
    # Protect ERP-related candidates from automatic
    protect_erp: bool = True


@dataclass(frozen=True)
class ICAParameters:
    # ---------- ICA parameters ----------
    exclude_channels: tuple[str, ...] = ("MASTl", "MASTr")
    ica_seed: int = 0
    component_number: int |None = None
    max_iterations: int = 1024
    # Initial fit + Infomax numerical restarts + requested manual refits.
    max_attempts: int = 50

    # ---------- ICA results transfer ----------
    if_transfer: bool = True
    highpass_train: float = 1

    # ---------- ICALabel parameters ----------
    label_threshold: float = 0.8
    n_other_threshold: float = 0.5

    # ---------- Epoch parameters ----------
    bad_channel_interpolation: bool = True
    epoch_window: tuple[float, float] = (-0.5, 0.5)
    baseline_correction: tuple[float | None, float | None] | None = None


@dataclass(frozen=True)
class GroupParameters:
    roi_channels: tuple = ("FCz",) # multiple channels are allowed
    win_analysis_s: tuple = (0, 0.1)
    alpha : float = 0.05
    # Group-entry review only; uses weights N - zero-based component + 1.
    iclabel_weighted_other_threshold: float = 0.60
