# EEGMANYANALYSTS ERN Analysis

Python workflow for the ManyAnalyst Flanker investigation described in [Information_Subsample.docx](Information_Subsample.docx). It validates dataset-specific BIDS metadata, preprocesses each participant independently, performs ICA and response epoching, exports individual ERN measures, and runs a group mixed-effects analysis.

The workflow supports automatic participant processing with a bounded thread pool and an optional manual-review mode. Completed individual outputs are validated before reuse. Group analysis prefers individual ERN CSV files and retains participant-condition ERP means rather than concatenating all trial waveforms.

This README describes the current scripts. Implemented exports are distinguished from completed scientific deliverables: full real-data validation and the three-participant reproducibility submission remain necessary.

## 1. Project requirements and analysis definitions

The project provides 20 harmonized datasets from 10 laboratories to develop an analysis intended for approximately 700 participants. The supplied EEG is sampled at 250 Hz, referenced to FCZ, and contains the relevant task segments; removed tasks and breaks are marked by `boundary` events. The shared Flanker data represent the experimenter-absent condition.

The hypotheses are:

1. Error-minus-correct ERN differences are associated with trait worry measured by PSWQ.
2. The difference is stronger for females than males.
3. The difference is stronger for 100% than 0% congruency.

For each retained trial, the pipeline averages the configured ROI channels and samples in the ERN window. Defaults are FCz, 0-100 ms after the response, in microvolts.

```text
ERN       = mean amplitude on incorrect trials (ACC = 0)
CRN       = mean amplitude on correct trials   (ACC = 1)
Delta ERN = ERN - CRN
```

The overall value pools trials across conditions separately for errors and correct responses. It is not the unweighted average of the four condition differences. ERN = -3 uV and CRN = 1 uV gives Delta ERN = -4 uV. A stronger negative response is numerically more negative.

| Project instruction | Implementation or remaining delivery |
| --- | --- |
| One file per participant with overall and four condition-specific error-minus-correct values | `<ID>_ern_summary.csv`: pooled row plus all source Response conditions (five rows when all four expected levels are present). |
| Independent participant processing and avoidance of redundant processing | Separate outputs, completion validation, and automatic threaded batches. |
| Continue when individual records fail | BIDS eligibility reporting and participant-level exception isolation in both modes. |
| Suggested participant preprocessing summary | `<ID>_analysis_summary.txt`, log, timings, and detailed QC tables. |
| Clear paths, dependencies, custom functions | Configuration/install instructions below; custom helpers are in `scripts/`. |
| Final preprocessed EEG for three participants | Export implemented; select and verify three actual completed datasets for submission. |
| Correlation estimate requested after submission | `PSWQ_correlation.tsv`: unadjusted Pearson r using one pooled Delta ERN per participant, separate from the LMM coefficient. |

The document permits analysts to choose preprocessing methods. The current ROI, filters, baseline, thresholds and ERN window are analysis choices, not parameters imposed by the project.

## 2. Paths to configure before running

| Setting | Location | Default |
| --- | --- | --- |
| Project root | `PathConstants.FOLDER_ROOT` in `scripts/constants.py` | Parent of `scripts/`, inferred from `__file__`. |
| Original dataset | `source` in `bids_correction.py:main()` | `<root>/eeglabset/` |
| Corrected working copy | `target` in `bids_correction.py:main()` | `<root>/eeglabset_fix/` |
| Active dataset | `prepared_data()` / first `bids_correction()` | Pinned by `bids_preparation_state.json` after the first completed preparation. |
| Report root | `PathConstants.FOLDER_RESULT` | `<project_root>/results/`; configurable independently of the dataset. |
| Group outputs | `group_output_dir(path_result)` | `<project_root>/results/group_analysis/` |
| Generated EEG/ICA files | Participant `eeg/` directory | `<active_dataset>/<ID>/eeg/` |

On the first preparation, any required swap/duration repair causes a copy to `eeglabset_fix`; otherwise the original directory becomes active. Participant reports go to `PathConstants.FOLDER_RESULT/<ID>/`; group tables, figures, models and diagnostics go to `PathConstants.FOLDER_RESULT/group_analysis/`. Every report-producing stage receives the same explicit `path_result`, including period QC, artifact review, ERN, logs and group exports. EEG/ICA/FIF files remain in the active participant EEG directory. Summary links are calculated relative to the actual report location, including custom output roots.

Later launches call `prepared_data()` and bypass `bids_correction()` when the persisted preparation is complete. The check does not rescan EEG/events or recopy data. A complete earlier BIDS report in a known dataset directory can initialize the marker without correction. Interrupted preparations have no completed marker and may run again. If a completed marker points to a missing directory/report, restore it or explicitly set `ModeConfiguration.rebuild_bids=True`.

`rebuild_bids=True` deliberately reruns preparation from `eeglabset`, potentially copying source files over the working directory. After fixing a BIDS-ineligible participant, fix the source files and rebuild to refresh eligibility, then return the flag to `False`. Normal failures in individual preprocessing do not require rebuilding BIDS. Use individual force-reprocessing or automatic source-change detection for those participants.

The supported production layout is one Flanker recording per participant without session/run entities:

```text
eeglabset/
  participants.tsv
  participants.json
  dataset_description.json
  channels.tsv
  electrodes.tsv
  electrodes.json
  sub-<ID>/
    eeg/
      sub-<ID>_task-Flanker_eeg.set
      sub-<ID>_task-Flanker_eeg.json
      sub-<ID>_task-Flanker_events.tsv
      sub-<ID>_task-Flanker_events.json
```

Keep external data files referenced by `.set` files alongside them. The correction code assumes dataset-level channel/electrode tables. General BIDS session/run discovery is not implemented.

Required metadata:

- `participants.tsv`: unique `participant_id`, `PSWQ`, and `Sex`; IDs include `sub-` and match directories.
- Event tables: `onset`, `value`, and `sample` when onset recovery is required; `duration` is checked/repaired.
- Response metadata: `Event`, `Trial`, `ACC`, `Congruency`; missing RT is recorded as unavailable.
- EEG: correct channel types and usable head-coordinate electrode locations for spatial QC.

`ACC` is `0 = incorrect`, `1 = correct`. Described congruency codes are `0`, `0.33`, `0.66`, `1`. Response Trial IDs must be unique within a recording for group matching. The epoch builder, artifact protection and shared BIDS matcher all recognize Response labels after trimming whitespace and ignoring case.

## 3. Environment and installation

Use Python 3.12 or newer; existing f-strings require its syntax. Example PowerShell setup from the project root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install mne mne-bids mne-icalabel onnxruntime numpy pandas scipy matplotlib statsmodels
```

For manual review, also install:

```powershell
.\.venv\Scripts\python.exe -m pip install mne-qt-browser PyQt6
```

MNE must support `Annotations.extras`. ICLabel uses the ONNX backend. A desktop/Qt environment is needed for `semi_auto=True`; automatic mode does not request review windows. Group figures are saved without `plt.show()`.

These versions were observed locally when this README was updated. This is an environment record, not a supplied lockfile or a claim that a fresh installation has been validated.

| Component | Observed version |
| --- | --- |
| Python | 3.12.3 |
| MNE / MNE-BIDS | 1.13.2 / 0.20.0 |
| mne-icalabel / onnxruntime | 0.10.0 / 1.30.0 |
| NumPy / pandas | 2.5.4 / 3.0.6 |
| SciPy / Matplotlib / statsmodels | 1.18.1 / 3.11.2 / 0.15.0 |
| mne-qt-browser / PyQt6 | 0.7.5 / 6.11.0 |

No dependency lockfile or automated regression suite is supplied. `scripts/test.py` is a guarded exploratory entry point using production epoching; it is not a test runner.

## 4. Configuration

Scientific parameters are primarily defined in `scripts/constants.py`. The values below describe the current checked-in defaults; each run records the settings actually used.

| Dataclass / setting | Default and purpose |
| --- | --- |
| `ModeConfiguration.semi_auto` | `False`: automatic; `True`: manual review and optional ICA-rerun interaction. |
| `ModeConfiguration.max_workers` | `2`: concurrent participants in automatic all-participant mode; positive integer required. |
| `ModeConfiguration.rebuild_bids` | `False`: reuse prepared data; `True`: explicitly rebuild preparation from source. |
| `ModeConfiguration.force_reprocess` | `False`: validate/reuse completed individual results; `True`: rerun selected/all individuals. |
| `FilterParameters` | 0.1-100 Hz FIR band-pass; 50 Hz screening at 8 dB, fraction 0.20, 4 s windows, 2 s steps. |
| `FilterParameters.resample_enabled` | `False` (default): preserve the original sampling rate throughout QC, ICA and epoching; `True`: enable boundary-aware resampling. |
| Continuous resampling | When enabled, target `2 * (lowpass_freq + 10)` Hz: 220 Hz with the current 100 Hz low-pass; disabled by default, so the supplied data stay at 250 Hz; FFT independently per boundary-separated segment, before band-pass filtering. |
| `PeriodQCConfig` zero detection | Tolerance 0 V, minimum period 2 s; tolerance is converted to uV for comparison. |
| `PeriodQCConfig` PTP | 200 uV; 0.2 s windows, 0.1 s steps, minimum sustained support 3 s. |
| `PeriodQCConfig` spatial criteria | 8 nearest neighbors; absolute correlation 0.8; simultaneous abnormality threshold 0.5. |
| `PeriodQCConfig` duration criteria | Shared intervals lasting at least `bad_period_min_sec` (default 3 s) become BAD; channel abnormal coverage must exceed `bad_channel_fraction=0.10`, with shared proportion below 0.50 to mark the channel bad. |
| `ICAPrep` candidate/severe thresholds | Candidate PTP 200 uV or power score 4; severe PTP 250 uV and power score 5 in the same channel/window; at least 1 severe channel. |
| `ICAPrep` timing/bands | 1 s windows, 0.1 s steps, persistence 0.20 s; bands 30-45 and 55-75 Hz. |
| `ICAPrep` repetition | Similarity 0.80; 3 matches including self; duration ratio at most 1.5; up to 8 comparison channels. |
| `ICAPrep` alignment | Intervals above 2 s resampled to 200 points; maximum shift 0.08 s; overlap at least 0.80. |
| `ICAPrep` response protection | -0.5 to +0.5 s; enabled. Automatic rejection of unique non-severe candidates disabled. |
| `ICAPrep.artifact_rejection_level` | `2`: reject nonrepetitive severe candidates and all period REVIEWs; repetitive candidates remain REVIEW. Levels 0-3 are detailed below. |
| `ICAParameters` epoch options | `epoch_window=(-0.5, 0.5)` s; `bad_channel_interpolation=True`; `baseline_correction=None` (disabled), or an interval in seconds. |
| `ICAParameters` fitting | `ica_seed=0`; `component_number=None`; `max_iterations=1024`; `max_attempts=50`; extended Infomax; 1 Hz training high-pass. |
| `ICAParameters.exclude_channels` | `("MASTl", "MASTr")`: excluded from ICA fitting, case-insensitive; channels remain stored in continuous data and epochs. |
| `ICAParameters` classification | ICLabel threshold 0.80; rerun suggestion above 50% `other`. |
| `GroupParameters` | ROI `("FCz",)`, ERN window `(0, 0.1)` s, alpha 0.05; weighted ICLabel Other review threshold 0.60. |

ROI names ignore case and surrounding whitespace and resolve to actual EEG channel names. Mastoids are excluded from period/candidate screening by default. Average reference also excludes `VOGbelow` and bad channels.

Bad channels are excluded from reference calculation and ICA fitting. With `ICAParameters.bad_channel_interpolation=True` (default), they are interpolated in the response epochs after ICA application and their bad flags are cleared. Successfully interpolated channel names and counts are recorded in the participant log and text summary; the state JSON stores the names in `interpolated_channels`. Interpolation can be disabled. After ICA application and optional interpolation, `ref_data(epochs)` recalculates the average reference before optional baseline correction. It uses the same exclusion policy as continuous preprocessing: `MASTl`, `MASTr`, `VOGbelow` and any channels still marked bad are excluded from the reference calculation. Successfully interpolated EEG channels are included unless excluded by name. ERN calculation still fails if a configured ROI channel remains bad or is missing.

`ICAParameters.baseline_correction=None` (default) disables baseline correction. Set an interval in seconds, such as `(-0.4, -0.2)` or `(None, 0)`, to enable correction after ICA and interpolation. The chosen interval must be valid within the epoch window. `(0, 0)` uses the response-time sample and does not disable correction. Baseline settings are recorded with the epoch configuration and actual epoch baseline; changing them invalidates individual-result reuse. The epoch configuration also records `final_reference="average_after_ica_and_interpolation"`; results created before this step was introduced fail the shared configuration check and must be reprocessed before reuse or group analysis.

Preprocessing constructs period/detection configurations from these defaults. Group configuration checks reconstruct the current defaults and compare them with each participant's recorded configuration. The artifact-protection interval `ICAPrep.response_window` is independent of the segmentation interval `ICAParameters.epoch_window`. Invalid seed, component count, iteration limit, epoch interval or baseline interval is rejected before participant preprocessing; baseline endpoints must lie within the configured epoch window.

## 5. Running the workflow

```powershell
.\.venv\Scripts\python.exe scripts/main.py
```

BIDS is prepared once and its persisted directory/report is reused on subsequent launches. Only participants marked `status == "ok"` and `analysis_eligible == True` enter the menu.

| Option | Behavior |
| --- | --- |
| `1` | Complete one eligible participant, including epochs and ERN. Select the participant ID or displayed zero-based index. |
| `2` | Complete all eligible participants: threaded in automatic mode, serial in manual mode. |
| `3` | Leave the individual menu and attempt group analysis using completed available results. This is not an exit-without-analysis option. |
| `4` | Force rerun one selected participant even when existing outputs validate. |

After option 1, 2 or 4, the menu reappears. Select 3 to proceed to group analysis. The menu remains interactive with `semi_auto=False`; there is no command-line argument interface for unattended scheduling.

Invalid menu choices, nonnumeric indices, negative indices and out-of-range indices are rejected without terminating analysis. `preprocessing_batch_status.tsv` records eligible/pending, completed, failed and BIDS-ineligible participants; it is refreshed after individual outcomes.

For direct Python use, add `scripts/` to `sys.path` and import its modules. Supply `epoch_config=ICAParameters()` (normally the same object passed as `ica_config`) when calling `analysis_individual()` to complete epochs and ERN. Without it, the function returns pre-ICA data, training data and ICA, with summary status `completed_before_epochs`; that is not a completed final analysis. Production `main.py` supplies the epoch configuration in every individual mode.

## 6. BIDS correction and eligibility

`scripts/bids_correction.py` inspects source files before choosing whether to update a working copy.

1. Identify TSV schemas: channels require `name/type/units`; electrodes require `name/x/y/z`. Swap contents only when the schemas are reversed. Unidentifiable global schemas stop correction.
2. Inspect event tables for missing durations or nonzero boundary durations. Record source-table errors per participant.
3. If any swap/repair is needed, copy all source data to `eeglabset_fix` and repair the copy.
4. Read SET sampling frequency and original annotations, then check event counts, normalized codes and one-to-one onset matching. Tolerance is `max(2e-6, 1e-6 / sfreq)` seconds.
5. Keep matching onsets; during required duration repair, try `sample / sfreq` only if existing onsets do not match. No universal one-sample shift is applied.
6. Restore missing durations only for non-boundary events; existing non-boundary values must agree with SET. Set boundary duration to 0 without recovering it from SET. Unknown/negative non-boundary SET durations fail the record.
7. Allow exactly one additional first SET `boundary` with negative onset as the sole count-mismatch exception.
8. Re-read using `read_raw_bids()` and compare non-boundary Raw codes, counts, onsets and durations after MNE's range handling. Boundary timing is checked against the original SET before clipping; its removed-data duration is not compared. Update onset/duration JSON units after repair when that sidecar exists.

Comparison normalizes marker case, whitespace and the leading `x`. Original SET annotations are read separately because Raw loading can clip out-of-range boundaries.

`results/inspect/bids_correction_summary.tsv` records swaps, duration/onset repairs, boundary exceptions, status, `analysis_eligible` and errors. A record becomes eligible only after final validation. Failed event edits are restored from backups. Restoration failures are recorded without cancelling other participants. The report is checkpointed after each participant; preparation is marked completed only after the entire pass finishes. Global configuration/copy/output failures may stop preparation.

## 7. Individual preprocessing and artifact preparation

Processing order:

```text
Read BIDS and preserve boundary event labels
-> restore FCz
-> initial average reference excluding already known bad channels and named mastoid/EOG channels
-> optional resampling of boundary-separated continuous segments (disabled by default; 250 Hz retained; if enabled, current target 220 Hz)
-> band-pass -> line-noise screening -> conditional notch
-> bad-channel QC on the filtered data; exclude marked channels from later calculations
-> recalculate average reference if new bad channels were marked
-> rebuild retained-channel neighbors and run period QC
-> apply automatic level to period labels -> candidate detection and classification
-> optional manual review; re-reference if new bad channels are marked
-> save pre-ICA EEG -> training-copy high-pass -> ICA fit -> ICLabel evaluation
-> optional manual refit -> save final pre-ICA EEG and ICA model
-> response epoch segmentation without baseline correction
-> reject BAD-overlapping epochs and explicitly reject boundary-containing epochs
-> ICA application -> optional bad-channel interpolation -> final average reference
-> optional baseline correction -> save final epochs
-> individual ERN CSV and analysis reports
```

### 7.1 Input, boundaries and early QC

EEG is loaded through `read_raw_bids()`. BIDS preparation assigns boundary events duration 0 instead of recovering their removed-data durations from SET. Their labels are preserved without adding a BAD prefix. Artifact screening and ICA sample rejection do not exclude boundary events as BAD intervals. Bandpass, optional notch and ICA-training highpass filtering split at interior boundary onsets. A shared context temporarily exposes those points as zero-duration EDGE cuts to MNE and restores the original labels/durations afterward; record endpoints, duplicate cuts and points already covered by genuine BAD/EDGE intervals do not introduce empty segments.

EEGLAB boundary duration describes data already removed, not an interval to remove from the retained recording. Besides defining resampling and filter segment edges, boundary events are checked after epoch construction: epochs containing a boundary onset are explicitly rejected, including a boundary exactly on the first or last epoch sample. The drop reason is `boundary`. Genuine BAD intervals still trigger normal annotation rejection. Filtering each continuous segment separately avoids mixing samples across a discontinuity. Segment endpoints can still have padding-related filtering effects, particularly for segments short relative to the filter length.

Bad-channel QC and period QC run as two separate passes after filtering. FCz restoration, initial average reference, boundary-aware resampling and bandpass/conditional notch happen first. The initial reference excludes only channels already marked bad in the input, plus the named mastoid/EOG channels; newly detected bad channels are not known yet.

The first QC pass uses this filtered data to detect channel abnormalities, calculate total coverage/shared fractions and mark predominantly independent channels exceeding `PeriodQCConfig.bad_channel_fraction`. It adds no period annotations. Scoped BAD/REVIEW annotations belonging solely to excluded channels are removed. If new bad channels were marked, average reference is recalculated using the remaining eligible channels before period QC; otherwise the initial reference is retained. The data are not filtered or resampled again at this point.

The second QC pass selects retained EEG channels again, rebuilds their neighbors and reruns the interval/shared-abnormality calculations. Excluded channels do not contribute to second-pass local PTP thresholds, correlations, zero co-occurrence or global period decisions. FCz participates in both passes after re-referencing, rather than being screened as a newly added zero-valued reference. Existing channel-specific BAD intervals are masked only for their affected retained channels. Marked bad channels remain stored for later interpolation. Both QC passes now use filtered data at the same sampling rate; differences between their reports reflect changed eligible channels/neighbors and, when needed, the reference update.

`PeriodQCConfig.qc_input_stage` records this pipeline order in run configuration; it is provenance metadata, not a processing-order option. Existing shared configuration checks reject results from the earlier input-reference QC order, so individual processing must be rerun before those results can be reused or included in group analysis.

### 7.2 Zero and sustained PTP periods

Zero detection requires at least 2 s satisfying the absolute tolerance. `zero_tolerance_v` is in volts and multiplied by `1e6` for comparison with uV data. The default detects exact zeros; this is not a general detector for every nonzero flat signal.

PTP screening uses 0.2 s windows advanced in 0.1 s steps. A channel/window is abnormal if PTP exceeds 200 uV **or** exceeds neighboring-channel mean PTP by three population standard deviations. For duration assessment, each flagged 0.2 s window marks only a 0.1 s segment centered within that window. Adjacent marked segments are joined, and a run is retained only if it lasts at least 3 s. This avoids counting the overlapping parts of successive windows more than once. The retained PTP intervals are then merged with zero-value intervals separately for each channel.

For each screened channel, the eight nearest other eligible EEG channels are selected as neighbors using Euclidean distance between their 3D electrode positions in head coordinates; fewer are used if fewer are available. An interval is classified as shared if at least one neighbor is also abnormal for at least 50% of that interval and meets either the zero co-occurrence criterion or an absolute waveform correlation of at least 0.8. Both positive and negative correlations qualify.

| Decision | Current rule |
| --- | --- |
| Shared BAD period | Shared interval lasting at least `bad_period_min_sec` (default 3 s). |
| REVIEW period | Shorter shared intervals and all independent intervals; independent labels retain channel scope. |
| Bad channel (first pass) | Total abnormal fraction strictly above `bad_channel_fraction`, predominantly independent. |
| Unusable record (second pass) | A retained channel has total abnormal fraction above `bad_channel_fraction`, predominantly shared. Save the period report, then stop processing before ICA. |

For the first-pass channel decision, `affected_fraction` includes both independent and shared abnormal intervals. Mark a channel bad when this total fraction is strictly greater than 0.10 and `shared_fraction` is below 0.50; this is not a test of independent abnormal seconds alone exceeding 10%. `shared_fraction` is shared abnormal duration divided by all abnormal duration. Second-pass unusability uses the same total coverage threshold with shared proportion at least 0.50.

The 3 s `bad_period_min_sec` threshold classifies already detected shared intervals; it does not change the detector's 2 s zero / 3 s sustained-PTP minimum durations. Independent intervals remain REVIEW at this stage regardless of their length; automatic level 2/3 may subsequently promote them to global BAD.

Fractions use the full recording sample count, not just unannotated time. `bad_channel_results.tsv` preserves the first-pass channel coverage, shared fraction, interval count, abnormal duration in seconds and `marked_bad` decision. `bad_period_results.tsv` contains only the second-pass detections on retained channels; excluded channels no longer appear there. The second pass does not introduce additional bad-channel decisions or iterate until convergence.

### 7.3 FCz, initial reference, resampling, filters and line noise

FCz is restored as a zero-valued original reference channel before re-reference, at `[0, 0.0388, 0.0922]` m in head coordinates. Existing FCz is not added twice; adding it requires a suitable montage.

Initial average reference is applied immediately after FCz restoration, using valid EEG channels excluding `MASTl`, `MASTr`, `VOGbelow` and any bad channels already known from input. After filtering, automatic bad-channel QC may mark additional channels; if so, reference is recalculated without those channels before period QC. An empty reference set raises an error.

When `FilterParameters.resample_enabled=True` (currently `False` by default), `resample_data()` then resamples each boundary-separated continuous segment independently with MNE's native FFT method and concatenates the results. The target is `2 * (FilterParameters.lowpass_freq + 10)` Hz, currently 220 Hz if enabled. With the default disabled setting, the supplied data remain at 250 Hz. It retains all source samples as inputs rather than excluding boundary durations. Original annotation labels, scopes and extras are preserved; their times and interval endpoints are adjusted for cumulative segment-length rounding. Synthetic BAD/EDGE joins from concatenation are replaced by the original annotations. The input Raw is unchanged. Segment count, old/new sampling rates and total duration-rounding shift are logged. A direct call may select `method="polyphase"`; segments whose rounded sample count is unchanged fall back to FFT with a message. The main workflow uses FFT. Set `FilterParameters.resample_enabled=False` to skip this step and retain the original sampling rate; the skip is logged and included in the text summary. Bandpass and detection bands must still lie below the actual Nyquist frequency, whether resampling is enabled or disabled. Changing this switch invalidates reuse through the existing configuration comparison.

A zero-phase FIR band-pass applies 0.1-100 Hz after optional resampling, with `0 < highpass < lowpass < new Nyquist` required. It respects the explicit skip annotations.

When 50 Hz lies between passband limits, screening uses eligible 4 s windows with a 2 s step. Welch PSD segments are at most 2 s. Peak PSD within 49.5-50.5 Hz is compared with median background PSD in 45-48 and 52-55 Hz:

```text
ratio_db = 10 * log10((line_peak + tiny) / (background_median + tiny))
```

Line noise is detected if any included EEG channel exceeds 8 dB in at least 20% of valid windows. BAD/REVIEW periods, genuine EDGE annotations and nonfinite windows are excluded; boundary point events do not exclude screening windows. Invalid sample lengths, unresolved frequency bands or no usable windows raise errors. Detection triggers a 50 Hz `spectrum_fit` notch, also respecting skip annotations.

The continuous data are already average-referenced before resampling and these filters; filtering is followed by bad-channel QC, a reference update when new bad channels are marked, and retained-channel period QC.

### 7.4 Detecting candidate artifact intervals and identifying severe intervals

Period QC and artifact screening reject basic invalid settings before reading EEG samples: nonpositive durations/amplitude/power thresholds or counts, out-of-range fractions, a step longer than its window, a duration ratio below 1, negative merge gaps/time shifts, and reversed response-protection bounds. Zero-value tolerance, merge gaps and time shifts may be zero. Frequency bands must be nonempty and lie below Nyquist. These checks cover ordinary configuration errors rather than every possible input type or extreme combination.

After resampling, filtering, retained-channel period QC and any level-2/3 period promotion, this detector scans the remaining eligible EEG channels in 1 s windows advanced in 0.1 s steps. It measures peak-to-peak amplitude and high-frequency power in each channel/window to identify time intervals that may contain artifacts, and flags a subset as severe. Channels already marked bad are excluded. Existing BAD and REVIEW periods are withheld from screening; boundary events do not exclude screening windows; windows overlapping genuine EDGE annotations or containing nonfinite samples are skipped. High-frequency power is calculated by integrating Welch PSD separately over 30-45 and 55-75 Hz.

The reference distribution for high-frequency power is estimated separately for each participant, channel and frequency band from the valid screening windows; this statistical baseline is unrelated to the pre-response baseline used for ERP correction:

```text
log_power = 10 * log10(max(power, 1e-20))
robust_sigma = max(1.4826 * MAD(log_power), 1.0)
z_power = (log_power - median(log_power)) / robust_sigma
```

| Time-window classification | Default rule |
| --- | --- |
| Candidate artifact window | At least one eligible channel has PTP > 200 uV OR a power score > 4 in either high-frequency band. |
| Severe artifact window | At least one eligible channel has both PTP > 250 uV AND a power score > 5 in either high-frequency band within the same window. |

These are classifications of time windows, not decisions to reject entire channels. Persistent windows are converted into candidate/severe time intervals for the repetition, response-protection and annotation steps below.

For persistence testing, each flagged window marks a 0.1 s segment around its center. Adjacent marked segments must form a run of at least 0.20 s before the detection is accepted. Accepted runs are then expanded to cover their contributing 1 s analysis windows and merged when overlapping or touching (`merge_gap=0`). Thus, the reported interval boundaries reflect the screening windows, not an exact estimate of the artifact's sample-level onset and offset.

### 7.5 Repetition and response protection

To determine whether candidate artifact intervals contain recurring waveform patterns, the detector extracts a temporary multichannel waveform from each interval and subtracts each channel's temporal mean. For intervals lasting at most 2 s, this comparison copy retains the original samples. For intervals longer than 2 s, each channel's waveform is resampled to 200 points, giving long intervals a common representation for waveform-shape comparison and limiting its computational cost. This waveform-comparison resampling affects only a temporary copy and does not change saved EEG or annotation timing; it is separate from continuous-data resampling in preprocessing. Short intervals are compared only with short intervals, and long intervals only with long intervals; the longer interval must be no more than 1.5 times the duration of the shorter one.

Similarity combines spatial amplitude-distribution agreement with signed temporal correlation over up to eight strong shared channels. Shifts are limited to 0.08 s and overlap must cover 80% of the longer waveform. Similarity at least 0.80 counts as a match. Three matches include self, so two other matching candidates meet the default repetition criterion.

Response protection recognizes trimmed, case-insensitive `Event` metadata. Candidates overlapping a -0.5 to +0.5 s response window are ERN-related. Protection does not undo BAD labels from earlier period QC.

| Candidate | Label at level 0 / in semi-automatic mode |
| --- | --- |
| Severe, nonrepetitive, not ERN-related | `BAD_severe` |
| Severe and repetitive and/or ERN-related | Corresponding `REVIEW_severe_*` label. |
| Non-severe and repetitive | Corresponding `REVIEW_repetitive*` label. |
| Non-severe and unique | `REVIEW_unique*`; non-ERN unique candidates become BAD only with `auto_reject_unique=True`. |

`ICAPrep.artifact_rejection_level` applies only when `ModeConfiguration.semi_auto=False`:

| Level | Automatic rejection policy |
| --- | --- |
| `0` | Preserve response protection and `auto_reject_unique`; repetitive candidates always remain REVIEW. |
| `1` | Apply level 0, but mark nonrepetitive severe candidates `BAD_severe` even when ERN-related. Repetitive candidates remain REVIEW, including severe ones. |
| `2` (current default) | Apply level 1, plus promote `REVIEW_period` and `REVIEW_period_independent_<channel>` to global BAD annotations. |
| `3` | Apply level 2, plus mark all nonrepetitive ordinary candidates `BAD_unique`, including `REVIEW_unique_ERN` and `REVIEW_unique`. |

Repetitive candidate protection takes priority over candidate severity at every level. Period QC does not classify repetition and follows its own policy: existing `BAD_period` remains excluded at every level; level 2/3 upgrades period REVIEWs before candidate detection. Upgraded local periods receive `BAD_period_independent_<channel>` labels with global scope, so their times are excluded from ICA and overlapping epochs across all channels. Original `bad_period_results.tsv` retains the initial period-QC decisions; `artifact_results_reviewed.tsv` records the resulting working annotations, and the automatic JSON summary records the number upgraded and resulting period labels.

Candidate screening skips existing BAD and REVIEW intervals at every level, including channel-specific period REVIEWs. At levels 0/1 these period REVIEWs remain retained for ICA and epoching but are not screened again for candidates. At levels 2/3 they are upgraded to global BAD before candidate detection and excluded from ICA and overlapping epochs. A protected repetitive candidate can still overlap a separately rejected period or another candidate; protection does not undo those independent decisions.

Semi-automatic mode always uses level 0 before manual review, regardless of the configured level. The effective level and original ERN/repetition flags are recorded in the automatic report; the automatic JSON summary and participant text/state reports also record the setting. Invalid automatic levels are rejected.

New labels are appended directly to the Raw copy, preserving timing for nonzero `first_samp`. The artifact-stage main function copies the annotated Raw instead of setting its annotations again.

### 7.6 Automatic versus manual decisions

| Mode | Behavior |
| --- | --- |
| `semi_auto=False` | No review GUI or ICA-rerun question. BAD remains excluded; REVIEW and its data remain retained, explicitly marked as not manually reviewed. |
| `semi_auto=True` | Blocking artifact browser. Resolve REVIEW to KEEP/global BAD, or mark the affected channel bad. Pending REVIEW/channel-scoped BAD decisions reopen the browser. |

Marking a channel bad means adding its name to `raw.info["bads"]`, which excludes that entire channel from ICA fitting and from calculation of the reference. It does not mean adding a BAD time-interval annotation.

During manual review:

- BAD/REVIEW annotations whose channel scope contains only channels now marked bad are removed from the working annotations. Those channels are already excluded as a whole; their local interval labels no longer need to block processing or request further review. This does not remove global annotations or annotations that also affect retained channels. Earlier detections remain available in the QC reports.
- If a channel-specific BAD interval remains on a channel that is still retained, the browser reopens. The user must explicitly decide whether to exclude the whole channel, exclude that time interval across all channels with a global BAD annotation, or keep it. This manual-review rule does not itself turn a local channel problem into global interval rejection; automatic level 2/3 performs the separate period promotion described above.
- A channel already marked bad at entry to manual review (including automatic bad-channel QC) cannot simply be changed back to good during this review; doing so requires restarting preprocessing with a revised channel decision.
- If the user marks additional channels bad during the first artifact review, the reference is recalculated from the remaining good channels before ICA is fitted. The same check and re-referencing step apply when manual review is repeated before an ICA rerun.

`artifact_results_reviewed.tsv` is generated in both modes. In automatic mode `manual_review_performed=False`; its filename alone does not imply human approval.

## 8. ICA, epochs and individual ERN

ICA uses extended Infomax on non-bad EEG channels, excluding `ICAParameters.exclude_channels` (default `MASTl`, `MASTr`; names ignore case and surrounding whitespace). EOG channels are also excluded. The excluded mastoids remain in continuous data and saved epochs, but are not corrected by ICA component subtraction. ICLabel extracts features from the same fitted ICA channels. The actual training-channel list is recorded in the log and text summary; the exclusion configuration is saved and checked before result reuse. `ICAParameters.component_number`, `ica_seed` and `max_iterations` are passed to MNE as `n_components`, `random_state` and `max_iter`, respectively; defaults are `None`, `0` and `1024`. It defaults to a separate 1 Hz high-pass training copy, so the current ICA training band is approximately 1-100 Hz. Final epochs are constructed from the 0.1-100 Hz analysis data, currently 250 Hz because resampling is disabled, rather than from the 1 Hz training copy. ICA training high-pass filtering also splits at boundary onsets. Disabling `if_transfer` skips this additional high-pass and uses the analysis band for training. Neither epoch construction nor ICA application adds a final low-pass.

`ICAParameters.max_attempts=50` bounds the cumulative number of initial fits, native Infomax numerical restarts and requested manual refits for one participant. For example, 50 permits the initial fit plus 49 restarts/refits. Infomax resets its own iteration counter during a numerical restart, so `max_iterations` alone does not impose this limit. A context-local observer of native Infomax restart notices counts those attempts independently for parallel participants. When the next attempt would exceed the limit, ICA raises `ICA failed: maximum fitting attempts exceeded`, the participant stops with failed status, and the automatic batch continues with other participants. Attempt counts and the failure reason appear in the individual log/state/text summary. This is an attempt limit, not a wall-clock timeout.

ICLabel uses training samples remaining after BAD segments are omitted and concatenated. A component is excluded when its highest class probability is at least 0.80 and its predicted class is neither `brain` nor `other`. Probabilities and exclusion flags are saved per participant.

Above 50% `other`, manual mode offers review/rerun; automatic mode keeps the current solution without prompting. The final ICA file is saved after exclusion decisions. Pre-ICA continuous EEG is first saved after artifact preparation and refreshed together with the ICA model after the final fitting/review decision; both saves preserve continuous data before ICA component subtraction. Initial and repeated ICA review both use `review_for_ica()`: unresolved annotations are checked, new bad channels trigger re-reference, and reviewed QC tables are refreshed. Invalid y/n input repeats the question rather than unnecessarily rerunning ICA.

ICA fitting and response epoch segmentation are separate operations. The ICA model is fitted first on the continuous training copy described above. `make_epochs()` then segments the analysis data, before ICA correction, into response-locked epochs using `ICAParameters.epoch_window` (default -0.5 to +0.5 s), where 0 s is the response. The pre-response part of each epoch is available for baseline correction if it is enabled. Epochs overlapping BAD annotations are rejected, and retained epochs preserve their trial metadata.

Next, `ica.apply(epochs)` removes the selected ICA components from the retained epochs. If enabled and bad channels are present, `epochs.interpolate_bads(reset_bads=True)` reconstructs those channels from the cleaned signals. Their names are captured before interpolation clears their bad flags and are logged only after interpolation succeeds. `ref_data(epochs)` then applies the final average reference, including reconstructed EEG channels that are no longer marked bad while preserving the named mastoid/EOG exclusions. Baseline correction is applied afterward only when `ICAParameters.baseline_correction` is not `None`: for each epoch and channel, the mean voltage over the configured interval is subtracted from every sample in that epoch. Both interval endpoints are included; `(None, 0)` means epoch start through response time, while `None` disables the operation entirely. ICA correction is applied to the whole epoch. Final epochs are then saved and used for ERN calculation. No additional amplitude-based epoch rejection threshold is configured.

`make_epochs()` matches response metadata to BIDS events by unique `Trial`, verifies ACC, and preserves exact numeric Congruency codes in saved epochs and individual ERN summaries, using the same matcher as group analysis. Condition rows cover all response levels present in the source BIDS events, including levels with no retained epochs. Existing summaries are checked against BIDS-matched epoch metadata before skipping a participant.

| CSV field | Meaning |
| --- | --- |
| `participant_id` | Full participant ID. |
| `condition` | `all` and `congruency_<value>` for each source BIDS response level. |
| `Congruency` | Numeric condition; `n/a` for pooled row. |
| `n_error`, `n_correct` | Retained error/correct trial counts. |
| `mean_ern_uv`, `mean_crn_uv` | Error/correct mean amplitudes. |
| `delta_ern_uv` | Error minus correct. |
| `roi` | Comma-separated channel names. |
| `tmin_s`, `tmax_s` | Measurement window. |

Missing response types produce `n/a` amplitudes/differences with zero counts, not fabricated zeros. There is no minimum error-trial threshold beyond having observations; numerical availability does not establish reliability.

## 9. Completion, reruns, logs and timing

Before processing, `participant_log()` uses the shared `load_completed_epochs()` helper to check `<ID>_analysis_state.json`, preprocessing settings, final epochs and BIDS response metadata. Group input loading uses the same helper; `read_analysis_state()` supplies the basic completion-state check. The text summary is a human-readable report and is not parsed for new runs. Legacy text summaries are not supported: without a valid new state JSON, individual analysis runs again.

Skipping a new individual preprocessing run and reusing that participant's previously completed outputs requires all of the following:

- matching participant, completed status and no recorded error;
- valid configuration and positive final epoch count;
- matching filter, period QC, artifact-detection, ICA and epoch settings;
- unchanged source SET/FDT sizes/modification times and matching SHA-256 content fingerprints for preprocessing metadata;
- nonempty pre-ICA EEG, ICA, final epochs, ERN CSV and compact text summary;
- valid CSV participant/conditions/counts/amplitudes, current ERN ROI/window and BIDS-matched metadata;
- agreement of saved epochs, state epoch count and ERN trial counts.

Missing/invalid outputs, failed/running state or changed scientific settings trigger the complete individual workflow from BIDS. Zero-trial `n/a` values are valid and do not by themselves cause repeated processing. Use menu option 4, pass `force=True` to `analysis_individual()`, or set `force_reprocess=True` to rerun despite valid outputs. Switching previously automatic results to manual review also triggers reprocessing.

Input comparison tracks participant EEG-directory TSV/JSON files and dataset-level channel, electrode, coordinate, inherited EEG and event metadata. Small metadata files are compared by SHA-256 content; changing content is detected even if size and modification time are preserved. Touching an unchanged metadata file does not require reprocessing. SET/FDT files use size and nanosecond modification time without reading their full contents; an EEG replacement preserving both is outside this lightweight check and can be handled with force reprocessing. Added/deleted tracked files also invalidate reuse, and messages identify changed files. Group and individual reuse use the same check before opening saved epochs.

`participants.tsv` PSWQ/Sex values are read afresh for group statistics and do not invalidate EEG preprocessing. Comparisons refer to the pinned active dataset, not a source directory that is no longer being read. Inputs are checked again before marking a new individual run completed; edits during processing leave a failed state requiring a rerun.

The participant state JSON is written with `status="running"` before analysis and changed to `completed` only after the required outputs and text report have been written. Exceptions handled by the script record the failed stage and error. If the process is forcibly terminated, the computer loses power, or another interruption prevents the cleanup code from executing, the last saved status may remain `running` even though no processing is active. Such a record is treated as incomplete on the next launch, and the participant is processed again when selected. JSON writes use a temporary file and replacement. Full traceback and stage timing remain in their own files when the reporting code has had an opportunity to write them.

The compact text summary directly reports channel removal, bad-channel exclusions, FCz restoration, ICA component removal, artifact review status/BAD duration, epoch counts and retained incorrect/correct counts for each condition and overall. It reports the count and names of successfully interpolated channels separately from channels marked bad before ICA. If interpolation is disabled, unnecessary, or fails before completion, no successful interpolation is recorded. A successful interpolation remains recorded even if a later stage fails. It includes key preprocessing/ERN settings, software versions and relative output paths. Full configuration, per-stage snapshots, QC tables, ICLabel probabilities and ERN amplitudes are not embedded; ERN amplitudes remain in the separate per-participant CSV.

Batch failures do not cancel other participants in either mode. Current-session failures are excluded from group analysis. There is no indefinite automatic retry within one batch.

| File in `results/<ID>/` | Contents |
| --- | --- |
| `<ID>_analysis.log` | Script messages with UTC time and participant ID, stage start/end messages and exception traceback. |
| `<ID>_step_timings.tsv` | Stage, start/end UTC, elapsed seconds, status. |
| `<ID>_analysis_summary.txt` | Compact standalone preprocessing report, channel/ICA decisions and retained trial counts by condition. |
| `<ID>_analysis_state.json` | Machine status, error/stage, configuration, source EEG sizes/timestamps, metadata content fingerprints, software versions and final epoch information. |

Elapsed durations use `time.perf_counter()`; wall-clock labels use `time` in UTC. Context-isolated logs support threaded participants. Each run overwrites its previous log/timings/summary/state rather than maintaining versioned history. Reports use snapshots from the current attempt; an epoch-count table is included only after the epoch/ERN stage succeeds.

Stage rows in `*_step_timings.tsv` are recorded in **start order**. Parent stages therefore precede their nested stages, even though a parent ends later. The log shows START/END boundaries, while the TSV preserves the same start sequence. `Initial average reference`, `Average reference after automatic bad-channel QC`, `Average reference after manual bad-channel changes` and `Final average reference` distinguish the reference contexts. Band-pass filtering, line-noise detection and an actual notch operation have separate stage labels. Epoch correction similarly distinguishes ICA application, successful interpolation, final reference, enabled baseline correction and saving; skipped interpolation/baseline/notch operations are stated explicitly. The ICA-fitting parent includes construction/high-pass filtering of its training copy and the numerical fit/restarts. Nested timings overlap and should not be added together as independent work.

Each new individual log states whether processing was forced, no state exists, or existing results failed validation, and records the run configuration. ICA fitting logs the actual training band, sampling rate, channels and final iteration count. Reaching `max_iterations` is flagged for review, not treated as proof of non-convergence or an automatic failure. The text summary reports the same iteration count and limit. The attempt counter is distinct from this final-iteration count.

Project `print()` calls are timestamped. MNE's own logging and warnings keep their library formatting and are not globally redirected into participant logs.

## 10. Group analysis and reuse of individual results

After menu option 3, `main.py` reads basic completed machine state and notes CSV availability; shared epoch/source checks run when the group reader loads each participant. Missing CSV alone can use group fallback; failed/running state or missing required EEG/events cannot. Editing the new text report does not change eligibility.

Before loading group EEG inputs, `group_analysis.main()` reports each candidate participant's ICLabel Other count, ordinary share and ordinal-weighted share. For zero-based component index `i` among `N` fitted components, `weight = N - i + 1`; the weighted Other share is the sum of Other-component weights divided by all component weights, including components later rejected. `GroupParameters.iclabel_weighted_other_threshold` defaults to `0.60`, with a strict greater-than comparison. This group-entry threshold is separate from the unweighted individual `ICAParameters.n_other_threshold`.

If any participant exceeds the threshold (or their ICLabel report cannot be read/validated), choose:

1. `Left these participants out of this group analysis`: exclude flagged participants from every analysis and plot in this attempt.
2. `Forced using all participants in this group analysis`: retain all candidates, while still applying normal input/configuration validation.
3. `Exit to rerun individual analysis`: cancel this group attempt; the interactive main program returns to the individual menu. Use force rerun to regenerate existing results; edit `constants.py` and restart to change the artifact level or manual mode.

**When weighted Other exceeds the threshold and the current `ICAPrep.artifact_rejection_level < 2`, a warning recommends rerunning preprocessing with a stricter automatic artifact-rejection level and lists the participant IDs to reprocess.**

**When weighted Other exceeds the threshold and the current `ICAPrep.artifact_rejection_level >= 2`, a warning recommends rerunning preprocessing in manual mode (`ModeConfiguration.semi_auto=True`), taking the current automatic level into account, and lists the participant IDs to reprocess.**

The recommendation uses the current configured automatic level. It is also saved for each above-threshold participant in the `recommendation` column of `group_iclabel_checks.tsv` and included in the group summary. Unavailable/invalid ICLabel reports are listed with their own reasons and still require an entry decision; they are not described as measured high Other values.

The prompt does not delete any individual files. With no flagged participants, analysis proceeds without this extra prompt. Statistics and decisions are saved in `group_iclabel_checks.tsv` and included in the group summary. Cancellation records `status=cancelled` and does not run ROI extraction, correlation, plotting or model fitting.

### 10.1 Configuration and input validation

`read_roi_based()` processes one participant at a time. Recorded filter, period QC, artifact-detection, ICA and epoch configurations must match the current defaults. Incompatible preprocessing is excluded and requires a new individual analysis; differently processed participants are not silently pooled.

The shared `load_completed_epochs()` checks preprocessing configuration and final epoch count, sampling rate and baseline against saved state, then matches metadata to BIDS response events. `participant_paths()` supplies the same file names to individual and group entry points. ROI availability, full ERN-window coverage, finite ROI samples and the common epoch time axis are checked. `match_bids_responses()` matches retained metadata to BIDS Response rows by unique `Trial`, verifies ACC, and keeps exact source Congruency values without nearest-level mapping.

Configuration and input checks are saved. Events, state, summary and ERN CSV receive SHA-256 fingerprints when present. Epoch files are recorded by absolute path, size and nanosecond modification time instead of a full hash, avoiding an extra full EEG read solely for hashing.

ROI channel names match case-insensitively and ignore surrounding whitespace in both individual ERN extraction and group analysis. For example, `("FCZ", "cz", "cpz")` resolves to the actual names `("FCz", "CZ", "CPZ")` in the current data. Repeated references to the same channel are selected once, preserving order. Missing channels still raise an error; if several actual names differ only by case, use an exact name to disambiguate. Individual CSVs store the resolved names, the group manifest records them per participant, and CSV ROI compatibility ignores case, surrounding whitespace and channel order. Excluded-channel settings and reference-channel selection also ignore case; EEG channel names themselves are preserved.

### 10.2 CSV-first inputs and bounded waveform storage

Individual CSV values are used directly when participant, ROI, window, source condition codes, trial counts and amplitude validity checks pass. No duplicate ERN table is embedded in or compared with the text summary. Counts are checked against retained BIDS-matched trials. The manifest records `model_source=personal_ern_csv`.

A missing, malformed or ROI/window/condition-incompatible individual ERN CSV triggers recalculation of that participant's condition-level amplitudes from compatible saved epochs. The manifest records `model_source=epochs_recomputed` and the reason the CSV could not be reused. These recalculated values are included in the group-level amplitude tables and statistics, but the fallback neither creates nor overwrites `results/<ID>/<ID>_ern_summary.csv`. Consequently, group analysis can succeed while the separate individual CSV required for submission is still missing or invalid. Rerun the individual workflow to regenerate that deliverable.

Epochs open with `preload=False`. ROI samples are processed one participant at a time. Only condition/ACC mean waveforms survive the iteration: no all-participant trial-waveform concatenation is retained. The model uses a small participant-condition scalar table. Trial amplitudes are appended to TSV per participant, not assembled globally in memory.

Plots still require reading included participants' ROI samples; CSV reuse does not eliminate waveform I/O. Subject-condition means are saved in compressed NPZ with a TSV index.

### 10.3 Model and diagnostics

The model remains a random-intercept LMM using REML:

```text
ACC_diff ~ C(Congruency) + PSWQ + C(Sex)
random intercept grouped by participant
```

Cells without errors, correct responses, finite PSWQ, sex or a usable difference are excluded and recorded. Pre-fit checks require at least two participants, two observed congruency levels, PSWQ variation, two sex levels, repeated measurements, full fixed-effects design rank and more observations than its rank.

Only observed BIDS levels become model categories. The lowest observed congruency is the reference; 0 and 1 must both be available to interpret the 100%-minus-0% hypothesis. With F/M labels, F is normally the sex reference: inspect effect names and signs.

Warnings, convergence and finite fixed-effect estimates/SEs are checked. Failures are caught and written to `group_fit_checks.tsv`; warnings remain recorded even if a converged model is exported. Consult the final `fit_status`.

Group outputs use fixed filenames rather than a new directory for every attempt. When a later model fit succeeds, it overwrites `LMM_model.pickle` and `LMM_results.tsv`; a successful plotting stage overwrites `ROI_ERP_comparison.png`. Input, diagnostic and other output tables are also overwritten when their respective writing steps execute. Files are not automatically deleted merely because a later stage fails or is not reached, so an older model or figure can remain on disk. A successful stage replaces its corresponding files; it does not purge unrelated leftovers. Check the stage statuses and registered outputs in `group_analysis_state.json` rather than inferring success from a file's presence.

ERP plots are scheduled by the group entry point separately from model fitting, independent of significance, and saved and closed without a GUI. A plotting failure is reported without preventing the model attempt. `roi_based_analysis()` accepts participant metadata, condition amplitudes, the output directory and group settings; it does not take waveforms or a time axis. Descriptive curves use eligible EEG data; model cells undergo additional pairing/covariate filtering, so their sample sizes can differ. Correct/error curves can also have different contributing participant counts, displayed in labels.

Exports include fixed-effect estimates, SEs, z statistics, p values and confidence intervals. Both printed and exported LMM intervals use confidence level `1 - GroupParameters.alpha`, matching the correlation analysis. The code does not currently export a random-slope model, residual/influence diagnostic report, precision weighting by trial counts or a multiple-testing adjustment. These require explicit analytical decisions. The project does not mandate a PSWQ-by-congruency interaction.

### 10.4 Pooled Delta ERN and PSWQ correlation

`PSWQ_correlation.tsv` reports unadjusted Pearson r, two-sided p, participant N, confidence interval (`1 - alpha`), status and the aggregation definition. It uses exactly one observation per participant. To obtain that participant's overall Delta ERN, all retained incorrect trials are pooled across congruency conditions, all retained correct trials are pooled separately, and the two pooled means are subtracted. Equivalently, for condition `c`:

```text
pooled_error   = sum(n_error[c]   * mean_ern[c]) / sum(n_error[c])
pooled_correct = sum(n_correct[c] * mean_crn[c]) / sum(n_correct[c])
overall_delta_ern = pooled_error - pooled_correct
```

A condition therefore contributes to the error mean in proportion to its number of error trials, and to the correct mean in proportion to its number of correct trials. These two sets of weights can differ. The code does not calculate `(delta_0 + delta_0.33 + delta_0.66 + delta_1) / 4`, which would give each condition equal weight regardless of trial count. The four condition rows are also not treated as four independent participants in the correlation.

`PSWQ_correlation_input.tsv` records pooled amplitudes/counts, PSWQ, inclusion and exclusion reasons. Missing Sex information does not exclude a participant from this unadjusted correlation. Participants without both response types or finite PSWQ are excluded. At least three usable participants and variation in both variables are required; otherwise the summary records `insufficient_data`. Correlation and LMM can therefore use different samples.

Each group attempt also writes `group_analysis_summary.txt` at completion or handled failure. Its status covers non-image analysis only; image content and image files are omitted. It also records the ICLabel screening decision and cancellation. The console reports ICLabel screening -> ROI validation/extraction -> Pearson correlation -> ERP plotting -> LMM -> final per-stage status. An LMM failure is reported as a model-stage failure rather than as the whole group workflow stopping. Tables use available participant means for descriptive summaries, whereas the Pearson estimate pools retained incorrect and correct trials separately within each participant.

At the start of each group attempt, `group_analysis_state.json` is overwritten with `status="running"` and an empty `outputs` list. On normal completion or a handled failure, it is updated to `completed`, `partial`, `failed`, `no_inputs` or `cancelled`, with separate model, correlation and plotting statuses.

The `outputs` list contains the filenames that the group entry point has registered for this attempt; it is not an inventory of everything in the output directory. For example, if the model fails before export, an older `LMM_results.tsv` may still exist but will not be registered as a current model result. If the next fit succeeds, that file is overwritten and registered for the new attempt. Use the corresponding stage status as well: an output can be a current diagnostic table describing failure rather than a successful analysis result. Some diagnostics written before a failure may not be registered in the list, so inspect `group_fit_checks.tsv` when investigating errors.

An attempt with no usable inputs still refreshes the state and diagnostic outputs. If the process is killed or otherwise stops before the final state-writing code can execute, the last saved status may remain `running` even though the process has stopped. That status indicates an unfinalized attempt, not verified usable results; rerun group analysis before treating its outputs as current.

## 11. Output reference

`<reports>` is `PathConstants.FOLDER_RESULT` (default `<project_root>/results`); `<active>` is the pinned EEG dataset directory; `<ID>` includes `sub-`. All report paths below use these definitions.

### Individual and inspection files

| Location | Files and purpose |
| --- | --- |
| `<reports>/inspect/` | `bids_correction_summary.tsv`: repairs, eligibility, errors; `bids_preparation_state.json`: completed preparation and pinned dataset. |
| `<reports>/<ID>/` | `bad_channel_results.tsv`: first-pass abnormal duration/coverage and automatic bad-channel decisions on the filtered data. |
| `<reports>/<ID>/` | `bad_period_results.tsv`: filtered-data period QC after excluding bad channels and rebuilding neighbors, before automatic-level promotion. |
| `<reports>/<ID>/` | `artifact_results_automatic.tsv`, `artifact_summary_automatic.json`: candidate classifications/totals; JSON also records effective level and promoted period-label counts. |
| `<reports>/<ID>/` | `artifact_results_reviewed.tsv`, `artifact_summary_reviewed.json`: initial review/pass-through decisions, mode and pending counts. |
| `<reports>/<ID>/` | `<ID>_iclabel.tsv`: labels, probabilities and exclusion flags. |
| `<reports>/<ID>/` | `<ID>_ern_summary.csv`: pooled plus source-condition ERN/CRN/Delta ERN rows. |
| `<reports>/<ID>/` | `<ID>_analysis.log`, `<ID>_step_timings.tsv`, `<ID>_analysis_summary.txt`, `<ID>_analysis_state.json`: run records. |
| `<active>/<ID>/eeg/` | `<ID>_task_Flanker_eeg_before_ica.fif`: continuous preprocessed EEG before component removal. |
| `<active>/<ID>/eeg/` | `<ID>_ica.fif`: final solution and exclusions. |
| `<active>/<ID>/eeg/` | `<ID>_task_Flanker_eeg_epochs.fif`: ICA-cleaned final response epochs, with interpolation and baseline correction according to the configured options. |

Generated FIF names are pipeline-specific, not a BIDS Derivatives scheme. Pre-ICA FIF is not the final ICA-cleaned deliverable.

The batch status file remains at `<reports>/preprocessing_batch_status.tsv`; it records per-participant processing/BIDS eligibility status and the latest error.

### Group files in `<reports>/group_analysis/`

| File | Contents |
| --- | --- |
| `group_entry_checks.tsv` | Main-menu entry checks and CSV availability. |
| `group_analysis_state.json` | Current attempt status, stage statuses and current output list. |
| `group_analysis_summary.txt` | Non-image workflow/settings, input sources and exclusions, condition descriptives, Pearson results, LMM estimates/checks/warnings and current non-image outputs; also written for no-input/failed/cancelled attempts. |
| `PSWQ_correlation.tsv`, `PSWQ_correlation_input.tsv` | Pooled participant-level Pearson correlation and input/exclusion table. |
| `group_analysis_config.json` | Settings, expected preprocessing, versions, policies and configuration hash. |
| `group_input_manifest.tsv` | Input fingerprints, model source/cache reason, inclusion and exclusion; one combined input/check report. |
| `ROI_based_trial_amplitudes.tsv` | Streamed trial amplitudes matched to BIDS conditions. |
| `ROI_ERN_condition_amplitudes.tsv` | Participant-condition scalar values. |
| `group_subject_condition_erps.tsv` | NPZ wave-key index: participant, Congruency, ACC. |
| `group_subject_condition_erps.npz` | `times_ms` and `erp_<index>` ROI means in uV. |
| `group_cell_checks.tsv` | Counts, covariate availability and exclusion reasons. |
| `group_iclabel_checks.tsv` | ICLabel Other counts, raw/ordinal-weighted shares, threshold flags, level-dependent rerun recommendations and the group-entry decision. |
| `group_fit_checks.tsv` | Pre-fit checks, design rank, fit warnings and final status. |
| `LMM_input.tsv` | Model input after exclusions. |
| `LMM_model.pickle`, `LMM_results.tsv` | Model and fixed-effect table when fitting succeeds. |
| `ROI_ERP_comparison.png` | Saved descriptive ERP curves. |

Outputs are overwritten for the current attempt, not versioned by run. Downstream files are created only when their stage succeeds: consult current checks before using older files. Trial amplitudes read from FIF can differ slightly from cached pre-serialization scalars because of floating-point storage precision.

## 12. Script reference

| Script | Responsibility |
| --- | --- |
| `main.py` | BIDS eligibility, menu, serial/threaded orchestration, exception isolation and group entry checks. |
| `constants.py` | Paths, modes and scientific dataclasses. |
| `bids_correction.py` | Conditional copy/swap, event repair/validation and eligibility report. |
| `preprocess.py` | BIDS import, FCz, initial reference, boundary-aware resampling/filtering, bad-channel QC, reference update and retained-channel period QC. |
| `ica_preparation.py` | Period/candidate classification, repetition, ERP protection, review and QC exports. |
| `ica.py` | ICA/ICLabel, individual workflow, epochs and ERN. |
| `analysis_validation.py` | Shared channel-name matching, parameter/epoch/ERN validation, paths, input fingerprints and atomic state writing. |
| `pipeline_logging.py` | Isolated timestamped output, timing, snapshots, completion/retry checks and summaries. |
| `group_analysis.py` | CSV-first data, compact ERPs, diagnostics, LMM and saved figures. |
| `test.py` | Guarded exploratory entry point using production epoching and the configured result root; not a regression suite. |

## 13. Troubleshooting and final delivery

| Symptom | Check or action |
| --- | --- |
| Participant absent from menu | Check `results/inspect/bids_correction_summary.tsv`; only eligible IDs are offered. |
| Unknown/negative non-boundary SET duration | Resolve the source issue or document exclusion. Boundary durations are deliberately standardized to zero; ordinary event durations are not fabricated. |
| No usable detection windows | Inspect BAD/EDGE coverage, record length and window settings. |
| Unusable period QC | Inspect `bad_period_results.tsv`; processing stops before ICA. |
| Browser repeatedly opens | Resolve REVIEW and unsupported channel-scoped BAD labels, or mark affected channels bad. |
| Existing participant reruns | Inspect completion-validation message and state JSON: missing files, incompatible settings, invalid CSV or failed/running status trigger full processing. |
| Need rerun after settings change | Changed scientific settings/source files trigger reprocessing. Use option 4 or `force_reprocess=True` to force an unchanged participant to rerun. |
| Group preprocessing mismatch | Regenerate the individual using the intended common settings. ROI/window-only changes can use compatible-epoch group fallback. |
| Group model unavailable | Read entry/file/cell checks and final `fit_status` in `group_fit_checks.tsv`. |
| Cached thirds differ from BIDS | Individual and group analysis preserve source codes; incompatible old personal CSV causes individual rerun or group recalculation. |


Development checks have exercised synthetic ERN extraction, cache reuse/fallback, summary validation, exception isolation, compact ERP storage and reference-model agreement. They do not establish full 700-participant performance, complete clean-environment reproducibility or a finished real-data statistical result. No formal automated regression suite is currently supplied.

## 14. License and authorship

Author: Xibin WANG  
Affiliation: MoDyCo Lab - UMR 7114, Universite Paris Nanterre

Original project code is licensed under the MIT License; see [LICENSE](LICENSE).
Copyright (c) 2026 Xibin WANG.

This license does not grant rights to the EEG datasets, supplied project documents
(including `Information_Subsample.docx`), or third-party software. Those materials
remain subject to their respective licenses and permissions.
