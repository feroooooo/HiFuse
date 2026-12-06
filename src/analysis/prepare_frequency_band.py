"""Prepare trial-averaged THINGS-EEG frequency-band inputs from continuous EEG."""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import mne
import numpy as np
from scipy.fft import irfft, rfft
from scipy.signal import butter, sosfreqz
from sklearn.utils import shuffle

from preprocess.eeg import apply_mvnn, fit_mvnn, load_raw_eeg


BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13),
         "beta": (13, 30), "gamma": (30, 80)}
CONDITIONS = {f"{mode}_{band}": (mode, edges)
              for mode in ("only", "drop") for band, edges in BANDS.items()}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def log(message):
    print(f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {message}",
          flush=True)


def make_filter(sfreq, mode, edges):
    return butter(4, edges, btype="bandpass" if mode == "only" else "bandstop",
                  fs=sfreq, output="sos")


def average_and_whiten(trials, whitening):
    # Averaging and the fixed spatial transform commute; transform the mean once.
    return apply_mvnn(trials.mean(axis=1), whitening).astype(np.float32)


def batch_resample(data, old_sfreq, new_sfreq):
    """Match MNE Epochs' FFT/auto-padding/edge/boxcar defaults in row batches."""
    if old_sfreq == new_sfreq:
        return data.copy()
    length = data.shape[-1]
    ratio = new_sfreq / old_sfreq
    final_length = max(int(round(ratio * length)), 1)
    min_add = min(length // 8, 100) * 2
    padded_length = 2 ** int(np.ceil(np.log2(length + min_add)))
    left, extra = divmod(padded_length - length, 2)
    right = left + extra
    fft_length = max(int(round(ratio * padded_length)), 1)
    trim_left = int(round(ratio * left))
    use_length = min(padded_length, fft_length)
    flat = data.reshape(-1, length)
    output = np.empty((len(flat), final_length), dtype=np.float64)
    for start in range(0, len(flat), 512):
        padded = np.pad(flat[start:start + 512], ((0, 0), (left, right)), mode="edge")
        spectrum = rfft(padded, axis=-1, workers=1)
        if use_length % 2 == 0:
            spectrum[:, use_length // 2:use_length // 2 + 1] *= (
                2 if fft_length < padded_length else 0.5)
        spectrum *= fft_length / padded_length
        restored = irfft(spectrum, n=fft_length, axis=-1, workers=1)
        output[start:start + 512] = restored[:, trim_left:trim_left + final_length]
    return output.reshape(*data.shape[:-1], final_length)


def frequency_epochs(raw, events, split, args, seed, *, average):
    """Select valid trials and optionally average before batched resampling."""
    epochs = mne.Epochs(raw, events, tmin=-args.baseline_duration,
                        tmax=args.after_duration, baseline=(None, 0), preload=True)
    data = epochs.get_data(copy=False)
    image_events = epochs.events[:, 2]
    image_ids = np.unique(image_events)
    repetitions = 2 if split == "train" else 20
    selected = [shuffle(np.flatnonzero(image_events == image), random_state=seed,
                        n_samples=repetitions) for image in image_ids]
    data = data[np.asarray(selected)]
    del epochs
    if average:
        data = data.mean(axis=1)
    data = batch_resample(data, raw.info["sfreq"], args.rfreq)
    return data[..., int(args.baseline_duration * args.rfreq):], image_ids, repetitions


def compare_reference(averaged, reference_path):
    """Compare against the existing per-trial fp16 cache in small image batches."""
    reference = np.load(reference_path, mmap_mode="r")
    flat = reference.reshape(-1, *reference.shape[2:])
    squared_error = squared_reference = 0.0
    max_abs_error = 0.0
    for start in range(0, len(flat), 64):
        # Match the dataset's mean dtype, then compare in float64.
        expected = np.mean(flat[start:start + 64], axis=1).astype(np.float64)
        difference = averaged[start:start + 64].astype(np.float64) - expected
        squared_error += float(np.sum(difference * difference))
        squared_reference += float(np.sum(expected * expected))
        max_abs_error = max(max_abs_error, float(np.max(np.abs(difference))))
    relative_rmse = float(np.sqrt(squared_error / squared_reference))
    result = {"relative_rmse": relative_rmse, "max_abs_error": max_abs_error,
              "reference": str(reference_path), "reference_dtype": str(reference.dtype)}
    # The existing input quantizes every trial to fp16 before averaging.
    if not np.isfinite(relative_rmse) or relative_rmse > 0.002:
        raise RuntimeError(f"Broadband input differs from reference: {result}")
    return result


def prepare_subject(subject, args, reference_info):
    output = args.output_dir
    subject_name = f"sub-{subject:02}"
    completed_path = output / f"{subject_name}.json"
    if completed_path.exists():
        log(f"{subject_name}: already complete, skipping")
        return json.loads(completed_path.read_text())

    started = time.monotonic()
    epoch_args = SimpleNamespace(
        baseline_duration=reference_info["baseline_duration"],
        after_duration=reference_info["after_duration"],
        rfreq=reference_info["sfreq"],
    )
    seed = reference_info["seed"]
    sums, counts, wide_sums, shapes = {}, {}, {}, {}
    for split in ("train", "test"):
        original_shape = reference_info[f"{split}_data_shape"]
        shape = (int(np.prod(original_shape[:2])), *original_shape[-2:])
        shapes[split] = (*original_shape[:2], 1, *original_shape[-2:])
        sums[split] = {name: np.zeros(shape, dtype=np.float32) for name in CONDITIONS}
        wide_sums[split] = np.zeros(shape, dtype=np.float32)
        counts[split] = np.zeros(shape[0], dtype=np.int32)

    stages = []
    for session in range(1, 5):
        session_dir = args.raw_dir / subject_name / f"ses-{session:02}"
        whitening = None
        for split, raw_name in (("train", "raw_eeg_training.npy"),
                                ("test", "raw_eeg_test.npy")):
            stage_started = time.monotonic()
            log(f"{subject_name} ses-{session:02} {split}: loading continuous EEG")
            raw, events = load_raw_eeg(session_dir / raw_name, reference_info["ch_names"])
            sfreq = float(raw.info["sfreq"])
            log(f"{subject_name} ses-{session:02} {split}: {sfreq:g} Hz, "
                f"{raw.n_times / sfreq / 60:.1f} min, {len(events)} events")
            trials, image_ids, repetitions = frequency_epochs(
                raw, events, split, epoch_args, seed, average=split == "test")
            if split == "train":
                log(f"{subject_name} ses-{session:02}: fitting broadband MVNN")
                whitening = fit_mvnn(trials)
                whitening_dir = output / "whitening"
                whitening_dir.mkdir(parents=True, exist_ok=True)
                np.save(whitening_dir / f"{subject_name}_ses-{session:02}.npy", whitening)
            # Image IDs in the raw recordings are one-based within each split.
            indices = image_ids.astype(int) - 1
            if split == "train":
                wide_mean = average_and_whiten(trials, whitening)
            else:
                wide_mean = apply_mvnn(trials, whitening).astype(np.float32)
            wide_sums[split][indices] += wide_mean * repetitions
            counts[split][indices] += repetitions
            del trials, wide_mean
            stages.append({"session": session, "split": split, "condition": "broadband",
                           "sfreq": sfreq, "seconds": time.monotonic() - stage_started})
            for name, (mode, edges) in CONDITIONS.items():
                stage_started = time.monotonic()
                log(f"{subject_name} ses-{session:02} {split}: {name}")
                sos = make_filter(sfreq, mode, edges)
                filtered = raw.copy().filter(
                    l_freq=edges[0] if mode == "only" else edges[1],
                    h_freq=edges[1] if mode == "only" else edges[0],
                    method="iir", iir_params={"sos": sos}, phase="zero", n_jobs=1,
                )
                averaged, filtered_ids, _ = frequency_epochs(
                    filtered, events, split, epoch_args, seed, average=True)
                np.testing.assert_array_equal(filtered_ids, image_ids)
                sums[split][name][indices] += (
                    apply_mvnn(averaged, whitening).astype(np.float32) * repetitions)
                del averaged, filtered
                elapsed = time.monotonic() - stage_started
                stages.append({"session": session, "split": split, "condition": name,
                               "seconds": elapsed})
                log(f"{subject_name} ses-{session:02} {split}: {name} done in {elapsed:.1f}s")
            del raw

    checks = {}
    for split in ("train", "test"):
        expected_count = reference_info[f"{split}_data_shape"][2]
        if not np.all(counts[split] == expected_count):
            raise RuntimeError(f"Unexpected trial counts for {subject_name} {split}")
        wide_sums[split] /= counts[split][:, None, None]
        checks[split] = compare_reference(
            wide_sums[split], args.reference_dir / subject_name / f"{split}.npy")
        log(f"{subject_name} {split}: broadband check {checks[split]}")
        for name in CONDITIONS:
            values = sums[split].pop(name)
            values /= counts[split][:, None, None]
            if not np.isfinite(values).all():
                raise RuntimeError(f"Non-finite output: {subject_name} {split} {name}")
            destination = output / name / subject_name
            destination.mkdir(parents=True, exist_ok=True)
            np.save(destination / f"{split}.npy", values.reshape(shapes[split]))
            del values

    report = {"subject": subject, "completed_at": datetime.now(timezone.utc).isoformat(),
              "elapsed_seconds": time.monotonic() - started,
              "implementation": "batch_fft_average_before_resampling",
              "reference_checks": checks, "stages": stages}
    write_json(completed_path, report)
    log(f"{subject_name}: COMPLETE in {report['elapsed_seconds'] / 60:.1f} min")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/things_eeg/raw_eeg"))
    parser.add_argument("--reference-dir", type=Path, default=Path("data/things_eeg/preprocessed_eeg"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 11)))
    args = parser.parse_args()
    mne.set_log_level("WARNING")
    reference_info = json.loads((args.reference_dir / "info.json").read_text())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frequency_responses = {}
    for name, (mode, edges) in CONDITIONS.items():
        info = dict(reference_info)
        info.update({"precision": "fp32", "frequency_band_hz": list(edges),
                     "frequency_mode": mode, "filter": "Butterworth IIR, N=4, SOS, forward-backward",
                     "normalization": "fixed broadband training MVNN per subject/session",
                     "trial_averaged": True, "original_train_repetitions": 4,
                     "original_test_repetitions": 80})
        for split in ("train", "test"):
            shape = list(info[f"{split}_data_shape"])
            shape[2] = 1
            info[f"{split}_data_shape"] = shape
        write_json(args.output_dir / name / "info.json", info)
        frequencies, response = sosfreqz(make_filter(1000, mode, edges), worN=8192, fs=1000)
        frequency_responses[f"{name}_amplitude"] = np.abs(response) ** 2
    np.savez(args.output_dir / "filter_responses_1000hz.npz", frequency_hz=frequencies,
             **frequency_responses)
    reports = [prepare_subject(subject, args, reference_info) for subject in args.subjects]
    write_json(args.output_dir / "completion.json", {
        "subjects": args.subjects, "conditions": list(CONDITIONS),
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": sum(report["elapsed_seconds"] for report in reports),
    })
    log("ALL REQUESTED SUBJECTS COMPLETE")


if __name__ == "__main__":
    main()
