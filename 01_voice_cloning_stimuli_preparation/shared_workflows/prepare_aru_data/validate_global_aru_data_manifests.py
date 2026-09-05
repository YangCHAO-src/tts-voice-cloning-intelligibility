#!/usr/bin/env python3
"""Validate the committed global ARU data manifests.

This script checks the repository-level ARU split files without requiring any
model-specific runtime folders. It can also check a materialized ARU audio root
when ``--audio-root`` is provided.
"""

from __future__ import annotations

import argparse
import csv
import json
import wave
from collections import Counter
from pathlib import Path


SPEAKERS = ("ID01", "ID03", "ID04", "ID06", "ID07", "ID08", "ID09", "ID10", "ID11", "ID12")
EXPECTED_SPLIT_COUNTS = {"train": 540, "val": 60, "reference": 40, "test": 80}
EXPECTED_TOTAL_ROWS = len(SPEAKERS) * sum(EXPECTED_SPLIT_COUNTS.values())


def default_repo_root() -> Path:
    """Return the root of this stimulus-preparation stage."""
    # Derive the stage root from this shared workflow script so the validator
    # works from any current working directory.
    return Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    """Parse manifest validation options."""
    # Keep audio checks optional because the repository may be inspected before
    # the licensed ARU corpus has been staged locally.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=default_repo_root())
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--selected-test", type=Path, default=None)
    parser.add_argument("--reference-pool", type=Path, default=None)
    parser.add_argument("--split-config", type=Path, default=None)
    parser.add_argument("--audio-root", type=Path, default=None)
    parser.add_argument("--report-dir", type=Path, default=None)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a UTF-8 CSV manifest into dictionaries."""
    # Use utf-8-sig to tolerate files that have been opened in spreadsheet tools.
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def add_issue(issues: list[dict[str, str]], severity: str, check: str, detail: str) -> None:
    """Append one validation issue to the report list."""
    # Use a stable issue schema so optional CSV reports are easy to inspect.
    issues.append({"severity": severity, "check": check, "detail": detail})


def wav_info(path: Path) -> tuple[float, int, int]:
    """Return duration, sample rate, and channel count for a wav file."""
    # Read only header-level wav metadata for fast optional audio checks.
    with wave.open(str(path), "rb") as handle:
        sample_rate = handle.getframerate()
        channels = handle.getnchannels()
        duration_s = handle.getnframes() / sample_rate
    return duration_s, sample_rate, channels


def validate_manifest_rows(rows: list[dict[str, str]], issues: list[dict[str, str]]) -> dict[str, object]:
    """Validate the main 7,200-row ARU audio-library manifest."""
    # Check that the committed corpus index still matches the intended ten-speaker
    # split design.
    required = {
        "speaker",
        "sample_id",
        "sentence_id",
        "split",
        "transcript",
        "relative_audio_path",
        "original_file_name",
        "duration_s",
        "sample_rate",
        "channels",
    }
    if not rows:
        add_issue(issues, "error", "manifest_empty", "aru_audio_library_manifest.csv has no rows.")
        return {}

    missing = required.difference(rows[0])
    if missing:
        add_issue(issues, "error", "manifest_columns", f"Missing columns: {sorted(missing)}")

    if len(rows) != EXPECTED_TOTAL_ROWS:
        add_issue(issues, "error", "row_count", f"Expected {EXPECTED_TOTAL_ROWS} rows, found {len(rows)}")

    speakers = sorted({row.get("speaker", "") for row in rows})
    if speakers != sorted(SPEAKERS):
        add_issue(issues, "error", "speaker_set", f"Expected {sorted(SPEAKERS)}, found {speakers}")

    sample_counts = Counter(row.get("sample_id", "") for row in rows)
    duplicates = [sample_id for sample_id, count in sample_counts.items() if count > 1]
    if duplicates:
        add_issue(issues, "error", "duplicate_sample_id", f"Found {len(duplicates)} duplicate sample IDs.")

    split_counts_by_speaker: dict[str, dict[str, int]] = {}
    for speaker in SPEAKERS:
        speaker_rows = [row for row in rows if row.get("speaker") == speaker]
        split_counts = Counter(row.get("split", "") for row in speaker_rows)
        split_counts_by_speaker[speaker] = dict(sorted(split_counts.items()))
        for split, expected in EXPECTED_SPLIT_COUNTS.items():
            observed = split_counts.get(split, 0)
            if observed != expected:
                add_issue(issues, "error", "split_count", f"{speaker}/{split}: expected {expected}, found {observed}")

    return {
        "n_rows": len(rows),
        "speakers": speakers,
        "split_counts_by_speaker": split_counts_by_speaker,
        "counts_by_split": dict(sorted(Counter(row.get("split", "") for row in rows).items())),
    }


def validate_named_sentence_file(
    path: Path,
    expected_rows: int,
    expected_split: str,
    manifest_rows: list[dict[str, str]],
    issues: list[dict[str, str]],
) -> None:
    """Validate selected-test or reference-pool sentence lists."""
    # Confirm that the compact sentence list agrees with the full audio manifest.
    rows = read_csv(path)
    if len(rows) != expected_rows:
        add_issue(issues, "error", path.name, f"Expected {expected_rows} rows, found {len(rows)}")

    manifest_by_file: dict[str, dict[str, str]] = {}
    for manifest_row in manifest_rows:
        if manifest_row["speaker"] != SPEAKERS[0]:
            continue
        original_file_name = manifest_row["original_file_name"]
        manifest_by_file[original_file_name] = manifest_row
        if original_file_name.startswith(f"{SPEAKERS[0]}_"):
            manifest_by_file[original_file_name[len(SPEAKERS[0]) + 1 :]] = manifest_row
    seen: set[str] = set()
    for row in rows:
        file_name = row.get("File Name", "").strip()
        if file_name in seen:
            add_issue(issues, "error", path.name, f"Duplicate File Name: {file_name}")
        seen.add(file_name)
        manifest_row = manifest_by_file.get(file_name)
        if manifest_row is None:
            add_issue(issues, "error", path.name, f"File Name not found in audio manifest: {file_name}")
        elif manifest_row["split"] != expected_split:
            add_issue(
                issues,
                "error",
                path.name,
                f"{file_name}: expected split {expected_split}, found {manifest_row['split']}",
            )


def validate_audio_root(audio_root: Path, rows: list[dict[str, str]], issues: list[dict[str, str]]) -> dict[str, object]:
    """Optionally validate the materialized by-speaker ARU audio library."""
    # Confirm that local audio files exist and match the metadata recorded in the
    # committed manifest.
    checked = 0
    missing = 0
    metadata_mismatches = 0
    for row in rows:
        wav_path = audio_root / row["relative_audio_path"]
        if not wav_path.exists():
            missing += 1
            if missing <= 10:
                add_issue(issues, "error", "audio_exists", f"Missing wav: {wav_path}")
            continue
        checked += 1
        duration_s, sample_rate, channels = wav_info(wav_path)
        if sample_rate != int(row["sample_rate"]) or channels != int(row["channels"]):
            metadata_mismatches += 1
            if metadata_mismatches <= 10:
                add_issue(
                    issues,
                    "error",
                    "audio_format",
                    f"{row['sample_id']}: expected {row['sample_rate']} Hz/{row['channels']} ch, "
                    f"found {sample_rate} Hz/{channels} ch",
                )
        if abs(duration_s - float(row["duration_s"])) > 0.02:
            metadata_mismatches += 1
            if metadata_mismatches <= 10:
                add_issue(
                    issues,
                    "error",
                    "audio_duration",
                    f"{row['sample_id']}: expected {row['duration_s']} s, found {duration_s:.6f} s",
                )
    return {"audio_root": str(audio_root), "n_audio_checked": checked, "n_audio_missing": missing}


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    """Write validation issues to CSV."""
    # Only write report files when the user requests a report directory.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Run global ARU manifest validation and print a compact summary."""
    # Resolve default committed files, run checks, and optionally write report
    # artifacts outside the repository manifests.
    args = parse_args()
    repo_root = args.repo_root.expanduser().resolve()
    manifest_dir = repo_root / "global_aru_data_manifests"
    manifest = (args.manifest or manifest_dir / "aru_audio_library_manifest.csv").expanduser().resolve()
    selected_test = (args.selected_test or manifest_dir / "selected_test_sentences.csv").expanduser().resolve()
    reference_pool = (args.reference_pool or manifest_dir / "reference_audio_40.csv").expanduser().resolve()
    split_config = (args.split_config or manifest_dir / "split_config.json").expanduser().resolve()

    issues: list[dict[str, str]] = []
    rows = read_csv(manifest)
    summary = validate_manifest_rows(rows, issues)
    validate_named_sentence_file(selected_test, 80, "test", rows, issues)
    validate_named_sentence_file(reference_pool, 40, "reference", rows, issues)

    config = json.loads(split_config.read_text(encoding="utf-8"))
    if config.get("validation_split_seed") != 20260523:
        add_issue(issues, "warning", "validation_seed", f"Unexpected validation seed: {config.get('validation_split_seed')}")
    summary["split_config"] = str(split_config)

    if args.audio_root is not None:
        summary.update(validate_audio_root(args.audio_root.expanduser().resolve(), rows, issues))

    summary["n_issues"] = len(issues)
    summary["n_errors"] = sum(1 for issue in issues if issue["severity"] == "error")
    summary["n_warnings"] = sum(1 for issue in issues if issue["severity"] == "warning")

    if args.report_dir is not None:
        report_dir = args.report_dir.expanduser().resolve()
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "global_aru_data_validation_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        write_csv(report_dir / "global_aru_data_validation_issues.csv", issues, ["severity", "check", "detail"])

    print(json.dumps(summary, indent=2, ensure_ascii=True))
    if summary["n_errors"]:
        raise SystemExit(f"Validation failed with {summary['n_errors']} error(s).")
    print("Validation passed.")


if __name__ == "__main__":
    main()
