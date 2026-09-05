#!/usr/bin/env python3
"""Prepare XTTS fine-tuning data from the global ARU manifest.

This script converts the portable ARU split manifest into the XTTS runtime
layout used for speaker-specific fine-tuning. The GitHub repository stores
sentence IDs, text, splits, and relative wav paths; the actual ARU audio files
are supplied separately through ``--aru-audio-root``.

For each speaker, the script:
- materializes training/validation wavs under ``xtts_dataset/<speaker>/wavs``;
- writes headerless LJSpeech-style ``metadata_train.csv`` and
  ``metadata_val.csv`` files;
- copies/links the selected XTTS reference wavs under ``reference_wavs``;
- returns unused reference-pool utterances to the training set.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path


# ARU sentence IDs encode the Harvard list and sentence number.
SENTENCE_RE = re.compile(r"^L(?P<list_id>\d+)S(?P<sentence_num>\d+)$")

# The global manifest must contain enough information to rebuild model-specific
# runtime files without storing absolute paths from the original workstation.
REQUIRED_COLUMNS = {
    "speaker",
    "sample_id",
    "sentence_id",
    "split",
    "transcript",
    "relative_audio_path",
    "duration_s",
    "sample_rate",
    "channels",
}


def parse_speakers(raw: str | None) -> list[str] | None:
    """Parse an optional comma- or space-separated speaker list."""
    # Normalize user-supplied speaker filters while allowing the default all-speaker
    # preparation path to pass through as None.
    if not raw:
        return None
    speakers = [item.strip() for chunk in raw.split(",") for item in chunk.split()]
    return [speaker for speaker in speakers if speaker]


def sentence_sort_key(row: dict[str, str]) -> tuple[int, int, str]:
    """Keep ARU rows in stable list/sentence order."""
    # Sort by the numeric Harvard-list components embedded in IDs such as L50S03.
    sentence_id = row["sentence_id"]
    match = SENTENCE_RE.match(sentence_id)
    if not match:
        return (10_000, 10_000, sentence_id)
    return (int(match.group("list_id")), int(match.group("sentence_num")), sentence_id)


def read_global_manifest(global_manifest: Path) -> list[dict[str, str]]:
    """Read and validate the corpus-level ARU split manifest."""
    # The global manifest is the single source of sentence IDs, splits, text, and
    # portable source-audio paths for rebuilding XTTS runtime data.
    with global_manifest.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    missing = REQUIRED_COLUMNS.difference(rows[0].keys() if rows else [])
    if missing:
        raise ValueError(f"{global_manifest} is missing columns: {sorted(missing)}")
    return rows


def materialize_audio(src: Path, dst: Path, mode: str, overwrite: bool) -> str:
    """Copy, symlink, or hardlink one source wav into the XTTS runtime tree."""
    # Place one licensed ARU wav into the XTTS dataset or reference folder without
    # altering the original corpus.
    if not src.exists():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if not overwrite:
            return "exists"
        dst.unlink()

    if mode == "copy":
        shutil.copy2(src, dst)
    elif mode == "symlink":
        dst.symlink_to(src)
    elif mode == "hardlink":
        dst.hardlink_to(src)
    else:
        raise ValueError(f"Unsupported materialization mode: {mode}")
    return mode


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    """Write a standard headered CSV for audit and provenance files."""
    # Headered CSVs are used for human-readable checks and provenance, not as the
    # direct Coqui XTTS training metadata.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_metadata(path: Path, rows: list[dict[str, object]]) -> None:
    """Write the headerless LJSpeech metadata format expected by XTTS."""
    # Coqui's LJSpeech formatter expects wav_stem|text|normalized_text with no
    # header row; here text and normalized_text are intentionally identical.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            sample_id = str(row["sample_id"])
            transcript = str(row["transcript"])
            handle.write(f"{sample_id}|{transcript}|{transcript}\n")


def make_sample(
    row: dict[str, str],
    split: str,
    output_root: Path,
    aru_root: Path,
    mode: str,
    overwrite: bool,
) -> dict[str, object]:
    """Materialize one train/validation item and return its provenance row."""
    # Convert one manifest row into both a wav file in the XTTS dataset tree and a
    # provenance record for later auditing.
    speaker = row["speaker"]
    sample_id = row["sample_id"]
    src = aru_root / row["relative_audio_path"]
    rel_wav_path = Path("wavs") / f"{sample_id}.wav"
    dst = output_root / "xtts_dataset" / speaker / rel_wav_path
    materialized_as = materialize_audio(src, dst, mode, overwrite)
    return {
        "speaker": speaker,
        "sample_id": sample_id,
        "sentence_id": row["sentence_id"],
        "split": split,
        "original_split": row["split"],
        "transcript": row["transcript"],
        "relative_wav_path": str(rel_wav_path),
        "dataset_wav_path": str(dst),
        "source_audio_path": str(src),
        "duration_s": row["duration_s"],
        "sample_rate": row["sample_rate"],
        "channels": row["channels"],
        "materialized_as": materialized_as,
    }


def make_reference(
    row: dict[str, str],
    output_root: Path,
    aru_root: Path,
    mode: str,
    overwrite: bool,
) -> dict[str, object]:
    """Materialize one selected reference wav for XTTS conditioning."""
    # Copy or link one of the final selected reference utterances for speaker
    # conditioning during fine-tuning diagnostics and test80 generation.
    speaker = row["speaker"]
    sample_id = row["sample_id"]
    src = aru_root / row["relative_audio_path"]
    dst = output_root / "reference_wavs" / speaker / f"{sample_id}.wav"
    materialized_as = materialize_audio(src, dst, mode, overwrite)
    return {
        "speaker": speaker,
        "sample_id": sample_id,
        "sentence_id": row["sentence_id"],
        "transcript": row["transcript"],
        "reference_wav_path": str(dst),
        "source_audio_path": str(src),
        "duration_s": row["duration_s"],
        "sample_rate": row["sample_rate"],
        "channels": row["channels"],
        "materialized_as": materialized_as,
    }


def build_monitor_rows(samples: list[dict[str, object]], count: int) -> list[dict[str, object]]:
    """Choose validation sentences for optional training-time audio checks."""
    # Pick short, middle, and long validation sentences so Coqui monitor synthesis
    # probes a small range of held-out utterance durations.
    val_rows = [row for row in samples if row["split"] == "val"]
    by_sentence: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in val_rows:
        by_sentence[str(row["sentence_id"])].append(row)

    stats: list[dict[str, object]] = []
    for sentence_id, rows in by_sentence.items():
        durations = [float(row["duration_s"]) for row in rows]
        stats.append(
            {
                "sentence_id": sentence_id,
                "transcript": str(rows[0]["transcript"]),
                "mean_duration_s": round(sum(durations) / len(durations), 3),
            }
        )
    stats.sort(key=lambda item: (float(item["mean_duration_s"]), str(item["sentence_id"])))
    if not stats or count <= 0:
        return []

    if count == 1:
        indices = [len(stats) // 2]
    elif count == 2:
        indices = [0, len(stats) - 1]
    else:
        indices = [0, len(stats) // 2, len(stats) - 1]
        if count > 3:
            remaining = [idx for idx in range(len(stats)) if idx not in indices]
            step = max(1, len(remaining) // (count - 3))
            indices.extend(remaining[::step][: count - 3])

    roles = ["short", "medium", "long"] + ["extra"] * count
    return [
        {"monitor_rank": rank + 1, "selection_role": roles[rank], **stats[index]}
        for rank, index in enumerate(sorted(dict.fromkeys(indices))[:count])
    ]


def summarize(samples: list[dict[str, object]], references: list[dict[str, object]]) -> list[dict[str, object]]:
    """Create compact per-speaker row and duration summaries."""
    # Collapse all prepared samples and references into row counts and total
    # durations for quick cross-speaker validation.
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in samples:
        grouped[(str(row["speaker"]), str(row["split"]))].append(row)
    for row in references:
        grouped[(str(row["speaker"]), "reference")].append(row)

    summary: list[dict[str, object]] = []
    for (speaker, split), rows in sorted(grouped.items()):
        duration_s = sum(float(row["duration_s"]) for row in rows)
        summary.append(
            {
                "speaker": speaker,
                "split": split,
                "count": len(rows),
                "duration_s": round(duration_s, 3),
                "duration_min": round(duration_s / 60.0, 3),
            }
        )
    return summary


def prepare(args: argparse.Namespace) -> None:
    """Build the complete XTTS runtime data tree for selected speakers."""
    # Orchestrate XTTS data preparation from the global ARU manifest through
    # materialized wavs, LJSpeech metadata, references, and audit summaries.
    global_manifest = Path(args.global_manifest).expanduser().resolve()
    aru_audio_root = Path(args.aru_audio_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser()
    speakers = parse_speakers(args.speakers)

    # Start from the corpus-level manifest; optional speaker filtering is
    # useful for smoke tests or rerunning one speaker on a cluster.
    rows = read_global_manifest(global_manifest)
    if speakers:
        keep = set(speakers)
        rows = [row for row in rows if row["speaker"] in keep]
    rows = sorted(rows, key=lambda row: (row["speaker"], sentence_sort_key(row)))
    if not rows:
        raise ValueError("No rows selected from the global ARU manifest.")

    if args.clean and output_root.exists():
        shutil.rmtree(output_root)

    # Work speaker-by-speaker so every runtime folder is self-contained.
    by_speaker: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_speaker[row["speaker"]].append(row)

    samples: list[dict[str, object]] = []
    references: list[dict[str, object]] = []
    speaker_config: dict[str, object] = {}

    for speaker, speaker_rows in sorted(by_speaker.items()):
        train_rows = sorted([row for row in speaker_rows if row["split"] == "train"], key=sentence_sort_key)
        val_rows = sorted([row for row in speaker_rows if row["split"] == "val"], key=sentence_sort_key)
        ref_rows = sorted([row for row in speaker_rows if row["split"] == "reference"], key=sentence_sort_key)

        if len(ref_rows) < args.reference_count:
            raise ValueError(
                f"{speaker} has only {len(ref_rows)} global-manifest reference rows; "
                f"need {args.reference_count}."
            )
        if len(val_rows) != args.val_count:
            raise ValueError(f"{speaker} has {len(val_rows)} validation rows; expected {args.val_count}.")

        # XTTS uses the first 10 final reference rows for conditioning.
        # The remaining 30 reference-pool utterances are returned to training,
        # yielding 570 train rows per speaker in the final XTTS condition.
        selected_refs = ref_rows[: args.reference_count]
        ref_to_train = ref_rows[args.reference_count :]

        speaker_samples = [
            make_sample(row, "train", output_root, aru_audio_root, args.mode, args.overwrite)
            for row in train_rows + ref_to_train
        ]
        speaker_samples.extend(
            make_sample(row, "val", output_root, aru_audio_root, args.mode, args.overwrite)
            for row in val_rows
        )
        speaker_refs = [
            make_reference(row, output_root, aru_audio_root, args.mode, args.overwrite)
            for row in selected_refs
        ]

        samples.extend(speaker_samples)
        references.extend(speaker_refs)

        speaker_dir = output_root / "xtts_dataset" / speaker
        train_samples = [row for row in speaker_samples if row["split"] == "train"]
        val_samples = [row for row in speaker_samples if row["split"] == "val"]
        train_samples.sort(key=lambda row: sentence_sort_key({"sentence_id": str(row["sentence_id"])}))
        val_samples.sort(key=lambda row: sentence_sort_key({"sentence_id": str(row["sentence_id"])}))

        # The metadata files are the direct XTTS training inputs. The
        # headered samples files retain path/duration provenance for audits.
        write_metadata(speaker_dir / "metadata_train.csv", train_samples)
        write_metadata(speaker_dir / "metadata_val.csv", val_samples)
        write_csv(speaker_dir / "samples_train.csv", train_samples, SAMPLE_FIELDNAMES)
        write_csv(speaker_dir / "samples_val.csv", val_samples, SAMPLE_FIELDNAMES)
        write_csv(
            output_root / "reference_wavs" / speaker / "reference_manifest.csv",
            speaker_refs,
            REFERENCE_FIELDNAMES,
        )

        speaker_config[speaker] = {
            "train_rows": len(train_samples),
            "val_rows": len(val_samples),
            "reference_rows": len(speaker_refs),
            "reference_count": args.reference_count,
            "reference_sentence_ids": [row["sentence_id"] for row in selected_refs],
            "reference_to_train_sentence_ids": [row["sentence_id"] for row in ref_to_train],
        }

    samples.sort(key=lambda row: (str(row["speaker"]), str(row["split"]), str(row["sentence_id"])))
    references.sort(key=lambda row: (str(row["speaker"]), str(row["sentence_id"])))

    # Also write cross-speaker manifests for quick validation of a
    # materialized runtime package.
    write_csv(output_root / "xtts_dataset" / "dataset_manifest.csv", samples, SAMPLE_FIELDNAMES)
    write_csv(output_root / "xtts_dataset" / "dataset_summary.csv", summarize(samples, references), SUMMARY_FIELDNAMES)
    write_csv(output_root / "reference_wavs" / "reference_manifest.csv", references, REFERENCE_FIELDNAMES)

    monitor_rows = build_monitor_rows(samples, args.monitor_count)
    if monitor_rows:
        write_csv(
            output_root / "xtts_dataset" / "monitor_sentences.csv",
            monitor_rows,
            ["monitor_rank", "selection_role", "sentence_id", "transcript", "mean_duration_s"],
        )

    # Save the materialization policy so the runtime folder can be
    # inspected later without reconstructing the command from shell history.
    config = {
        "global_manifest": str(global_manifest),
        "aru_audio_root": str(aru_audio_root),
        "output_root": str(output_root),
        "mode": args.mode,
        "metadata_format": "ljspeech",
        "reference_policy": "first N global-manifest reference rows by sentence_id; remaining global-manifest reference rows join train",
        "reference_count": args.reference_count,
        "val_count_expected": args.val_count,
        "monitor_count": args.monitor_count,
        "speakers": speaker_config,
    }
    (output_root / "xtts_runtime_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print(f"Prepared XTTS runtime data in {output_root}")
    print(f"Speakers: {' '.join(sorted(by_speaker))}")
    print(f"Dataset root: {output_root / 'xtts_dataset'}")
    print(f"Reference root: {output_root / 'reference_wavs'}")
    for speaker in sorted(speaker_config):
        cfg = speaker_config[speaker]
        print(
            f"{speaker}: train={cfg['train_rows']} val={cfg['val_rows']} "
            f"reference={cfg['reference_rows']}"
        )


# Headered provenance fields for train/validation samples. XTTS itself
# reads metadata_train.csv and metadata_val.csv, not these audit CSVs.
SAMPLE_FIELDNAMES = [
    "speaker",
    "sample_id",
    "sentence_id",
    "split",
    "original_split",
    "transcript",
    "relative_wav_path",
    "dataset_wav_path",
    "source_audio_path",
    "duration_s",
    "sample_rate",
    "channels",
    "materialized_as",
]
# Headered provenance fields for the selected reference wavs.
REFERENCE_FIELDNAMES = [
    "speaker",
    "sample_id",
    "sentence_id",
    "transcript",
    "reference_wav_path",
    "source_audio_path",
    "duration_s",
    "sample_rate",
    "channels",
    "materialized_as",
]
SUMMARY_FIELDNAMES = [
    "speaker",
    "split",
    "count",
    "duration_s",
    "duration_min",
]


def parse_args() -> argparse.Namespace:
    """Parse data-preparation arguments."""
    # Define the public data-preparation interface without any local workstation
    # or cluster-specific paths baked into the script.
    parser = argparse.ArgumentParser(description=__doc__)
    # Corpus-level manifest and source-audio root.
    parser.add_argument(
        "--global-manifest",
        required=True,
        help="Path to global_aru_data_manifests/aru_audio_library_manifest.csv.",
    )
    parser.add_argument(
        "--aru-audio-root",
        required=True,
        help="Root containing speaker folders referenced by relative_audio_path, e.g. <PROJECT_ROOT>/data/ARU_22kHz_by_speaker.",
    )
    # Output and speaker-selection controls.
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--speakers", default=None, help="Comma- or space-separated speaker ids.")
    # Final XTTS split policy.
    parser.add_argument("--reference-count", type=int, default=10)
    parser.add_argument("--val-count", type=int, default=60)
    parser.add_argument("--monitor-count", type=int, default=3)
    # Materialization mode controls whether audio is linked or copied.
    parser.add_argument("--mode", choices=["symlink", "copy", "hardlink"], default="symlink")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    prepare(parse_args())
