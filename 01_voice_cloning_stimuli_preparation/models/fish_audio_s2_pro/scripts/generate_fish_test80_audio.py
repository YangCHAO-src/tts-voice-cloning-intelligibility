#!/usr/bin/env python3
"""Generate Fish Audio S2-Pro held-out test80 audio.

The same generation pathway is used for both project conditions:
- ``--mode zeroshot`` uses the base Fish Audio S2-Pro model plus the final refA
  prompt for the target speaker;
- ``--mode finetuned`` uses the merged speaker-specific LoRA model plus the
  same final refA prompt.

Fish-Speech generation is served through its HTTP API. This script can either
connect to a server that is already running, or start a local server from an
upstream Fish-Speech checkout with ``--start-api-server``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path


# Fixed speaker set and reference condition used in the final experiment. The
# public entrypoint exposes only the final refA condition used for all speakers.
SPEAKERS = ("ID01", "ID03", "ID04", "ID06", "ID07", "ID08", "ID09", "ID10", "ID11", "ID12")
PROJECT_PLACEHOLDER = "<PROJECT_ROOT>"
REFERENCE_CONDITION = "A"
REFERENCE_IDS = ("refA",)
DEFAULT_RUN_LABELS = {
    "zeroshot": "zeroshot",
    "finetuned": "lr1e4_fast_ar_cosine_es",
}


def default_repo_root() -> Path:
    """Return the root of this exported reproducibility repository."""
    # Infer the repository root from the script location so the default manifests
    # work after the repository is cloned to any path.
    return Path(__file__).resolve().parents[3]


def parse_args() -> argparse.Namespace:
    """Parse portable settings for Fish Audio test80 generation."""
    # Collect the portable generation settings plus the optional Fish-Speech
    # server-launch settings used when the script manages the API process itself.
    parser = argparse.ArgumentParser(description=__doc__)
    # The repository path and the runtime project path are separated on purpose:
    # repo-root points to the portable manifests, while project-root points to
    # the user's local/HPC workspace containing materialized audio and outputs.
    parser.add_argument("--repo-root", type=Path, default=default_repo_root())
    parser.add_argument(
        "--project-root",
        type=Path,
        required=True,
        help="User workspace root used to replace <PROJECT_ROOT> in manifest path templates.",
    )
    parser.add_argument(
        "--fish-project-root",
        type=Path,
        default=None,
        help="Optional Fish project root. Defaults to <project-root>/Fish_Audio_S2_Pro.",
    )
    parser.add_argument("--mode", choices=("zeroshot", "finetuned"), required=True)
    parser.add_argument("--speaker", choices=SPEAKERS, required=True)
    parser.add_argument("--run-label", default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--test-manifest", type=Path, default=None)
    parser.add_argument("--reference-manifest", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    # By default the script talks to an already running Fish-Speech API server.
    # This is convenient on managed clusters where users often start the server
    # inside their own job script.
    parser.add_argument("--api-url", default="http://127.0.0.1:8080/v1/tts")
    parser.add_argument("--request-timeout", type=int, default=300)
    parser.add_argument("--format", choices=("wav", "mp3", "opus"), default="wav")
    parser.add_argument("--chunk-length", type=int, default=300)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--latency", choices=("normal", "balanced"), default="normal")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-memory-cache", choices=("on", "off"), default="on")
    parser.add_argument(
        "--start-api-server",
        action="store_true",
        help="Start a Fish-Speech API server before generation and stop it afterwards.",
    )
    # These arguments are only required when this script is responsible for
    # launching the server. Otherwise the active API endpoint determines which
    # base or merged model is used.
    parser.add_argument("--fish-speech-root", type=Path, default=None)
    parser.add_argument("--base-model-root", type=Path, default=None)
    parser.add_argument(
        "--merged-model-dir",
        type=Path,
        default=None,
        help="Merged LoRA model directory. Required when --mode finetuned and --start-api-server are used.",
    )
    parser.add_argument("--decoder-checkpoint", type=Path, default=None)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--server-start-timeout", type=int, default=600)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a UTF-8 CSV file."""
    # Use one CSV reader for test and reference manifests so BOM handling is
    # consistent across files exported from different spreadsheet tools.
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    """Write the generation manifest with a stable column order."""
    # Generation manifests are audit records, so the column order is explicit and
    # stable across zero-shot and fine-tuned runs.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, object]) -> None:
    """Write generation configuration and provenance."""
    # The companion JSON records the run-level settings that are shared by all
    # generated test80 sentences in a folder.
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def sentence_for_tts(text: str) -> str:
    """Normalize whitespace and add final punctuation if needed."""
    # Fish-Speech generation is more predictable when prompt text has compact
    # whitespace and explicit sentence-final punctuation.
    text = " ".join(text.strip().split())
    if not text or text[-1] in ".?!":
        return text
    return f"{text}."


def resolve_manifest_path(path: Path | None, default_path: Path) -> Path:
    """Resolve an optional manifest argument."""
    # Allow callers to use the repository manifest defaults or pass resolved
    # runtime manifests produced by the preparation script.
    return (path or default_path).expanduser().resolve()


def resolve_manifest_asset(path_value: str, project_root: Path, fallback_dir: Path) -> Path:
    """Resolve reference wav/lab paths from runtime or repository manifests."""
    # Accept both portable <PROJECT_ROOT> templates and concrete paths so the same
    # generation code can read committed manifests or runtime copies.
    expanded = path_value.replace(PROJECT_PLACEHOLDER, str(project_root))
    candidate = Path(expanded).expanduser()
    if candidate.exists():
        return candidate
    if not candidate.is_absolute() and (project_root / candidate).exists():
        return project_root / candidate
    fallback = fallback_dir / candidate.name
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"Could not resolve referenced audio asset: {path_value}")


def load_test_rows(test_manifest: Path) -> list[dict[str, str]]:
    """Load and validate the held-out 80-sentence generation manifest."""
    # Convert the public test80 manifest into the exact text rows that will be
    # sent to the Fish-Speech API.
    rows: list[dict[str, str]] = []
    for index, row in enumerate(read_csv(test_manifest), start=1):
        transcript = row["transcript"].strip()
        rows.append(
            {
                "selected_order": row.get("selected_order") or str(index),
                "sentence_id": row["sentence_id"].strip(),
                "transcript": transcript,
                "gen_text": sentence_for_tts(row.get("gen_text") or transcript),
                "planned_output_name": row.get("planned_output_name") or "",
            }
        )
    if len(rows) != 80:
        raise ValueError(f"Expected 80 rows in {test_manifest}, found {len(rows)}")

    # A duplicated sentence ID would silently overwrite or duplicate stimuli in
    # downstream listener experiments, so fail before sending any API requests.
    seen: set[str] = set()
    duplicates: set[str] = set()
    for row in rows:
        sentence_id = row["sentence_id"]
        if sentence_id in seen:
            duplicates.add(sentence_id)
        seen.add(sentence_id)
    if duplicates:
        raise ValueError(f"Duplicate sentence IDs in {test_manifest}: {sorted(duplicates)}")
    return rows


def load_reference_audio(reference_manifest: Path, project_root: Path, fish_project_root: Path):
    """Build Fish-Speech reference objects for the final refA condition."""
    # Read the final refA prompt audio and transcript, then wrap them in the
    # schema object expected by the Fish-Speech serving API.
    # Fish-Speech is imported lazily so --help and manifest inspection still work
    # in lightweight environments that do not have the upstream package installed.
    from fish_speech.utils.schema import ServeReferenceAudio

    by_id = {row["reference_id"]: row for row in read_csv(reference_manifest)}
    references = []
    fallback_dir = fish_project_root / "zero_shot" / "reference_audio"
    for reference_id in REFERENCE_IDS:
        if reference_id not in by_id:
            raise KeyError(f"Missing {reference_id} in {reference_manifest}")
        row = by_id[reference_id]
        # Repository manifests contain portable path templates. If a resolved
        # runtime manifest is supplied instead, the same resolver also accepts
        # concrete absolute paths.
        wav_path = resolve_manifest_asset(row["reference_wav"], project_root, fallback_dir)
        lab_path = resolve_manifest_asset(row["reference_lab"], project_root, fallback_dir)
        references.append(
            ServeReferenceAudio(
                audio=wav_path.read_bytes(),
                text=lab_path.read_text(encoding="utf-8").strip(),
            )
        )
    return references


def wav_metadata(path: Path) -> tuple[float | str, int | str, int | str]:
    """Return duration, sample rate, and channel count for wav outputs."""
    # Add lightweight audio QC fields to the generation manifest when the output
    # format is wav; non-wav formats leave these fields blank.
    if path.suffix.lower() != ".wav" or not path.exists():
        return "", "", ""
    try:
        with wave.open(str(path), "rb") as handle:
            frames = handle.getnframes()
            sample_rate = handle.getframerate()
            channels = handle.getnchannels()
        return round(frames / sample_rate, 3), sample_rate, channels
    except wave.Error:
        return "", "", ""


def health_url(api_url: str) -> str:
    """Convert the /v1/tts endpoint URL into the Fish health endpoint URL."""
    # Fish-Speech exposes a health route beside the TTS endpoint; this helper
    # derives it from the user-supplied API URL.
    if api_url.endswith("/v1/tts"):
        return api_url[: -len("/v1/tts")] + "/v1/health"
    return api_url.rstrip("/") + "/health"


def wait_for_server(api_url: str, timeout_s: int) -> None:
    """Wait until the Fish-Speech HTTP server reports healthy."""
    # Poll the health endpoint before the first generation request so failures
    # are caught as server-startup issues rather than missing audio files.
    deadline = time.time() + timeout_s
    url = health_url(api_url)
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                if 200 <= response.status < 300:
                    return
        except (urllib.error.URLError, TimeoutError):
            time.sleep(5)
    raise TimeoutError(f"Fish API server did not become ready at {url}")


def start_api_server(args: argparse.Namespace, api_url: str, log_path: Path) -> subprocess.Popen:
    """Start Fish-Speech API server for the requested generation mode."""
    # Launch upstream Fish-Speech with either the base S2-Pro model or the merged
    # speaker-specific LoRA model, depending on the requested condition.
    if args.fish_speech_root is None:
        raise ValueError("--fish-speech-root is required with --start-api-server")
    if args.base_model_root is None:
        raise ValueError("--base-model-root is required with --start-api-server")
    fish_speech_root = args.fish_speech_root.expanduser().resolve()
    base_model_root = args.base_model_root.expanduser().resolve()
    decoder_checkpoint = (args.decoder_checkpoint or base_model_root / "codec.pth").expanduser().resolve()
    if args.mode == "finetuned":
        if args.merged_model_dir is None:
            raise ValueError("--merged-model-dir is required for finetuned server startup")
        llama_checkpoint = args.merged_model_dir.expanduser().resolve()
    else:
        llama_checkpoint = base_model_root

    command = [
        sys.executable,
        "tools/api_server.py",
        "--llama-checkpoint-path",
        str(llama_checkpoint),
        "--decoder-checkpoint-path",
        str(decoder_checkpoint),
        "--listen",
        f"127.0.0.1:{args.port}",
        "--half",
    ]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_handle = log_path.open("w", encoding="utf-8")
    # The server owns the model weights; this generation script only sends text
    # and prompt audio. That mirrors the original Fish-Speech API workflow.
    process = subprocess.Popen(
        command,
        cwd=str(fish_speech_root),
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
        env=os.environ.copy(),
    )
    wait_for_server(api_url, args.server_start_timeout)
    return process


def output_name(mode: str, speaker: str, sentence_id: str, run_label: str, audio_format: str) -> str:
    """Name output files without relying on historical manifest filenames."""
    # Derive a readable stimulus filename from the active condition so output
    # folders remain interpretable even without the manifest beside them.
    if mode == "zeroshot":
        return f"{speaker}_{sentence_id}_fish_s2_pro_zeroshot_refA.{audio_format}"
    return f"{speaker}_{sentence_id}_fish_s2_pro_lora_{run_label}_refA.{audio_format}"


def main() -> None:
    """Generate Fish Audio zero-shot or fine-tuned test80 stimuli."""
    # Resolve manifests and runtime paths, optionally start the API server, send
    # each test80 sentence, and write both per-file and run-level provenance.
    args = parse_args()
    repo_root = args.repo_root.expanduser().resolve()
    project_root = args.project_root.expanduser().resolve()
    fish_project_root = (args.fish_project_root or project_root / "Fish_Audio_S2_Pro").expanduser().resolve()
    run_label = args.run_label or DEFAULT_RUN_LABELS[args.mode]
    api_url = f"http://127.0.0.1:{args.port}/v1/tts" if args.start_api_server else args.api_url

    # The default manifests are the portable repository manifests. Users may
    # instead pass the resolved runtime manifests written by
    # prepare_fish_finetuning_data.py.
    model_manifest_root = repo_root / "models" / "fish_audio_s2_pro" / "manifests" / args.speaker
    test_manifest = resolve_manifest_path(args.test_manifest, model_manifest_root / "test" / "test80_manifest.csv")
    reference_manifest = resolve_manifest_path(
        args.reference_manifest,
        model_manifest_root / "reference" / "reference_chunks.csv",
    )

    if args.output_root is None:
        # Use separate default output folders for zero-shot and fine-tuned
        # stimuli so both conditions can be generated for the same speaker
        # without clobbering one another.
        if args.mode == "zeroshot":
            output_root = fish_project_root / "zero_shot" / "test80_generations" / args.speaker / "fish_s2_pro_zeroshot_refA"
        else:
            output_root = fish_project_root / "fine_tuning" / "test80_generations" / args.speaker / f"{run_label}_refA"
    else:
        output_root = args.output_root.expanduser().resolve()
    wav_dir = output_root / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    server_process: subprocess.Popen | None = None
    if args.start_api_server:
        server_process = start_api_server(args, api_url, output_root / "fish_api_server.log")

    try:
        # Request serialization libraries are also imported lazily to keep
        # command-line validation independent of a full Fish runtime install.
        import ormsgpack
        import requests
        from fish_speech.utils.schema import ServeTTSRequest

        references = load_reference_audio(reference_manifest, project_root, fish_project_root)
        generation_rows = load_test_rows(test_manifest)
        if args.limit > 0:
            generation_rows = generation_rows[: args.limit]

        generated_rows: list[dict[str, object]] = []
        for index, row in enumerate(generation_rows, start=1):
            out_path = wav_dir / output_name(args.mode, args.speaker, row["sentence_id"], run_label, args.format)
            started = time.time()
            status = "ok"
            error = ""
            if out_path.exists() and not args.overwrite:
                status = "exists"
            else:
                # The final study used non-streaming requests so each output
                # file is written only after the complete response arrives.
                payload = ServeTTSRequest(
                    text=row["gen_text"],
                    references=references,
                    reference_id=None,
                    format=args.format,
                    latency=args.latency,
                    chunk_length=args.chunk_length,
                    max_new_tokens=args.max_new_tokens,
                    top_p=args.top_p,
                    temperature=args.temperature,
                    repetition_penalty=args.repetition_penalty,
                    seed=args.seed,
                    use_memory_cache=args.use_memory_cache,
                    streaming=False,
                )
                response = requests.post(
                    api_url,
                    params={"format": "msgpack"},
                    data=ormsgpack.packb(payload, option=ormsgpack.OPT_SERIALIZE_PYDANTIC),
                    headers={"content-type": "application/msgpack"},
                    timeout=args.request_timeout,
                )
                if response.status_code != 200:
                    status = "error"
                    error = response.text[:1000]
                else:
                    out_path.write_bytes(response.content)

            duration_s, sample_rate, channels = wav_metadata(out_path)
            generated_rows.append(
                {
                    "speaker": args.speaker,
                    "mode": args.mode,
                    "run_label": run_label,
                    "reference_condition": REFERENCE_CONDITION,
                    "reference_ids": " ".join(REFERENCE_IDS),
                    "selected_order": row["selected_order"],
                    "sentence_id": row["sentence_id"],
                    "transcript": row["transcript"],
                    "gen_text": row["gen_text"],
                    "manifest_planned_output_name": row["planned_output_name"],
                    "output_path": str(out_path),
                    "duration_s": duration_s,
                    "sample_rate": sample_rate,
                    "channels": channels,
                    "status": status,
                    "error": error,
                    "elapsed_s": round(time.time() - started, 3),
                    "api_url": api_url,
                    "merged_model_dir": str(args.merged_model_dir.expanduser().resolve()) if args.merged_model_dir else "",
                    "param_chunk_length": args.chunk_length,
                    "param_max_new_tokens": args.max_new_tokens,
                    "param_top_p": args.top_p,
                    "param_temperature": args.temperature,
                    "param_repetition_penalty": args.repetition_penalty,
                    "param_latency": args.latency,
                    "param_seed": args.seed,
                }
            )
            print(f"[{args.speaker} {index:02d}/{len(generation_rows):02d}] {row['sentence_id']} {status}")

        fieldnames = [
            "speaker",
            "mode",
            "run_label",
            "reference_condition",
            "reference_ids",
            "selected_order",
            "sentence_id",
            "transcript",
            "gen_text",
            "manifest_planned_output_name",
            "output_path",
            "duration_s",
            "sample_rate",
            "channels",
            "status",
            "error",
            "elapsed_s",
            "api_url",
            "merged_model_dir",
            "param_chunk_length",
            "param_max_new_tokens",
            "param_top_p",
            "param_temperature",
            "param_repetition_penalty",
            "param_latency",
            "param_seed",
        ]
        write_csv(output_root / "generation_manifest.csv", generated_rows, fieldnames)
        write_json(
            output_root / "generation_config.json",
            {
                "model": "Fish Audio S2-Pro",
                "mode": args.mode,
                "speaker": args.speaker,
                "run_label": run_label,
                "test_manifest": str(test_manifest),
                "reference_manifest": str(reference_manifest),
                "reference_condition": REFERENCE_CONDITION,
                "generation_seed": args.seed,
                "chunk_length": args.chunk_length,
                "max_new_tokens": args.max_new_tokens,
                "top_p": args.top_p,
                "temperature": args.temperature,
                "repetition_penalty": args.repetition_penalty,
                "latency": args.latency,
                "api_url": api_url,
            },
        )
        print(f"Wrote manifest: {output_root / 'generation_manifest.csv'}")
    finally:
        if server_process is not None and server_process.poll() is None:
            server_process.terminate()
            try:
                server_process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server_process.kill()


if __name__ == "__main__":
    main()
