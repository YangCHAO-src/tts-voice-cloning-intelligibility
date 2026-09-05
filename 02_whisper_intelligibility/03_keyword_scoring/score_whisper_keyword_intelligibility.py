#!/usr/bin/env python3
"""Score Whisper transcriptions using a fixed five-keyword answer sheet."""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path


# Normalize words before both answer-sheet matching and ASR-output matching.
def normalize_text(text: str) -> str:
    text = (text or "").lower().replace("'", "")
    text = re.sub(r"[-_/]", " ", text)
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# Convert normalized text to tokens. Empty strings stay empty.
def tokenize(text: str) -> list[str]:
    text = normalize_text(text)
    return text.split() if text else []


# Read a CSV into dictionaries while accepting UTF-8 files with or without BOMs.
def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


# Write a headered CSV and create the parent directory when needed.
def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# Identify consonants for regular English suffix generation.
def consonant(char: str) -> bool:
    return char.isalpha() and char not in "aeiou"


# Generate the exact and regular suffix forms used in the final scoring run.
def regular_suffix_forms(word: str) -> set[str]:
    """Return exact plus regular -s/-es/-ed/-ing variants.

    This reproduces the tolerance rule used for the final dissertation scoring.
    It is intentionally surface-form based rather than a full lemmatizer: exact
    lexical substitutions, homophones, and arbitrary substrings remain excluded,
    while simple singular/plural and tense/aspect variants are accepted as
    complete-token matches.
    """
    word = normalize_text(word)
    if not word or " " in word:
        return {word} if word else set()

    forms = {word}

    # Add surface suffix variants in the same broad order as the original final
    # scoring script. The final match still has to appear as a complete token or
    # complete token sequence in the ASR transcript.
    forms.update({word + "s", word + "es", word + "ed", word + "ing"})
    if word.endswith("e") and len(word) > 1:
        forms.add(word + "d")
        forms.add(word[:-1] + "ing")
    if len(word) >= 2 and word.endswith("y") and consonant(word[-2]):
        forms.add(word[:-1] + "ies")
        forms.add(word[:-1] + "ied")
    if len(word) >= 3 and consonant(word[-1]) and word[-1] not in "wxy" and word[-2] in "aeiou" and consonant(word[-3]):
        forms.add(word + word[-1] + "ed")
        forms.add(word + word[-1] + "ing")

    # When the target keyword is already inflected, also accept its regular base
    # surface form. This preserves the final singular/plural and tense/aspect
    # tolerance used by the dissertation scores.
    if word.endswith("ies") and len(word) > 3:
        forms.add(word[:-3] + "y")
    if word.endswith("ied") and len(word) > 3:
        forms.add(word[:-3] + "y")
    if word.endswith("es") and len(word) > 2:
        forms.add(word[:-2])
    if word.endswith("s") and len(word) > 1 and not word.endswith("ss"):
        forms.add(word[:-1])
    if word.endswith("ed") and len(word) > 2:
        stem = word[:-2]
        forms.add(stem)
        if len(stem) >= 2 and stem[-1] == stem[-2] and consonant(stem[-1]):
            forms.add(stem[:-1])
        if stem and stem[-1] not in "aeiou":
            forms.add(stem + "e")
    if word.endswith("d") and len(word) > 2 and word[-2] == "e":
        forms.add(word[:-1])
    if word.endswith("ing") and len(word) > 4:
        stem = word[:-3]
        forms.add(stem)
        if len(stem) >= 2 and stem[-1] == stem[-2] and consonant(stem[-1]):
            forms.add(stem[:-1])
        if stem and stem[-1] not in "aeiou":
            forms.add(stem + "e")

    return {form for form in forms if form and len(form) > 1}


# Check whether one accepted form appears as whole tokens in the ASR output.
def contains_token_form(asr_tokens: list[str], form: str) -> bool:
    form_tokens = tokenize(form)
    if not form_tokens:
        return False
    if len(form_tokens) == 1:
        return form_tokens[0] in asr_tokens
    n = len(form_tokens)
    return any(asr_tokens[i:i + n] == form_tokens for i in range(len(asr_tokens) - n + 1))


# Build a transcript-to-canonical-sentence mapping from the answer sheet.
def build_sentence_map(answer_rows: list[dict[str, str]]) -> dict[str, str]:
    sentence_map = {}
    for row in answer_rows:
        key = normalize_text(row["reference_transcript"])
        if key in sentence_map:
            raise SystemExit(f"Duplicate reference transcript: {row['reference_transcript']}")
        sentence_map[key] = row["canonical_sentence_id"]
    if len(sentence_map) != 80:
        raise SystemExit(f"Expected 80 answer-sheet sentences, found {len(sentence_map)}")
    return sentence_map


# Build per-sentence keyword rules from the five keyword columns.
def build_rules(answer_rows: list[dict[str, str]]) -> dict[str, dict[int, dict[str, set[str] | str]]]:
    rules = defaultdict(dict)
    for row in answer_rows:
        sentence_id = row["canonical_sentence_id"]
        keywords = [row[f"keyword_{pos}"] for pos in range(1, 6)]
        # Each of the five keyword slots has its own accepted-form set. Keeping
        # slots separate prevents the same word in a sentence from filling the
        # wrong keyword position.
        for pos, keyword in enumerate(keywords, 1):
            forms = regular_suffix_forms(keyword)
            rules[sentence_id][pos] = {
                "canonical_keyword": keyword,
                "forms": forms,
                "exact_forms": {normalize_text(keyword)},
                "joined_forms": set(),
            }

        # Joined adjacent keyword spellings are accepted only as complete tokens.
        # This covers cases such as "fairy tales" -> "fairytales" without allowing
        # substring matches such as "round" inside "around".
        for pos in range(1, 6):
            joined = set()
            if pos > 1:
                joined.add(normalize_text(keywords[pos - 2] + keywords[pos - 1]))
            if pos < 5:
                joined.add(normalize_text(keywords[pos - 1] + keywords[pos]))
            if pos > 1 and pos < 5:
                joined.add(normalize_text(keywords[pos - 2] + keywords[pos - 1] + keywords[pos]))
            rules[sentence_id][pos]["joined_forms"] = {j for j in joined if j}

    return rules


# Return the first accepted match and its match class for one keyword slot.
def first_match(asr_tokens: list[str], rule: dict[str, set[str] | str]) -> tuple[str, str]:
    canonical = normalize_text(str(rule["canonical_keyword"]))
    if canonical in asr_tokens:
        return canonical, "exact"

    for form in sorted(rule["forms"]):
        if form == canonical:
            continue
        if contains_token_form(asr_tokens, form):
            return form, "regular_suffix"

    for joined in sorted(rule["joined_forms"]):
        if joined in asr_tokens:
            return joined, "joined_adjacent_keywords"

    return "", "incorrect"


# Summarize sentence-level scores over a requested grouping.
def summarize_utterances(rows: list[dict[str, str]], group_fields: list[str]) -> list[dict[str, str]]:
    groups = {}
    for row in rows:
        key = tuple(row[field] for field in group_fields)
        if key not in groups:
            groups[key] = {
                "n_utterances": 0,
                "total_keywords_correct": 0,
                "total_keywords": 0,
                "sum_keyword_correct_rate": 0.0,
            }
        group = groups[key]
        group["n_utterances"] += 1
        group["total_keywords_correct"] += int(row["n_keywords_correct"])
        group["total_keywords"] += 5
        group["sum_keyword_correct_rate"] += float(row["keyword_correct_rate"])

    out = []
    for key, group in groups.items():
        record = {field: value for field, value in zip(group_fields, key)}
        record.update({
            "n_utterances": group["n_utterances"],
            "total_keywords_correct": group["total_keywords_correct"],
            "total_keywords": group["total_keywords"],
            "mean_keyword_correct_rate": f"{group['sum_keyword_correct_rate'] / group['n_utterances']:.6f}",
            "pooled_keyword_accuracy": f"{group['total_keywords_correct'] / group['total_keywords']:.6f}",
        })
        out.append(record)

    return sorted(out, key=lambda row: tuple(float(row[f]) if f == "snr_db" else row[f] for f in group_fields))


# Count exact, accepted-variant, and incorrect keyword matches over a requested grouping.
def summarize_match_types(keyword_rows: list[dict[str, str]], group_fields: list[str]) -> list[dict[str, str]]:
    counts = defaultdict(Counter)
    for row in keyword_rows:
        key = tuple(row[field] for field in group_fields)
        counts[key][row["match_type"]] += 1
        counts[key]["total"] += 1

    match_types = ["exact", "regular_suffix", "joined_adjacent_keywords", "incorrect"]
    out = []
    for key, counter in counts.items():
        total = counter["total"]
        correct = total - counter["incorrect"]
        record = {field: value for field, value in zip(group_fields, key)}
        record["total_keyword_slots"] = total
        record["correct"] = correct
        record["incorrect"] = counter["incorrect"]
        record["keyword_correct_rate"] = f"{correct / total:.6f}"
        for match_type in match_types:
            record[f"{match_type}_n"] = counter[match_type]
            record[f"{match_type}_prop_all"] = f"{counter[match_type] / total:.6f}"
            record[f"{match_type}_prop_correct"] = f"{counter[match_type] / correct:.6f}" if correct else ""
        out.append(record)

    return sorted(out, key=lambda row: tuple(float(row[f]) if f == "snr_db" else row[f] for f in group_fields))


# Score every transcription row and write sentence-level, keyword-level, and summary outputs.
def score_transcriptions(
    transcriptions: Path,
    answer_sheet: Path,
    scored_output: Path,
    keyword_output: Path,
    summaries_dir: Path,
    audit_outputs_dir: Path,
) -> None:
    answer_rows = read_csv(answer_sheet)
    sentence_map = build_sentence_map(answer_rows)
    rules = build_rules(answer_rows)
    results = read_csv(transcriptions)

    utterance_rows = []
    keyword_rows = []
    for result in results:
        # The answer sheet uses canonical 80-sentence IDs; the transcription
        # manifest carries the reference transcript. Normalize the transcript so
        # harmless punctuation differences do not break the sentence lookup.
        sentence_id = sentence_map.get(normalize_text(result["reference_transcript"]))
        if not sentence_id:
            raise SystemExit(f"Could not map result transcript to answer sheet: {result['reference_transcript']}")

        asr_tokens = tokenize(result["asr_text"])
        scored = dict(result)
        scored["canonical_sentence_id"] = sentence_id
        scored["asr_normalized"] = " ".join(asr_tokens)

        n_correct = 0
        for pos in range(1, 6):
            rule = rules[sentence_id][pos]
            matched, match_type = first_match(asr_tokens, rule)
            correct = match_type != "incorrect"
            n_correct += int(correct)

            # Store both the compact sentence-level columns and the expanded
            # keyword-level rows. The expanded rows support transparent audit of
            # every keyword slot without reparsing the wide scored CSV.
            scored[f"kw{pos}_keyword"] = rule["canonical_keyword"]
            scored[f"kw{pos}_correct"] = str(int(correct))
            scored[f"kw{pos}_matched_form"] = matched
            scored[f"kw{pos}_match_type"] = match_type
            scored[f"kw{pos}_accept_forms"] = "|".join(sorted(rule["forms"]))

            keyword_rows.append({
                "row_index": result["row_index"],
                "condition_id": result["condition_id"],
                "model": result["model"],
                "version": result["version"],
                "speaker": result["speaker"],
                "snr_db": result["snr_db"],
                "snr_label": result["snr_label"],
                "canonical_sentence_id": sentence_id,
                "keyword_position": str(pos),
                "canonical_keyword": rule["canonical_keyword"],
                "accept_forms": "|".join(sorted(rule["forms"])),
                "correct": str(int(correct)),
                "matched_form": matched,
                "match_type": match_type,
                "reference_transcript": result["reference_transcript"],
                "asr_text": result["asr_text"],
                "audio_path": result["audio_path"],
            })

        scored["n_keywords_correct"] = str(n_correct)
        scored["keyword_correct_rate"] = f"{n_correct / 5:.6f}"
        utterance_rows.append(scored)

    base_fields = list(results[0].keys())
    added_fields = ["canonical_sentence_id", "asr_normalized"]
    for pos in range(1, 6):
        # Wide keyword columns make the sentence-level CSV easy to inspect and
        # allow the audit script to recompute row totals without joining files.
        added_fields.extend([
            f"kw{pos}_keyword",
            f"kw{pos}_correct",
            f"kw{pos}_matched_form",
            f"kw{pos}_match_type",
            f"kw{pos}_accept_forms",
        ])
    added_fields.extend(["n_keywords_correct", "keyword_correct_rate"])

    scored_path = scored_output
    keyword_path = keyword_output
    summary_condition_snr_path = summaries_dir / "summary_by_condition_snr.csv"
    summary_condition_speaker_snr_path = summaries_dir / "summary_by_condition_speaker_snr.csv"
    match_condition_path = audit_outputs_dir / "match_type_counts_by_condition.csv"
    match_condition_snr_path = audit_outputs_dir / "match_type_counts_by_condition_snr.csv"

    write_csv(scored_path, utterance_rows, base_fields + added_fields)
    write_csv(keyword_path, keyword_rows)
    write_csv(summary_condition_snr_path, summarize_utterances(utterance_rows, ["condition_id", "model", "version", "snr_db"]))
    write_csv(summary_condition_speaker_snr_path, summarize_utterances(utterance_rows, ["condition_id", "model", "version", "speaker", "snr_db"]))
    write_csv(match_condition_path, summarize_match_types(keyword_rows, ["condition_id"]))
    write_csv(match_condition_snr_path, summarize_match_types(keyword_rows, ["condition_id", "snr_db"]))

    print(f"Transcription rows: {len(results)}")
    print(f"Sentence-level rows: {len(utterance_rows)}")
    print(f"Keyword-level rows: {len(keyword_rows)}")
    print(f"Wrote {scored_path}")


# Command-line entrypoint for the keyword-intelligibility scoring stage.
def main() -> None:
    stage_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--transcriptions",
        default=stage_root / "05_data_analysis" / "analysis_inputs" / "whisper_large_v3_transcriptions_32000.csv",
        type=Path,
    )
    parser.add_argument(
        "--answer-sheet",
        default=stage_root / "05_data_analysis" / "analysis_inputs" / "keyword_answer_sheet.csv",
        type=Path,
    )
    parser.add_argument(
        "--scored-output",
        default=stage_root / "05_data_analysis" / "analysis_inputs" / "whisper_large_v3_keyword_intelligibility_scored.csv",
        type=Path,
    )
    parser.add_argument(
        "--keyword-output",
        default=stage_root / "03_keyword_scoring" / "outputs" / "whisper_large_v3_keyword_level_matches.csv",
        type=Path,
    )
    parser.add_argument(
        "--summaries-dir",
        default=stage_root / "05_data_analysis" / "descriptive_intelligibility" / "summaries",
        type=Path,
    )
    parser.add_argument(
        "--audit-outputs-dir",
        default=stage_root / "04_scoring_audit" / "outputs",
        type=Path,
    )
    args = parser.parse_args()

    score_transcriptions(
        transcriptions=args.transcriptions.expanduser(),
        answer_sheet=args.answer_sheet.expanduser(),
        scored_output=args.scored_output.expanduser(),
        keyword_output=args.keyword_output.expanduser(),
        summaries_dir=args.summaries_dir.expanduser(),
        audit_outputs_dir=args.audit_outputs_dir.expanduser(),
    )


if __name__ == "__main__":
    main()
