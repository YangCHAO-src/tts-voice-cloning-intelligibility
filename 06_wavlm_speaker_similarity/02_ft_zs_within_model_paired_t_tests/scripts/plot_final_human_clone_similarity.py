#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ConditionInfo:
    family: str
    regime: str
    label: str


CONDITION_INFO = {
    "human_test80": ConditionInfo("Human", "human", "Human"),
    "xtts_v2_zeroshot": ConditionInfo("XTTS-v2", "zero-shot", "ZS"),
    "xtts_v2_finetuned": ConditionInfo("XTTS-v2", "fine-tuned", "FT"),
    "f5_tts_zeroshot": ConditionInfo("F5-TTS", "zero-shot", "ZS"),
    "f5_tts_finetuned": ConditionInfo("F5-TTS", "fine-tuned", "FT"),
    "fish_audio_zeroshot": ConditionInfo("Fish Audio", "zero-shot", "ZS"),
    "fish_audio_finetuned": ConditionInfo("Fish Audio", "fine-tuned", "FT"),
    "cosyvoice3_zeroshot": ConditionInfo("Fun-CosyVoice3", "zero-shot", "ZS"),
    "cosyvoice3_finetuned": ConditionInfo("Fun-CosyVoice3", "fine-tuned", "FT"),
    "elevenlabs_cloned": ConditionInfo("ElevenLabs", "cloned", "Cloned"),
}

GROUP_ORDER = ["Human", "XTTS-v2", "F5-TTS", "Fish Audio", "Fun-CosyVoice3", "ElevenLabs"]
REGIME_OFFSETS = {"human": 0.0, "zero-shot": -0.18, "fine-tuned": 0.18, "cloned": 0.0}
REGIME_MARKERS = {"human": "D", "zero-shot": "o", "fine-tuned": "s", "cloned": "^"}
REGIME_LABELS = {
    "human": "Human",
    "zero-shot": "Zero-shot",
    "fine-tuned": "Fine-tuned",
    "cloned": "ElevenLabs",
}
CONDITION_COLORS = {
    ("Human", "human"): "#3F3F3F",
    ("XTTS-v2", "zero-shot"): "#6BAED6",
    ("XTTS-v2", "fine-tuned"): "#08519C",
    ("F5-TTS", "zero-shot"): "#EF8A9A",
    ("F5-TTS", "fine-tuned"): "#B2182B",
    ("Fish Audio", "zero-shot"): "#74C476",
    ("Fish Audio", "fine-tuned"): "#006D2C",
    ("Fun-CosyVoice3", "zero-shot"): "#9E9AC8",
    ("Fun-CosyVoice3", "fine-tuned"): "#54278F",
    ("ElevenLabs", "cloned"): "#E69F00",
}


def condition_color(condition: str) -> str:
    info = CONDITION_INFO[condition]
    return CONDITION_COLORS[(info.family, info.regime)]


def choose_score_col(df: pd.DataFrame, requested: str | None) -> str:
    if requested:
        if requested not in df.columns:
            raise ValueError(f"Requested score column not found: {requested}")
        return requested
    for col in ["score_mean", "predicted_mos", "cosine_similarity", "mos_pred", "score"]:
        if col in df.columns:
            return col
    raise ValueError(f"Could not infer score column from: {list(df.columns)}")


def choose_speaker_col(df: pd.DataFrame, requested: str | None) -> str:
    if requested:
        if requested not in df.columns:
            raise ValueError(f"Requested speaker column not found: {requested}")
        return requested
    for col in ["speaker_id", "speaker"]:
        if col in df.columns:
            return col
    raise ValueError("Could not infer speaker column. Pass --speaker-col.")


def t_critical_975(df: int) -> float:
    if df <= 0:
        return 0.0
    try:
        from scipy.stats import t

        return float(t.ppf(0.975, df))
    except Exception:
        table = {
            1: 12.706,
            2: 4.303,
            3: 3.182,
            4: 2.776,
            5: 2.571,
            6: 2.447,
            7: 2.365,
            8: 2.306,
            9: 2.262,
            10: 2.228,
            11: 2.201,
            12: 2.179,
            13: 2.160,
            14: 2.145,
            15: 2.131,
            16: 2.120,
            17: 2.110,
            18: 2.101,
            19: 2.093,
            20: 2.086,
            21: 2.080,
            22: 2.074,
            23: 2.069,
            24: 2.064,
            25: 2.060,
            26: 2.056,
            27: 2.052,
            28: 2.048,
            29: 2.045,
            30: 2.042,
        }
        return table.get(df, 1.96)


def add_condition_metadata(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    unknown = sorted(set(out["condition"]) - set(CONDITION_INFO))
    if unknown:
        raise ValueError(f"Unknown conditions: {unknown}")
    out["family"] = out["condition"].map(lambda x: CONDITION_INFO[x].family)
    out["regime"] = out["condition"].map(lambda x: CONDITION_INFO[x].regime)
    out["condition_short"] = out["condition"].map(lambda x: CONDITION_INFO[x].label)
    return out


def condition_positions(df: pd.DataFrame) -> tuple[list[str], dict[str, float]]:
    families = [family for family in GROUP_ORDER if family in set(df["family"])]
    family_x = {family: i for i, family in enumerate(families)}
    positions = {}
    for condition, row in df.drop_duplicates("condition").set_index("condition").iterrows():
        positions[condition] = family_x[row["family"]] + REGIME_OFFSETS[row["regime"]]
    return families, positions


def summarise(df: pd.DataFrame, score_col: str) -> pd.DataFrame:
    rows = []
    for condition, g in df.groupby("condition", sort=False):
        values = g[score_col].dropna()
        rows.append(
            {
                "condition": condition,
                "family": g["family"].iloc[0],
                "regime": g["regime"].iloc[0],
                "condition_short": g["condition_short"].iloc[0],
                "n": int(values.count()),
                "mean": float(values.mean()),
                "sd": float(values.std(ddof=1)),
                "min": float(values.min()),
                "q25": float(values.quantile(0.25)),
                "median": float(values.median()),
                "q75": float(values.quantile(0.75)),
                "max": float(values.max()),
            }
        )
    out = pd.DataFrame(rows)
    out["rank"] = out["mean"].rank(ascending=False, method="min").astype(int)
    return out


def compute_human_upper_band(
    df: pd.DataFrame,
    score_col: str,
    condition: str,
    ci_method: str,
) -> tuple[float, float, int] | None:
    if not condition:
        return None
    subset = df[df["condition"] == condition]
    if subset.empty:
        return None
    for speaker_col in ("speaker_id", "speaker"):
        if speaker_col in subset.columns:
            values = subset.groupby(speaker_col, dropna=False)[score_col].mean().dropna()
            break
    else:
        values = subset[score_col].dropna()
    n = int(values.count())
    if n == 0:
        return None
    crit = t_critical_975(n - 1) if ci_method == "t" else 1.96
    half_ci = crit * float(values.std(ddof=1)) / math.sqrt(n) if n > 1 else 0.0
    return float(values.mean()), half_ci, n


def make_condition_mean_ci(df: pd.DataFrame, score_col: str, speaker_col: str) -> pd.DataFrame:
    rows = []
    for condition, g in df.groupby("condition", sort=False):
        values = g.groupby(speaker_col, dropna=False)[score_col].mean().dropna()
        n = int(values.count())
        mean = float(values.mean()) if n > 0 else np.nan
        sd = float(values.std(ddof=1)) if n > 1 else np.nan
        se = sd / math.sqrt(n) if n > 1 else 0.0
        crit = t_critical_975(n - 1) if n > 1 else 0.0
        half_ci = crit * se if n > 1 else 0.0
        rows.append(
            {
                "condition": condition,
                "n_speakers": n,
                "speaker_mean": mean,
                "speaker_sd": sd,
                "speaker_se": se,
                "t_crit": crit,
                "ci95_half_width": half_ci,
                "ci95_low": mean - half_ci,
                "ci95_high": mean + half_ci,
            }
        )
    return pd.DataFrame(rows)


def build_delta(summary: pd.DataFrame) -> pd.DataFrame:
    pair_families = ["XTTS-v2", "F5-TTS", "Fish Audio", "Fun-CosyVoice3"]
    wide = summary[summary["family"].isin(pair_families)].pivot_table(
        index="family",
        columns="regime",
        values="mean",
        aggfunc="first",
    )
    out = wide.reset_index()
    if {"fine-tuned", "zero-shot"}.issubset(out.columns):
        out["ft_minus_zs"] = out["fine-tuned"] - out["zero-shot"]
    return out


def plot_metric(
    df: pd.DataFrame,
    summary: pd.DataFrame,
    positions: dict[str, float],
    families: list[str],
    score_col: str,
    ylabel: str,
    title: str,
    out_dir: Path,
    prefix: str,
    y_limits: tuple[float, float] | None,
    point_alpha: float,
    point_size: float,
    show_fliers: bool,
    human_upper_band: tuple[float, float, int] | None,
    human_band_label: str,
    condition_mean_ci: bool,
    condition_mean_label: str,
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(16.2, 8.8))
    rng = np.random.default_rng(20260806)

    if human_upper_band is not None:
        upper_mean, upper_ci, _ = human_upper_band
        ax.axhspan(
            upper_mean - upper_ci,
            upper_mean + upper_ci,
            color="#D1D5DB",
            alpha=0.35,
            zorder=0,
        )
        ax.axhline(
            upper_mean,
            color="#6B7280",
            linestyle="--",
            linewidth=1.15,
            alpha=0.90,
            zorder=1,
        )

    ordered_conditions = sorted(positions, key=lambda c: positions[c])
    data = [df.loc[df["condition"] == c, score_col].dropna().to_numpy() for c in ordered_conditions]
    xs = [positions[c] for c in ordered_conditions]

    for condition in ordered_conditions:
        g = df[df["condition"] == condition]
        color = condition_color(condition)
        jitter = rng.uniform(-0.060, 0.060, len(g))
        ax.scatter(
            positions[condition] + jitter,
            g[score_col],
            s=point_size,
            color=color,
            alpha=point_alpha,
            linewidth=0,
            rasterized=True,
            zorder=1,
        )

    box = ax.boxplot(
        data,
        positions=xs,
        widths=0.19,
        patch_artist=True,
        showfliers=show_fliers,
        medianprops={"color": "black", "linewidth": 1.25},
        boxprops={"edgecolor": "black", "linewidth": 0.95},
        whiskerprops={"color": "black", "linewidth": 0.85},
        capprops={"color": "black", "linewidth": 0.85},
        flierprops={"marker": ".", "markersize": 2.0, "alpha": 0.20},
    )
    for patch, condition in zip(box["boxes"], ordered_conditions):
        patch.set_facecolor(condition_color(condition))
        patch.set_alpha(0.18)
        patch.set_zorder(2)

    for family in ["XTTS-v2", "F5-TTS", "Fish Audio", "Fun-CosyVoice3"]:
        fam = summary[summary["family"] == family]
        if {"zero-shot", "fine-tuned"}.issubset(set(fam["regime"])):
            zs = fam[fam["regime"] == "zero-shot"].iloc[0]
            ft = fam[fam["regime"] == "fine-tuned"].iloc[0]
            ax.plot(
                [positions[zs["condition"]], positions[ft["condition"]]],
                [zs["mean"], ft["mean"]],
                color="#374151",
                linewidth=2.0,
                alpha=0.9,
                zorder=5,
            )

    if condition_mean_ci and {"ci95_low", "ci95_high"}.issubset(summary.columns):
        for _, row in summary.iterrows():
            if pd.isna(row.get("ci95_low")) or pd.isna(row.get("ci95_high")):
                continue
            color = condition_color(row["condition"])
            yerr = np.array(
                [
                    [row["mean"] - row["ci95_low"]],
                    [row["ci95_high"] - row["mean"]],
                ]
            )
            ax.errorbar(
                positions[row["condition"]],
                row["mean"],
                yerr=yerr,
                fmt="none",
                ecolor=color,
                elinewidth=1.45,
                capsize=4.0,
                capthick=1.35,
                alpha=0.95,
                zorder=5.8,
            )

    for _, row in summary.iterrows():
        color = condition_color(row["condition"])
        ax.scatter(
            positions[row["condition"]],
            row["mean"],
            s=116,
            marker=REGIME_MARKERS[row["regime"]],
            facecolor="white",
            edgecolor=color,
            linewidth=2.15,
            zorder=6,
        )

    if "human_test80" in set(summary["condition"]):
        human_mean = float(summary.loc[summary["condition"] == "human_test80", "mean"].iloc[0])
        ax.axhline(human_mean, color="#6b7280", linestyle="--", linewidth=1.1, alpha=0.65, zorder=0)

    ax.set_xticks(range(len(families)))
    ax.set_xticklabels(families, fontsize=18)
    ax.set_ylabel(ylabel, fontsize=20)
    if title:
        ax.set_title(title, fontsize=21, pad=12)
    ax.set_xlim(-0.55, len(families) - 0.45)
    if y_limits is not None:
        ax.set_ylim(*y_limits)
    else:
        ymin = df[score_col].min()
        ymax = df[score_col].max()
        pad = (ymax - ymin) * 0.10 if ymax > ymin else 0.1
        ax.set_ylim(ymin - pad, ymax + pad)
    ax.grid(axis="y", alpha=0.25)
    ax.grid(axis="x", alpha=0.10)
    ax.tick_params(axis="y", labelsize=16)
    ax.tick_params(axis="x", labelsize=18)

    regimes = [r for r in ["human", "zero-shot", "fine-tuned", "cloned"] if r in set(summary["regime"])]
    handles = [
        Line2D(
            [0],
            [0],
            marker=REGIME_MARKERS[r],
            color="black",
            markerfacecolor="black",
            linestyle="None",
            markersize=8.3,
            label=REGIME_LABELS[r],
        )
        for r in regimes
    ]
    handles.extend(
        [
            Line2D(
                [0],
                [0],
                marker="o",
                color="black",
                markerfacecolor="white",
                markeredgewidth=1.8,
                linestyle="-" if condition_mean_ci else "None",
                linewidth=1.35 if condition_mean_ci else 0,
                markersize=8.8,
                label=condition_mean_label,
            ),
            Line2D([0], [0], color="#374151", linewidth=2.0, label="Fine-tuning change"),
        ]
    )
    if human_upper_band is not None:
        handles.append(
            Line2D(
                [0],
                [0],
                color="#6B7280",
                linestyle="--",
                linewidth=1.15,
                label=human_band_label,
            )
        )
    ax.legend(
        handles=handles,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.145),
        fontsize=15,
        ncol=3,
        columnspacing=1.35,
        handlelength=2.5,
        handletextpad=0.6,
        labelspacing=0.8,
        borderaxespad=0.0,
    )
    fig.subplots_adjust(left=0.080, right=0.985, top=0.970, bottom=0.265)

    path = out_dir / f"{prefix}.png"
    fig.savefig(path, dpi=300)
    print(f"Wrote {path}")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Plot boxplots with utterance-level points and condition mean FT-ZS links."
    )
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--score-col")
    parser.add_argument("--speaker-col")
    parser.add_argument("--ylabel", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--ylim", nargs=2, type=float)
    parser.add_argument("--point-alpha", type=float, default=0.13)
    parser.add_argument("--point-size", type=float, default=7.0)
    parser.add_argument("--show-fliers", action="store_true")
    parser.add_argument(
        "--condition-mean-ci",
        action="store_true",
        help="Draw t-based 95%% CI error bars for each condition mean, computed across speaker-level means.",
    )
    parser.add_argument(
        "--condition-mean-label",
        default="Condition mean",
        help="Legend label for the condition mean marker.",
    )
    parser.add_argument(
        "--human-band-ci-method",
        choices=["normal", "t"],
        default="normal",
        help="CI multiplier for the horizontal human reference band.",
    )
    parser.add_argument(
        "--human-band-label",
        default="Human upper-bound mean +/- 95% CI",
        help="Legend label for the horizontal human reference band.",
    )
    parser.add_argument(
        "--human-upper-condition",
        default="human_upper",
        help="Condition to summarize as a horizontal human upper-bound reference band, then exclude from the grouped boxes.",
    )
    parser.add_argument(
        "--exclude-condition",
        action="append",
        default=[],
        help="Condition name to drop before plotting. Can be repeated.",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.scores)
    if "condition" not in df and "condition_id" in df:
        df["condition"] = df["condition_id"].replace({
            "elevenlabs_clone": "elevenlabs_cloned",
            "xtts_v2_finetune": "xtts_v2_finetuned",
            "f5_tts_finetune": "f5_tts_finetuned",
            "fish_audio_finetune": "fish_audio_finetuned",
            "cosyvoice3_finetune": "cosyvoice3_finetuned",
        })
    if "cosine_similarity" not in df and "cosine_similarity_to_human_centroid" in df:
        df["cosine_similarity"] = df["cosine_similarity_to_human_centroid"]
    score_col = choose_score_col(df, args.score_col)
    human_upper_band = compute_human_upper_band(
        df,
        score_col,
        args.human_upper_condition,
        args.human_band_ci_method,
    )
    exclude_conditions = set(args.exclude_condition)
    if args.human_upper_condition:
        exclude_conditions.add(args.human_upper_condition)
    if exclude_conditions:
        df = df[~df["condition"].isin(exclude_conditions)].copy()
    df = add_condition_metadata(df)
    df = df[df[score_col].notna()].copy()

    families, positions = condition_positions(df)
    summary = summarise(df, score_col)
    if args.condition_mean_ci:
        speaker_col = choose_speaker_col(df, args.speaker_col)
        condition_ci = make_condition_mean_ci(df, score_col, speaker_col)
        summary = summary.merge(condition_ci, on="condition", how="left")
    summary["x"] = summary["condition"].map(positions)
    summary = summary.sort_values("x")
    delta = build_delta(summary)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_metric(
        df=df,
        summary=summary,
        positions=positions,
        families=families,
        score_col=score_col,
        ylabel=args.ylabel,
        title=args.title,
        out_dir=args.out_dir,
        prefix=args.prefix,
        y_limits=tuple(args.ylim) if args.ylim else None,
        point_alpha=args.point_alpha,
        point_size=args.point_size,
        show_fliers=args.show_fliers,
        human_upper_band=human_upper_band,
        human_band_label=args.human_band_label,
        condition_mean_ci=args.condition_mean_ci,
        condition_mean_label=args.condition_mean_label,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
