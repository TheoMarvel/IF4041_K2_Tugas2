"""
Algorithm performance comparison for Ide Bisnis 1 & 2 (`algorithm_comparison.py`).

Compares `AprioriMiner` and `FPGrowthMiner` across the 8 selected Computer
Science topics for both business models (author referral and conference
referral), verifies exact itemset equivalence, optionally benchmarks sensitivity
across multiple `min_support` thresholds, and provides summary visualizations.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from .association_rule import iter_rules
from .frequent_item import (
    AprioriMiner,
    FPGrowthMiner,
    load_frequent_itemsets,
)


def _check_topic_exact_match(
    fi_res: dict[str, object],
    topic: str,
    ap_row: pd.Series,
    fp_row: pd.Series,
    verify_csv: bool = True,
) -> bool:
    # Checks whether Apriori and FP-Growth produced identical frequent itemsets on one topic.
    results = fi_res.get("results")
    if isinstance(results, dict):
        topic_map = results.get(topic)
        if isinstance(topic_map, dict) and "apriori" in topic_map and "fpgrowth" in topic_map:
            df_ap = topic_map["apriori"]["itemsets_df"]  # type: ignore[index]
            df_fp = topic_map["fpgrowth"]["itemsets_df"]  # type: ignore[index]
            if isinstance(df_ap, pd.DataFrame) and isinstance(df_fp, pd.DataFrame):
                return bool(df_ap.equals(df_fp))

    if verify_csv:
        output_files = fi_res.get("output_files")
        if isinstance(output_files, dict) and topic in output_files:
            algo_files = output_files[topic]
            if isinstance(algo_files, dict):
                ap_path = Path(algo_files.get("apriori", ""))
                fp_path = Path(algo_files.get("fpgrowth", ""))
                if ap_path.is_file() and fp_path.is_file():
                    df_ap = load_frequent_itemsets(ap_path)
                    df_fp = load_frequent_itemsets(fp_path)
                    return bool(df_ap.equals(df_fp))

    return bool(
        int(ap_row["total_itemsets"]) == int(fp_row["total_itemsets"])
        and int(ap_row["k1_itemsets"]) == int(fp_row["k1_itemsets"])
        and int(ap_row["k2_itemsets"]) == int(fp_row["k2_itemsets"])
        and int(ap_row["k3_plus_itemsets"]) == int(fp_row["k3_plus_itemsets"])
    )


def compare_topic_results(
    fi_res: dict[str, object],
    tx_summary_df: pd.DataFrame | None = None,
    rule_summary_df: pd.DataFrame | None = None,
    label: str = "",
    verify_csv: bool = True,
) -> dict[str, object]:
    # Builds a per-topic and aggregate performance comparison between Apriori and FP-Growth.
    summary_df = fi_res.get("summary_df")
    if not isinstance(summary_df, pd.DataFrame) or summary_df.empty:
        raise ValueError("fi_res['summary_df'] must be a non-empty DataFrame")

    tx_lookup: dict[str, pd.Series] = {}
    if isinstance(tx_summary_df, pd.DataFrame) and not tx_summary_df.empty:
        tx_lookup = {str(row["topic"]): row for _, row in tx_summary_df.iterrows()}

    rule_lookup: dict[str, pd.Series] = {}
    if isinstance(rule_summary_df, pd.DataFrame) and not rule_summary_df.empty:
        rule_lookup = {str(row["topic"]): row for _, row in rule_summary_df.iterrows()}

    topics_order = list(dict.fromkeys(summary_df["topic"].astype(str)))
    rows: list[dict[str, object]] = []

    for topic in topics_order:
        sub = summary_df[summary_df["topic"] == topic]
        ap_sub = sub[sub["algorithm"] == "apriori"]
        fp_sub = sub[sub["algorithm"] == "fpgrowth"]
        if ap_sub.empty or fp_sub.empty:
            raise ValueError(
                f"Both 'apriori' and 'fpgrowth' rows are required for topic {topic!r}"
            )

        ap_row = ap_sub.iloc[0]
        fp_row = fp_sub.iloc[0]
        ap_sec = float(ap_row["runtime_sec"])
        fp_sec = float(fp_row["runtime_sec"])
        speedup = round(ap_sec / fp_sec, 4) if fp_sec > 0 else float("inf")
        if fp_sec < ap_sec:
            faster = "FP-Growth"
        elif ap_sec < fp_sec:
            faster = "Apriori"
        else:
            faster = "Tie"

        exact_match = _check_topic_exact_match(
            fi_res,
            topic,
            ap_row,
            fp_row,
            verify_csv=verify_csv,
        )

        row_dict: dict[str, object] = {
            "topic": topic,
            "n_transactions": int(fp_row["n_transactions"]),
        }
        if topic in tx_lookup:
            tx_row = tx_lookup[topic]
            row_dict["unique_items"] = int(tx_row["unique_items"])
            row_dict["avg_items_per_tx"] = float(tx_row["avg_items_per_tx"])

        row_dict.update(
            {
                "min_support": float(fp_row["min_support"]),
                "min_count": int(fp_row["min_count"]),
                "l1_size": int(fp_row["l1_size"]),
                "k2_itemsets": int(fp_row["k2_itemsets"]),
                "k3_plus_itemsets": int(fp_row["k3_plus_itemsets"]),
                "total_itemsets": int(fp_row["total_itemsets"]),
            }
        )

        if topic in rule_lookup:
            r_row = rule_lookup[topic]
            row_dict["n_rules"] = int(r_row["n_rules"])
            row_dict["rule_sec"] = float(r_row["runtime_sec"])

        row_dict.update(
            {
                "apriori_sec": round(ap_sec, 4),
                "fpgrowth_sec": round(fp_sec, 4),
                "time_saved_sec": round(ap_sec - fp_sec, 4),
                "speedup": speedup,
                "faster_algo": faster,
                "exact_match": exact_match,
            }
        )
        rows.append(row_dict)

    comp_df = pd.DataFrame(rows)
    total_ap = round(float(comp_df["apriori_sec"].sum()), 4)
    total_fp = round(float(comp_df["fpgrowth_sec"].sum()), 4)
    overall_speedup = round(total_ap / total_fp, 4) if total_fp > 0 else float("inf")

    max_idx = int(comp_df["speedup"].idxmax())
    min_idx = int(comp_df["speedup"].idxmin())

    aggregate: dict[str, object] = {
        "label": label,
        "n_topics": len(comp_df),
        "total_transactions": int(comp_df["n_transactions"].sum()),
        "min_support": float(comp_df["min_support"].iloc[0]),
        "total_l1_items": int(comp_df["l1_size"].sum()),
        "total_k2_itemsets": int(comp_df["k2_itemsets"].sum()),
        "total_k3_plus_itemsets": int(comp_df["k3_plus_itemsets"].sum()),
        "total_itemsets": int(comp_df["total_itemsets"].sum()),
        "total_rules": int(comp_df["n_rules"].sum()) if "n_rules" in comp_df.columns else None,
        "total_apriori_sec": total_ap,
        "total_fpgrowth_sec": total_fp,
        "total_time_saved_sec": round(total_ap - total_fp, 4),
        "overall_speedup": overall_speedup,
        "mean_topic_speedup": round(float(comp_df["speedup"].mean()), 4),
        "median_topic_speedup": round(float(comp_df["speedup"].median()), 4),
        "max_speedup": float(comp_df.loc[max_idx, "speedup"]),
        "max_speedup_topic": str(comp_df.loc[max_idx, "topic"]),
        "min_speedup": float(comp_df.loc[min_idx, "speedup"]),
        "min_speedup_topic": str(comp_df.loc[min_idx, "topic"]),
        "fpgrowth_wins": int((comp_df["faster_algo"] == "FP-Growth").sum()),
        "apriori_wins": int((comp_df["faster_algo"] == "Apriori").sum()),
        "all_exact_match": bool(comp_df["exact_match"].all()),
    }
    return {
        "label": label,
        "comparison_df": comp_df,
        "aggregate": aggregate,
    }


def build_overall_summary_df(
    comparisons: Sequence[dict[str, object]],
) -> pd.DataFrame:
    # Combines aggregate metrics from Ide Bisnis 1 and Ide Bisnis 2 into one summary table.
    rows: list[dict[str, object]] = []
    for comp in comparisons:
        agg: dict[str, object] = comp["aggregate"]  # type: ignore[assignment]
        comp_df: pd.DataFrame = comp["comparison_df"]  # type: ignore[assignment]
        row: dict[str, object] = {
            "ide_bisnis": agg["label"],
            "n_topics": agg["n_topics"],
            "total_transactions": agg["total_transactions"],
            "min_support": agg["min_support"],
        }
        if "avg_items_per_tx" in comp_df.columns:
            row["mean_items_per_tx"] = round(float(comp_df["avg_items_per_tx"].mean()), 2)
        row.update(
            {
                "total_l1_items": agg["total_l1_items"],
                "total_itemsets": agg["total_itemsets"],
                "total_rules": agg["total_rules"],
                "apriori_total_sec": agg["total_apriori_sec"],
                "fpgrowth_total_sec": agg["total_fpgrowth_sec"],
                "time_saved_sec": agg["total_time_saved_sec"],
                "overall_speedup": agg["overall_speedup"],
                "fpgrowth_topic_wins": f"{agg['fpgrowth_wins']}/{agg['n_topics']}",
                "all_exact_match": agg["all_exact_match"],
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def benchmark_support_sensitivity(
    tx_csv: Path | str,
    supports: Sequence[float],
    output_dir: Path | str | None = None,
    cache_tag: str = "sensitivity",
    max_len: int = 3,
    min_item_occurrences: int = 3,
    min_confidence: float = 0.5,
    min_lift: float = 1.0,
) -> pd.DataFrame:
    # Benchmarks Apriori vs FP-Growth across multiple min_support thresholds on one topic DB.
    tx_path = Path(tx_csv)
    sup_list = [float(s) for s in supports]
    if not sup_list:
        raise ValueError("supports must be non-empty")

    cache_csv: Path | None = None
    cache_json: Path | None = None
    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        cache_csv = out_path / f"{cache_tag}.csv"
        cache_json = out_path / f"{cache_tag}_manifest.json"
        if cache_csv.is_file() and cache_json.is_file():
            saved = json.loads(cache_json.read_text(encoding="utf-8"))
            if (
                saved.get("source_file") == tx_path.name
                and saved.get("supports") == sup_list
                and saved.get("max_len") == int(max_len)
                and saved.get("min_item_occurrences") == int(min_item_occurrences)
                and saved.get("min_confidence") == float(min_confidence)
                and saved.get("min_lift") == float(min_lift)
            ):
                return pd.read_csv(cache_csv)

    if not tx_path.is_file():
        raise FileNotFoundError(f"Transactional CSV not found for benchmark: {tx_path}")

    rows: list[dict[str, object]] = []
    for sup in sup_list:
        ap_res = AprioriMiner(
            min_support=sup,
            max_len=max_len,
            min_item_occurrences=min_item_occurrences,
        ).fit(tx_path)
        fp_res = FPGrowthMiner(
            min_support=sup,
            max_len=max_len,
            min_item_occurrences=min_item_occurrences,
        ).fit(tx_path)

        df_ap: pd.DataFrame = ap_res["itemsets_df"]  # type: ignore[assignment]
        df_fp: pd.DataFrame = fp_res["itemsets_df"]  # type: ignore[assignment]
        exact = bool(df_ap.equals(df_fp))

        n_tx = int(fp_res["n_transactions"])  # type: ignore[arg-type]
        n_rules = sum(
            1
            for _ in iter_rules(
                df_fp,
                n_transactions=n_tx,
                min_confidence=min_confidence,
                min_lift=min_lift,
            )
        )

        len_counts = df_fp["length"].value_counts().to_dict() if not df_fp.empty else {}
        ap_sec = float(ap_res["runtime_sec"])  # type: ignore[arg-type]
        fp_sec = float(fp_res["runtime_sec"])  # type: ignore[arg-type]
        speedup = round(ap_sec / fp_sec, 4) if fp_sec > 0 else float("inf")

        rows.append(
            {
                "min_support": sup,
                "support_pct": f"{sup * 100:.1f}%",
                "min_count": int(fp_res["min_count"]),  # type: ignore[arg-type]
                "k1_itemsets": int(len_counts.get(1, 0)),
                "k2_itemsets": int(len_counts.get(2, 0)),
                "k3_plus_itemsets": sum(
                    int(cnt) for length, cnt in len_counts.items() if int(length) >= 3
                ),
                "total_itemsets": int(fp_res["n_itemsets"]),  # type: ignore[arg-type]
                "n_rules": n_rules,
                "apriori_sec": round(ap_sec, 4),
                "fpgrowth_sec": round(fp_sec, 4),
                "speedup": speedup,
                "faster_algo": (
                    "FP-Growth"
                    if fp_sec < ap_sec
                    else ("Apriori" if ap_sec < fp_sec else "Tie")
                ),
                "exact_match": exact,
            }
        )

    sens_df = pd.DataFrame(rows)
    if cache_csv is not None and cache_json is not None:
        sens_df.to_csv(cache_csv, index=False)
        manifest = {
            "source_file": tx_path.name,
            "supports": sup_list,
            "max_len": int(max_len),
            "min_item_occurrences": int(min_item_occurrences),
            "min_confidence": float(min_confidence),
            "min_lift": float(min_lift),
        }
        cache_json.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    return sens_df


def plot_topic_runtime_comparison(
    comp_res: dict[str, object],
    title_prefix: str = "",
    log_runtime: bool = False,
    figsize: tuple[float, float] = (14, 5.6),
):
    # Plots side-by-side per-topic runtime bars and Apriori/FP-Growth speedup factors.
    import matplotlib.pyplot as plt

    comp_df: pd.DataFrame = comp_res["comparison_df"]  # type: ignore[assignment]
    if comp_df.empty:
        raise ValueError("comparison_df is empty")

    plot_df = comp_df.iloc[::-1].reset_index(drop=True)
    y_pos = list(range(len(plot_df)))
    height = 0.36
    prefix = f"{title_prefix} — " if title_prefix else ""

    fig, (ax_rt, ax_sp) = plt.subplots(1, 2, figsize=figsize, sharey=True)

    bars_ap = ax_rt.barh(
        [y + height / 2 for y in y_pos],
        plot_df["apriori_sec"],
        height=height,
        color="#2b6cb0",
        label="Apriori",
    )
    bars_fp = ax_rt.barh(
        [y - height / 2 for y in y_pos],
        plot_df["fpgrowth_sec"],
        height=height,
        color="#dd6b20",
        label="FP-Growth",
    )

    if log_runtime:
        ax_rt.set_xscale("log")
        max_rt = float(max(plot_df["apriori_sec"].max(), plot_df["fpgrowth_sec"].max()))
        if max_rt > 0:
            ax_rt.set_xlim(right=max_rt * 4.2)
    else:
        max_rt = float(max(plot_df["apriori_sec"].max(), plot_df["fpgrowth_sec"].max()))
        if max_rt > 0:
            ax_rt.set_xlim(right=max_rt * 1.26)

    for bar in (*bars_ap, *bars_fp):
        val = bar.get_width()
        ax_rt.text(
            val,
            bar.get_y() + bar.get_height() / 2.0,
            f" {val:.2f}s",
            va="center",
            ha="left",
            fontsize=8,
        )

    ax_rt.set_yticks(y_pos)
    ax_rt.set_yticklabels(plot_df["topic"])
    ax_rt.set_xlabel("Runtime (detik)" + (" [skala log]" if log_runtime else ""))
    ax_rt.set_ylabel("Topik")
    ax_rt.set_title(f"{prefix}Runtime Apriori vs FP-Growth")
    ax_rt.grid(axis="x", linestyle="--", alpha=0.35)
    ax_rt.legend(loc="lower right")

    sp_colors = [
        "#2f855a" if sp >= 1.0 else "#c53030" for sp in plot_df["speedup"]
    ]
    bars_sp = ax_sp.barh(y_pos, plot_df["speedup"], height=0.55, color=sp_colors)
    ax_sp.axvline(1.0, color="#4a5568", linestyle="--", linewidth=1.2, label="1.0x (Setara)")

    max_sp = float(max(plot_df["speedup"].max(), 1.2))
    ax_sp.set_xlim(0, max_sp * 1.24)
    for bar, sp in zip(bars_sp, plot_df["speedup"]):
        ax_sp.text(
            bar.get_width(),
            bar.get_y() + bar.get_height() / 2.0,
            f" {sp:.2f}x",
            va="center",
            ha="left",
            fontsize=8.5,
        )

    ax_sp.set_xlabel("Speedup (Runtime Apriori / FP-Growth)")
    ax_sp.set_title(f"{prefix}Speedup FP-Growth terhadap Apriori")
    ax_sp.grid(axis="x", linestyle="--", alpha=0.35)
    ax_sp.legend(loc="lower right")

    fig.tight_layout()
    return fig, (ax_rt, ax_sp)


def plot_complexity_vs_runtime(
    ib1_comp: dict[str, object],
    ib2_comp: dict[str, object],
    figsize: tuple[float, float] = (13.5, 5.2),
):
    # Plots total frequent itemsets vs execution time for Apriori and FP-Growth on IB1 & IB2.
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=figsize)
    specs = [
        (axes[0], ib1_comp, "Ide Bisnis 1 (Author, min_sup=5%)"),
        (axes[1], ib2_comp, "Ide Bisnis 2 (Konferensi, min_sup=10%)"),
    ]

    for ax, comp_res, title in specs:
        df: pd.DataFrame = comp_res["comparison_df"].sort_values("total_itemsets")  # type: ignore[assignment]
        ax.plot(
            df["total_itemsets"],
            df["apriori_sec"],
            marker="o",
            linewidth=2,
            color="#2b6cb0",
            label="Apriori",
        )
        ax.plot(
            df["total_itemsets"],
            df["fpgrowth_sec"],
            marker="s",
            linewidth=2,
            color="#dd6b20",
            label="FP-Growth",
        )
        for _, row in df.iterrows():
            ax.annotate(
                str(row["topic"]).replace("_and_", "/").replace("_", " "),
                (float(row["total_itemsets"]), float(row["apriori_sec"])),
                textcoords="offset points",
                xytext=(0, 6),
                ha="center",
                fontsize=7.5,
                alpha=0.85,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Total Frequent Itemsets (skala log)")
        ax.set_ylabel("Runtime (detik, skala log)")
        ax.set_title(title)
        ax.grid(True, which="both", linestyle="--", alpha=0.35)
        ax.legend(loc="upper left")

    fig.tight_layout()
    return fig, axes


def plot_support_sensitivity(
    sens_df: pd.DataFrame,
    title_prefix: str = "",
    figsize: tuple[float, float] = (14.5, 4.6),
):
    # Plots runtime, frequent-itemset count, and rule count across varying min_support levels.
    import matplotlib.pyplot as plt

    if sens_df.empty:
        raise ValueError("sens_df is empty")

    df = sens_df.sort_values("min_support").reset_index(drop=True)
    x = list(range(len(df)))
    labels = list(df["support_pct"])
    width = 0.36
    prefix = f"{title_prefix} — " if title_prefix else ""

    fig, (ax_rt, ax_fi, ax_rl) = plt.subplots(1, 3, figsize=figsize)

    bars_ap = ax_rt.bar(
        [i - width / 2 for i in x],
        df["apriori_sec"],
        width=width,
        color="#2b6cb0",
        label="Apriori",
    )
    bars_fp = ax_rt.bar(
        [i + width / 2 for i in x],
        df["fpgrowth_sec"],
        width=width,
        color="#dd6b20",
        label="FP-Growth",
    )
    max_rt = float(max(df["apriori_sec"].max(), df["fpgrowth_sec"].max(), 1e-4))
    ax_rt.set_ylim(0, max_rt * 1.22)
    for bar in (*bars_ap, *bars_fp):
        h = bar.get_height()
        ax_rt.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + max_rt * 0.02,
            f"{h:.2f}s",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax_rt.set_xticks(x)
    ax_rt.set_xticklabels(labels)
    ax_rt.set_xlabel("Minimum Support")
    ax_rt.set_ylabel("Runtime (detik)")
    ax_rt.set_title(f"{prefix}Runtime vs Support")
    ax_rt.grid(axis="y", linestyle="--", alpha=0.35)
    ax_rt.legend()

    ax_fi.plot(x, df["total_itemsets"], marker="o", linewidth=2, color="#2b6cb0", label="Total")
    ax_fi.plot(x, df["k1_itemsets"], marker="^", linestyle="--", color="#718096", label="1-itemset")
    ax_fi.plot(
        x,
        df["k2_itemsets"] + df["k3_plus_itemsets"],
        marker="s",
        linestyle="-.",
        color="#2f855a",
        label=">=2-itemset",
    )
    ax_fi.set_xticks(x)
    ax_fi.set_xticklabels(labels)
    ax_fi.set_xlabel("Minimum Support")
    ax_fi.set_ylabel("Jumlah Frequent Itemsets")
    ax_fi.set_title(f"{prefix}Frequent Itemsets vs Support")
    ax_fi.grid(True, linestyle="--", alpha=0.35)
    ax_fi.legend()

    bars_rl = ax_rl.bar(x, df["n_rules"], width=0.5, color="#805ad5")
    max_rl = float(max(df["n_rules"].max(), 1))
    ax_rl.set_ylim(0, max_rl * 1.2)
    for bar in bars_rl:
        h = int(bar.get_height())
        ax_rl.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + max_rl * 0.02,
            f"{h:,}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax_rl.set_xticks(x)
    ax_rl.set_xticklabels(labels)
    ax_rl.set_xlabel("Minimum Support")
    ax_rl.set_ylabel("Jumlah Association Rules")
    ax_rl.set_title(f"{prefix}Rules (conf>=50%) vs Support")
    ax_rl.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    return fig, (ax_rt, ax_fi, ax_rl)
