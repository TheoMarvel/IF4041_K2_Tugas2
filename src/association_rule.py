"""
Association rule generation for Ide Bisnis 1 & 2 (`association_rule.py`).

Converts the frequent itemsets produced by `frequent_item.py` into association
rules `A -> B` and scores them with support, confidence, lift, leverage, and
conviction. Every non-empty proper subset of a frequent itemset is used as an
antecedent, so rule generation is exact (no sampling).

Rules are streamed to CSV per topic so a topic with hundreds of thousands of
itemsets does not have to keep every rule in memory; only the top-N rules per
topic are retained for display.
"""

from __future__ import annotations

import csv
import heapq
import json
import time
from collections.abc import Iterator
from itertools import combinations
from pathlib import Path

import pandas as pd

from .frequent_item import load_frequent_itemsets

RULE_COLUMNS: tuple[str, ...] = (
    "antecedent",
    "consequent",
    "support",
    "confidence",
    "lift",
    "leverage",
    "conviction",
)


def _validate_params(min_confidence: float, min_lift: float) -> None:
    # Validates shared confidence and lift thresholds for rule generation.
    if not 0.0 < min_confidence <= 1.0:
        raise ValueError("min_confidence must be in (0, 1]")
    if min_lift < 0.0:
        raise ValueError("min_lift must be >= 0")


def _as_itemset_tuple(value: object) -> tuple[str, ...]:
    # Normalizes a JSON string, list, tuple, or frozenset into a sorted tuple of strings.
    if isinstance(value, str):
        value = json.loads(value) if value.strip() else ()
    if not isinstance(value, (list, tuple, set, frozenset)):
        return ()
    return tuple(sorted(str(item) for item in value))


def _support_map(itemsets_df: pd.DataFrame) -> dict[tuple[str, ...], float]:
    # Builds an itemset -> support lookup from a frequent-itemset DataFrame.
    support: dict[tuple[str, ...], float] = {}
    if itemsets_df.empty:
        return support
    for row in itemsets_df.itertuples(index=False):
        itemset = _as_itemset_tuple(row.itemset)
        if itemset:
            support[itemset] = float(row.support)
    return support


def iter_rules(
    itemsets_df: pd.DataFrame,
    n_transactions: int,
    min_confidence: float = 0.5,
    min_lift: float = 1.0,
) -> Iterator[dict[str, object]]:
    # Yields every rule A -> B that passes min_confidence and min_lift.
    _validate_params(min_confidence, min_lift)
    if n_transactions <= 0:
        return

    support = _support_map(itemsets_df)
    for itemset, sup_union in support.items():
        if len(itemset) < 2:
            continue
        for size in range(1, len(itemset)):
            for raw_antecedent in combinations(itemset, size):
                antecedent = tuple(sorted(raw_antecedent))
                consequent = tuple(sorted(set(itemset) - set(antecedent)))
                sup_a = support.get(antecedent)
                sup_b = support.get(consequent)
                if sup_a is None or sup_b is None or sup_a <= 0.0 or sup_b <= 0.0:
                    continue

                confidence = sup_union / sup_a
                lift = confidence / sup_b
                if confidence < min_confidence or lift < min_lift:
                    continue

                leverage = sup_union - sup_a * sup_b
                conviction = (
                    float("inf")
                    if confidence >= 1.0
                    else (1.0 - sup_b) / (1.0 - confidence)
                )
                yield {
                    "antecedent": antecedent,
                    "consequent": consequent,
                    "support": round(sup_union, 6),
                    "confidence": round(confidence, 6),
                    "lift": round(lift, 6),
                    "leverage": round(leverage, 6),
                    "conviction": round(conviction, 6),
                }


def generate_rules(
    itemsets_df: pd.DataFrame,
    n_transactions: int,
    min_confidence: float = 0.5,
    min_lift: float = 1.0,
) -> pd.DataFrame:
    # Materializes all filtered rules in memory, sorted by lift, confidence, then support.
    rows = list(iter_rules(itemsets_df, n_transactions, min_confidence, min_lift))
    if not rows:
        return pd.DataFrame(columns=RULE_COLUMNS)
    return (
        pd.DataFrame(rows, columns=RULE_COLUMNS)
        .sort_values(
            by=["lift", "confidence", "support"],
            ascending=False,
            kind="mergesort",
        )
        .reset_index(drop=True)
    )


def _topic_itemsets(fi_res: dict[str, object], topic: str, algorithm: str) -> pd.DataFrame:
    # Returns the in-memory itemsets when available, otherwise reloads the saved CSV.
    results = fi_res.get("results")
    if isinstance(results, dict):
        algo_map = results.get(topic)
        if isinstance(algo_map, dict) and algorithm in algo_map:
            return algo_map[algorithm]["itemsets_df"]  # type: ignore[index]
    output_files = fi_res["output_files"]  # type: ignore[index]
    return load_frequent_itemsets(output_files[topic][algorithm])  # type: ignore[index]


def _topic_n_transactions(fi_res: dict[str, object], topic: str, algorithm: str) -> int:
    # Reads the transaction count from the saved summary (works for fresh and reused runs).
    summary = fi_res.get("summary_df")
    if isinstance(summary, pd.DataFrame) and not summary.empty:
        match = summary[
            (summary["topic"] == topic) & (summary["algorithm"] == algorithm)
        ]
        if not match.empty:
            return int(match.iloc[0]["n_transactions"])

    results = fi_res.get("results")
    if isinstance(results, dict):
        return int(results[topic][algorithm]["n_transactions"])  # type: ignore[index]
    raise KeyError(f"n_transactions not found for topic {topic!r} / {algorithm!r}")


def _write_rule_csv(
    path: Path,
    rules: Iterator[dict[str, object]],
    top_n: int,
) -> tuple[int, list[dict[str, object]]]:
    # Streams rules to CSV and keeps the top-N by (lift, confidence, support).
    path.parent.mkdir(parents=True, exist_ok=True)
    heap: list[tuple[tuple[float, float, float, int], dict[str, object]]] = []
    n_rules = 0
    seq = 0

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(RULE_COLUMNS)
        for rule in rules:
            n_rules += 1
            writer.writerow(
                [
                    json.dumps(list(rule["antecedent"]), ensure_ascii=False),  # type: ignore[arg-type]
                    json.dumps(list(rule["consequent"]), ensure_ascii=False),  # type: ignore[arg-type]
                    rule["support"],
                    rule["confidence"],
                    rule["lift"],
                    rule["leverage"],
                    rule["conviction"],
                ]
            )

            if top_n <= 0:
                continue
            seq += 1
            key = (
                float(rule["lift"]),  # type: ignore[arg-type]
                float(rule["confidence"]),  # type: ignore[arg-type]
                float(rule["support"]),  # type: ignore[arg-type]
                -seq,
            )
            if len(heap) < top_n:
                heapq.heappush(heap, (key, rule))
            elif key > heap[0][0]:
                heapq.heapreplace(heap, (key, rule))

    top = [rule for _, rule in sorted(heap, key=lambda item: item[0], reverse=True)]
    return n_rules, top


def mine_topic_rules(
    fi_res: dict[str, object],
    output_dir: Path | str,
    min_confidence: float = 0.5,
    min_lift: float = 1.0,
    algorithm: str = "fpgrowth",
    top_n: int = 25,
) -> dict[str, object]:
    # Generates rules for every topic in a frequent-itemset result and saves CSV + summary.
    _validate_params(min_confidence, min_lift)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    output_files: dict[str, str] = {}
    top_rules: dict[str, pd.DataFrame] = {}
    summary_rows: list[dict[str, object]] = []
    total_rules = 0

    for topic in fi_res["output_files"]:  # type: ignore[index]
        itemsets_df = _topic_itemsets(fi_res, topic, algorithm)
        n_tx = _topic_n_transactions(fi_res, topic, algorithm)
        t0 = time.perf_counter()

        out_csv = out_path / f"rules_{algorithm}_{topic}.csv"
        n_rules, top = _write_rule_csv(
            out_csv,
            iter_rules(itemsets_df, n_tx, min_confidence, min_lift),
            top_n,
        )
        runtime = round(time.perf_counter() - t0, 4)

        output_files[topic] = str(out_csv)
        top_rules[topic] = pd.DataFrame(top, columns=RULE_COLUMNS)
        total_rules += n_rules
        summary_rows.append(
            {
                "topic": topic,
                "algorithm": algorithm,
                "n_transactions": n_tx,
                "n_itemsets": len(itemsets_df),
                "min_confidence": float(min_confidence),
                "min_lift": float(min_lift),
                "n_rules": n_rules,
                "runtime_sec": runtime,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_path / "rules_summary.csv", index=False)

    manifest = {
        "min_confidence": float(min_confidence),
        "min_lift": float(min_lift),
        "algorithm": algorithm,
        "top_n": int(top_n),
        "topics": list(fi_res["output_files"].keys()),  # type: ignore[index]
        "total_rules": int(total_rules),
        "output_files": output_files,
    }
    (out_path / "rules_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return {
        "manifest": manifest,
        "summary_df": summary_df,
        "output_files": output_files,
        "top_rules": top_rules,
    }


def format_rules(rules_df: pd.DataFrame) -> pd.DataFrame:
    # Returns a display copy with readable "A + B" itemsets and a combined rule column.
    if rules_df.empty:
        return rules_df
    out = rules_df.copy()
    out["antecedent"] = out["antecedent"].map(lambda items: " + ".join(items))
    out["consequent"] = out["consequent"].map(lambda items: " + ".join(items))
    out.insert(0, "rule", out["antecedent"] + " -> " + out["consequent"])
    return out


def load_rules(csv_path: Path | str) -> pd.DataFrame:
    # Loads a saved rule CSV and parses antecedent/consequent JSON lists back into tuples.
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Association rule CSV not found: {path}")

    df = pd.read_csv(path, keep_default_na=False)
    if not df.empty:
        for col in ("antecedent", "consequent"):
            df[col] = df[col].map(
                lambda val: tuple(json.loads(val)) if isinstance(val, str) and val else ()
            )
        for col in ("support", "confidence", "lift", "leverage", "conviction"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def load_rule_results(output_dir: Path | str) -> dict[str, object]:
    # Reloads a saved rule manifest and summary DataFrame from disk.
    out_path = Path(output_dir)
    manifest_path = out_path / "rules_manifest.json"
    summary_path = out_path / "rules_summary.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Rule manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    summary_df = pd.read_csv(summary_path, keep_default_na=False)
    return {
        "manifest": manifest,
        "summary_df": summary_df,
        "output_files": manifest["output_files"],
    }
