"""
Construct per-topic transactional databases for Ide Bisnis 1 & 2 (`transactional_db.py`).

Builds 8 separate transactional databases (one per selected CS topic):
- Ide Bisnis 1 (`tx_ib1_<topic>.csv`): `TID = (keyword, year)`, items = canonical authors.
- Ide Bisnis 2 (`tx_ib2_<topic>.csv`): `TID = (keyword, year)`, items = canonical conferences.
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from .data_preprocessing import (
    ACM_CCS_TOPICS,
    _TERM_TO_TOPICS,
    select_head_tail_authors,
)

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

SELECTED_TOPICS: tuple[str, ...] = (
    "machine_learning",
    "networks_and_communications",
    "robotics_and_control",
    "theory_and_algorithms",
    "natural_language_processing",
    "artificial_intelligence",
    "security_and_privacy",
    "computer_vision",
)


def _build_keyword_to_selected_topics(
    topics: Sequence[str],
) -> dict[str, tuple[str, ...]]:
    # Validates selected topic names and maps each taxonomy keyword to matching selected topics.
    unknown = [t for t in topics if t not in ACM_CCS_TOPICS]
    if unknown:
        raise ValueError(f"Unknown topics requested: {unknown}")

    selected_set = set(topics)
    kw_map: dict[str, tuple[str, ...]] = {}
    for kw, kw_topics in _TERM_TO_TOPICS.items():
        matched = tuple(t for t in kw_topics if t in selected_set)
        if matched:
            kw_map[kw] = matched
    return kw_map


def _resolve_author_labels(id_to_name: dict[str, str]) -> dict[str, str]:
    # Maps each author_id to its canonical name, appending [author_id] only when names collide.
    name_counts = Counter(id_to_name.values())
    return {
        author_id: (name if name_counts[name] == 1 else f"{name} [{author_id}]")
        for author_id, name in id_to_name.items()
    }


def _parse_year(year_val: object) -> int | None:
    # Parses a year cell safely into an integer, returning None if missing or invalid.
    try:
        return int(year_val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _compute_tx_stats(
    topic: str,
    tx_map: dict[tuple[str, int], set[str]],
) -> dict[str, object]:
    # Computes summary statistics for one topic's (keyword, year) transactional database.
    if not tx_map:
        return {
            "topic": topic,
            "transactions": 0,
            "unique_keywords": 0,
            "unique_items": 0,
            "avg_items_per_tx": 0.0,
            "median_items_per_tx": 0.0,
            "min_items": 0,
            "max_items": 0,
            "tx_len_1": 0,
            "tx_len_ge_2": 0,
            "top_tid": "",
            "top_tid_items": 0,
        }

    lengths = [len(items) for items in tx_map.values()]
    unique_items: set[str] = set()
    for items in tx_map.values():
        unique_items.update(items)

    (top_kw, top_year), top_items = max(
        tx_map.items(),
        key=lambda kv: (len(kv[1]), kv[0][0], kv[0][1]),
    )
    tx_len_1 = sum(1 for n in lengths if n == 1)
    return {
        "topic": topic,
        "transactions": len(tx_map),
        "unique_keywords": len({kw for kw, _ in tx_map}),
        "unique_items": len(unique_items),
        "avg_items_per_tx": round(sum(lengths) / len(lengths), 2),
        "median_items_per_tx": round(float(statistics.median(lengths)), 2),
        "min_items": min(lengths),
        "max_items": max(lengths),
        "tx_len_1": tx_len_1,
        "tx_len_ge_2": len(lengths) - tx_len_1,
        "top_tid": f"{top_kw} | {top_year}",
        "top_tid_items": len(top_items),
    }


def _write_topic_tx_csv(
    path: Path,
    tx_map: dict[tuple[str, int], set[str]],
    item_col: str,
) -> None:
    # Writes one topic's transactional database CSV sorted by itemset size descending.
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("tid", "keyword", "year", "num_items", item_col),
        )
        writer.writeheader()
        for (kw, year), items in sorted(
            tx_map.items(),
            key=lambda kv: (-len(kv[1]), kv[0][0], kv[0][1]),
        ):
            writer.writerow(
                {
                    "tid": f"{kw} | {year}",
                    "keyword": kw,
                    "year": year,
                    "num_items": len(items),
                    item_col: json.dumps(sorted(items), ensure_ascii=False),
                }
            )


def build_ide_bisnis_1_databases(
    ib1_csv: Path | str,
    output_dir: Path | str,
    topics: Sequence[str] = SELECTED_TOPICS,
    first_n_authors: int | None = 1,
    last_n_authors: int | None = 1,
    chunksize: int = 250_000,
    progress_every_chunks: int | None = 20,
) -> dict[str, object]:
    # Builds 8 per-topic transactional DBs for Ide Bisnis 1 keeping first N + last N authors per paper.
    source_path = Path(ib1_csv)
    if not source_path.is_file():
        raise FileNotFoundError(f"Ide Bisnis 1 CSV not found: {source_path}")

    topic_list = tuple(topics)
    kw_to_topics = _build_keyword_to_selected_topics(topic_list)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"Building IB1 transactional DBs from {source_path.name} ...", file=sys.stderr, flush=True)

    tx_ids: dict[str, dict[tuple[str, int], set[str]]] = {t: defaultdict(set) for t in topic_list}
    id_to_name: dict[str, str] = {}
    rows_scanned = 0
    rows_matched = 0

    current_key: str | None = None
    paper_rows: list[tuple[str, str, str, str, str]] = []

    def _flush_paper(rows: list[tuple[str, str, str, str, str]]) -> None:
        # Filters one paper's author rows to first N + last N and updates matching topic transactions.
        nonlocal rows_matched
        if not rows:
            return
        year_val, _, _, raw_kw, raw_topic = rows[0]
        if not raw_topic or not any(t in raw_topic for t in topic_list):
            return
        year_int = _parse_year(year_val)
        if year_int is None or not raw_kw:
            return
        keywords = json.loads(raw_kw)
        matched_pairs = [
            (sys.intern(kw), kw_to_topics[kw])
            for kw in keywords
            if kw in kw_to_topics
        ]
        if not matched_pairs:
            return

        selected_rows = select_head_tail_authors(rows, first_n=first_n_authors, last_n=last_n_authors)
        rows_matched += len(selected_rows)
        for _, author_id, author_name, _, _ in selected_rows:  # type: ignore[misc]
            if not author_id:
                continue
            aid = sys.intern(author_id)
            if aid not in id_to_name:
                id_to_name[aid] = author_name or aid
            for kwi, matched_topics in matched_pairs:
                tx_key = (kwi, year_int)
                for topic in matched_topics:
                    tx_ids[topic][tx_key].add(aid)

    for chunk_idx, chunk in enumerate(
        pd.read_csv(
            source_path,
            usecols=["record_key", "year", "author_id", "author_name", "keyword", "topic"],
            chunksize=chunksize,
            keep_default_na=False,
        ),
        start=1,
    ):
        rows_scanned += len(chunk)
        for row in zip(
            chunk["record_key"],
            chunk["year"],
            chunk["author_id"],
            chunk["author_name"],
            chunk["keyword"],
            chunk["topic"],
        ):
            rkey = row[0]
            payload = (row[1], row[2], row[3], row[4], row[5])
            if current_key is not None and (rkey != current_key or not rkey):
                _flush_paper(paper_rows)
                paper_rows = []
            current_key = rkey
            paper_rows.append(payload)

        if progress_every_chunks and chunk_idx % progress_every_chunks == 0:
            print(
                f"  IB1 chunks: {chunk_idx} | scanned: {rows_scanned:,} | matched: {rows_matched:,}",
                file=sys.stderr,
                flush=True,
            )

    _flush_paper(paper_rows)

    id_to_label = _resolve_author_labels(id_to_name)
    del id_to_name

    output_files: dict[str, str] = {}
    summary_rows: list[dict[str, object]] = []
    for topic in topic_list:
        labeled_map = {
            tx_key: {id_to_label[aid] for aid in aids}
            for tx_key, aids in tx_ids[topic].items()
        }
        tx_ids[topic].clear()
        csv_file = out_path / f"tx_ib1_{topic}.csv"
        _write_topic_tx_csv(csv_file, labeled_map, item_col="authors")
        output_files[topic] = str(csv_file)
        summary_rows.append(_compute_tx_stats(topic, labeled_map))

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_path / "ib1_tx_summary.csv", index=False)

    manifest: dict[str, object] = {
        "ide_bisnis": "ide_bisnis_1",
        "source_file": source_path.name,
        "tid": "keyword_year",
        "item_col": "authors",
        "first_n_authors": first_n_authors,
        "last_n_authors": last_n_authors,
        "topics": list(topic_list),
        "rows_scanned": rows_scanned,
        "rows_matched": rows_matched,
        "output_files": output_files,
    }
    (out_path / "ib1_tx_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "manifest": manifest,
        "summary_df": summary_df,
        "output_files": output_files,
    }


def build_ide_bisnis_2_databases(
    ib2_csv: Path | str,
    output_dir: Path | str,
    topics: Sequence[str] = SELECTED_TOPICS,
    chunksize: int = 250_000,
    progress_every_chunks: int | None = 10,
) -> dict[str, object]:
    # Builds 8 per-topic transactional DBs for Ide Bisnis 2 with TID=(keyword, year) and items=conferences.
    source_path = Path(ib2_csv)
    if not source_path.is_file():
        raise FileNotFoundError(f"Ide Bisnis 2 CSV not found: {source_path}")

    topic_list = tuple(topics)
    kw_to_topics = _build_keyword_to_selected_topics(topic_list)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"Building IB2 transactional DBs from {source_path.name} ...", file=sys.stderr, flush=True)

    tx_venues: dict[str, dict[tuple[str, int], set[str]]] = {t: defaultdict(set) for t in topic_list}
    rows_scanned = 0
    rows_matched = 0

    for chunk_idx, chunk in enumerate(
        pd.read_csv(
            source_path,
            usecols=["year", "venue", "keyword", "topic"],
            chunksize=chunksize,
            keep_default_na=False,
        ),
        start=1,
    ):
        rows_scanned += len(chunk)
        topic_series = chunk["topic"]
        mask = False
        for t in topic_list:
            mask = mask | topic_series.str.contains(t, regex=False)
        filtered = chunk[mask]
        rows_matched += len(filtered)

        for year_val, venue, raw_kw in zip(
            filtered["year"],
            filtered["venue"],
            filtered["keyword"],
        ):
            year_int = _parse_year(year_val)
            if year_int is None or not venue or not raw_kw:
                continue
            keywords = json.loads(raw_kw)
            vi = sys.intern(venue)
            for kw in keywords:
                matched_topics = kw_to_topics.get(kw)
                if matched_topics is None:
                    continue
                kwi = sys.intern(kw)
                tx_key = (kwi, year_int)
                for topic in matched_topics:
                    tx_venues[topic][tx_key].add(vi)

        if progress_every_chunks and chunk_idx % progress_every_chunks == 0:
            print(
                f"  IB2 chunks: {chunk_idx} | scanned: {rows_scanned:,} | matched: {rows_matched:,}",
                file=sys.stderr,
                flush=True,
            )

    output_files: dict[str, str] = {}
    summary_rows: list[dict[str, object]] = []
    for topic in topic_list:
        csv_file = out_path / f"tx_ib2_{topic}.csv"
        _write_topic_tx_csv(csv_file, tx_venues[topic], item_col="conferences")
        output_files[topic] = str(csv_file)
        summary_rows.append(_compute_tx_stats(topic, tx_venues[topic]))

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_path / "ib2_tx_summary.csv", index=False)

    manifest: dict[str, object] = {
        "ide_bisnis": "ide_bisnis_2",
        "source_file": source_path.name,
        "tid": "keyword_year",
        "item_col": "conferences",
        "topics": list(topic_list),
        "rows_scanned": rows_scanned,
        "rows_matched": rows_matched,
        "output_files": output_files,
    }
    (out_path / "ib2_tx_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "manifest": manifest,
        "summary_df": summary_df,
        "output_files": output_files,
    }


def load_tx_databases(output_dir: Path | str, prefix: str) -> dict[str, object]:
    # Reloads saved transactional database manifest and per-topic summary from disk.
    out_path = Path(output_dir)
    manifest_path = out_path / f"{prefix}_tx_manifest.json"
    summary_path = out_path / f"{prefix}_tx_summary.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Transactional DB manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    summary_df = pd.read_csv(summary_path, keep_default_na=False)
    return {
        "manifest": manifest,
        "summary_df": summary_df,
        "output_files": manifest["output_files"],
    }


def load_topic_transactions(
    csv_path: Path | str,
    nrows: int | None = None,
    parse_items: bool = True,
) -> pd.DataFrame:
    # Loads a single topic transactional CSV safely (even with wide itemsets) into a DataFrame.
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Topic transactional CSV not found: {path}")

    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or len(reader.fieldnames) < 5:
            raise ValueError(f"Unexpected transactional CSV header in {path}")
        item_col = reader.fieldnames[4]
        for idx, row in enumerate(reader):
            if nrows is not None and idx >= nrows:
                break
            items_val = json.loads(row[item_col]) if parse_items else row[item_col]
            rows.append(
                {
                    "tid": row["tid"],
                    "keyword": row["keyword"],
                    "year": int(row["year"]),
                    "num_items": int(row["num_items"]),
                    item_col: items_val,
                }
            )
    return pd.DataFrame(rows)


def preview_topic_transactions(
    csv_path: Path | str,
    nrows: int = 5,
    max_items_preview: int = 5,
) -> pd.DataFrame:
    # Returns a compact preview DataFrame showing top (keyword, year) TIDs and truncated item samples.
    df = load_topic_transactions(csv_path, nrows=nrows, parse_items=True)
    if df.empty:
        return df

    item_col = df.columns[4]

    def _format_preview(items: list[str]) -> str:
        # Formats an item list as a short readable string with an overflow count.
        shown = ", ".join(items[:max_items_preview])
        extra = len(items) - max_items_preview
        return f"[{shown}, ... (+{extra:,} lainnya)]" if extra > 0 else f"[{shown}]"

    return pd.DataFrame(
        {
            "tid": df["tid"],
            "keyword": df["keyword"],
            "year": df["year"],
            "num_items": df["num_items"],
            f"{item_col}_sample": df[item_col].map(_format_preview),
        }
    )
