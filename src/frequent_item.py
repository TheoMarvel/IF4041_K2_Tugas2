"""
Frequent Itemset Mining for Ide Bisnis 1 & 2 (`frequent_item.py`).

Implements separate `AprioriMiner` and `FPGrowthMiner` classes with L1
pre-pruning (minimum item occurrences >= 3 and `min_support`) and configurable
`max_len`. Association rule generation is intentionally handled separately.
"""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from itertools import combinations
from pathlib import Path

import pandas as pd

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


def _clean_items(raw: object) -> frozenset[str]:
    # Parses a JSON string or collection of items into a deduplicated frozenset of interned strings.
    if isinstance(raw, str):
        raw = json.loads(raw) if raw.strip() else ()
    if not isinstance(raw, Iterable):
        return frozenset()
    cleaned: set[str] = set()
    for item in raw:
        if isinstance(item, str) and item:
            cleaned.add(sys.intern(item))
    return frozenset(cleaned)


def _load_transactions(
    source: object,
    item_col: str | None = None,
) -> tuple[list[frozenset[str]], int]:
    # Loads transactions from a transactional CSV path, DataFrame, or iterable of item collections.
    txs: list[frozenset[str]] = []

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Transactional CSV not found: {path}")
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                return [], 0
            col = item_col
            if col is None:
                for cand in ("authors", "conferences"):
                    if cand in reader.fieldnames:
                        col = cand
                        break
                else:
                    col = reader.fieldnames[-1]
            if col not in reader.fieldnames:
                raise KeyError(f"Column {col!r} not found in {path.name}: {reader.fieldnames}")
            for row in reader:
                tx = _clean_items(row[col])
                if tx:
                    txs.append(tx)
        return txs, len(txs)

    if isinstance(source, pd.DataFrame):
        if source.empty:
            return [], 0
        col = item_col
        if col is None:
            for cand in ("authors", "conferences"):
                if cand in source.columns:
                    col = cand
                    break
            else:
                col = str(source.columns[-1])
        if col not in source.columns:
            raise KeyError(f"Column {col!r} not found in DataFrame: {list(source.columns)}")
        for val in source[col]:
            tx = _clean_items(val)
            if tx:
                txs.append(tx)
        return txs, len(txs)

    if isinstance(source, Iterable):
        for val in source:
            tx = _clean_items(val)
            if tx:
                txs.append(tx)
        return txs, len(txs)

    raise TypeError("source must be a CSV path, DataFrame, or iterable of transactions")


def _preprune_l1(
    transactions: list[frozenset[str]],
    min_support: float,
    min_item_occurrences: int = 3,
) -> tuple[dict[str, int], list[frozenset[str]], int]:
    # Pre-prunes items below max(ceil(min_support * N), min_item_occurrences) before L1/mining.
    n_tx = len(transactions)
    if n_tx == 0:
        return {}, [], max(1, min_item_occurrences)

    min_count = max(math.ceil(min_support * n_tx), min_item_occurrences)
    raw_counts: Counter[str] = Counter()
    for tx in transactions:
        raw_counts.update(tx)

    l1_counts = {item: cnt for item, cnt in raw_counts.items() if cnt >= min_count}
    if not l1_counts:
        return {}, [], min_count

    l1_keys = frozenset(l1_counts)
    pruned_multi_txs: list[frozenset[str]] = []
    for tx in transactions:
        filtered = tx & l1_keys
        if len(filtered) >= 2:
            pruned_multi_txs.append(filtered)
    return l1_counts, pruned_multi_txs, min_count


def _format_itemsets_df(
    itemsets: dict[tuple[str, ...], int],
    n_transactions: int,
) -> pd.DataFrame:
    # Formats mined itemset counts into a sorted pandas DataFrame with support values.
    if not itemsets or n_transactions <= 0:
        return pd.DataFrame(columns=["length", "itemset", "count", "support"])

    rows = [
        {
            "length": len(iset),
            "itemset": iset,
            "count": cnt,
            "support": round(cnt / n_transactions, 6),
        }
        for iset, cnt in itemsets.items()
    ]
    df = pd.DataFrame(rows)
    return df.sort_values(
        by=["length", "count", "itemset"],
        ascending=[True, False, True],
        kind="mergesort",
    ).reset_index(drop=True)


def _validate_miner_params(
    min_support: float,
    max_len: int,
    min_item_occurrences: int,
) -> None:
    # Validates shared min_support, max_len, and min_item_occurrences bounds for miners.
    if not 0.0 < min_support <= 1.0:
        raise ValueError("min_support must be in (0, 1]")
    if max_len < 1:
        raise ValueError("max_len must be >= 1")
    if min_item_occurrences < 1:
        raise ValueError("min_item_occurrences must be >= 1")


class AprioriMiner:
    # Mines frequent itemsets level-by-level using candidate generation and L1 pre-pruning.

    def __init__(
        self,
        min_support: float,
        max_len: int = 3,
        min_item_occurrences: int = 3,
    ) -> None:
        # Stores and validates Apriori thresholds (min_support, max_len, min_item_occurrences).
        _validate_miner_params(min_support, max_len, min_item_occurrences)
        self.min_support = float(min_support)
        self.max_len = int(max_len)
        self.min_item_occurrences = int(min_item_occurrences)

    @staticmethod
    def _generate_candidates(
        prev_frequent: list[tuple[str, ...]],
        k: int,
    ) -> list[tuple[str, ...]]:
        # Generates C_k via L_{k-1} prefix join and prunes candidates with infrequent subsets.
        prev_sorted = sorted(prev_frequent)
        prev_set = set(prev_sorted)
        candidates: list[tuple[str, ...]] = []
        n = len(prev_sorted)

        for i in range(n):
            left = prev_sorted[i]
            prefix = left[:-1]
            for j in range(i + 1, n):
                right = prev_sorted[j]
                if right[:-1] != prefix:
                    break
                cand = left + (right[-1],)
                if k <= 2 or all(
                    cand[:pos] + cand[pos + 1 :] in prev_set
                    for pos in range(k - 2)
                ):
                    candidates.append(cand)
        return candidates

    def fit(
        self,
        source: object,
        item_col: str | None = None,
    ) -> dict[str, object]:
        # Runs L1 pre-pruning and level-wise Apriori counting up to max_len.
        t0 = time.perf_counter()
        transactions, n_tx = _load_transactions(source, item_col=item_col)
        l1_counts, multi_txs, min_count = _preprune_l1(
            transactions,
            self.min_support,
            self.min_item_occurrences,
        )

        all_itemsets: dict[tuple[str, ...], int] = {
            (item,): cnt for item, cnt in l1_counts.items()
        }
        prev_frequent = [(item,) for item in sorted(l1_counts)]

        sorted_multi_txs = [tuple(sorted(tx)) for tx in multi_txs]
        k = 2
        while k <= self.max_len and len(prev_frequent) >= 2 and sorted_multi_txs:
            candidates = self._generate_candidates(prev_frequent, k)
            if not candidates:
                break

            active_items = frozenset(item for cand in candidates for item in cand)
            filtered_txs = [
                tuple(item for item in tx if item in active_items)
                for tx in sorted_multi_txs
            ]
            filtered_txs = [tx for tx in filtered_txs if len(tx) >= k]
            if not filtered_txs:
                break

            cand_counts: Counter[tuple[str, ...]] = Counter()
            cand_set = set(candidates)
            cand_fsets = [(cand, frozenset(cand)) for cand in candidates]
            n_cands = len(candidates)

            for tx in filtered_txs:
                if math.comb(len(tx), k) <= n_cands:
                    for comb in combinations(tx, k):
                        if comb in cand_set:
                            cand_counts[comb] += 1
                else:
                    tx_set = frozenset(tx)
                    for cand, cand_fs in cand_fsets:
                        if cand_fs.issubset(tx_set):
                            cand_counts[cand] += 1

            curr_frequent = [
                cand for cand, cnt in cand_counts.items() if cnt >= min_count
            ]
            if not curr_frequent:
                break

            for cand in curr_frequent:
                all_itemsets[cand] = cand_counts[cand]

            prev_frequent = curr_frequent
            sorted_multi_txs = filtered_txs
            k += 1

        runtime = round(time.perf_counter() - t0, 4)
        itemsets_df = _format_itemsets_df(all_itemsets, n_tx)
        return {
            "algorithm": "apriori",
            "min_support": self.min_support,
            "min_count": min_count,
            "min_item_occurrences": self.min_item_occurrences,
            "max_len": self.max_len,
            "n_transactions": n_tx,
            "l1_size": len(l1_counts),
            "n_itemsets": len(itemsets_df),
            "runtime_sec": runtime,
            "itemsets_df": itemsets_df,
        }


class _FPNode:
    # Represents a node in an FP-Tree with parent, children, and header-table sibling link.

    __slots__ = ("item", "count", "parent", "children", "link")

    def __init__(self, item: str | None, count: int, parent: _FPNode | None) -> None:
        # Initializes an FP-Tree node with an item label, initial count, and parent reference.
        self.item = item
        self.count = count
        self.parent = parent
        self.children: dict[str, _FPNode] = {}
        self.link: _FPNode | None = None


class FPGrowthMiner:
    # Mines frequent itemsets without candidate generation using an FP-Tree and L1 pre-pruning.

    def __init__(
        self,
        min_support: float,
        max_len: int = 3,
        min_item_occurrences: int = 3,
    ) -> None:
        # Stores and validates FP-Growth thresholds (min_support, max_len, min_item_occurrences).
        _validate_miner_params(min_support, max_len, min_item_occurrences)
        self.min_support = float(min_support)
        self.max_len = int(max_len)
        self.min_item_occurrences = int(min_item_occurrences)

    @staticmethod
    def _build_tree(
        weighted_txs: Sequence[tuple[Iterable[str], int]],
        min_count: int,
    ) -> tuple[_FPNode | None, dict[str, _FPNode | None], dict[str, int]]:
        # Builds an FP-Tree and header table from weighted transactions filtered by min_count.
        item_counts: Counter[str] = Counter()
        for items, weight in weighted_txs:
            for item in items:
                item_counts[item] += weight

        freq_counts = {item: cnt for item, cnt in item_counts.items() if cnt >= min_count}
        if not freq_counts:
            return None, {}, {}

        root = _FPNode(None, 1, None)
        header: dict[str, _FPNode | None] = {item: None for item in freq_counts}
        tails: dict[str, _FPNode | None] = {item: None for item in freq_counts}

        for items, weight in weighted_txs:
            ordered = sorted(
                (item for item in items if item in freq_counts),
                key=lambda item: (-freq_counts[item], item),
            )
            if not ordered:
                continue
            curr = root
            for item in ordered:
                child = curr.children.get(item)
                if child is None:
                    child = _FPNode(item, weight, curr)
                    curr.children[item] = child
                    if header[item] is None:
                        header[item] = child
                    else:
                        prev_tail = tails[item]
                        assert prev_tail is not None
                        prev_tail.link = child
                    tails[item] = child
                else:
                    child.count += weight
                curr = child

        return root, header, freq_counts

    def _mine_tree(
        self,
        header: dict[str, _FPNode | None],
        freq_counts: dict[str, int],
        prefix: tuple[str, ...],
        min_count: int,
        out_itemsets: dict[tuple[str, ...], int],
    ) -> None:
        # Recursively mines conditional FP-Trees bottom-up for itemsets up to self.max_len.
        sorted_items = sorted(freq_counts.items(), key=lambda kv: (kv[1], kv[0]))
        for item, support_cnt in sorted_items:
            new_prefix = tuple(sorted(prefix + (item,)))
            if len(new_prefix) >= 2:
                out_itemsets[new_prefix] = support_cnt

            if len(new_prefix) >= self.max_len:
                continue

            cond_txs: list[tuple[list[str], int]] = []
            node = header.get(item)
            while node is not None:
                path: list[str] = []
                parent = node.parent
                while parent is not None and parent.item is not None:
                    path.append(parent.item)
                    parent = parent.parent
                if path:
                    cond_txs.append((path, node.count))
                node = node.link

            if cond_txs:
                cond_root, cond_header, cond_counts = self._build_tree(cond_txs, min_count)
                if cond_root is not None and cond_header:
                    self._mine_tree(cond_header, cond_counts, new_prefix, min_count, out_itemsets)

    def fit(
        self,
        source: object,
        item_col: str | None = None,
    ) -> dict[str, object]:
        # Runs L1 pre-pruning and builds/mines the FP-Tree for frequent itemsets up to max_len.
        t0 = time.perf_counter()
        transactions, n_tx = _load_transactions(source, item_col=item_col)
        l1_counts, multi_txs, min_count = _preprune_l1(
            transactions,
            self.min_support,
            self.min_item_occurrences,
        )

        all_itemsets: dict[tuple[str, ...], int] = {
            (item,): cnt for item, cnt in l1_counts.items()
        }

        if self.max_len >= 2 and multi_txs:
            weighted_multi = [(tx, 1) for tx in multi_txs]
            root, header, freq_counts = self._build_tree(weighted_multi, min_count)
            if root is not None and header:
                self._mine_tree(header, freq_counts, (), min_count, all_itemsets)

        runtime = round(time.perf_counter() - t0, 4)
        itemsets_df = _format_itemsets_df(all_itemsets, n_tx)
        return {
            "algorithm": "fpgrowth",
            "min_support": self.min_support,
            "min_count": min_count,
            "min_item_occurrences": self.min_item_occurrences,
            "max_len": self.max_len,
            "n_transactions": n_tx,
            "l1_size": len(l1_counts),
            "n_itemsets": len(itemsets_df),
            "runtime_sec": runtime,
            "itemsets_df": itemsets_df,
        }


def mine_topics(
    topic_files: dict[str, str | Path],
    output_dir: Path | str,
    min_support: float,
    max_len: int = 3,
    min_item_occurrences: int = 3,
    algorithms: Sequence[str] = ("apriori", "fpgrowth"),
) -> dict[str, object]:
    # Runs AprioriMiner and/or FPGrowthMiner across all topic DBs and saves itemsets + summary.
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    miner_classes = {
        "apriori": AprioriMiner,
        "fpgrowth": FPGrowthMiner,
    }
    algos = tuple(a.lower() for a in algorithms)
    unknown = [a for a in algos if a not in miner_classes]
    if unknown:
        raise ValueError(f"Unknown algorithms requested: {unknown}")

    results: dict[str, dict[str, dict[str, object]]] = defaultdict(dict)
    output_files: dict[str, dict[str, str]] = defaultdict(dict)
    summary_rows: list[dict[str, object]] = []

    for topic, csv_path in topic_files.items():
        for algo in algos:
            miner = miner_classes[algo](
                min_support=min_support,
                max_len=max_len,
                min_item_occurrences=min_item_occurrences,
            )
            res = miner.fit(csv_path)
            df: pd.DataFrame = res["itemsets_df"]  # type: ignore[assignment]

            out_csv = out_path / f"fi_{algo}_{topic}.csv"
            export_df = df.copy()
            if not export_df.empty:
                export_df["itemset"] = export_df["itemset"].map(
                    lambda iset: json.dumps(list(iset), ensure_ascii=False)
                )
            export_df.to_csv(out_csv, index=False)

            results[topic][algo] = res
            output_files[topic][algo] = str(out_csv)

            len_counts = df["length"].value_counts().to_dict() if not df.empty else {}
            summary_rows.append(
                {
                    "topic": topic,
                    "algorithm": algo,
                    "n_transactions": res["n_transactions"],
                    "min_support": res["min_support"],
                    "min_count": res["min_count"],
                    "min_item_occurrences": res["min_item_occurrences"],
                    "max_len": res["max_len"],
                    "l1_size": res["l1_size"],
                    "total_itemsets": res["n_itemsets"],
                    "k1_itemsets": int(len_counts.get(1, 0)),
                    "k2_itemsets": int(len_counts.get(2, 0)),
                    "k3_plus_itemsets": sum(
                        int(cnt) for length, cnt in len_counts.items() if int(length) >= 3
                    ),
                    "runtime_sec": res["runtime_sec"],
                }
            )

    if "apriori" in algos and "fpgrowth" in algos:
        for topic in topic_files:
            df_ap = results[topic]["apriori"]["itemsets_df"]
            df_fp = results[topic]["fpgrowth"]["itemsets_df"]
            assert isinstance(df_ap, pd.DataFrame) and isinstance(df_fp, pd.DataFrame)
            if not df_ap.equals(df_fp):
                raise RuntimeError(
                    f"Mismatch between Apriori and FP-Growth itemsets on topic '{topic}'"
                )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_path / "fi_summary.csv", index=False)

    manifest: dict[str, object] = {
        "min_support": float(min_support),
        "max_len": int(max_len),
        "min_item_occurrences": int(min_item_occurrences),
        "algorithms": list(algos),
        "topics": list(topic_files.keys()),
        "output_files": dict(output_files),
    }
    (out_path / "fi_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return {
        "manifest": manifest,
        "summary_df": summary_df,
        "output_files": dict(output_files),
        "results": dict(results),
    }


def load_frequent_itemsets(csv_path: Path | str) -> pd.DataFrame:
    # Loads a saved frequent-itemset CSV and parses itemset JSON lists back into tuples.
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Frequent itemsets CSV not found: {path}")

    df = pd.read_csv(path, keep_default_na=False)
    if not df.empty:
        df["length"] = df["length"].astype(int)
        df["count"] = df["count"].astype(int)
        df["support"] = df["support"].astype(float)
        df["itemset"] = df["itemset"].map(
            lambda val: tuple(json.loads(val)) if isinstance(val, str) and val else ()
        )
    return df


def load_mining_results(output_dir: Path | str) -> dict[str, object]:
    # Reloads saved frequent-itemset manifest and summary DataFrame from disk.
    out_path = Path(output_dir)
    manifest_path = out_path / "fi_manifest.json"
    summary_path = out_path / "fi_summary.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Frequent itemset manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    summary_df = pd.read_csv(summary_path, keep_default_na=False)
    return {
        "manifest": manifest,
        "summary_df": summary_df,
        "output_files": manifest["output_files"],
    }
