"""
Explore the DBLP XML dump prior to preprocessing (`data_exploration.py`).

Supports:
- Full-dump exploration across all DBLP record types and fields (`explore_dump`,
  `load_exploration`, `snippets_by_type`, `field_matrix`), capped to a year
  window (default 2015-2025) and keeping only the first 3 (head) and last 3
  (tail) records per record type in memory (`records_snippets.csv`).
- Visualizing total record counts and attribute/field coverage across all record
  types or for a single record type (`plot_record_type_counts`,
  `plot_attribute_coverage`).
"""

from __future__ import annotations

import gzip
import html.entities
import json
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict, deque
from datetime import date
from pathlib import Path
from typing import BinaryIO, Iterator

import pandas as pd

ENTITY = re.compile(rb"&([A-Za-z][A-Za-z0-9]+);")
YEAR = re.compile(r"\d{4}")
DEFAULT_MIN_YEAR, DEFAULT_MAX_YEAR = 2015, 2025

RECORD_COLUMNS = (
    "record_type",
    "record_key",
    "key_prefix",
    "mdate",
    "publtype",
    "title",
    "year",
    "month",
    "authors",
    "author_count",
    "author_orcids",
    "editors",
    "booktitle",
    "journal",
    "venue",
    "crossref",
    "volume",
    "number",
    "pages",
    "publisher",
    "series",
    "school",
    "isbn",
    "ee",
    "url",
    "note",
    "extra_fields",
)
SNIPPET_COLUMNS = ("record_type", "snippet_position", *RECORD_COLUMNS[1:])
SCALAR_TAGS = (
    "title",
    "year",
    "month",
    "booktitle",
    "journal",
    "crossref",
    "volume",
    "number",
    "pages",
    "publisher",
    "series",
    "school",
)
LIST_TAGS = ("isbn", "ee", "url", "note")
_KNOWN_RECORD_ATTRS = {"key", "mdate", "publtype"}
_SCALAR_TAG_SET = set(SCALAR_TAGS)
_LIST_TAG_SET = set(LIST_TAGS)


def normalize(value: str | None) -> str:
    # Cleans text by applying Unicode NFKC normalization and collapsing repeated whitespace.
    """NFKC-normalize and collapse whitespace."""
    return " ".join(unicodedata.normalize("NFKC", value or "").split())


def element_text(element: ET.Element | None) -> str:
    # Extracts all text inside an XML element, including text inside nested tags like <i>.
    """Extract and normalize all text inside an XML element, including nested tags."""
    if element is None:
        return ""
    return normalize("".join(element.itertext()))


def _require_source(source: Path | str) -> Path:
    # Validates that the source DBLP dump path exists as a file and returns it as a Path.
    source_path = Path(source)
    if not source_path.is_file():
        raise FileNotFoundError(f"DBLP XML dump not found: {source_path}")
    return source_path


def _key_prefix(record_key: str, default: str = "") -> str:
    # Extracts the top-level prefix (e.g. 'conf', 'journals') from a DBLP record key.
    if not record_key:
        return default
    return record_key.split("/", 1)[0] if "/" in record_key else record_key


def _entity(match: re.Match[bytes]) -> bytes:
    # Converts a single HTML/DBLP named entity (e.g. &auml;) into numeric XML character references.
    text = html.entities.html5.get(match.group(1).decode("ascii") + ";")
    return match.group(0) if text is None else "".join(f"&#{ord(c)};" for c in text).encode()


def entity_chunks(raw: BinaryIO) -> Iterator[bytes]:
    # Streams raw XML bytes in 1 MB chunks while rewriting named entities safely across chunk boundaries.
    """Yield the dump with DBLP's named entities rewritten as numeric XML refs."""
    pending = b""
    while chunk := raw.read(1 << 20):
        data = pending + chunk
        cut = data.rfind(b"&")
        if cut != -1 and b";" not in data[cut:]:
            pending, data = data[cut:], data[:cut]
        else:
            pending = b""
        yield ENTITY.sub(_entity, data)
    if pending:
        yield ENTITY.sub(_entity, pending)


class EntityStream:
    # Wraps entity_chunks() in a file-like stream object so ElementTree.iterparse can read it.
    """Minimal file-like adapter so ElementTree can parse entity_chunks()."""

    def __init__(self, raw: BinaryIO) -> None:
        # Initializes the buffered byte-stream adapter around entity_chunks().
        self._chunks = entity_chunks(raw)
        self._buffer = b""

    def read(self, size: int = -1) -> bytes:
        # Provides a file-like read(size) interface so ElementTree.iterparse can consume entity_chunks().
        if size < 0:
            self._buffer += b"".join(self._chunks)
            data, self._buffer = self._buffer, b""
            return data
        while len(self._buffer) < size:
            try:
                self._buffer += next(self._chunks)
            except StopIteration:
                break
        data, self._buffer = self._buffer[:size], self._buffer[size:]
        return data


def iter_dblp_elements(
    source: Path | str,
    max_records: int | None = None,
) -> Iterator[ET.Element]:
    # Streams top-level DBLP record elements one by one in O(1) memory from .xml or .xml.gz.
    """Stream direct child record elements of <dblp> in O(1) memory."""
    source_path = _require_source(source)
    if max_records is not None and max_records <= 0:
        return

    raw = (
        gzip.open(source_path, "rb")
        if source_path.suffix.lower() == ".gz"
        else source_path.open("rb")
    )
    with raw:
        root: ET.Element | None = None
        depth = 0
        yielded = 0
        for event, element in ET.iterparse(EntityStream(raw), events=("start", "end")):
            if event == "start":
                depth += 1
                if depth == 1 and root is None:
                    root = element
                continue

            is_record = depth == 2
            depth -= 1
            if not is_record:
                continue

            yield element
            element.clear()
            if root is not None:
                root.clear()

            yielded += 1
            if max_records is not None and yielded >= max_records:
                break


def extract_record_dict(element: ET.Element) -> dict[str, object]:
    # Converts one XML record element into a flat dict of standardized columns plus extra_fields JSON.
    """Convert a DBLP XML record element into a flat dictionary matching RECORD_COLUMNS."""
    record_type = element.tag
    record_key = normalize(element.get("key"))
    key_prefix = _key_prefix(record_key)
    mdate = normalize(element.get("mdate"))
    publtype = normalize(element.get("publtype"))

    extra: dict[str, object] = {}
    for attr_name, attr_val in element.attrib.items():
        if attr_name not in _KNOWN_RECORD_ATTRS:
            extra[f"@{attr_name}"] = normalize(attr_val)

    authors_list: list[str] = []
    author_orcids: dict[str, str] = {}
    editors_list: list[str] = []
    scalar_values: dict[str, list[str]] = defaultdict(list)
    list_values: dict[str, list[str]] = defaultdict(list)
    extra_lists: dict[str, list[object]] = defaultdict(list)

    for child in element:
        tag = child.tag
        text = element_text(child)

        if tag == "author":
            if text:
                authors_list.append(text)
                if orcid := normalize(child.get("orcid")):
                    author_orcids[text] = orcid
        elif tag == "editor":
            if text:
                editors_list.append(text)
        elif tag in _SCALAR_TAG_SET:
            if text:
                scalar_values[tag].append(text)
        elif tag in _LIST_TAG_SET:
            if tag == "note":
                note_type = normalize(child.get("type"))
                val = f"[{note_type}] {text}" if (note_type and text) else text
            else:
                val = text
            if val:
                list_values[tag].append(val)
        else:
            if child.attrib:
                clean_attrs = {k: normalize(v) for k, v in child.attrib.items()}
                val_obj: object = {"text": text, **clean_attrs} if text else clean_attrs
            else:
                val_obj = text
            if val_obj:
                extra_lists[tag].append(val_obj)

    scalar_out = {
        tag: (
            ""
            if not (vals := scalar_values.get(tag))
            else (vals[0] if len(vals) == 1 else " | ".join(vals))
        )
        for tag in SCALAR_TAGS
    }

    for tag, vals in extra_lists.items():
        extra[tag] = vals[0] if len(vals) == 1 else vals

    return {
        "record_type": record_type,
        "record_key": record_key,
        "key_prefix": key_prefix,
        "mdate": mdate,
        "publtype": publtype,
        "title": scalar_out["title"],
        "year": scalar_out["year"],
        "month": scalar_out["month"],
        "authors": json.dumps(authors_list, ensure_ascii=False),
        "author_count": len(authors_list),
        "author_orcids": json.dumps(author_orcids, ensure_ascii=False) if author_orcids else "",
        "editors": json.dumps(editors_list, ensure_ascii=False) if editors_list else "",
        "booktitle": scalar_out["booktitle"],
        "journal": scalar_out["journal"],
        "venue": scalar_out["booktitle"] or scalar_out["journal"],
        "crossref": scalar_out["crossref"],
        "volume": scalar_out["volume"],
        "number": scalar_out["number"],
        "pages": scalar_out["pages"],
        "publisher": scalar_out["publisher"],
        "series": scalar_out["series"],
        "school": scalar_out["school"],
        "isbn": json.dumps(list_values["isbn"], ensure_ascii=False) if list_values["isbn"] else "",
        "ee": json.dumps(list_values["ee"], ensure_ascii=False) if list_values["ee"] else "",
        "url": json.dumps(list_values["url"], ensure_ascii=False) if list_values["url"] else "",
        "note": json.dumps(list_values["note"], ensure_ascii=False) if list_values["note"] else "",
        "extra_fields": json.dumps(extra, ensure_ascii=False) if extra else "",
    }


def _pct(part: int, whole: int, digits: int = 2) -> float:
    # Computes a rounded percentage (part / whole * 100), returning 0.0 when whole is 0.
    return round(100.0 * part / whole, digits) if whole else 0.0


def _field_kind(field: str) -> str:
    # Classifies a field name as an XML attribute (@...), author attribute (author@orcid), or child element.
    if field.startswith("@"):
        return "attribute"
    if field == "author@orcid":
        return "author_attribute"
    return "element"


def explore_dump(
    source: Path | str,
    output_dir: Path | str,
    retrieved_date: str | None = None,
    head_per_type: int = 3,
    tail_per_type: int = 3,
    min_year: int | None = DEFAULT_MIN_YEAR,
    max_year: int | None = DEFAULT_MAX_YEAR,
    include_undated: bool = True,
    max_records: int | None = None,
    progress_every: int | None = 500_000,
) -> dict[str, object]:
    # Scans the dump (capped to min_year..max_year) to compute stats and collect head + tail snippets per record_type.
    """Stream the DBLP XML dump and build year-capped stats + head/tail snippet DataFrames."""
    source_path = _require_source(source)
    if retrieved_date:
        try:
            date.fromisoformat(retrieved_date)
        except ValueError as error:
            raise ValueError("retrieved_date must use YYYY-MM-DD format") from error
    if head_per_type < 0 or tail_per_type < 0:
        raise ValueError("head_per_type and tail_per_type must be >= 0")
    if min_year is not None and max_year is not None and min_year > max_year:
        raise ValueError("min_year must be <= max_year")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    print(f"Exploring {source_path.name} ...", file=sys.stderr, flush=True)

    type_counts: Counter[str] = Counter()
    key_prefixes: dict[str, Counter[str]] = defaultdict(Counter)
    field_record_counts: dict[str, Counter[str]] = defaultdict(Counter)
    field_total_counts: dict[str, Counter[str]] = defaultdict(Counter)
    field_examples: dict[tuple[str, str], str] = {}
    min_years: dict[str, int] = {}
    max_years: dict[str, int] = {}
    invalid_year_by_type: Counter[str] = Counter()
    type_multi_author: Counter[str] = Counter()
    heads: dict[str, list[dict[str, object]]] = defaultdict(list)
    tail_raw: dict[str, deque[str]] = defaultdict(lambda: deque(maxlen=tail_per_type))

    total_scanned = 0
    total_records = 0
    skipped_out_of_year_range = 0

    for element in iter_dblp_elements(source_path, max_records=max_records):
        rtype = element.tag
        total_scanned += 1
        if progress_every and total_scanned % progress_every == 0:
            print(
                f"  scanned: {total_scanned:,} | kept: {total_records:,}",
                file=sys.stderr,
                flush=True,
            )

        year_el = element.find("year")
        year_val = element_text(year_el) if year_el is not None else ""
        year_num: int | None = None
        if year_val:
            if YEAR.fullmatch(year_val):
                year_num = int(year_val)
                if (min_year is not None and year_num < min_year) or (
                    max_year is not None and year_num > max_year
                ):
                    skipped_out_of_year_range += 1
                    continue
            else:
                invalid_year_by_type[rtype] += 1
                if min_year is not None or max_year is not None:
                    skipped_out_of_year_range += 1
                    continue
        elif (min_year is not None or max_year is not None) and not include_undated:
            skipped_out_of_year_range += 1
            continue

        total_records += 1
        type_counts[rtype] += 1

        prefix = _key_prefix(normalize(element.get("key")), default="(missing)")
        key_prefixes[rtype][prefix] += 1

        for attr_name, attr_val in element.attrib.items():
            fkey = f"@{attr_name}"
            field_record_counts[rtype][fkey] += 1
            field_total_counts[rtype][fkey] += 1
            if (rtype, fkey) not in field_examples:
                if ex := normalize(attr_val):
                    field_examples[(rtype, fkey)] = ex[:160]

        seen_tags: set[str] = set()
        author_count = 0
        has_orcid = False

        for child in element:
            tag = child.tag
            field_total_counts[rtype][tag] += 1
            if tag not in seen_tags:
                seen_tags.add(tag)
                field_record_counts[rtype][tag] += 1

            if (rtype, tag) not in field_examples:
                ex = element_text(child)
                if not ex and child.attrib:
                    ex = json.dumps({k: normalize(v) for k, v in child.attrib.items()}, ensure_ascii=False)
                if ex:
                    field_examples[(rtype, tag)] = ex[:160]

            if tag == "author":
                author_count += 1
                if orcid := normalize(child.get("orcid")):
                    has_orcid = True
                    field_total_counts[rtype]["author@orcid"] += 1
                    if (rtype, "author@orcid") not in field_examples:
                        field_examples[(rtype, "author@orcid")] = orcid[:160]

        if has_orcid:
            field_record_counts[rtype]["author@orcid"] += 1
        if author_count >= 2:
            type_multi_author[rtype] += 1
        if year_num is not None:
            if rtype not in min_years or year_num < min_years[rtype]:
                min_years[rtype] = year_num
            if rtype not in max_years or year_num > max_years[rtype]:
                max_years[rtype] = year_num

        if head_per_type > 0 and len(heads[rtype]) < head_per_type:
            row = extract_record_dict(element)
            row["snippet_position"] = "head"
            heads[rtype].append(row)
        elif tail_per_type > 0:
            tail_raw[rtype].append(ET.tostring(element, encoding="unicode"))

    sorted_types = sorted(type_counts.items(), key=lambda item: (-item[1], item[0]))

    record_type_rows: list[dict[str, object]] = []
    for rtype, count in sorted_types:
        rec_counts = field_record_counts[rtype]
        element_fields = [
            (field, cnt)
            for field, cnt in rec_counts.items()
            if _field_kind(field) == "element"
        ]
        element_fields.sort(key=lambda item: (-item[1], item[0]))

        record_type_rows.append(
            {
                "record_type": rtype,
                "count": count,
                "pct_total": _pct(count, total_records, digits=4),
                "min_year": min_years.get(rtype, pd.NA),
                "max_year": max_years.get(rtype, pd.NA),
                "pct_with_title": _pct(rec_counts.get("title", 0), count),
                "pct_with_author": _pct(rec_counts.get("author", 0), count),
                "pct_with_editor": _pct(rec_counts.get("editor", 0), count),
                "pct_with_year": _pct(rec_counts.get("year", 0), count),
                "pct_with_booktitle": _pct(rec_counts.get("booktitle", 0), count),
                "pct_with_journal": _pct(rec_counts.get("journal", 0), count),
                "pct_with_crossref": _pct(rec_counts.get("crossref", 0), count),
                "pct_with_orcid": _pct(rec_counts.get("author@orcid", 0), count),
                "pct_multi_author": _pct(type_multi_author.get(rtype, 0), count),
                "top_key_prefixes": ", ".join(
                    f"{p} ({c:,})" for p, c in key_prefixes[rtype].most_common(5)
                ),
                "distinct_child_tags": len(element_fields),
                "common_fields": ", ".join(
                    f"{field} ({_pct(cnt, count, digits=1)}%)"
                    for field, cnt in element_fields[:10]
                ),
            }
        )

    if record_type_rows:
        record_types_df = pd.DataFrame(record_type_rows)
        record_types_df["min_year"] = record_types_df["min_year"].astype("Int64")
        record_types_df["max_year"] = record_types_df["max_year"].astype("Int64")
    else:
        record_types_df = pd.DataFrame(
            columns=[
                "record_type",
                "count",
                "pct_total",
                "min_year",
                "max_year",
                "pct_with_title",
                "pct_with_author",
                "pct_with_editor",
                "pct_with_year",
                "pct_with_booktitle",
                "pct_with_journal",
                "pct_with_crossref",
                "pct_with_orcid",
                "pct_multi_author",
                "top_key_prefixes",
                "distinct_child_tags",
                "common_fields",
            ]
        )

    field_rows: list[dict[str, object]] = []
    for rtype in sorted(type_counts):
        type_total = type_counts[rtype]
        items = sorted(
            field_record_counts[rtype].items(),
            key=lambda item: (-item[1], item[0]),
        )
        for field, rec_count in items:
            tot_count = field_total_counts[rtype][field]
            field_rows.append(
                {
                    "record_type": rtype,
                    "field": field,
                    "field_kind": _field_kind(field),
                    "record_count": rec_count,
                    "pct_of_type": _pct(rec_count, type_total, digits=4),
                    "total_occurrences": tot_count,
                    "avg_when_present": round(tot_count / rec_count, 4) if rec_count else 0.0,
                    "example_value": field_examples.get((rtype, field), ""),
                }
            )
    fields_df = (
        pd.DataFrame(field_rows)
        if field_rows
        else pd.DataFrame(
            columns=[
                "record_type",
                "field",
                "field_kind",
                "record_count",
                "pct_of_type",
                "total_occurrences",
                "avg_when_present",
                "example_value",
            ]
        )
    )

    snippet_rows: list[dict[str, object]] = []
    for rtype, _ in sorted_types:
        snippet_rows.extend(heads.get(rtype, []))
        for raw_xml in tail_raw.get(rtype, ()):
            row = extract_record_dict(ET.fromstring(raw_xml))
            row["snippet_position"] = "tail"
            snippet_rows.append(row)
    snippets_df = pd.DataFrame(snippet_rows, columns=list(SNIPPET_COLUMNS))

    record_types_df.to_csv(out_path / "record_type_summary.csv", index=False)
    fields_df.to_csv(out_path / "field_coverage_by_type.csv", index=False)
    snippets_df.to_csv(out_path / "records_snippets.csv", index=False)

    outputs = [
        "record_type_summary.csv",
        "field_coverage_by_type.csv",
        "records_snippets.csv",
    ]
    summary: dict[str, object] = {
        "dataset_source": "https://dblp.org/xml/",
        "source_file": source_path.name,
        "retrieval_date": retrieved_date,
        "total_scanned": total_scanned,
        "total_records": total_records,
        "skipped_out_of_year_range": skipped_out_of_year_range,
        "min_year": min_year,
        "max_year": max_year,
        "include_undated": include_undated,
        "max_records": max_records,
        "head_per_type": head_per_type,
        "tail_per_type": tail_per_type,
        "record_type_counts": dict(sorted(type_counts.items())),
        "invalid_year_counts": dict(sorted(invalid_year_by_type.items())),
        "outputs": outputs,
    }
    (out_path / "exploration_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return {
        "summary": summary,
        "record_types_df": record_types_df,
        "fields_df": fields_df,
        "snippets_df": snippets_df,
    }


def load_exploration(output_dir: Path | str) -> dict[str, object]:
    # Reloads saved exploration CSVs and JSON metadata from disk back into DataFrames.
    """Load saved exploration outputs back into DataFrames and summary metadata."""
    out_path = Path(output_dir)
    summary_path = out_path / "exploration_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Exploration summary not found: {summary_path}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    record_types_df = pd.read_csv(
        out_path / "record_type_summary.csv",
        dtype={"min_year": "Int64", "max_year": "Int64"},
    )
    for col in ("top_key_prefixes", "common_fields"):
        if col in record_types_df.columns:
            record_types_df[col] = record_types_df[col].fillna("")

    fields_df = pd.read_csv(out_path / "field_coverage_by_type.csv", keep_default_na=False)
    snippets_df = pd.read_csv(
        out_path / "records_snippets.csv",
        low_memory=False,
        keep_default_na=False,
    )

    return {
        "summary": summary,
        "record_types_df": record_types_df,
        "fields_df": fields_df,
        "snippets_df": snippets_df,
    }


def snippets_by_type(
    snippets_df: pd.DataFrame,
    record_type: str,
    drop_empty_cols: bool = True,
) -> pd.DataFrame:
    # Filters snippets_df (head + tail) to a single record_type and optionally drops completely empty columns.
    """Return the head/tail snippet rows for a single record_type, optionally hiding empty columns."""
    subset = snippets_df[snippets_df["record_type"] == record_type].reset_index(drop=True)
    if not drop_empty_cols or subset.empty:
        return subset

    keep_cols: list[str] = []
    for col in subset.columns:
        if col in {"record_type", "snippet_position", "record_key"}:
            keep_cols.append(col)
            continue
        series = subset[col]
        has_value = series.map(
            lambda val: False if pd.isna(val) else val not in ("", "[]")
        ).any()
        if has_value:
            keep_cols.append(col)
    return subset[keep_cols]


def field_matrix(
    fields_df: pd.DataFrame,
    metric: str = "pct_of_type",
    include_attributes: bool = True,
) -> pd.DataFrame:
    # Pivots fields_df into a field x record_type table for side-by-side comparison.
    """Pivot field coverage into a field x record_type comparison DataFrame."""
    if metric not in fields_df.columns:
        raise ValueError(f"Unknown metric column: {metric}")

    df = fields_df if include_attributes else fields_df[fields_df["field_kind"] == "element"]
    if df.empty:
        return pd.DataFrame()

    matrix = df.pivot(index="field", columns="record_type", values=metric).fillna(0.0)
    order = (
        matrix.assign(_mean=matrix.mean(axis=1))
        .sort_values(by="_mean", ascending=False, kind="mergesort")
        .index
    )
    matrix = matrix.loc[order]
    matrix.columns.name = "record_type"
    return matrix


def plot_record_type_counts(
    record_types_df: pd.DataFrame,
    log_scale: bool = False,
    figsize: tuple[float, float] = (10, 5),
    ax=None,
):
    # Plots a horizontal bar chart of total record counts and percentages for each record_type.
    """Plot total record counts and share of dump for each DBLP record_type."""
    import matplotlib.pyplot as plt

    if record_types_df.empty:
        raise ValueError("record_types_df is empty")

    df = record_types_df.sort_values(by="count", ascending=True).reset_index(drop=True)
    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    bars = ax.barh(df["record_type"], df["count"], color="#2b6cb0")
    if log_scale:
        ax.set_xscale("log")

    max_count = float(df["count"].max())
    if max_count > 0:
        ax.set_xlim(right=max_count * (4.5 if log_scale else 1.28))

    for bar, (_, row) in zip(bars, df.iterrows()):
        count = int(row["count"])
        pct = float(row["pct_total"])
        y = bar.get_y() + bar.get_height() / 2.0
        ax.text(
            bar.get_width(),
            y,
            f" {count:,} ({pct:.2f}%)",
            va="center",
            ha="left",
            fontsize=9,
        )

    ax.set_xlabel("Total Records" + (" (log scale)" if log_scale else ""))
    ax.set_ylabel("Record Type")
    ax.set_title("DBLP Record Counts by Record Type")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    if created_fig:
        fig.tight_layout()
    return fig, ax


def plot_attribute_coverage(
    fields_df: pd.DataFrame,
    record_type: str | None = None,
    include_attributes: bool = True,
    metric: str = "pct_of_type",
    min_pct: float = 0.0,
    top_n: int | None = None,
    figsize: tuple[float, float] | None = None,
    ax=None,
):
    # Visualizes attribute/child-tag coverage as a cross-type heatmap or single-type bar chart.
    """Plot attribute and field coverage across all record types or for one record_type."""
    import matplotlib.pyplot as plt

    if record_type is not None:
        df = fields_df[fields_df["record_type"] == record_type]
        if not include_attributes:
            df = df[df["field_kind"] == "element"]
        if min_pct > 0:
            df = df[df["pct_of_type"] >= min_pct]
        if df.empty:
            raise ValueError(f"No fields found for record_type='{record_type}'")

        limit = 20 if top_n is None else top_n
        df = (
            df.sort_values(by=["pct_of_type", "field"], ascending=[False, True])
            .head(limit)
            .iloc[::-1]
            .reset_index(drop=True)
        )

        created_fig = ax is None
        if created_fig:
            fig, ax = plt.subplots(figsize=figsize or (10, max(4.5, 0.38 * len(df) + 1.8)))
        else:
            fig = ax.figure

        colors = ["#805ad5" if kind != "element" else "#2b6cb0" for kind in df["field_kind"]]
        bars = ax.barh(df["field"], df["pct_of_type"], color=colors)
        ax.set_xlim(0, 122)

        for bar, (_, row) in zip(bars, df.iterrows()):
            pct = float(row["pct_of_type"])
            rec_count = int(row["record_count"])
            y = bar.get_y() + bar.get_height() / 2.0
            ax.text(
                bar.get_width(),
                y,
                f" {pct:.1f}% ({rec_count:,})",
                va="center",
                ha="left",
                fontsize=8.5,
            )

        ax.set_xlabel("Coverage (% of records)")
        ax.set_ylabel("Attribute / Child Tag")
        ax.set_title(f"Attribute & Field Coverage for '{record_type}'")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        if created_fig:
            fig.tight_layout()
        return fig, ax

    matrix = field_matrix(fields_df, metric=metric, include_attributes=include_attributes)
    if matrix.empty:
        raise ValueError("No fields available to plot")

    if min_pct > 0:
        matrix = matrix[matrix.max(axis=1) >= min_pct]
    if top_n is not None:
        matrix = matrix.head(top_n)
    if matrix.empty:
        raise ValueError("No fields remain after filtering")

    if figsize is None:
        figsize = (
            max(8.0, 1.15 * matrix.shape[1] + 2.5),
            max(5.0, 0.42 * matrix.shape[0] + 2.0),
        )

    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    values = matrix.to_numpy(dtype=float)
    vmax = 100.0 if metric == "pct_of_type" else (float(values.max()) or 1.0)
    im = ax.imshow(values, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=vmax)

    ax.set_xticks(range(matrix.shape[1]))
    ax.set_xticklabels(matrix.columns, rotation=35, ha="right")
    ax.set_yticks(range(matrix.shape[0]))
    ax.set_yticklabels(matrix.index)

    threshold = vmax * 0.55
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = values[i, j]
            if val <= 0:
                label = ""
            elif metric == "pct_of_type":
                label = f"{val:.1f}%"
            elif val >= 1000:
                label = f"{val:,.0f}"
            else:
                label = f"{val:.1f}"
            if label:
                color = "white" if val > threshold else "#1a202c"
                ax.text(j, i, label, ha="center", va="center", color=color, fontsize=8)

    cbar_label = "% of Records" if metric == "pct_of_type" else metric
    fig.colorbar(im, ax=ax, label=cbar_label)
    ax.set_title(f"DBLP Attribute & Field Coverage by Record Type ({metric})")
    ax.set_xlabel("Record Type")
    ax.set_ylabel("Attribute / Child Tag")
    if created_fig:
        fig.tight_layout()
    return fig, ax
