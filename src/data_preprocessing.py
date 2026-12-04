"""
Preprocess the DBLP XML dump for Tugas 2 (`data_preprocessing.py`).

Produces two cleaned CSV datasets from the DBLP XML dump:
1. Ide Bisnis 1 (`ide_bisnis_1_authors.csv`): `inproceedings` + `article`
   records exploded into one row per author, with canonical author
   normalization and disambiguation via `www` (`homepages/...`) + `orcid`.
2. Ide Bisnis 2 (`ide_bisnis_2_conferences.csv`): `inproceedings` records only,
   kept at one row per title, with conference/venue normalization via
   `proceedings` / `record_key` slugs.

Both outputs preserve the original `title` and add normalized `keyword` and
`topic` columns (mapped via ACM CCS-style Computer Science topic classes).
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Iterator

import pandas as pd

from .data_exploration import (
    DEFAULT_MAX_YEAR,
    DEFAULT_MIN_YEAR,
    YEAR,
    _require_source,
    element_text,
    iter_dblp_elements,
    normalize,
)

ORCID_RE = re.compile(r"\b(\d{4}-\d{4}-\d{4}-\d{3}[\dX])\b")
NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
YEAR_TOKEN_RE = re.compile(r"\b(?:19|20)\d{2}\b")
ORDINAL_RE = re.compile(r"\b\d+(?:st|nd|rd|th)\b", re.IGNORECASE)
LEADING_PROCS_RE = re.compile(r"^proceedings\s+of\s+(?:the\s+)?", re.IGNORECASE)
NIPS_WORKSHOP_RE = re.compile(r"@nips\b", re.IGNORECASE)

KNOWN_VENUE_RENAMES: dict[str, str] = {
    "nips": "NeurIPS",
    "kdd": "KDD",
}

IDE_BISNIS_1_COLUMNS = (
    "record_key",
    "record_type",
    "title",
    "year",
    "author_id",
    "author_name",
    "author_raw",
    "author_orcid",
    "venue",
    "venue_raw",
    "proceedings_title",
    "keyword",
    "topic",
)
IDE_BISNIS_2_COLUMNS = (
    "record_key",
    "title",
    "year",
    "venue",
    "venue_raw",
    "venue_slug",
    "crossref",
    "proceedings_title",
    "authors",
    "author_ids",
    "keyword",
    "topic",
)
JSON_LIST_COLUMNS = ("keyword", "topic", "authors", "author_ids")

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "across", "after", "against", "all", "almost", "along",
        "also", "although", "always", "among", "an", "and", "another", "any", "are",
        "around", "as", "at", "be", "because", "been", "before", "being", "below",
        "between", "beyond", "both", "but", "by", "can", "could", "did", "do", "does",
        "doing", "done", "down", "during", "each", "either", "enough", "etc", "even",
        "every", "few", "for", "from", "further", "get", "had", "has", "have",
        "having", "he", "her", "here", "hers", "him", "his", "how", "however", "i",
        "if", "in", "into", "is", "it", "its", "just", "less", "let", "like", "made",
        "make", "many", "may", "me", "might", "more", "most", "much", "must", "my",
        "near", "neither", "no", "nor", "not", "now", "of", "off", "on", "once",
        "one", "only", "or", "other", "our", "out", "over", "own", "per", "perhaps",
        "same", "see", "several", "she", "should", "since", "so", "some", "such",
        "than", "that", "the", "their", "them", "then", "there", "these", "they",
        "this", "those", "though", "through", "to", "too", "toward", "towards",
        "under", "until", "up", "upon", "us", "use", "used", "using", "various",
        "very", "via", "was", "we", "well", "were", "what", "when", "where", "which",
        "while", "who", "whom", "whose", "why", "will", "with", "within", "without",
        "would", "you", "your",
        # Generic academic paper-title filler words
        "analysis", "application", "approach", "approaches", "automatic", "automated",
        "based", "case", "challenge", "challenges", "comparative", "comparison",
        "comprehensive", "design", "detection", "development", "dynamic", "effective",
        "efficient", "empirical", "enhanced", "enhancing", "evaluating", "evaluation",
        "experimental", "exploration", "exploring", "fast", "framework", "high",
        "hybrid", "impact", "improved", "improving", "integrated", "interactive",
        "investigation", "large", "level", "low", "method", "methods", "model",
        "modeling", "modelling", "models", "multi", "new", "novel", "overview",
        "paper", "performance", "perspective", "practical", "preliminary", "problem",
        "problems", "real", "research", "review", "robust", "scalable", "scale",
        "simple", "smart", "solution", "solutions", "strategy", "strategies",
        "study", "survey", "system", "systems", "technique", "techniques", "time",
        "tool", "tools", "two", "understanding", "unified",
    }
)

ACM_CCS_TOPICS: dict[str, tuple[str, ...]] = {
    "machine_learning": (
        "machine learning", "deep learning", "neural network", "convolutional neural network",
        "recurrent neural network", "graph neural network", "transformer", "attention mechanism",
        "self attention", "supervised learning", "unsupervised learning", "semi supervised learning",
        "self supervised learning", "reinforcement learning", "deep reinforcement learning",
        "transfer learning", "meta learning", "federated learning", "continual learning",
        "active learning", "few shot learning", "zero shot learning", "contrastive learning",
        "representation learning", "metric learning", "ensemble learning", "decision tree",
        "random forest", "gradient boosting", "support vector machine", "logistic regression",
        "linear regression", "naive bayes", "k nearest neighbor", "clustering", "k means",
        "dimensionality reduction", "principal component analysis", "autoencoder",
        "variational autoencoder", "generative adversarial network", "diffusion model",
        "generative model", "bayesian network", "markov decision process", "gaussian process",
        "kernel method", "feature selection", "feature extraction", "hyperparameter optimization",
        "gradient descent", "backpropagation", "anomaly detection", "classification",
        "regression", "foundation model", "graph learning", "neural architecture search",
    ),
    "computer_vision": (
        "computer vision", "image processing", "image classification", "image segmentation",
        "semantic segmentation", "instance segmentation", "panoptic segmentation",
        "object detection", "object tracking", "face recognition", "facial expression recognition",
        "pose estimation", "action recognition", "activity recognition", "video understanding",
        "video classification", "optical flow", "depth estimation", "stereo vision",
        "3d reconstruction", "point cloud", "scene understanding", "visual question answering",
        "image captioning", "image generation", "image synthesis", "image restoration",
        "super resolution", "image denoising", "image registration", "image retrieval",
        "medical image analysis", "remote sensing", "hyperspectral image", "sar image",
        "lidar", "visual localization", "simultaneous localization and mapping",
        "neural radiance field", "3d gaussian splatting", "vision transformer", "ocr",
        "optical character recognition", "person re identification", "gaze estimation",
    ),
    "natural_language_processing": (
        "natural language processing", "computational linguistics", "large language model",
        "language model", "pre trained language model", "text classification",
        "sentiment analysis", "emotion recognition", "named entity recognition",
        "relation extraction", "information extraction", "question answering",
        "machine translation", "neural machine translation", "text summarization",
        "text generation", "dialogue system", "conversational ai", "chatbot",
        "retrieval augmented generation", "topic modeling", "word embedding",
        "sentence embedding", "dependency parsing", "part of speech tagging",
        "coreference resolution", "semantic parsing", "speech recognition",
        "automatic speech recognition", "text to speech", "speaker recognition",
        "fake news detection", "hate speech detection", "prompt engineering",
        "instruction tuning", "in context learning", "hallucination", "corpus",
        "morphological analysis", "cross lingual", "multilingual", "document understanding",
    ),
    "artificial_intelligence": (
        "artificial intelligence", "knowledge representation", "knowledge graph",
        "ontology", "semantic web", "automated reasoning", "symbolic reasoning",
        "sat solver", "constraint satisfaction", "automated planning", "heuristic search",
        "a star search", "monte carlo tree search", "multi agent system", "game theory",
        "nash equilibrium", "mechanism design", "evolutionary computation", "genetic algorithm",
        "particle swarm optimization", "ant colony optimization", "fuzzy logic",
        "expert system", "causal inference", "causal discovery", "explainable ai",
        "interpretable ai", "fairness", "algorithmic fairness", "ai safety", "alignment",
        "bayesian inference", "probabilistic graphical model", "logic programming",
        "answer set programming", "decision making", "recommender system",
    ),
    "robotics_and_control": (
        "robotics", "robot", "autonomous vehicle", "autonomous driving", "self driving car",
        "unmanned aerial vehicle", "drone", "mobile robot", "manipulator", "robotic arm",
        "motion planning", "path planning", "trajectory planning", "trajectory optimization",
        "control system", "model predictive control", "pid control", "adaptive control",
        "optimal control", "robust control", "feedback control", "nonlinear control",
        "kinematics", "dynamics", "visual servoing", "grasp planning", "grasping",
        "humanoid robot", "swarm robotics", "soft robotics", "sensor fusion",
        "kalman filter", "navigation", "obstacle avoidance", "teleoperation",
        "legged locomotion", "quadruped", "exoskeleton",
    ),
    "data_mining_and_databases": (
        "data mining", "database", "relational database", "nosql", "graph database",
        "time series", "spatial data", "spatio temporal", "stream processing",
        "data stream", "query optimization", "query processing", "sql", "indexing",
        "data warehouse", "olap", "information retrieval", "search engine",
        "learning to rank", "collaborative filtering", "frequent itemset",
        "association rule", "pattern mining", "sequential pattern", "graph mining",
        "social network analysis", "community detection", "link prediction",
        "data cleaning", "entity resolution", "record linkage", "data integration",
        "data lake", "big data", "knowledge discovery", "outlier detection",
        "transaction processing", "concurrency control", "provenance",
    ),
    "security_and_privacy": (
        "security", "cybersecurity", "network security", "information security", "privacy",
        "differential privacy", "cryptography", "encryption", "homomorphic encryption",
        "attribute based encryption", "public key", "digital signature", "zero knowledge proof",
        "secure multi party computation", "authentication", "authorization", "access control",
        "intrusion detection", "malware detection", "ransomware", "vulnerability detection",
        "fuzzing", "penetration testing", "phishing", "botnet", "ddos",
        "adversarial attack", "adversarial robustness", "backdoor attack", "membership inference",
        "blockchain", "smart contract", "post quantum cryptography", "side channel attack",
        "hardware security", "trusted execution environment", "federated privacy",
        "federated security", "threat intelligence", "zero trust", "anonymity",
    ),
    "networks_and_communications": (
        "computer network", "wireless network", "sensor network", "wireless sensor network",
        "ad hoc network", "vehicular network", "vanet", "mobile network", "5g", "6g",
        "internet of things", "software defined networking", "network function virtualization",
        "routing protocol", "congestion control", "packet scheduling", "traffic engineering",
        "quality of service", "bandwidth allocation", "resource allocation", "mimo",
        "massive mimo", "ofdm", "beamforming", "channel estimation", "signal processing",
        "antenna", "rfid", "radar", "cognitive radio", "optical network",
        "satellite communication", "underwater communication", "bluetooth", "wifi",
        "tcp", "quic", "cellular network", "network slicing", "mec",
    ),
    "distributed_and_cloud_computing": (
        "distributed system", "distributed computing", "cloud computing", "edge computing",
        "fog computing", "serverless computing", "faas", "microservice", "container",
        "kubernetes", "docker", "virtualization", "virtual machine", "parallel computing",
        "high performance computing", "gpu computing", "cuda", "mpi", "mapreduce",
        "spark", "consensus protocol", "byzantine fault tolerance", "raft", "paxos",
        "fault tolerance", "load balancing", "task scheduling", "workflow scheduling",
        "peer to peer", "replication", "consistency", "data center", "green computing",
        "energy efficiency", "federated system", "stream computing",
    ),
    "software_engineering": (
        "software engineering", "software testing", "unit testing", "mutation testing",
        "automated program repair", "bug localization", "bug prediction", "defect prediction",
        "code generation", "code summarization", "code completion", "code search",
        "code clone", "code review", "static analysis", "dynamic analysis", "program analysis",
        "symbolic execution", "model checking", "formal verification", "program synthesis",
        "refactoring", "software architecture", "design pattern", "technical debt",
        "requirements engineering", "devops", "continuous integration", "agile",
        "software maintenance", "software quality", "compiler", "domain specific language",
        "type system", "api recommendation", "vulnerability repair", "software evolution",
    ),
    "human_computer_interaction": (
        "human computer interaction", "user experience", "user interface", "usability",
        "accessibility", "human factors", "human robot interaction", "human ai interaction",
        "crowdsourcing", "social computing", "computer supported cooperative work",
        "collaborative work", "data visualization", "information visualization",
        "visual analytics", "eye tracking", "gesture recognition", "touchscreen",
        "haptic", "wearable", "brain computer interface", "affective computing",
        "gamification", "educational technology", "e learning", "intelligent tutoring",
        "augmented reality", "virtual reality", "mixed reality", "extended reality",
        "user study", "assistive technology", "explainability",
    ),
    "theory_and_algorithms": (
        "algorithm", "approximation algorithm", "online algorithm", "randomized algorithm",
        "streaming algorithm", "parallel algorithm", "graph algorithm", "shortest path",
        "minimum spanning tree", "network flow", "matching", "graph coloring",
        "computational complexity", "np hard", "parameterized complexity", "fixed parameter",
        "computational geometry", "convex hull", "voronoi", "combinatorial optimization",
        "linear programming", "integer programming", "convex optimization", "submodular",
        "data structure", "hashing", "bloom filter", "automata", "formal language",
        "petri net", "temporal logic", "quantum computing", "quantum algorithm",
        "cryptographic protocol", "lower bound", "string matching", "suffix tree",
    ),
    "hardware_and_architecture": (
        "computer architecture", "microprocessor", "processor", "risc v", "fpga", "asic",
        "vlsi", "cmos", "digital circuit", "integrated circuit", "cache", "memory",
        "non volatile memory", "dram", "sram", "flash memory", "ssd", "storage system",
        "network on chip", "system on chip", "embedded system", "real time system",
        "cyber physical system", "hardware accelerator", "neural processing unit",
        "neuromorphic computing", "spiking neural network", "in memory computing",
        "low power design", "power consumption", "thermal management", "timing analysis",
        "electronic design automation", "fault tolerant hardware", "reconfigurable computing",
    ),
    "computer_graphics_and_multimedia": (
        "computer graphics", "rendering", "ray tracing", "path tracing", "physically based rendering",
        "mesh", "triangle mesh", "surface reconstruction", "geometric modeling",
        "shape analysis", "animation", "character animation", "physics simulation",
        "fluid simulation", "cloth simulation", "virtual environment", "3d modeling",
        "procedural generation", "texture synthesis", "shader", "audio processing",
        "music information retrieval", "video coding", "video compression", "image compression",
        "streaming media", "multimedia", "360 video", "holography", "light field",
        "colorization", "style transfer", "digital twin",
    ),
    "bioinformatics_and_health": (
        "bioinformatics", "computational biology", "genomics", "transcriptomics",
        "proteomics", "metagenomics", "single cell", "rna seq", "dna sequence",
        "sequence alignment", "gene expression", "protein structure", "protein folding",
        "molecular docking", "drug discovery", "drug design", "pharmacogenomics",
        "medical imaging", "radiology", "pathology", "histopathology", "mri", "ct scan",
        "ultrasound", "ecg", "eeg", "clinical decision support", "electronic health record",
        "precision medicine", "epidemiology", "covid 19", "healthcare", "telemedicine",
        "biomedical", "disease prediction", "survival analysis",
    ),
}

KEYWORD_SYNONYMS: dict[str, str] = {
    "ml": "machine learning",
    "dl": "deep learning",
    "rl": "reinforcement learning",
    "drl": "deep reinforcement learning",
    "ai": "artificial intelligence",
    "xai": "explainable ai",
    "cv": "computer vision",
    "nlp": "natural language processing",
    "llm": "large language model",
    "plm": "pre trained language model",
    "rag": "retrieval augmented generation",
    "nmt": "neural machine translation",
    "ner": "named entity recognition",
    "asr": "automatic speech recognition",
    "tts": "text to speech",
    "vqa": "visual question answering",
    "cnn": "convolutional neural network",
    "rnn": "recurrent neural network",
    "gnn": "graph neural network",
    "gan": "generative adversarial network",
    "vae": "variational autoencoder",
    "svm": "support vector machine",
    "pca": "principal component analysis",
    "mdp": "markov decision process",
    "nas": "neural architecture search",
    "vit": "vision transformer",
    "nerf": "neural radiance field",
    "slam": "simultaneous localization and mapping",
    "uav": "unmanned aerial vehicle",
    "mpc": "model predictive control",
    "hci": "human computer interaction",
    "hri": "human robot interaction",
    "cscw": "computer supported cooperative work",
    "ux": "user experience",
    "ui": "user interface",
    "ar": "augmented reality",
    "vr": "virtual reality",
    "mr": "mixed reality",
    "xr": "extended reality",
    "bci": "brain computer interface",
    "iot": "internet of things",
    "wsn": "wireless sensor network",
    "sdn": "software defined networking",
    "nfv": "network function virtualization",
    "qos": "quality of service",
    "hpc": "high performance computing",
    "vm": "virtual machine",
    "p2p": "peer to peer",
    "bft": "byzantine fault tolerance",
    "abe": "attribute based encryption",
    "zkp": "zero knowledge proof",
    "ids": "intrusion detection",
    "tee": "trusted execution environment",
    "noc": "network on chip",
    "soc": "system on chip",
    "cps": "cyber physical system",
    "snn": "spiking neural network",
    "eda": "electronic design automation",
    "nvm": "non volatile memory",
    "dsl": "domain specific language",
    "apr": "automated program repair",
    "ci": "continuous integration",
    "ehr": "electronic health record",
    "mir": "music information retrieval",
    "pbr": "physically based rendering",
    "sar": "sar image",
}


def match_key(value: str | None) -> str:
    # Produces a case-insensitive normalized key for comparing author or venue strings.
    return normalize(value).casefold()


def _digest(text: str) -> bytes:
    # Computes a compact 16-byte blake2b digest for memory-safe duplicate tracking.
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def fingerprint(title: str, year: int, venue: str, author_ids: list[str]) -> bytes:
    # Builds an order-independent digest over paper fields for duplicate detection.
    payload = json.dumps(
        [match_key(title), year, match_key(venue), sorted(set(author_ids))],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return _digest(payload)


def _singularize_token(token: str) -> str:
    # Applies lightweight deterministic singularization tailored to CS terminology.
    if len(token) <= 3 or not token.isalpha():
        return token
    if token.endswith(("ss", "us", "is", "os", "as", "ics")):
        return token
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith(("xes", "ches", "shes")):
        return token[:-2]
    if token.endswith("s"):
        return token[:-1]
    return token


def normalize_title_tokens(title: str) -> list[str]:
    # Normalizes, lowercases, strips punctuation, and singularizes tokens from a paper title.
    cleaned = NON_ALNUM_RE.sub(" ", normalize(title).casefold()).strip()
    if not cleaned:
        return []
    return [_singularize_token(tok) for tok in cleaned.split()]


def _normalize_phrase(phrase: str) -> str:
    # Normalizes an ACM CCS taxonomy phrase using the same tokenization rules as paper titles.
    return " ".join(normalize_title_tokens(phrase))


def _build_taxonomy_index() -> tuple[dict[str, tuple[str, ...]], dict[str, str], int]:
    # Precomputes phrase-to-topics and synonym-to-canonical-keyword lookup tables at import time.
    term_topics: dict[str, set[str]] = {}
    canonical_map: dict[str, str] = {}

    for topic, phrases in ACM_CCS_TOPICS.items():
        for phrase in phrases:
            norm_phrase = _normalize_phrase(phrase)
            if not norm_phrase:
                continue
            canonical_map[norm_phrase] = norm_phrase
            term_topics.setdefault(norm_phrase, set()).add(topic)

    for alias, target in KEYWORD_SYNONYMS.items():
        norm_alias = _normalize_phrase(alias)
        norm_target = _normalize_phrase(target)
        if norm_alias and norm_target in term_topics:
            canonical_map[norm_alias] = norm_target

    frozen_topics = {term: tuple(sorted(topics)) for term, topics in term_topics.items()}
    max_words = max((len(term.split()) for term in canonical_map), default=1)
    return frozen_topics, canonical_map, max_words


_TERM_TO_TOPICS, _CANONICAL_TERM, _MAX_TERM_WORDS = _build_taxonomy_index()


def extract_keywords_and_topics(
    title: str,
    include_extra_tokens: bool = False,
) -> tuple[list[str], list[str]]:
    # Extracts normalized keywords and ACM CCS topic labels from a paper title without modifying it.
    tokens = normalize_title_tokens(title)
    if not tokens:
        return [], ["other"]

    keywords: list[str] = []
    seen_kw: set[str] = set()
    topics_set: set[str] = set()
    covered = [False] * len(tokens)

    idx = 0
    n_tokens = len(tokens)
    while idx < n_tokens:
        matched_term = None
        matched_len = 0
        max_span = min(_MAX_TERM_WORDS, n_tokens - idx)
        for span in range(max_span, 0, -1):
            candidate = " ".join(tokens[idx : idx + span])
            if candidate in _CANONICAL_TERM:
                matched_term = _CANONICAL_TERM[candidate]
                matched_len = span
                break

        if matched_term is not None:
            if matched_term not in seen_kw:
                seen_kw.add(matched_term)
                keywords.append(matched_term)
            topics_set.update(_TERM_TO_TOPICS.get(matched_term, ()))
            for pos in range(idx, idx + matched_len):
                covered[pos] = True
            idx += matched_len
        else:
            idx += 1

    if include_extra_tokens or not keywords:
        for pos, tok in enumerate(tokens):
            if covered[pos] or len(tok) < 3 or tok.isdigit() or tok in STOPWORDS:
                continue
            if tok not in seen_kw:
                seen_kw.add(tok)
                keywords.append(tok)

    topics = sorted(topics_set) if topics_set else ["other"]
    return keywords, topics


def _extract_venue_slug(record_key: str, crossref: str = "") -> str:
    # Extracts the '<prefix>/<venue>' slug (e.g. 'conf/neurips') from crossref or record_key.
    ref = crossref or record_key
    parts = [part for part in ref.split("/") if part]
    if len(parts) >= 2:
        return f"{parts[0]}/{parts[1]}"
    return ref


def _is_workshop_venue(venue: str) -> bool:
    # Detects workshop/satellite venues so they are not merged into the parent main conference.
    lower = venue.casefold()
    return "@" in venue or "workshop" in lower


def _clean_venue_text(venue: str) -> str:
    # Normalizes whitespace, removes leading 'Proceedings of' and embedded year/ordinal clutter.
    text = normalize(venue)
    if not text:
        return ""
    cleaned = LEADING_PROCS_RE.sub("", text)
    cleaned = YEAR_TOKEN_RE.sub("", cleaned)
    cleaned = ORDINAL_RE.sub("", cleaned)
    cleaned = re.sub(r"\s*[,;:\-]+\s*$", "", cleaned)
    cleaned = " ".join(cleaned.split())
    return cleaned or text


def normalize_venue(
    raw_venue: str,
    record_type: str,
    venue_slug: str,
    slug_canonical_venue: dict[str, str],
) -> str:
    # Normalizes a conference or journal name and unifies renamed main conference venues via slug.
    cleaned = _clean_venue_text(raw_venue)
    if not cleaned:
        return ""

    if record_type == "inproceedings":
        if not _is_workshop_venue(cleaned) and venue_slug in slug_canonical_venue:
            canonical = slug_canonical_venue[venue_slug]
        else:
            canonical = cleaned

        renamed = KNOWN_VENUE_RENAMES.get(canonical.casefold())
        if renamed is not None:
            return renamed
        return NIPS_WORKSHOP_RE.sub("@NeurIPS", canonical)

    return cleaned


def build_lookup_tables(
    source: Path | str,
    max_records: int | None = None,
    progress_every: int | None = 1_000_000,
) -> dict[str, object]:
    # Pass 1: scans DBLP <www> homepages and <proceedings> to build author alias and venue lookup tables.
    source_path = _require_source(source)
    print(f"Pass 1: building author/venue lookup tables from {source_path.name} ...", file=sys.stderr, flush=True)

    alias_to_person: dict[str, tuple[str, str, str]] = {}
    primary_names: set[str] = set()
    orcid_to_person: dict[str, tuple[str, str]] = {}
    proceedings_titles: dict[str, str] = {}
    slug_best_year: dict[str, tuple[int, str]] = {}

    scanned = 0
    n_www_kept = 0
    n_proceedings = 0

    for element in iter_dblp_elements(source_path, max_records=max_records):
        scanned += 1
        if progress_every and scanned % progress_every == 0:
            print(
                f"  Pass 1 scanned: {scanned:,} | aliases: {len(alias_to_person):,} | proceedings: {n_proceedings:,}",
                file=sys.stderr,
                flush=True,
            )

        rtype = element.tag
        if rtype == "www":
            key = normalize(element.get("key"))
            if not key.startswith("homepages/") or element.get("publtype") == "disambiguation":
                continue

            names: list[str] = []
            orcids: list[str] = []
            for child in element:
                if child.tag == "author":
                    if name := element_text(child):
                        names.append(name)
                    if orcid := normalize(child.get("orcid")):
                        orcids.append(orcid)
                elif child.tag == "url":
                    if url_text := element_text(child):
                        if match := ORCID_RE.search(url_text):
                            orcids.append(match.group(1))

            if not names:
                continue

            primary_orcid = orcids[0] if orcids else ""
            if len(names) < 2 and not primary_orcid:
                continue

            canonical_name = names[0]
            n_www_kept += 1

            for orcid in orcids:
                orcid_to_person.setdefault(orcid, (canonical_name, key))

            for idx, name in enumerate(names):
                nkey = match_key(name)
                if not nkey:
                    continue
                if idx == 0:
                    primary_names.add(nkey)
                    alias_to_person[nkey] = (canonical_name, key, primary_orcid)
                elif nkey not in primary_names and nkey not in alias_to_person:
                    alias_to_person[nkey] = (canonical_name, key, primary_orcid)

        elif rtype == "proceedings":
            n_proceedings += 1
            key = normalize(element.get("key"))
            title = element_text(element.find("title"))
            booktitle = element_text(element.find("booktitle"))
            year_text = element_text(element.find("year"))

            if key and title:
                proceedings_titles[key] = title

            if key.startswith("conf/") and booktitle:
                cleaned_bt = _clean_venue_text(booktitle)
                cleaned_bt = KNOWN_VENUE_RENAMES.get(cleaned_bt.casefold(), cleaned_bt)
                if cleaned_bt and not _is_workshop_venue(cleaned_bt):
                    slug = _extract_venue_slug(key)
                    year_num = int(year_text) if YEAR.fullmatch(year_text) else 0
                    prev = slug_best_year.get(slug)
                    if prev is None or year_num > prev[0]:
                        slug_best_year[slug] = (year_num, cleaned_bt)

    slug_canonical_venue = {slug: venue for slug, (_, venue) in slug_best_year.items()}

    return {
        "alias_to_person": alias_to_person,
        "orcid_to_person": orcid_to_person,
        "proceedings_titles": proceedings_titles,
        "slug_canonical_venue": slug_canonical_venue,
        "stats": {
            "pass1_scanned": scanned,
            "www_homepages_indexed": n_www_kept,
            "author_aliases_mapped": len(alias_to_person),
            "orcids_mapped": len(orcid_to_person),
            "proceedings_indexed": len(proceedings_titles),
            "conference_slugs_mapped": len(slug_canonical_venue),
        },
    }


def resolve_author(
    raw_name: str,
    raw_orcid: str,
    alias_to_person: dict[str, tuple[str, str, str]],
    orcid_to_person: dict[str, tuple[str, str]],
) -> tuple[str, str, str]:
    # Resolves an author's canonical ID, canonical display name, and ORCID from lookup tables.
    homepage_key = ""
    resolved_orcid = raw_orcid
    canonical_name = raw_name

    if raw_orcid and raw_orcid in orcid_to_person:
        canonical_name, homepage_key = orcid_to_person[raw_orcid]
    else:
        nkey = match_key(raw_name)
        if nkey in alias_to_person:
            canonical_name, homepage_key, alias_orcid = alias_to_person[nkey]
            if not resolved_orcid:
                resolved_orcid = alias_orcid

    if resolved_orcid:
        author_id = f"orcid:{resolved_orcid}"
    elif homepage_key:
        author_id = f"dblp:{homepage_key}"
    else:
        author_id = f"name:{match_key(canonical_name)}"

    return author_id, canonical_name, resolved_orcid


def select_head_tail_authors(
    authors: Sequence[object],
    first_n: int | None = 2,
    last_n: int | None = 2,
) -> list[object]:
    # Keeps only the first N and last N authors in order without duplicating elements on short lists.
    if first_n is not None and first_n < 0:
        raise ValueError("first_n must be >= 0")
    if last_n is not None and last_n < 0:
        raise ValueError("last_n must be >= 0")
    author_list = list(authors)
    if first_n is None and last_n is None:
        return author_list
    head = first_n or 0
    tail = last_n or 0
    if head == 0 and tail == 0:
        return []
    if len(author_list) <= head + tail:
        return author_list
    kept_head = author_list[:head] if head > 0 else []
    kept_tail = author_list[-tail:] if tail > 0 else []
    return kept_head + kept_tail


def preprocess_dump(
    source: Path | str,
    output_dir: Path | str,
    retrieved_date: str | None = None,
    min_year: int = DEFAULT_MIN_YEAR,
    max_year: int = DEFAULT_MAX_YEAR,
    exclude_corr: bool = False,
    include_extra_tokens: bool = False,
    first_n_authors: int | None = 2,
    last_n_authors: int | None = 2,
    max_records: int | None = None,
    progress_every: int | None = 500_000,
) -> dict[str, object]:
    # Runs the full 2-pass Tugas 2 preprocessing pipeline and writes Ide Bisnis 1 & 2 CSV files.
    source_path = _require_source(source)
    if retrieved_date:
        try:
            date.fromisoformat(retrieved_date)
        except ValueError as error:
            raise ValueError("retrieved_date must use YYYY-MM-DD format") from error
    if min_year > max_year:
        raise ValueError("min_year must be <= max_year")
    if first_n_authors is not None and first_n_authors < 0:
        raise ValueError("first_n_authors must be >= 0")
    if last_n_authors is not None and last_n_authors < 0:
        raise ValueError("last_n_authors must be >= 0")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    lookups = build_lookup_tables(
        source_path,
        max_records=max_records,
        progress_every=progress_every,
    )
    alias_to_person: dict[str, tuple[str, str, str]] = lookups["alias_to_person"]  # type: ignore[assignment]
    orcid_to_person: dict[str, tuple[str, str]] = lookups["orcid_to_person"]  # type: ignore[assignment]
    proceedings_titles: dict[str, str] = lookups["proceedings_titles"]  # type: ignore[assignment]
    slug_canonical_venue: dict[str, str] = lookups["slug_canonical_venue"]  # type: ignore[assignment]

    ib1_path = out_path / "ide_bisnis_1_authors.csv"
    ib2_path = out_path / "ide_bisnis_2_conferences.csv"

    print(f"Pass 2: preprocessing records from {source_path.name} ...", file=sys.stderr, flush=True)

    seen_keys_ib1: set[bytes] = set()
    seen_fp_ib1: set[bytes] = set()
    seen_keys_ib2: set[bytes] = set()
    seen_fp_ib2: set[bytes] = set()

    scanned = 0
    candidate_counts: Counter[str] = Counter()
    dropped_missing = 0
    dropped_invalid_year = 0
    dropped_out_of_period = 0
    dropped_corr = 0
    dropped_dup_ib1 = 0
    dropped_dup_ib2 = 0
    kept_papers_ib1 = 0
    kept_rows_ib1 = 0
    kept_papers_ib2 = 0

    with (
        ib1_path.open("w", encoding="utf-8", newline="") as ib1_file,
        ib2_path.open("w", encoding="utf-8", newline="") as ib2_file,
    ):
        ib1_writer = csv.DictWriter(ib1_file, fieldnames=IDE_BISNIS_1_COLUMNS)
        ib2_writer = csv.DictWriter(ib2_file, fieldnames=IDE_BISNIS_2_COLUMNS)
        ib1_writer.writeheader()
        ib2_writer.writeheader()

        for element in iter_dblp_elements(source_path, max_records=max_records):
            scanned += 1
            if progress_every and scanned % progress_every == 0:
                print(
                    f"  Pass 2 scanned: {scanned:,} | IB1 rows: {kept_rows_ib1:,} | IB2 papers: {kept_papers_ib2:,}",
                    file=sys.stderr,
                    flush=True,
                )

            rtype = element.tag
            if rtype not in {"inproceedings", "article"}:
                continue
            candidate_counts[rtype] += 1

            title = element_text(element.find("title"))
            year_text = element_text(element.find("year"))
            venue_tag = "booktitle" if rtype == "inproceedings" else "journal"
            raw_venue = element_text(element.find(venue_tag))
            raw_authors = [
                (element_text(node), normalize(node.get("orcid")))
                for node in element.findall("author")
            ]
            raw_authors = [(name, orcid) for name, orcid in raw_authors if name]

            if not title or not raw_venue or not year_text or not raw_authors:
                dropped_missing += 1
                continue
            if not YEAR.fullmatch(year_text):
                dropped_invalid_year += 1
                continue
            year_num = int(year_text)
            if not min_year <= year_num <= max_year:
                dropped_out_of_period += 1
                continue
            if exclude_corr and rtype == "article" and match_key(raw_venue) == "corr":
                dropped_corr += 1
                continue

            record_key = normalize(element.get("key"))
            crossref = element_text(element.find("crossref")) if rtype == "inproceedings" else ""
            venue_slug = _extract_venue_slug(record_key, crossref)
            venue = normalize_venue(raw_venue, rtype, venue_slug, slug_canonical_venue)
            proceedings_title = proceedings_titles.get(crossref, "") if crossref else ""

            resolved_authors: list[tuple[str, str, str, str]] = []
            seen_author_ids: set[str] = set()
            for raw_name, raw_orcid in raw_authors:
                author_id, canonical_name, resolved_orcid = resolve_author(
                    raw_name,
                    raw_orcid,
                    alias_to_person,
                    orcid_to_person,
                )
                if author_id not in seen_author_ids:
                    seen_author_ids.add(author_id)
                    resolved_authors.append((author_id, canonical_name, raw_name, resolved_orcid))

            author_ids = [item[0] for item in resolved_authors]
            author_names = [item[1] for item in resolved_authors]
            key_digest = _digest(record_key) if record_key else b""
            fp_digest = fingerprint(title, year_num, venue, author_ids)

            keywords, topics = extract_keywords_and_topics(
                title,
                include_extra_tokens=include_extra_tokens,
            )
            keyword_json = json.dumps(keywords, ensure_ascii=False)
            topic_json = json.dumps(topics, ensure_ascii=False)

            # Ide Bisnis 1 (inproceedings + article, exploded 1 row per author)
            is_dup_ib1 = (bool(key_digest) and key_digest in seen_keys_ib1) or fp_digest in seen_fp_ib1
            if is_dup_ib1:
                dropped_dup_ib1 += 1
            else:
                if key_digest:
                    seen_keys_ib1.add(key_digest)
                seen_fp_ib1.add(fp_digest)
                kept_papers_ib1 += 1
                ib1_authors = select_head_tail_authors(
                    resolved_authors,
                    first_n=first_n_authors,
                    last_n=last_n_authors,
                )
                for author_id, canonical_name, raw_name, resolved_orcid in ib1_authors:  # type: ignore[misc]
                    ib1_writer.writerow(
                        {
                            "record_key": record_key,
                            "record_type": rtype,
                            "title": title,
                            "year": year_num,
                            "author_id": author_id,
                            "author_name": canonical_name,
                            "author_raw": raw_name,
                            "author_orcid": resolved_orcid,
                            "venue": venue,
                            "venue_raw": raw_venue,
                            "proceedings_title": proceedings_title,
                            "keyword": keyword_json,
                            "topic": topic_json,
                        }
                    )
                    kept_rows_ib1 += 1

            # Ide Bisnis 2 (inproceedings only, 1 row per title)
            if rtype == "inproceedings":
                is_dup_ib2 = (bool(key_digest) and key_digest in seen_keys_ib2) or fp_digest in seen_fp_ib2
                if is_dup_ib2:
                    dropped_dup_ib2 += 1
                else:
                    if key_digest:
                        seen_keys_ib2.add(key_digest)
                    seen_fp_ib2.add(fp_digest)
                    ib2_writer.writerow(
                        {
                            "record_key": record_key,
                            "title": title,
                            "year": year_num,
                            "venue": venue,
                            "venue_raw": raw_venue,
                            "venue_slug": venue_slug,
                            "crossref": crossref,
                            "proceedings_title": proceedings_title,
                            "authors": json.dumps(author_names, ensure_ascii=False),
                            "author_ids": json.dumps(author_ids, ensure_ascii=False),
                            "keyword": keyword_json,
                            "topic": topic_json,
                        }
                    )
                    kept_papers_ib2 += 1

    summary: dict[str, object] = {
        "dataset_source": "https://dblp.org/xml/",
        "source_file": source_path.name,
        "retrieval_date": retrieved_date,
        "year_range": [min_year, max_year],
        "exclude_corr": exclude_corr,
        "include_extra_tokens": include_extra_tokens,
        "max_records": max_records,
        "lookup_stats": lookups["stats"],
        "records_scanned": scanned,
        "candidate_records": dict(sorted(candidate_counts.items())),
        "dropped_missing_required_fields": dropped_missing,
        "dropped_invalid_year": dropped_invalid_year,
        "dropped_out_of_period": dropped_out_of_period,
        "dropped_corr": dropped_corr,
        "ide_bisnis_1": {
            "record_types": ["article", "inproceedings"],
            "first_n_authors": first_n_authors,
            "last_n_authors": last_n_authors,
            "papers_kept": kept_papers_ib1,
            "author_rows_written": kept_rows_ib1,
            "duplicates_removed": dropped_dup_ib1,
            "output_file": str(ib1_path),
        },
        "ide_bisnis_2": {
            "record_types": ["inproceedings"],
            "papers_kept": kept_papers_ib2,
            "duplicates_removed": dropped_dup_ib2,
            "output_file": str(ib2_path),
        },
    }
    (out_path / "preprocessing_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def _parse_list_columns(df: pd.DataFrame) -> pd.DataFrame:
    # Decodes JSON list strings in keyword/topic/authors/author_ids columns into Python lists.
    for col in JSON_LIST_COLUMNS:
        if col in df.columns:
            df[col] = df[col].map(lambda val: json.loads(val) if isinstance(val, str) and val else [])
    return df


def _iter_preprocessed_chunks(
    path: Path,
    chunksize: int,
    parse_json_cols: bool,
    **read_kwargs: object,
) -> Iterator[pd.DataFrame]:
    # Yields DataFrame chunks from a large preprocessed CSV, optionally parsing JSON list columns.
    for chunk in pd.read_csv(path, chunksize=chunksize, **read_kwargs):
        if parse_json_cols:
            _parse_list_columns(chunk)
        yield chunk


def load_preprocessed_df(
    path: Path | str,
    nrows: int | None = None,
    chunksize: int | None = None,
    parse_json_cols: bool = False,
) -> pd.DataFrame | Iterator[pd.DataFrame]:
    # Loads a preprocessed CSV (or chunk iterator) into a pandas DataFrame for inspection or downstream mining.
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Preprocessed CSV not found: {file_path}")

    read_kwargs: dict[str, object] = {
        "nrows": nrows,
        "low_memory": False,
        "keep_default_na": False,
    }
    if chunksize is not None:
        return _iter_preprocessed_chunks(
            file_path,
            chunksize=chunksize,
            parse_json_cols=parse_json_cols,
            **read_kwargs,
        )

    df = pd.read_csv(file_path, **read_kwargs)
    if parse_json_cols:
        _parse_list_columns(df)
    return df
