"""Load UCI labels, build offline features and allocate complete domain groups."""

from collections import Counter
from hashlib import file_digest
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

from features import FEATURE_NAMES, NEUTRAL_PREFIX, PREFIX_AFFECTED, InvalidURL, extract_features


UCI_PAGE = "https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset"
UCI_ZIP = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
UCI_ZIP_SHA256 = "0a639fd03aea6308c5b1c10c92aa23c2ce1505447a9137271865cd0badc9a59a"
CSV_NAME = "PhiUSIIL_Phishing_URL_Dataset.csv"
SEED = 42


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def get_official_zip(target: Path) -> Path:
    return download_verified(UCI_ZIP, target, UCI_ZIP_SHA256)


def download_verified(url: str, target: Path, digest: str) -> Path:
    if target.exists():
        if sha256(target) != digest:
            raise ValueError("现有数据文件的 SHA-256 与记录版本不一致。")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, suffix=".download", delete=False) as temp:
        pending = Path(temp.name)
    try:
        with urlopen(url, timeout=60) as response, pending.open("wb") as output:
            shutil.copyfileobj(response, output)
        if sha256(pending) != digest:
            raise ValueError("下载文件的 SHA-256 与记录版本不一致。")
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)
    return target


def load_features(path: Path, *, include_audit: bool = False):
    options = {"usecols": ["URL", "label"], "keep_default_na": False, "dtype": str}
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive, archive.open(CSV_NAME) as stream:
            source = pd.read_csv(stream, **options)
    else:
        source = pd.read_csv(path, **options)
    return featurize_urls(source, path, UCI_PAGE, include_audit=include_audit)


def featurize_urls(source: pd.DataFrame, path: Path, source_page: str, *, include_audit: bool = False):
    """Clean URL and label columns where an original label of zero means phishing."""
    clean = {}
    conflicts = set()
    invalid = Counter()
    duplicates = 0
    raw_strings = set()
    exact_duplicates = 0
    for url, original_label in zip(source["URL"], source["label"], strict=True):
        if url in raw_strings:
            exact_duplicates += 1
        raw_strings.add(url)
        if original_label not in {"0", "1"}:
            invalid["无效或缺失标签"] += 1
            continue
        label = 1 - int(original_label)
        try:
            record = extract_features(url, include_audit=include_audit)
        except InvalidURL as error:
            invalid[str(error)] += 1
            continue
        key = record.canonical_key
        previous = clean.get(key)
        if previous is None:
            row = record.values
            if record.neutral_lexical is not None:
                row = row | {f"{NEUTRAL_PREFIX}{name}": value for name, value in record.neutral_lexical.items()}
                row["observed_scheme"] = record.observed_scheme
            clean[key] = (record.group, label, row)
        else:
            duplicates += 1
            if previous[1] != label:
                conflicts.add(key)

    rows = [record for key, record in clean.items() if key not in conflicts]
    groups = np.array([row[0] for row in rows])
    labels = np.array([row[1] for row in rows], dtype=np.uint8)
    numeric = FEATURE_NAMES + ([f"{NEUTRAL_PREFIX}{name}" for name in PREFIX_AFFECTED] if include_audit else [])
    columns = numeric + (["observed_scheme"] if include_audit else [])
    features = pd.DataFrame.from_records([row[2] for row in rows], columns=columns).astype(dict.fromkeys(numeric, "float32"))
    audit = {
        "raw_rows": len(source), "raw_legitimate": int(source["label"].eq("1").sum()),
        "raw_phishing": int(source["label"].eq("0").sum()), "exact_duplicate_rows": exact_duplicates,
        "repeated_canonical_rows": duplicates, "conflicting_keys": len(conflicts),
        "invalid_rows": sum(invalid.values()), "rejection_reasons": dict(invalid),
        "clean_rows": len(rows), "clean_phishing": int(labels.sum()),
        "source_sha256": sha256(path), "source_page": source_page,
    }
    assert len(rows) + duplicates + len(conflicts) + audit["invalid_rows"] == len(source)
    return features, labels, groups, audit


def group_partitions(labels, groups, proportions, seed=SEED):
    unique_groups, group_ids = np.unique(groups, return_inverse=True)
    n_partitions = len(proportions)
    if len(unique_groups) < n_partitions or len(np.unique(labels)) != 2:
        raise ValueError("域名组数量或类别不足，无法划分。")
    targets = np.outer(np.asarray(proportions, dtype=float), np.bincount(labels))
    composition = np.zeros((len(unique_groups), 2), dtype=np.int64)
    np.add.at(composition, (group_ids, labels), 1)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(unique_groups))
    order = order[np.argsort(-composition[order].sum(axis=1), kind="stable")]
    occupancy = np.zeros_like(targets)
    membership = np.empty(len(unique_groups), dtype=np.int8)
    for group_id in order:
        counts = composition[group_id]
        # Change in target-normalized squared error after assigning this whole group.
        penalty = ((2 * (occupancy - targets) + counts) * counts / targets).sum(axis=1)
        partition = int(np.argmin(penalty))
        membership[group_id] = partition
        occupancy[partition] += counts

    split = membership[group_ids]
    partitions = [np.flatnonzero(split == partition) for partition in range(n_partitions)]
    for indices in partitions:
        if len(np.unique(labels[indices])) != 2:
            raise ValueError("至少一个数据子集未同时包含两种类别。")
    assert sum(len(np.unique(groups[indices])) for indices in partitions) == len(unique_groups)
    return partitions
