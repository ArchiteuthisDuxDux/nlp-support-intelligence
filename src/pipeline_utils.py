"""Shared validation, labels and index provenance; imports no ML libraries."""
import hashlib
import json
import random
from pathlib import Path

from runtime_config import configure_runtime

# Inference/build entry points import this module before heavy dependencies.
configure_runtime()

ROOT = Path(__file__).resolve().parents[1]
SPLIT_SEED = 42
VALIDATION_SIZE = 0.2
MINILM_MODEL_NAME = "all-MiniLM-L6-v2"


def validate_query(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Query must be a non-empty string.")
    return text


def validate_top_k(top_k):
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")


def load_label_names():
    # Keep the exact original ordering, capitalization and question marks.
    with (ROOT / "data" / "dataset_infos.json").open(encoding="utf-8") as handle:
        info = json.load(handle)
    names = info["default"]["features"]["label"]["names"]
    if len(names) != 77 or len(set(names)) != 77:
        raise ValueError("Expected 77 unique BANKING77 label names.")
    return names


def load_banking77(split="train"):
    """Read cached Parquet directly offline: no downloads or dataset-cache locks."""
    if split not in ("train", "test"):
        raise ValueError("BANKING77 split must be train or test.")
    from runtime_config import load_settings
    if not load_settings()["offline_only"]:
        from datasets import load_dataset
        return load_dataset("PolyAI/banking77", split=split)
    from huggingface_hub import try_to_load_from_cache
    from datasets import Dataset
    import pyarrow.parquet as parquet
    filename = f"data/{split}-00000-of-00001.parquet"
    path = try_to_load_from_cache("PolyAI/banking77", filename, repo_type="dataset")
    if not isinstance(path, str):
        raise FileNotFoundError(f"BANKING77 {split} Parquet is missing in the local Hub cache.")
    dataset = Dataset(parquet.read_table(path))
    if dataset.features["label"].names != load_label_names():
        raise ValueError("Cached BANKING77 label mapping differs from the model contract.")
    expected = 10003 if split == "train" else 3080
    if len(dataset) != expected:
        raise ValueError(f"Unexpected BANKING77 {split} row count: {len(dataset)}.")
    return dataset


def validation_split_indices(labels):
    from sklearn.model_selection import train_test_split
    return train_test_split(
        list(range(len(labels))), test_size=VALIDATION_SIZE,
        random_state=SPLIT_SEED, stratify=list(labels),
    )


def dataset_fingerprint(texts, labels):
    payload = json.dumps(
        list(zip(texts, map(int, labels))), ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def index_paths(scope="train", data_dir=None):
    if scope not in ("train", "validation"):
        raise ValueError("Index scope must be train or validation.")
    directory = Path(data_dir) if data_dir is not None else ROOT / "data"
    suffix = "_validation" if scope == "validation" else ""
    return {
        "prototypes": directory / f"knowledge_base_prototypes{suffix}.npy",
        "labels": directory / f"knowledge_base_prototype_labels{suffix}.npy",
        "documents": directory / f"prototype_documents{suffix}.json",
        "metadata": directory / f"knowledge_base_prototypes{suffix}.metadata.json",
    }


def validate_index_metadata(metadata, fingerprint, fit_indices, heldout_indices):
    expected_fit = set(map(int, fit_indices))
    heldout = set(map(int, heldout_indices))
    actual = metadata.get("fit_indices", [])
    if expected_fit & heldout:
        raise ValueError("Training and held-out indices overlap.")
    if (metadata.get("schema_version") != 1
            or metadata.get("scope") != "validation"
            or metadata.get("split_seed") != SPLIT_SEED
            or metadata.get("validation_size") != VALIDATION_SIZE
            or metadata.get("dataset_fingerprint") != fingerprint
            or metadata.get("embedding_model") != MINILM_MODEL_NAME):
        raise ValueError("Validation index provenance does not match this experiment.")
    if len(actual) != len(set(actual)) or set(actual) != expected_fit:
        raise ValueError("Index fit indices do not match the training partition.")
    if set(actual) & heldout:
        raise ValueError("Validation samples leaked into the index.")


def verify_index_files(paths, metadata, require_documents=False):
    keys = ["prototypes", "labels"]
    if require_documents:
        keys.append("documents")
    for key in keys:
        expected = metadata.get(f"{key}_sha256")
        if not expected or file_sha256(paths[key]) != expected:
            raise ValueError(f"Stale or modified index artifact: {paths[key]}")


def verify_validation_index(texts, labels, fit_indices, heldout_indices):
    paths = index_paths("validation")
    if not paths["metadata"].exists():
        raise ValueError(
            "Build a clean validation index first: "
            "python src/build_kb_prototypes.py --split validation, then "
            "python src/build_prototype_documents.py --split validation."
        )
    metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    validate_index_metadata(
        metadata, dataset_fingerprint(texts, labels), fit_indices, heldout_indices,
    )
    verify_index_files(paths, metadata, require_documents=True)
    documents = json.loads(paths["documents"].read_text(encoding="utf-8"))
    allowed = set(map(int, fit_indices))
    for document in documents:
        source_ids = document.get("source_indices", [])
        if (len(source_ids) != len(document["examples"])
                or not source_ids or not set(source_ids) <= allowed):
            raise ValueError("Prompt examples have missing or held-out source indices.")
        for source_id, example in zip(source_ids, document["examples"]):
            if (texts[source_id] != example
                    or int(labels[source_id]) != document["intent_id"]):
                raise ValueError("Prompt example provenance does not match the dataset.")
    return metadata


def select_sample_indices(indices, maximum=0, seed=SPLIT_SEED):
    if maximum < 0:
        raise ValueError("max_samples must be non-negative; 0 means all.")
    indices = list(map(int, indices))
    if maximum and len(indices) > maximum:
        return sorted(random.Random(seed).sample(indices, maximum))
    return indices
