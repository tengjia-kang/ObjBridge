"""File identities for a versioned full-gallery cache bundle."""

from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re

from objbridge.core import SPLITS, VIEWS


def gallery_path(dataset, split):
    return f"galleries/{dataset}/{split}.json"


def queries_path(dataset, split):
    return f"queries/{dataset}/{split}.jsonl"


def score_path(dataset, method, encoder, split, view):
    return f"caches/{dataset}/{method}/{encoder}/{split}_{view}.jsonl"


def required_paths(cells):
    paths = set()
    for dataset, method, encoder in cells:
        for split in SPLITS:
            paths.update((gallery_path(dataset, split), queries_path(dataset, split)))
            paths.update(score_path(dataset, method, encoder, split, view) for view in VIEWS)
    return sorted(paths)


def sha256_file(path):
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def valid_protocol(protocol):
    return isinstance(protocol, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", protocol)


def checked_path(root, relative):
    item = PurePosixPath(relative)
    if item.is_absolute() or ".." in item.parts or str(item) != relative or relative == ".":
        raise ValueError(f"invalid manifest path: {relative!r}")
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"resource path escapes root: {relative}")
    return path


def read_manifest(path):
    data = json.loads(Path(path).read_bytes())
    if data.get("schema_version") != 1 or not valid_protocol(data.get("protocol")):
        raise ValueError(f"{path}: expected a versioned cache manifest")
    return data["protocol"], file_hashes(data["files"])


def file_hashes(files):
    hashes = {}
    for item in files:
        name, digest = item["path"], item["sha256"]
        if name in hashes or not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError(f"invalid or duplicate SHA-256 entry: {name}")
        hashes[name] = digest
    if not hashes:
        raise ValueError("resource file manifest is empty")
    return hashes


def read_split(root, dataset, split, hashes):
    gallery_file = gallery_path(dataset, split)
    queries_file = queries_path(dataset, split)
    inputs = []
    for name in (gallery_file, queries_file):
        content = checked_path(root, name).read_bytes()
        if sha256(content).hexdigest() != hashes[name]:
            raise ValueError(f"{name}: SHA-256 mismatch")
        inputs.append(content)
    gallery = json.loads(inputs[0])
    if (
        not isinstance(gallery, list)
        or not gallery
        or not all(isinstance(scene, str) and scene for scene in gallery)
        or len(set(gallery)) != len(gallery)
    ):
        raise ValueError(f"{gallery_file}: expected unique scene IDs")
    scenes = set(gallery)
    queries, keys = [], set()
    for line in inputs[1].splitlines():
        row = json.loads(line)
        key, scene, digest = row["key"], row["scene_id"], row["description_sha256"]
        if (
            not isinstance(key, str) or not key or key in keys or scene not in scenes
            or not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)
        ):
            raise ValueError(f"{queries_file}: invalid or duplicate canonical query {key!r}")
        keys.add(key)
        queries.append((key, scene, digest))
    if not queries:
        raise ValueError(f"{queries_file}: expected a nonempty query manifest")
    return gallery, queries
