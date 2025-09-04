import json
import gzip
import hashlib
from pathlib import Path
from typing import Any, Mapping, Optional


DEFAULT_CACHE_ROOT = Path("data/_cache_populations")


def _stable_json_hash(payload: Any) -> str:
    """Return a stable SHA-256 hex digest over a compact, sorted JSON blob."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _maybe_hash_explicit_list(values) -> Optional[str]:
    if not values:
        return None
    joined = "\u0001".join(values)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def _normalize_language(language_params: Mapping[str, Any]) -> Mapping[str, Any]:
    """Select the subset of language params that affect initial morphology.

    Excludes utterance length and any runtime sampling parameters.
    """
    stems = language_params.get("stems", {}) or {}
    affixes = language_params.get("affixes", {}) or {}
    phon = language_params.get("phonology", {}) or {}
    return {
        "stems": {
            "template": stems.get("template"),
            "count": int(stems.get("count", 0)),
            "other_templates": list(stems.get("other_templates", []) or []),
        },
        "affixes": {
            "template": affixes.get("template"),
            "count": int(affixes.get("count", 0)),
            "explicit_list_hash": _maybe_hash_explicit_list(
                affixes.get("explicit_list", []) or []
            ),
            "split_among_agents": bool(affixes.get("split_among_agents", False)),
        },
        "phonology": {"rules": list(phon.get("rules", []) or [])},
        "dialects": int(language_params.get("dialects", 1)),
        "dialect_different_stems": int(
            language_params.get("dialect_different_stems", 0)
        ),
        "dialect_different_affixes": int(
            language_params.get("dialect_different_affixes", 0)
        ),
        "agent_is_dialect": bool(language_params.get("agent_is_dialect", False)),
    }


def morph_cache_key(
    *,
    num_agents: int,
    language_params: Mapping[str, Any],
    include_seed: bool = False,
    seed: Optional[int] = None,
    version: int = 1,
) -> str:
    """Compute a short key for morphology initialization caches.

    - Excludes utterance length and network configuration by design.
    - Optionally includes a seed for strict replay reproducibility.
    """
    payload = {
        "v": int(version),
        "num_agents": int(num_agents),
        "language": _normalize_language(language_params),
    }
    if include_seed and seed is not None:
        payload["seed"] = int(seed)
    return _stable_json_hash(payload)[:16]


def cache_dir(kind: str, base: Optional[Path] = None) -> Path:
    """Return the directory for a given cache kind ('morph' or 'network')."""
    root = Path(base) if base is not None else DEFAULT_CACHE_ROOT
    return root / ("morph" if kind == "morph" else "network")


def morph_cache_path(key: str, base: Optional[Path] = None) -> Path:
    d = cache_dir("morph", base)
    d.mkdir(parents=True, exist_ok=True)
    return d / f"agents_{key}.json.gz"


def load_json_gz(path: Path) -> Optional[Any]:
    if not path.exists():
        return None
    with gzip.open(path, "rt", encoding="utf-8") as stm:
        return json.load(stm)


def save_json_gz(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as stm:
        json.dump(payload, stm, separators=(",", ":"))
