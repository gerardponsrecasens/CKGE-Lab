"""Append-only mappings for tab-separated snapshot deltas."""
from inspect import signature
from pathlib import Path

import numpy as np
from pykeen.triples import TriplesFactory


# The 1.11.2 development checkout moved inverse generation to Model.
FACTORY_INVERSES = "create_inverse_triples" in signature(TriplesFactory).parameters


def factory_options(inverse: bool) -> dict[str, bool]:
    """Return only options accepted by this PyKEEN factory API."""
    return {"create_inverse_triples": inverse} if FACTORY_INVERSES else {}


def model_options(inverse: bool) -> dict[str, bool]:
    """Select inverse training on releases where the model owns that policy."""
    return {} if FACTORY_INVERSES else {"use_inverse_triples": inverse}


def extend(previous: dict, labels) -> dict:
    """Assign new IDs in lexical order."""
    if set(previous.values()) != set(range(len(previous))):
        raise ValueError("Expected dense zero-based IDs")
    result = previous.copy()
    for label in sorted(set(map(str, labels)).difference(previous)):
        result[label] = len(result)
    return result


def create_triples_factory(dataset_name, snapshot, entity_to_id=None, relation_to_id=None, inverse_triples=False):
    """Load a train/validation/test tuple without silently dropping unknown labels."""
    root = Path("data") / dataset_name / str(snapshot)
    if snapshot and (entity_to_id is None or relation_to_id is None):
        raise ValueError("Later snapshots require previous mappings")
    entities, relations = entity_to_id or {}, relation_to_id or {}
    splits = []
    for split in ("train", "valid", "test"):
        path = root / f"{split}.txt"
        data = np.loadtxt(path, dtype=str, delimiter="\t", comments=None, ndmin=2, encoding="utf8")
        if not data.size or data.shape[1] != 3 or (data == "").any():
            raise ValueError(f"Expected nonempty labeled triples in {path}")
        e = extend(entities, data[:, (0, 2)].flat)
        r = extend(relations, data[:, 1])
        if split == "train":
            entities, relations = e, r
        elif e != entities or r != relations:
            raise ValueError(f"Unknown entity or relation in {path}")
        splits.append(TriplesFactory.from_labeled_triples(
            data, entity_to_id=entities, relation_to_id=relations, compact_id=False,
            filter_out_candidate_inverse_relations=False, **factory_options(inverse_triples),
        ))
    return tuple(splits)
