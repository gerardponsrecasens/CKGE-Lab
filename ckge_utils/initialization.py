"""Initialization strategies receive isolated copies of old and proposed rows."""
from collections import defaultdict

import torch
from torch.nn.functional import normalize


def unit_xavier(old, new, labels):
    """Use the archived TransH random baseline distribution for new entity rows."""
    return normalize(torch.nn.init.xavier_uniform_(new, gain=2**.5), dim=-1)


def schema(old, new, labels, *, class_dict, random_noise=0.0, _coverage=None):
    """Average historical class centroids with optional population-standard-deviation noise."""
    # A repeated class label represents the same membership, not another vote.
    groups = defaultdict(list)
    for i, label in enumerate(labels[:len(old)]):
        for key in dict.fromkeys(class_dict.get(label, ())):
            groups[key].append(i)
    stats = {key: torch.std_mean(old[indices], dim=0, unbiased=False) for key, indices in groups.items()}
    matched = 0
    for i, label in enumerate(labels[len(old):]):
        known = [stats[key] for key in dict.fromkeys(class_dict.get(label, ())) if key in stats]
        if known:
            matched += 1
            std, mean = (torch.stack(values).mean(0) for values in zip(*known))
            new[i] = mean + torch.randn_like(mean) * std * random_noise
    if _coverage is not None:
        _coverage.update(new_entities=len(new), matched=matched, fallback=len(new)-matched)
    return new


def resolve(method, options):
    """Return a row initializer, or None for native model initialization."""
    from functools import partial

    if callable(method):
        return partial(method, **options)
    if method == "unit_xavier":
        return unit_xavier
    if method == "schema":
        if "class_dict" not in options:
            raise ValueError("schema requires class_dict")
        return partial(schema, **options)
    if method != "random":
        raise ValueError(f"Unknown initialization {method}")
    return None
