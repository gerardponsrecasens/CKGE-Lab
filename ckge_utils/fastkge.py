"""FastKGE for TransE. Only this snapshot's low-rank groups receive gradients."""
from collections import defaultdict, deque
from contextlib import contextmanager
import math
from pathlib import Path
import warnings

import torch
from torch import nn
from pykeen.models import TransE

from .strategies import FineTune


def entity_groups(triples, old, size, layers, base_rank, adaptive):
    """Equations 1, 2 and 6–8. Return global IDs and requested ranks."""
    if size == old:
        return []
    neighbors = defaultdict(set)
    for h, _, t in triples.tolist():
        neighbors[h].add(t)
        neighbors[t].add(h)
    distance = {i: 0 for i in neighbors if i < old}
    queue = deque(distance)
    while queue:
        node = queue.popleft()
        for other in neighbors[node]:
            if other not in distance:
                distance[other] = distance[node] + 1
                queue.append(other)
    # Use the release's ascending degree tie-break. IDs never change.
    ids = sorted(range(old, size), key=lambda i: (distance.get(i, math.inf), len(neighbors[i]), i))
    # Avoid singleton groups when possible. A single row cannot be compressed.
    count = min(layers, max(1, len(ids) // 2))
    width, remainder = divmod(len(ids), count)
    groups = []
    start = 0
    for i in range(count):
        stop = start + width + int(i < remainder)
        groups.append(ids[start:stop])
        start = stop
    # The common centrality denominator cancels in the ratio to the mean.
    mass = [sum(len(neighbors[i]) for i in group) for group in groups]
    total = sum(mass)
    return [(group, max(1, base_rank * score * count // total) if adaptive and total else base_rank)
            for group, score in zip(groups, mass, strict=True)]


class Block(nn.Module):
    """A rank-bounded factorization, or a dense row if no positive rank fits."""

    def __init__(self, initial, requested):
        super().__init__()
        n, d = initial.shape
        self.rows = n
        self.rank = min(requested, n * d // (n + d))
        if not self.rank:
            self.dense = nn.Parameter(initial.clone())
            return
        # Project the proposed new rows onto rank r. This also handles schema init.
        u, s, vh = torch.linalg.svd(initial, full_matrices=False)
        self.left = nn.Parameter((u[:, :self.rank] * s[:self.rank]).contiguous())
        self.right = nn.Parameter(vh[:self.rank].clone().contiguous())

    def forward(self):
        return self.left @ self.right if self.rank else self.dense


class IncrementalTable(nn.Module):
    """Temporary backend for a PyKEEN Embedding, with a frozen historical prefix."""

    def __init__(self, original, old, groups, constrain):
        super().__init__()
        self.register_buffer("prefix", original[:old].detach(), persistent=False)
        self.constrain = constrain
        order = torch.tensor([i for ids, _ in groups for i in ids], device=original.device)
        if not torch.equal(order.sort().values, torch.arange(old, len(original), device=order.device)):
            raise ValueError("FastKGE groups must cover every new row exactly once")
        self.register_buffer("order", order)
        self.register_buffer("restore", order.argsort(), persistent=False)
        self.blocks = nn.ModuleList(Block(original.detach()[ids], rank) for ids, rank in groups)

    def suffix(self):
        value = torch.cat([block() for block in self.blocks])[self.restore]
        return self.constrain(value) if self.constrain is not None else value

    @property
    def weight(self):
        return torch.cat((self.prefix, self.suffix()))

    def forward(self, indices):
        # Keep the large historical table out of autograd and gather only requested rows.
        offset = len(self.prefix)
        old = self.prefix[indices.clamp_max(offset - 1)]
        relative = (indices - offset).clamp_min(0)
        if len(self.order) <= indices.numel():
            new = self.suffix()[relative]
            return torch.where((indices < offset).unsqueeze(-1), old, new)

        # For a large increment, multiply just the requested rows of A by B.
        # Empty selections stay in the graph even for all-historical batches.
        position = self.restore[relative]
        start = 0
        for block in self.blocks:
            stop = start + block.rows
            mask = (indices >= offset) & (position >= start) & (position < stop)
            rows = position[mask] - start
            values = block.left[rows] @ block.right if block.rank else block.dense[rows]
            old[mask] = self.constrain(values) if self.constrain is not None else values
            start = stop
        return old


class FastKGE(FineTune):
    """Train the initial model normally and isolate each later vocabulary increment."""

    def __init__(self, *, entity_layers=2, entity_rank=10, relation_rank=20, adaptive_rank=True):
        for name, value in (("entity_layers", entity_layers), ("entity_rank", entity_rank),
                            ("relation_rank", relation_rank)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(adaptive_rank) is not bool:
            raise ValueError("adaptive_rank must be a boolean")
        self.config = dict(entity_layers=entity_layers, entity_rank=entity_rank,
                           relation_rank=relation_rank, adaptive_rank=adaptive_rank)
        self.sizes = None
        self.history = []

    def validate_model(self, model_cls):
        if model_cls is not TransE:
            message = f"FastKGE only supports PyKEEN TransE. Received {model_cls.__name__}."
            warnings.warn(message, UserWarning, stacklevel=3)
            raise ValueError(message)

    def before_training(self, model, train):
        self.validate_model(type(model))
        self.adapters = {}
        self.info = dict(snapshot=len(self.history), training_triples=train.num_triples)
        if self.sizes is None:
            return
        old_e, old_r = self.sizes
        cfg = self.config
        self.groups = dict(
            entity=entity_groups(train.mapped_triples, old_e, model.num_entities,
                                 cfg["entity_layers"], cfg["entity_rank"], cfg["adaptive_rank"]),
            relation=[(list(range(old_r, model.num_relations)), cfg["relation_rank"])]
                     if model.num_relations > old_r else [],
        )

    @contextmanager
    def adapt(self, model):
        originals = []
        flags = [(p, p.requires_grad) for p in model.parameters()]
        try:
            model.requires_grad_(False)
            for kind, old in zip(("entity", "relation"), self.sizes, strict=True):
                rep, = getattr(model, kind + "_representations")
                original = rep._embeddings
                constrain = rep.constrainer
                originals.append((kind, rep, original, constrain, old))
                # PyKEEN would normally constrain all rows after each optimizer step.
                rep.constrainer = None
                if self.groups[kind]:
                    rep._embeddings = IncrementalTable(original.weight, old, self.groups[kind], constrain)
            yield
            # At this point PyKEEN has restored its selected validation checkpoint.
            with torch.no_grad():
                updates = []
                for kind, rep, original, _, old in originals:
                    if not self.groups[kind]:
                        continue
                    table = rep._embeddings
                    rows = table.suffix()
                    if not rows.isfinite().all():
                        raise FloatingPointError(f"Nonfinite FastKGE {kind} embeddings")
                    updates.append((original.weight[old:], rows))
                    self.adapters[kind] = {k: v.detach().cpu() for k, v in table.state_dict().items()}
                    self.info[kind + "_ranks"] = [block.rank for block in table.blocks]
                    self.info[kind + "_sizes"] = [len(ids) for ids, _ in self.groups[kind]]
                for target, rows in updates:
                    target.copy_(rows)
        finally:
            for _, rep, original, constrain, _ in originals:
                rep._embeddings = original
                rep.constrainer = constrain
            for param, enabled in flags:
                param.requires_grad_(enabled)

    def fit_snapshot(self, method, model, train, lr, epochs, **kwargs):
        if self.sizes is None:
            self.info.update(mode="initial", trainable=sum(p.numel() for p in model.get_grad_params()))
            return method(model, train, lr, epochs, **kwargs)
        n = model.num_entities - self.sizes[0]
        r = model.num_relations - self.sizes[1]
        dim = model.entity_representations[0]._embeddings.weight.shape[1]
        self.info.update(new_entities=n, new_relations=r, dense_new=(n+r)*dim, trainable=0,
                         entity_ranks=[], relation_ranks=[], entity_sizes=[], relation_sizes=[])
        if not epochs:
            self.info["mode"] = "zero_epochs"
            return method(model, train, lr, epochs, **kwargs)
        if not (n or r):
            self.info["mode"] = "no_growth"
            return []
        with self.adapt(model):
            self.info.update(mode="incremental", trainable=sum(p.numel() for p in model.get_grad_params()))
            return method(model, train, lr, epochs, **kwargs)

    def after_training(self, model, train, past_train):
        self.sizes = (model.num_entities, model.num_relations)
        self.history.append(self.info)

    def state_dict(self):
        return dict(config=self.config, sizes=self.sizes, history=list(self.history), adapters=self.adapters)

    def load_state_dict(self, state):
        if state["config"] != self.config:
            raise ValueError("FastKGE checkpoint configuration mismatch")
        self.sizes, self.history = state["sizes"], list(state["history"])
        self.adapters = state["adapters"]

    def save(self, directory):
        torch.save(self.state_dict(), Path(directory) / "trained_model" / "fastkge.pt")
