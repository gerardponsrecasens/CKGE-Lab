"""IncDE for PyKEEN TransE (Liu et al., AAAI 2024)."""
from contextlib import contextmanager
import math
from pathlib import Path
import warnings

import networkx as nx
import torch
from torch.nn import functional as F
from pykeen.models import TransE
from pykeen.stoppers import EarlyStopper
from pykeen.training import SLCWATrainingLoop

from .expand_models import embedding_tables
from .strategies import FineTune


def hierarchy(triples, old_entities, layer_size):
    """Return original row indices in BFS order and new-graph node importance."""
    rows = triples.tolist()
    graph = nx.Graph()
    graph.add_edges_from((h, t) for h, _, t in rows)
    # The release uses undirected edge betweenness, not relation frequencies.
    degree = nx.degree_centrality(graph)
    nodes = nx.betweenness_centrality(graph)
    edges = nx.edge_betweenness_centrality(graph)
    seeds = [n for n in graph if n < old_entities]
    distance = nx.multi_source_dijkstra_path_length(graph, seeds, weight=None) if seeds else {}
    groups = {}
    for i, (h, r, t) in enumerate(rows):
        depth = min(distance.get(h, math.inf), distance.get(t, math.inf))
        score = max(degree[h], degree[t]) + edges.get((h, t), edges.get((t, h), 0.))
        groups.setdefault(depth, []).append((-score, h, r, t, i))
    layers = []
    for depth in sorted(groups):
        indices = [entry[-1] for entry in sorted(groups[depth])]
        layers.extend(indices[i:i+layer_size] for i in range(0, len(indices), layer_size))
    return layers, {n: degree[n] + nodes[n] for n in graph}


class JointStopper(EarlyStopper):
    """Never select a frozen-stage checkpoint over a joint-training checkpoint."""
    warmup = 0

    def should_evaluate(self, epoch):
        return epoch > self.warmup and super().should_evaluate(epoch)


class OrderedBatches:
    """Let PyKEEN generate fresh negatives, but visit positives in curriculum order."""

    def __init__(self, instances, policy, batch_size, inverse):
        self.instances = instances
        self.policy = policy
        self.batches = []
        size = min(batch_size, policy.config["batch_size"])
        for layer in policy.layers:
            ids = layer
            if inverse:
                ids = [j for i in layer for j in (i, i + policy.n_triples)]
            self.batches.append([ids[i:i+size] for i in range(0, len(ids), size)])

    def __len__(self):
        return sum(map(len, self.batches))

    def __iter__(self):
        policy = self.policy
        policy.start_epoch()
        for i, layer in enumerate(self.batches):
            for ids in layer:
                yield self.instances[ids]
                # PyKEEN has applied Adam and the model's post-update constraints.
                policy.restore_frozen()
            policy.finish_layer(i)


class IncDELoop(SLCWATrainingLoop):
    def _create_training_data_loader(self, triples_factory, *, batch_size, **kwargs):
        # We index the dataset directly, so no shuffled iterator is ever consumed.
        kwargs.pop("shuffle", None)
        loader = super()._create_training_data_loader(triples_factory, batch_size=batch_size, **kwargs)
        return OrderedBatches(loader.dataset, self.policy, batch_size, self.model.use_inverse_triples)

    def _process_batch(self, batch, start, stop, **kwargs):
        loss = super()._process_batch(batch=batch, start=start, stop=stop, **kwargs)
        if self.policy.frozen or (start and self.model.loss.reduction != "mean"):
            return loss
        return loss + self.policy.distillation()


class IncDE(FineTune):
    """Two-stage training with fixed historical and rolling new-entity teachers."""
    stopper_cls = JointStopper

    def __init__(self, *, layer_size=1024, batch_size=256, warmup_epochs=20, distill_weight=0.01):
        for name, value in [("layer_size",layer_size), ("batch_size",batch_size), ("warmup_epochs",warmup_epochs)]:
            if type(value) is not int or value < (0 if name == "warmup_epochs" else 1):
                raise ValueError(f"Invalid IncDE {name}")
        if type(distill_weight) not in (int,float) or not math.isfinite(distill_weight) or distill_weight < 0:
            raise ValueError("distill_weight must be finite and nonnegative")
        self.config = dict(layer_size=layer_size, batch_size=batch_size, warmup_epochs=warmup_epochs,
                           distill_weight=distill_weight)
        self.sizes = None
        self.history = []

    def validate_model(self, model_cls):
        if model_cls is not TransE:
            message = f"IncDE only supports PyKEEN TransE. Received {model_cls.__name__}."
            warnings.warn(message, UserWarning, stacklevel=3)
            raise ValueError(message)

    def before_training(self, model, train):
        self.epoch = self.warmup = 0
        self.layers = []
        if self.sizes is None:
            return
        self.validate_model(type(model))
        self.n_triples = train.num_triples
        self.layers, scores = hierarchy(train.mapped_triples, self.sizes[0], self.config["layer_size"])
        self.members = [train.mapped_triples[ids][:, (0,2)].unique().to(model.device) for ids in self.layers]
        self.tables = tuple(p for _, p in embedding_tables(model))
        self.old = tuple(p[:n].detach().clone() for p,n in zip(self.tables, self.sizes, strict=True))
        self.importance = self.tables[0].new_tensor([scores.get(i, 0.) for i in range(self.sizes[0], model.num_entities)])
        self.gain = torch.nn.Parameter(torch.zeros_like(self.importance))

    def training_options(self, model):
        return {"incde": self} if self.layers else {}

    @contextmanager
    def training(self, model, epochs, stopper):
        # The total budget includes both stages. Always reserve a joint epoch.
        growing = self.sizes != (model.num_entities, model.num_relations)
        self.warmup = min(self.config["warmup_epochs"], max(0, epochs - 1)) if growing else 0
        if isinstance(stopper, JointStopper):
            stopper.warmup = self.warmup
        self.frozen = False
        hooks = []
        def mask(n):
            def apply(grad):
                if self.frozen:
                    grad = grad.clone()
                    grad[:n].zero_()
                return grad
            return apply

        # Register temporarily so Adam and early stopping both track the gains.
        model.register_parameter("_incde_gain", self.gain)
        try:
            for p,n in zip(self.tables, self.sizes, strict=True):
                if p.requires_grad:
                    hooks.append(p.register_hook(mask(n)))
            yield
        finally:
            for hook in hooks:
                hook.remove()
            del model._incde_gain

    @torch.no_grad()
    def start_epoch(self):
        self.epoch += 1
        self.frozen = self.epoch <= self.warmup
        self.seen = torch.zeros_like(self.importance, dtype=torch.bool)
        self.teacher = self.tables[0][self.sizes[0]:].detach().clone()

    @torch.no_grad()
    def restore_frozen(self):
        if self.frozen:
            for param, old in zip(self.tables, self.old, strict=True):
                param[:len(old)].copy_(old)

    @torch.no_grad()
    def finish_layer(self, i):
        # Only positive occurrences count. Sampled negatives cannot create teachers.
        members = self.members[i]
        offset = self.sizes[0]
        ids = members[members >= offset] - offset
        self.teacher[ids] = self.tables[0][ids + offset]
        self.seen[ids] = True

    def distillation(self):
        e = self.tables[0]
        n = self.sizes[0]
        old = F.huber_loss(e[:n], self.old[0], reduction="sum")
        new = F.huber_loss(e[n:], self.teacher, reduction="none").sum(dim=1)
        # Positive diagonal W (Eq. 8), initialized to one. Mask unseen rows.
        weights = self.importance * self.seen * (F.softplus(self.gain) / math.log(2))
        return self.config["distill_weight"] * (old + (weights * new).sum())

    def after_training(self, model, train, past_train):
        self.sizes = (model.num_entities, model.num_relations)
        entry = dict(snapshot=len(self.history), training_triples=train.num_triples,
                     layers=[len(layer) for layer in self.layers])
        if self.layers:
            entry.update(frozen_epochs=min(self.epoch,self.warmup), joint_epochs=max(0,self.epoch-self.warmup),
                         learned_gains=int(self.gain.detach().ne(0).sum()))
            del self.tables, self.old, self.members, self.importance, self.gain
            if self.epoch:
                del self.seen, self.teacher
        self.history.append(entry)

    def state_dict(self):
        return dict(config=self.config, sizes=self.sizes, history=list(self.history))

    def load_state_dict(self, state):
        if state["config"] != self.config:
            raise ValueError("IncDE checkpoint configuration mismatch")
        self.sizes = state["sizes"]
        self.history = list(state["history"])

    def save(self, directory):
        torch.save(self.state_dict(), Path(directory) / "trained_model" / "incde.pt")
