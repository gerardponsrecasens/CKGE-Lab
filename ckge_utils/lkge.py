"""TransE lifelong KGE. See LKGE equations (2), (5)–(6), and (8)–(12)."""
import math
import warnings
from pathlib import Path

import torch
from pykeen.models import TransE

from .expand_models import embedding_tables
from .strategies import FineTune


def _tables(model):
    tables = dict(embedding_tables(model))
    return tables["entity"], tables["relation"]


def _counts(index, size):
    return torch.bincount(index, minlength=size).unsqueeze(1)


def _sum(index, messages, size):
    return messages.new_zeros(size, messages.shape[1]).index_add_(0, index, messages)


class DeltaGraph:
    """One training delta, with a message for each incident entity and relation."""

    def __init__(self, model, train):
        triples = train.mapped_triples.to(model.device)
        h, r, t = triples.T
        if model.use_inverse_triples:
            inverter = model.relation_inverter
            convert = getattr(inverter, "to_internal_batch", None) or inverter.map
            r = convert(batch=triples.clone(), index=1, invert=False)[:, 1]
            reverse = convert(batch=triples.clone(), index=1, invert=True)[:, 1]
            self.rel = torch.cat((r, reverse))
            self.head, self.tail = torch.cat((h, t)), torch.cat((t, h))
        else:
            reverse = r
            self.head, self.rel, self.tail = h, r, t

        # A self-loop is a single incident fact. Count its tail once.
        distinct = h != t
        self.src = torch.cat((h, t[distinct]))
        self.dst = torch.cat((t, h[distinct]))
        self.edge = torch.cat((r, reverse[distinct]))
        self.sign = torch.ones_like(self.edge).unsqueeze(1)
        if not model.use_inverse_triples:
            self.sign[len(h):] = -1
        self.counts = (_counts(self.dst, model.num_entities), _counts(self.rel, model.num_relations))

    def messages(self, entities, relations):
        return (entities[self.src] + self.sign * relations[self.edge],
                entities[self.tail] - entities[self.head])

    @torch.no_grad()
    def transfer(self, entities, relations, old_entities, old_relations):
        # Both endpoints of each translation must be available before the update.
        # Compute both sets of messages before writing either table.
        masks = ((self.dst >= old_entities) & (self.src < old_entities) & (self.edge < old_relations),
                 (self.rel >= old_relations) & (self.head < old_entities) & (self.tail < old_entities))
        result = []
        for table, index, values, mask in zip((entities, relations), (self.dst, self.rel),
                                               self.messages(entities, relations), masks, strict=True):
            rows = index[mask]
            counts = _counts(rows, len(table))
            matched = counts[:, 0] > 0
            table[matched] = _sum(rows, values[mask], len(table))[matched] / counts[matched]
            result.append(int(matched.sum()))
        return result


class LKGE(FineTune):
    """Online TransE reconstruction, transfer and frequency-weighted retention."""

    def __init__(self, *, regular_weight=0.01, reconstruct_weight=0.1,
                 embedding_transfer=True, reconstruction_reduction="mean"):
        for value in (regular_weight, reconstruct_weight):
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError("LKGE weights must be finite and nonnegative")
        if type(embedding_transfer) is not bool:
            raise ValueError("embedding_transfer must be a boolean")
        if reconstruction_reduction not in ("mean", "sum"):
            raise ValueError("reconstruction_reduction must be 'mean' or 'sum'")
        self.config = dict(regular_weight=regular_weight, reconstruct_weight=reconstruct_weight,
                           embedding_transfer=embedding_transfer, reconstruction_reduction=reconstruction_reduction)
        self.reference = ()
        self.counts = ()
        self.history = []

    def validate_model(self, model_cls):
        if model_cls is not TransE:
            message = f"LKGE only supports PyKEEN TransE. Received {model_cls.__name__}."
            warnings.warn(message, UserWarning, stacklevel=3)
            raise ValueError(message)

    @torch.no_grad()
    def before_training(self, model, train):
        self.validate_model(type(model))
        tables = _tables(model)
        self.graph = DeltaGraph(model, train)
        previous_sizes = [len(t) for t in self.reference] if self.reference else [0, 0]
        transferred = [0, 0]
        if self.reference and self.config["embedding_transfer"]:
            transferred = self.graph.transfer(*tables, *previous_sizes)
        self.total = []
        self.weights = []
        self.priors = []
        for i, current in enumerate(self.graph.counts):
            total = current.clone()
            if self.reference:
                old = self.counts[i]
                total[:len(old)] += old
                self.weights.append(old.to(tables[i]) / total[:len(old)].clamp_min(1))
                self.priors.append(self.reference[i] * old)
            self.total.append(total)
        self.info = dict(snapshot=len(self.history), training_triples=train.num_triples,
                         new_entities=len(tables[0])-previous_sizes[0],
                         new_relations=len(tables[1])-previous_sizes[1],
                         transferred_entities=transferred[0], transferred_relations=transferred[1])

    def training_options(self, model):
        if self.config["reconstruct_weight"] or (self.reference and self.config["regular_weight"]):
            return {"penalty": self.penalty}
        return {}

    def reconstruction(self, model):
        tables = _tables(model)
        errors = []
        for i, (table, index, values) in enumerate(zip(
                tables, (self.graph.dst, self.graph.rel), self.graph.messages(*tables), strict=True)):
            estimate = _sum(index, values, len(table))
            if self.priors:
                prior = self.priors[i]
                estimate[:len(prior)] += prior
            estimate = estimate / self.total[i].clamp_min(1)
            error = (table - estimate).square().sum()
            if self.config["reconstruction_reduction"] == "mean":
                error = error / len(table)
            errors.append(error)
        return sum(errors)

    def retention(self, model):
        loss = torch.zeros((), device=model.device)
        for table, old, weight in zip(_tables(model), self.reference, self.weights):
            loss = loss + (weight * (table[:len(old)] - old).square()).sum()
        return loss

    def penalty(self, model):
        loss = torch.zeros((), device=model.device)
        if self.config["regular_weight"] and self.reference:
            loss = loss + self.config["regular_weight"] * self.retention(model)
        if self.config["reconstruct_weight"]:
            loss = loss + self.config["reconstruct_weight"] * self.reconstruction(model)
        return loss

    @torch.no_grad()
    def after_training(self, model, train, past_train):
        self.info.update(reconstruction=float(self.reconstruction(model)), retention=float(self.retention(model)))
        self.history.append(self.info)
        self.reference = tuple(p.detach().clone() for p in _tables(model))
        self.counts = tuple(self.total)
        # Keep no historical edges or computation graphs in the strategy.
        del self.graph, self.priors, self.weights, self.total

    def state_dict(self):
        return dict(config=self.config, counts=self.counts, reference=self.reference, history=list(self.history))

    def load_state_dict(self, state):
        if state["config"] != self.config:
            raise ValueError("LKGE checkpoint configuration mismatch")
        self.counts, self.reference = state["counts"], state["reference"]
        self.history = list(state["history"])

    def save(self, directory):
        torch.save(self.state_dict(), Path(directory) / "trained_model" / "lkge.pt")
