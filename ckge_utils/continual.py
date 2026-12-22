"""Update an existing PyKEEN model without a snapshot directory or evaluation splits."""

import csv
from copy import deepcopy
from math import isfinite
from os import PathLike
from pathlib import Path

import numpy as np
import torch
from pykeen.models import ERModel
from pykeen.triples import TriplesFactory
from pykeen.utils import set_random_seed

from .expand_models import embedding_tables, expand, resized_copy
from .snapshots import extend, factory_options
from .strategies import make_strategy
from .train import fit


def _mapping(mapping):
    if not mapping or any(
        not isinstance(k, str) or not isinstance(i, (int, np.integer)) for k, i in mapping.items()
    ):
        raise ValueError("Provide the original nonempty label-to-integer mappings")
    return extend({str(k): int(i) for k, i in mapping.items()}, ())


def _vocabulary(entities, relations, inverse):
    return TriplesFactory(
        mapped_triples=torch.empty((0, 3), dtype=torch.long),
        entity_to_id=entities,
        relation_to_id=relations,
        **factory_options(inverse),
    )


def _delta(triples, entities, relations, inverse):
    if isinstance(triples, TriplesFactory):
        triples = triples.label_triples(triples.mapped_triples.cpu())
    elif isinstance(triples, (str, PathLike)):
        with Path(triples).open(encoding="utf-8-sig", newline="") as stream:
            triples = list(csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE))
    rows = np.asarray(list(triples), dtype=object)
    if rows.shape == (3,) and all(isinstance(x, str) for x in rows):
        rows = rows.reshape(1, 3)
    if (
        rows.ndim != 2
        or rows.shape[1] != 3
        or not len(rows)
        or any(not isinstance(label, str) or not label.strip() for label in rows.flat)
    ):
        raise ValueError("Expected a nonempty batch of (head, relation, tail) string labels")
    rows = rows.astype(str)
    return TriplesFactory.from_labeled_triples(
        rows,
        entity_to_id=extend(entities, rows[:, (0, 2)].flat),
        relation_to_id=extend(relations, rows[:, 1]),
        compact_id=False,
        filter_out_candidate_inverse_relations=False,
        **factory_options(inverse),
    )


class ContinualModel:
    """Attach a trained ERModel to its original vocabulary and accept successive deltas.

    Supply the original training TriplesFactory, or both ID maps when historical
    facts are unavailable. A fresh strategy is initialized from the baseline once.
    Use load() to resume an existing continual run with its accumulated state.
    """

    def __init__(
        self,
        model,
        training=None,
        *,
        entity_to_id=None,
        relation_to_id=None,
        strategy="fine_tune",
        strategy_kwargs=None,
        random_seed=42,
    ):
        if training is not None:
            if (
                not isinstance(training, TriplesFactory)
                or entity_to_id is not None
                or relation_to_id is not None
            ):
                raise ValueError("Pass either a labeled training TriplesFactory or the two original ID maps")
            entity_to_id, relation_to_id = training.entity_to_id, training.relation_to_id
        self._setup(model, entity_to_id, relation_to_id, strategy, strategy_kwargs, random_seed)
        if training is None:
            training = self._vocabulary
        if (
            getattr(training, "create_inverse_triples", model.use_inverse_triples)
            != model.use_inverse_triples
        ):
            raise ValueError("Training factory and model disagree on inverse triples")
        needs_rows = (
            strategy == "lkge" or self._uses_history or (strategy == "emr" and self._policy.memory_size)
        )
        if needs_rows and not training.num_triples:
            raise ValueError(f"{strategy} needs the original training triples to initialize its state")
        self._policy.before_training(model, training)
        self._policy.after_training(model, training, self._past)
        if self._uses_history:
            self._past.append(training.mapped_triples.detach().cpu().clone())

    def _setup(self, model, entities, relations, strategy, options, seed):
        if not isinstance(model, ERModel):
            raise TypeError("Expected a trained PyKEEN ERModel")
        self.model = model
        self.strategy = strategy
        self._options = dict(options or {})
        self._seed = seed
        self.step = 0
        self._policy = make_strategy(strategy, self._options, seed)
        self._policy.validate_model(type(model))
        self._uses_history = strategy == "ewc" and bool(self._policy.ewc_lambda)
        self._past = []
        self._vocabulary = _vocabulary(_mapping(entities), _mapping(relations), model.use_inverse_triples)
        if (
            self._vocabulary.num_entities != model.num_entities
            or self._vocabulary.real_num_relations * (2 if model.use_inverse_triples else 1)
            != model.num_relations
        ):
            raise ValueError("Original ID mappings do not match model capacity")
        for kind, table in embedding_tables(model):
            if len(table) != (model.num_entities if kind == "entity" else model.num_relations):
                raise ValueError(f"Unexpected {kind} table capacity")

    @property
    def entity_to_id(self):
        return self._vocabulary.entity_to_id.copy()

    @property
    def relation_to_id(self):
        return self._vocabulary.relation_to_id.copy()

    def update(self, triples, *, epochs=1, lr=0.001, batch_size=256, entity_init=None, relation_init=None):
        """Train on labeled rows, a headerless TSV path, or a separately mapped TriplesFactory.

        Return epoch losses. The new model is available as self.model. Commit only
        after expansion, fitting, and consolidation have all succeeded.
        """
        if type(epochs) is not int or epochs < 0 or type(batch_size) is not int or batch_size < 1:
            raise ValueError("Use a nonnegative epoch count and a positive batch size")
        if not isfinite(lr) or lr <= 0:
            raise ValueError("Learning rate must be finite and positive")
        old = self.model
        train = _delta(
            triples, self._vocabulary.entity_to_id, self._vocabulary.relation_to_id, old.use_inverse_triples
        )
        set_random_seed(self._seed + self.step + 1)
        model = expand(
            old,
            train,
            lambda tf: resized_copy(old, tf),
            previous=self._vocabulary,
            entity_init=entity_init,
            relation_init=relation_init,
        )
        if model is old:
            model = deepcopy(old)
        policy = deepcopy(self._policy)
        policy.before_training(model, train)
        current = policy.prepare(train)
        instances = current.num_triples * (2 if model.use_inverse_triples else 1)
        if self.strategy == "incde":
            batch_size = min(batch_size, policy.config["batch_size"])
        losses = policy.fit_snapshot(
            fit,
            model,
            current,
            lr,
            epochs,
            batch_size=min(instances, batch_size),
            use_tqdm=False,
            **policy.training_options(model),
        )
        if not all(map(isfinite, losses)) or any(not torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError("Nonfinite update, previous model retained")
        policy.after_training(model, train, self._past)
        self._vocabulary = _vocabulary(train.entity_to_id, train.relation_to_id, old.use_inverse_triples)
        if self._uses_history:
            self._past.append(train.mapped_triples)
        self.model, self._policy = model.train(old.training), policy
        self.step += 1
        return losses

    def save(self, path):
        """Save tensors, ID maps and strategy state. Active EWC includes past training facts."""
        torch.save(
            dict(
                model=self.model.state_dict(),
                model_name=type(self.model).__qualname__,
                dtype=next(self.model.parameters()).dtype,
                training=self.model.training,
                frozen=[k for k, p in self.model.named_parameters() if not p.requires_grad],
                inverse=self.model.use_inverse_triples,
                entities=self.entity_to_id,
                relations=self.relation_to_id,
                strategy=self.strategy,
                options=self._options,
                policy=self._policy.state_dict() if hasattr(self._policy, "state_dict") else None,
                past=self._past,
                seed=self._seed,
                step=self.step,
            ),
            path,
        )

    @classmethod
    def load(cls, path, build, *, device="cpu"):
        """Restore a session. build(factory) must reproduce the original model configuration."""
        state = torch.load(path, weights_only=True, map_location=device)
        factory = _vocabulary(state["entities"], state["relations"], state["inverse"])
        model = build(factory).to(device=device, dtype=state["dtype"])
        if type(model).__qualname__ != state["model_name"] or model.use_inverse_triples != state["inverse"]:
            raise ValueError("Model type or inverse policy differs from checkpoint")
        model.load_state_dict(state["model"])
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name not in state["frozen"])
        obj = cls.__new__(cls)
        obj._setup(
            model.train(state["training"]),
            state["entities"],
            state["relations"],
            state["strategy"],
            state["options"],
            state["seed"],
        )
        if state["policy"] is not None:
            obj._policy.load_state_dict(state["policy"])
        obj._past = [x.cpu() for x in state["past"]]
        obj.step = state["step"]
        return obj
