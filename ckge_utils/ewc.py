"""Online EWC with one moving anchor and one accumulated diagonal."""
import math
from pathlib import Path

import torch

from .expand_models import embedding_tables
from .fisher import coordinates, pairwise_fisher, trainable
from .strategies import FineTune


class OnlineEWC(FineTune):
    def __init__(self, *, seed, ewc_lambda, decay=1.0, fisher_estimator="pairwise",
                 fisher_samples=1024, num_negatives=5, temperature=1.0, weighting="snapshot"):
        for name, value in (("ewc_lambda", ewc_lambda), ("decay", decay), ("temperature", temperature)):
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if decay > 1 or temperature == 0:
            raise ValueError("Require decay in [0,1] and positive temperature")
        if fisher_samples is not None and (type(fisher_samples) is not int or fisher_samples < 1):
            raise ValueError("fisher_samples must be positive or None")
        if type(num_negatives) is not int or num_negatives < 1:
            raise ValueError("num_negatives must be a positive integer")
        if fisher_estimator != "pairwise" or weighting not in ("snapshot", "triple"):
            raise ValueError("Expected pairwise Fisher with snapshot or triple weighting")
        self.seed = seed
        self.ewc_lambda = ewc_lambda
        self.decay = decay
        self.weighting = weighting
        self.sampling = dict(fisher_samples=fisher_samples, num_negatives=num_negatives,
                             temperature=temperature)
        self.config = dict(ewc_lambda=ewc_lambda, decay=decay, weighting=weighting,
                           fisher_estimator=fisher_estimator, **self.sampling)
        self.reference = {}
        self.fisher = {}
        self.history = []

    def validate(self, model):
        params = trainable(model)
        if params.keys() != self.reference.keys() or params.keys() != self.fisher.keys():
            raise ValueError("EWC parameter names changed")
        tables = {id(p) for _, p in embedding_tables(model)}
        for name, p in params.items():
            old = self.reference[name]
            if old.dtype != p.dtype or self.fisher[name].shape != coordinates(old).shape:
                raise ValueError(f"Incompatible EWC state for {name}")
            if p.shape != old.shape and not (
                id(p) in tables and p.shape[1:] == old.shape[1:] and len(p) > len(old)
            ):
                raise ValueError(f"Unexpected parameter growth for {name}")

    def training_options(self, model):
        if not self.ewc_lambda or not self.reference:
            return {}
        self.validate(model)
        return {"penalty": self.penalty}

    def penalty(self, model):
        total = torch.zeros((), device=model.device)
        for name, p in trainable(model).items():
            anchor = self.reference[name]
            prefix = p if p.shape == anchor.shape else p[:len(anchor)]
            total = total + (self.fisher[name] * coordinates(prefix - anchor).square()).sum()
        return total * (self.ewc_lambda / 2)

    def after_training(self, model, train, past_train):
        if not self.ewc_lambda:
            return
        if self.reference:
            self.validate(model)
        snapshot = len(self.history)
        fresh, info = pairwise_fisher(model, train, past_train, seed=self.seed + snapshot, **self.sampling)
        for name, value in fresh.items():
            if self.weighting == "triple":
                value.mul_(train.num_triples)
            if name in self.fisher:
                old = self.fisher[name]
                prefix = value if value.shape == old.shape else value[:len(old)]
                prefix.add_(old, alpha=self.decay)
            if not value.isfinite().all():
                raise FloatingPointError(f"Nonfinite accumulated importance for {name}")
        self.fisher = fresh
        self.reference = {k: p.detach().clone() for k, p in trainable(model).items()}
        self.history.append(dict(snapshot=snapshot, **info))

    def state_dict(self):
        return dict(reference=self.reference, fisher=self.fisher, history=list(self.history),
                    config=self.config, seed=self.seed)

    def load_state_dict(self, state):
        if state["config"] != self.config or state["seed"] != self.seed:
            raise ValueError("EWC checkpoint configuration mismatch")
        self.reference = state["reference"]
        self.fisher = state["fisher"]
        self.history = list(state["history"])

    def save(self, directory):
        if self.ewc_lambda:
            torch.save(self.state_dict(), Path(directory) / "trained_model" / "ewc.pt")
