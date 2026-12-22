"""Per-run strategies for continual training on append-only triple IDs."""
from random import Random

import torch
from pykeen.triples import TriplesFactory


class FineTune:
    """Train only on the current delta."""

    def validate_model(self, model_cls):
        """Check model support before dataset access."""

    def before_training(self, model, train):
        """Prepare per-snapshot state after expansion and before optimization."""

    def prepare(self, train: TriplesFactory) -> TriplesFactory:
        return train

    def training_options(self, model):
        """Optional arguments for the optimization loop."""
        return {}

    def fit_snapshot(self, method, model, train, lr, epochs, **kwargs):
        """Delegate optimization, allowing strategies to swap trainable representations."""
        return method(model, train, lr, epochs, **kwargs)

    def after_training(self, model, train, past_train):
        self.observe(train)

    def save(self, directory):
        """Persist any additional consolidation state."""

    def observe(self, train: TriplesFactory) -> None:
        """Consume the original delta after successful training."""


class EMR(FineTune):
    """Episodic memory replay with uniform reservoir sampling over training events."""

    def __init__(self, *, memory_size: int, seed: int):
        if type(memory_size) is not int or memory_size < 0:
            raise ValueError("memory_size must be a non-negative integer")
        self.memory_size = memory_size
        self._rng = Random(seed)
        self._memory: list[tuple[int, int, int]] = []
        self._seen = 0

    @property
    def stored(self) -> int:
        return len(self._memory)

    def prepare(self, train: TriplesFactory) -> TriplesFactory:
        if not self._memory:
            return train
        # Repeated observations affect sampling probability, but a positive
        # appears at most once in the combined training factory.
        replay = dict.fromkeys(self._memory)
        for row in train.mapped_triples.tolist():
            replay.pop(tuple(row), None)
        if not replay:
            return train
        current = train.mapped_triples
        combined = torch.cat((current, current.new_tensor(list(replay))))
        return train.clone_and_exchange_triples(mapped_triples=combined)

    def observe(self, train: TriplesFactory) -> None:
        if not self.memory_size:
            return
        # Algorithm R. Store values, never views into entire snapshot tensors.
        for row in train.mapped_triples.tolist():
            self._seen += 1
            if self._seen <= self.memory_size:
                self._memory.append(tuple(row))
            else:
                index = self._rng.randrange(self._seen)
                if index < self.memory_size:
                    self._memory[index] = tuple(row)

    def state_dict(self):
        return dict(memory_size=self.memory_size, memory=list(self._memory),
                    seen=self._seen, rng=self._rng.getstate())

    def load_state_dict(self, state):
        if self.memory_size != state["memory_size"]:
            raise ValueError("EMR checkpoint memory size mismatch")
        self._memory = list(state["memory"])
        self._seen = state["seen"]
        self._rng.setstate(state["rng"])


def make_strategy(name, options, seed):
    """Create fresh state for each run, independent of model and sampler RNGs."""
    if name == "fine_tune":
        if options:
            raise ValueError("fine_tune takes no strategy options")
        return FineTune()
    if name == "emr":
        if set(options) != {"memory_size"}:
            raise ValueError("emr requires exactly one option, memory_size")
        return EMR(memory_size=options["memory_size"], seed=seed)
    if name == "ewc":
        from .ewc import OnlineEWC
        return OnlineEWC(seed=seed, **options)
    if name == "lkge":
        from .lkge import LKGE
        return LKGE(**options)
    if name == "incde":
        from .incde import IncDE
        return IncDE(**options)
    if name == "fastkge":
        from .fastkge import FastKGE
        return FastKGE(**options)
    raise ValueError(f"Unknown strategy {name!r}. Choose 'fine_tune', 'emr', 'ewc', 'lkge', 'incde' or 'fastkge'.")
