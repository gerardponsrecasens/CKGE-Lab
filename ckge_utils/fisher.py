"""Reference diagonal Fisher for sampled Bernoulli ranking comparisons."""
from contextlib import contextmanager
from random import Random

import torch

from .expand_models import embedding_tables


def coordinates(value):
    """Treat real and imaginary parts as independent real coordinates."""
    return torch.view_as_real(value) if value.is_complex() else value


def trainable(model):
    return {name: p for name, p in model.named_parameters() if p.requires_grad}


def corrupt(triple, known, size, rng):
    """Uniform rejection sampling, with exhaustive fallback for dense queries."""
    h, r, t = triple
    for _ in range(32):
        e = rng.randrange(size)
        candidate = (e, r, t) if rng.randrange(2) else (h, r, e)
        if candidate not in known:
            return candidate
    valid = [x for e in range(size) for x in ((e, r, t), (h, r, e)) if x not in known]
    return rng.choice(valid) if valid else None


@contextmanager
def evaluation(model):
    modes = [(m, m.training) for m in model.modules()]
    buffers = [(b, b.detach().clone()) for b in model.buffers()]
    try:
        model.eval()
        with torch.random.fork_rng(), torch.enable_grad():
            yield
    finally:
        with torch.no_grad():
            for buf, old in buffers:
                if not torch.equal(buf, old):
                    buf.copy_(old)
        for module, mode in modes:
            module.training = mode


def orientations(model, pair):
    if not model.use_inverse_triples:
        yield pair
        return
    inverter = model.relation_inverter
    for reverse in (False, True):
        # PyKEEN 1.10.x calls this operation map().
        convert = getattr(inverter, "to_internal_batch", None) or inverter.map
        mapped = convert(batch=pair.clone(), index=1, invert=reverse)
        yield mapped.flip(1) if reverse else mapped


def pairwise_fisher(model, train, past_train, *, seed, fisher_samples, num_negatives, temperature):
    """Average individual weighted squared logit derivatives, never batch gradients."""
    rng = Random(seed)
    triples = list(map(tuple, train.mapped_triples.tolist()))
    known = set(triples)
    for previous in past_train:
        known.update(map(tuple, previous.tolist()))
    if fisher_samples is not None and fisher_samples < len(triples):
        triples = rng.sample(triples, fisher_samples)
    params = trainable(model)
    fisher = {k: torch.zeros_like(coordinates(p)) for k, p in params.items()}
    comparisons = skipped = 0
    with evaluation(model):
        for triple in triples:
            for _ in range(num_negatives):
                negative = corrupt(triple, known, train.num_entities, rng)
                if negative is None:
                    skipped += 1
                    break
                pair = torch.tensor([triple, negative], device=model.device)
                for batch in orientations(model, pair):
                    positive, negative_score = model.score_hrt(batch).reshape(2)
                    z = (positive - negative_score) / temperature
                    weight = z.detach().sigmoid() * (-z.detach()).sigmoid()
                    grads = torch.autograd.grad(z, tuple(params.values()), allow_unused=True)
                    for name, grad in zip(params, grads, strict=True):
                        if grad is not None:
                            fisher[name].add_(coordinates(grad).square() * weight)
                    comparisons += 1

    for name, value in fisher.items():
        value.div_(max(1, comparisons))
        if not value.isfinite().all():
            raise FloatingPointError(f"Nonfinite Fisher for {name}")
    tables = {id(p): kind for kind, p in embedding_tables(model)}
    coverage = {name: dict(kind=tables[id(p)], rows=len(p),
                           nonzero=int(fisher[name].reshape(len(p), -1).any(dim=1).sum()))
                for name, p in params.items() if id(p) in tables}
    return fisher, dict(sampled=len(triples), skipped=skipped, comparisons=comparisons, coverage=coverage)
