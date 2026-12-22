"""Transfer learned state into a larger, natively constructed ERModel."""
from copy import deepcopy

import torch
from pykeen.models import ERModel
from pykeen.nn import Embedding


def embedding_tables(model):
    """Yield the physical tables allowed to grow along dimension zero."""
    seen = set()
    for kind in ("entity", "relation"):
        for rep in getattr(model, kind + "_representations"):
            if not isinstance(rep, Embedding):
                raise TypeError(f"Unsupported representation {type(rep)}")
            weight, = (m.weight for m in rep.modules() if isinstance(m, torch.nn.Embedding))
            if id(weight) in seen:
                raise ValueError("Shared embedding tables require a dedicated transfer policy")
            seen.add(id(weight))
            yield kind, weight


@torch.no_grad()
def resized_copy(model, factory):
    """Build the target for expand() when the original constructor is unavailable."""
    target = deepcopy(model)
    target.num_entities = factory.num_entities
    target.num_relations = factory.real_num_relations * (2 if model.use_inverse_triples else 1)
    for kind, size in (("entity", target.num_entities), ("relation", target.num_relations)):
        for rep in getattr(target, kind + "_representations"):
            table = rep._embeddings
            if rep.max_id == size:
                continue
            # Keep the Parameter object: some regularizers refer to it directly.
            rep.max_id = table.num_embeddings = size
            table.weight.set_(table.weight.new_empty(size, table.embedding_dim))
            rep.reset_parameters()
            rep.post_parameter_update()
    return target


@torch.no_grad()
def expand(model: ERModel, factory, build, *, previous=None, entity_init=None, relation_init=None) -> ERModel:
    """Expand to an append-only factory using the original constructor configuration."""
    if previous is not None:
        if (previous.num_entities, previous.real_num_relations) != (
            model.num_entities, model.num_relations // (2 if model.use_inverse_triples else 1)
        ):
            raise ValueError("Previous factory does not match model capacity")
        for kind in ("entity", "relation"):
            labels = getattr(previous, kind + "_to_id")
            current = getattr(factory, kind + "_to_id")
            if any(current.get(label) != i for label, i in labels.items()):
                raise ValueError(f"Changed {kind} IDs")
    inverse = getattr(factory, "create_inverse_triples", model.use_inverse_triples)
    expected_relations = factory.real_num_relations * (2 if inverse else 1)
    if model.use_inverse_triples != inverse:
        raise ValueError("Inverse policy changed")
    if factory.num_entities < model.num_entities or expected_relations < model.num_relations:
        raise ValueError("Cannot shrink a snapshot vocabulary")
    if relation_init is not None and inverse:
        raise ValueError("Custom relation initialization requires explicit forward-only IDs")
    if (model.num_entities, model.num_relations) == (factory.num_entities, expected_relations):
        return model
    first = next(model.parameters())
    target = build(factory).to(device=first.device, dtype=first.dtype)
    if target.num_entities != factory.num_entities:
        raise ValueError("Builder did not use the expanded entity vocabulary")
    if target.use_inverse_triples != inverse or target.num_relations != expected_relations:
        raise ValueError("Builder must preserve the inverse policy and use the new factory")
    if type(target) is not type(model):
        raise ValueError("Model type changed")
    tables = {id(weight): (factory.entity_to_id, entity_init) if kind == "entity"
              else (factory.relation_to_id, relation_init)
              for kind, weight in embedding_tables(target)}

    source = model.state_dict(keep_vars=True)
    state = target.state_dict(keep_vars=True)
    if source.keys() != state.keys():
        raise ValueError("Incompatible state keys")
    for name, dest in state.items():
        old = source[name]
        if old.dtype != dest.dtype:
            raise TypeError(f"Incompatible dtype for {name}")
        if isinstance(dest, torch.nn.Parameter):
            dest.requires_grad_(old.requires_grad)
        if old.shape == dest.shape:
            dest.copy_(old)
            continue
        if id(dest) not in tables or old.shape[1:] != dest.shape[1:] or len(old) >= len(dest):
            raise ValueError(f"Unexpected shape change for {name}")
        dest[:len(old)].copy_(old)
        mapping, init = tables[id(dest)]
        if init is not None:
            suffix = dest[len(old):]
            values = init(old.clone(), suffix.clone(), sorted(mapping, key=mapping.get))
            if not isinstance(values, torch.Tensor) or values.device != suffix.device or values.dtype != suffix.dtype:
                raise TypeError(f"Initializer must preserve device and dtype for {name}")
            if values.shape != suffix.shape or not torch.isfinite(values).all():
                raise ValueError(f"Invalid initializer output for {name}")
            suffix.copy_(values)
    return target.train(model.training)

