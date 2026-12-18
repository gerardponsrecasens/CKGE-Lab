"""Run continual fine-tuning with PyKEEN."""
import json
import os
from copy import deepcopy

import pandas as pd
import torch
from pykeen.evaluation import RankBasedEvaluator
from pykeen.models import ERModel, model_resolver
from pykeen.stoppers import EarlyStopper
from pykeen.training import SLCWATrainingLoop

from .expand_models import expand
from .helper import evaluate, get_metrics, save_snapshot
from .initialization import resolve
from .snapshots import FACTORY_INVERSES, create_triples_factory, model_options


def fit(model, train, lr, epochs, **kwargs):
    """Train existing weights with fresh Adam moments for this snapshot."""
    optimizer = torch.optim.Adam(model.get_grad_params(), lr=lr)
    if FACTORY_INVERSES:
        # Older loops check for optimizer state before the first step. Adam lazily
        # fills empty per-parameter dictionaries on the first real gradient.
        for parameter in model.get_grad_params():
            optimizer.state.setdefault(parameter, {})
    loop = SLCWATrainingLoop(model=model, optimizer=optimizer, triples_factory=train,
                             automatic_memory_optimization=False)
    return loop.train(triples_factory=train, num_epochs=epochs, continue_training=True, **kwargs)


def train_CKGE(embedding_model, dataset_name, number_snapshots, embedding_dimension,
               lr_0, lr_inc, epochs_0, epochs_inc, random_seed, initialization_args=None,
               inverse_triples=False, dashboarding=False, *, model_kwargs=None, method=fit,
               relation_init=None, device=None):
    """Train on delta splits, evaluate historical tests and persist each snapshot."""
    if number_snapshots < 1:
        raise ValueError("Expected at least one snapshot")
    if min(epochs_0, epochs_inc) < 0:
        raise ValueError("Epoch counts must be nonnegative")
    if inverse_triples and relation_init is not None:
        raise ValueError("Custom relation initialization requires forward-only IDs")
    model_cls = model_resolver.lookup(embedding_model)
    if not issubclass(model_cls, ERModel):
        raise TypeError("Continual expansion requires an ERModel subclass")
    model_name = embedding_model if isinstance(embedding_model, str) else model_cls.__name__
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    config = initialization_args or {"method": "random"}
    initialization = config["method"]
    options = config.get("args", {})
    random_noise = options.get("random_noise", 0)
    entity_init = resolve(initialization, options)
    if callable(initialization):
        initialization = getattr(initialization, "__name__", "custom")

    def build(factory):
        return model_cls(
            triples_factory=factory, embedding_dim=embedding_dimension,
            random_seed=random_seed, **model_options(inverse_triples), **deepcopy(model_kwargs or {}))

    total_results, test_list, filters, losses = {}, [], [], []
    previous = entities = relations = None
    for snapshot in range(number_snapshots):
        train, valid, test = create_triples_factory(dataset_name, snapshot, entities, relations, inverse_triples)
        entities, relations = train.entity_to_id, train.relation_to_id
        if snapshot:
            model = expand(model, train, build, previous=previous, entity_init=entity_init, relation_init=relation_init)
        else:
            model = build(train).to(device)
        previous = train
        stopper = EarlyStopper(model=model, evaluator=RankBasedEvaluator(), training_triples_factory=train,
                               evaluation_triples_factory=valid, patience=2, frequency=10, metric="hits@3")
        # Batch-normalized models drop incomplete batches, even during zero-epoch setup.
        instances = train.num_triples * (2 if model.use_inverse_triples else 1)
        losses.append(method(model, train, lr_inc if snapshot else lr_0, epochs_inc if snapshot else epochs_0,
                             batch_size=min(256, instances), stopper=stopper))
        test_list.append(test)
        filters.extend([train.mapped_triples, valid.mapped_triples])
        total_results[snapshot] = evaluate(model, test_list, filters)
        save_snapshot(model, train, f"data/{dataset_name}/{snapshot}")

    os.makedirs("results", exist_ok=True)
    metrics = get_metrics(number_snapshots, test_list, total_results)

    # Store the results

    report = {'epochs': [epochs_0, epochs_inc], 'inverse_triples': inverse_triples,
              'method': getattr(method, '__name__', type(method).__name__), 'losses':losses, 'dataset': dataset_name, 'emb_dim': embedding_dimension, 'seed': random_seed, 'init': initialization,
            'RN': random_noise, 'model': model_name, 'model_class': model_cls.__qualname__,
              'model_kwargs': json.loads(json.dumps(model_kwargs or {}, default=str)), 'lr_0': lr_0, 'lr_inc': lr_inc, 'total_results': total_results, 'metrics':metrics}

    report_path = './results/' + dataset_name + '_' + model_name + '_' + initialization + '_' +str(lr_inc)+'_'+ str(random_noise)+ '_' +str(random_seed)

    with open(report_path+'.json', 'w') as f:
        json.dump(report, f)

    
    metrics = pd.DataFrame({k: [v] for k, v in metrics.items()}).round(3)
    cols_to_keep = ['acf_mrr', 'new_mrr','mrr', 'hits@1', 'hits@3', 'hits@10']
    metrics = metrics[cols_to_keep]
    metrics.rename(columns={'acf_mrr': 'ACF', 'new_mrr': 'Ω_new'}, inplace=True)
    metrics.attrs["ckge_report"] = report
    if dashboarding:
        from .dashboard import launch_dashboard
        launch_dashboard(report)
    return model, metrics
