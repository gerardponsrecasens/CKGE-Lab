"""Run continual training with PyKEEN."""
import json
import os
import warnings
from copy import deepcopy

import pandas as pd
import torch
from pykeen.evaluation import RankBasedEvaluator
from pykeen.models import ERModel, model_resolver
from pykeen.stoppers import EarlyStopper
from pykeen.training import SLCWATrainingLoop

from .strategies import EMR, make_strategy
from .expand_models import expand
from .helper import evaluate, get_metrics, save_snapshot
from .initialization import resolve
from .snapshots import FACTORY_INVERSES, create_triples_factory, model_options


class ConsolidationLoop(SLCWATrainingLoop):
    """Use PyKEEN's own sub-batch weighting for mean-reduced losses."""

    def _process_batch(self, batch, start, stop, **kwargs):
        loss = super()._process_batch(batch=batch, start=start, stop=stop, **kwargs)
        if start and self.model.loss.reduction != "mean":
            return loss
        return loss + self.penalty(self.model)


def fit(model, train, lr, epochs, *, penalty=None, incde=None, **kwargs):
    """Train existing weights with fresh Adam moments for this snapshot."""
    if incde is not None:
        from .incde import IncDELoop
        with incde.training(model, epochs, kwargs.get("stopper")):
            return _fit(model, train, lr, epochs, IncDELoop, policy=incde, **kwargs)
    loop_cls = SLCWATrainingLoop if penalty is None else ConsolidationLoop
    return _fit(model, train, lr, epochs, loop_cls, penalty=penalty, **kwargs)


def _fit(model, train, lr, epochs, loop_cls, *, policy=None, penalty=None, **kwargs):
    optimizer = torch.optim.Adam(model.get_grad_params(), lr=lr)
    if FACTORY_INVERSES:
        # Older loops check for optimizer state before the first step. Adam lazily
        # fills empty per-parameter dictionaries on the first real gradient.
        for parameter in model.get_grad_params():
            optimizer.state.setdefault(parameter, {})
    loop = loop_cls(model=model, optimizer=optimizer, triples_factory=train,
                             automatic_memory_optimization=False)
    if policy is not None:
        loop.policy = policy
    if penalty is not None:
        loop.penalty = penalty
    return loop.train(triples_factory=train, num_epochs=epochs, continue_training=True, **kwargs)


def train_CKGE(embedding_model, dataset_name, number_snapshots, embedding_dimension,
               lr_0, lr_inc, epochs_0, epochs_inc, random_seed, initialization_args=None,
               inverse_triples=False, dashboarding=False, *, model_kwargs=None, method=fit,
               relation_init=None, device=None, strategy="fine_tune", strategy_kwargs=None):
    """Train on delta splits, evaluate historical tests and persist each snapshot."""
    if number_snapshots < 1:
        raise ValueError("Expected at least one snapshot")
    if min(epochs_0, epochs_inc) < 0:
        raise ValueError("Epoch counts must be nonnegative")
    if inverse_triples and relation_init is not None:
        raise ValueError("Custom relation initialization requires forward-only IDs")
    strategy_kwargs = dict(strategy_kwargs or {})
    learner = make_strategy(strategy, strategy_kwargs, random_seed)
    replay = []
    past_train = [] if strategy == "ewc" else None
    model_cls = model_resolver.lookup(embedding_model)
    learner.validate_model(model_cls)
    if not issubclass(model_cls, ERModel):
        raise TypeError("Continual expansion requires an ERModel subclass")
    model_name = embedding_model if isinstance(embedding_model, str) else model_cls.__name__
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    config = initialization_args or {"method": "random"}
    initialization = config["method"]
    options = config.get("args", {})
    random_noise = options.get("random_noise", 0)
    coverage = {}
    if initialization == "schema":
        options = {**options, "_coverage": coverage}
    entity_init = resolve(initialization, options)
    if callable(initialization):
        initialization = getattr(initialization, "__name__", "custom")

    def build(factory):
        return model_cls(
            triples_factory=factory, embedding_dim=embedding_dimension,
            random_seed=random_seed, **model_options(inverse_triples), **deepcopy(model_kwargs or {}))

    schema_coverage = []
    total_results, test_list, filters, losses = {}, [], [], []
    previous = entities = relations = None
    for snapshot in range(number_snapshots):
        train, valid, test = create_triples_factory(dataset_name, snapshot, entities, relations, inverse_triples)
        entities, relations = train.entity_to_id, train.relation_to_id
        coverage.clear()
        if snapshot:
            model = expand(model, train, build, previous=previous, entity_init=entity_init, relation_init=relation_init)
        else:
            model = build(train).to(device)
        if coverage:
            schema_coverage.append({"snapshot": snapshot, **coverage})
            if not coverage["matched"]:
                warnings.warn(f"Snapshot {snapshot}: no new entity shares a class with historical "
                              "entities. All new rows kept native initialization. Check class_dict keys.",
                              stacklevel=2)
        previous = train
        learner.before_training(model, train)
        training = learner.prepare(train)
        stopper_cls = getattr(learner, "stopper_cls", EarlyStopper)
        stopper = stopper_cls(model=model, evaluator=RankBasedEvaluator(), training_triples_factory=training,
                               evaluation_triples_factory=valid, patience=2, frequency=10, metric="hits@3")
        # Batch-normalized models drop incomplete batches, even during zero-epoch setup.
        instances = training.num_triples * (2 if model.use_inverse_triples else 1)
        batch_size = learner.config["batch_size"] if strategy == "incde" and snapshot else 256
        losses.append(learner.fit_snapshot(method, model, training, lr_inc if snapshot else lr_0, epochs_inc if snapshot else epochs_0,
                             batch_size=min(batch_size, instances), stopper=stopper, **learner.training_options(model)))
        learner.after_training(model, train, past_train)
        if past_train is not None:
            past_train.append(train.mapped_triples)
        if isinstance(learner, EMR):
            replay.append(dict(snapshot=snapshot, current=train.num_triples,
                               replayed=training.num_triples - train.num_triples, stored=learner.stored))
        test_list.append(test)
        filters.extend([train.mapped_triples, valid.mapped_triples])
        total_results[snapshot] = evaluate(model, test_list, filters)
        directory = f"data/{dataset_name}/{snapshot}"
        save_snapshot(model, train, directory)
        learner.save(directory)

    os.makedirs("results", exist_ok=True)
    metrics = get_metrics(number_snapshots, test_list, total_results)

    # Store the results

    report = {'strategy': strategy, 'strategy_kwargs': strategy_kwargs,
              'epochs': [epochs_0, epochs_inc], 'inverse_triples': inverse_triples,
              'method': getattr(method, '__name__', type(method).__name__), 'losses':losses, 'dataset': dataset_name, 'emb_dim': embedding_dimension, 'seed': random_seed, 'init': initialization,
            'RN': random_noise, 'model': model_name, 'model_class': model_cls.__qualname__,
              'model_kwargs': json.loads(json.dumps(model_kwargs or {}, default=str)), 'lr_0': lr_0, 'lr_inc': lr_inc, 'total_results': total_results, 'metrics':metrics}

    if initialization == "schema":
        report["schema_coverage"] = schema_coverage

    report_path = './results/' + dataset_name + '_' + model_name + '_' + initialization + '_' +str(lr_inc)+'_'+ str(random_noise)+ '_' +str(random_seed)

    if isinstance(learner, EMR):
        report["replay"] = replay
        report_path += f"_emr_{learner.memory_size}"

    if strategy in ("ewc", "lkge", "incde", "fastkge"):
        report[strategy] = learner.history
        report["strategy_kwargs"] = learner.config
        if strategy == "ewc":
            report_path += f"_ewc_{learner.ewc_lambda}"
        elif strategy == "fastkge":
            cfg = learner.config
            report_path += (f"_fastkge_{cfg['entity_layers']}_{cfg['entity_rank']}"
                            f"_{cfg['relation_rank']}_{cfg['adaptive_rank']}")
        elif strategy == "incde":
            cfg = learner.config
            report_path += (f"_incde_{cfg['layer_size']}_{cfg['batch_size']}"
                            f"_{cfg['warmup_epochs']}_{cfg['distill_weight']}")
        else:
            cfg = learner.config
            report_path += (f"_lkge_{cfg['regular_weight']}_{cfg['reconstruct_weight']}"
                            f"_{cfg['embedding_transfer']}_{cfg['reconstruction_reduction']}")

    with open(report_path+'.json', 'w') as f:
        json.dump(report, f)

    
    metrics = pd.DataFrame({k: [v] for k, v in metrics.items()})
    cols_to_keep = ['acf_mrr', 'new_mrr','mrr', 'hits@1', 'hits@3', 'hits@10']
    metrics = metrics[cols_to_keep]
    metrics.rename(columns={'acf_mrr': 'ACF', 'new_mrr': 'Ω_new'}, inplace=True)
    metrics.attrs["ckge_report"] = report
    if dashboarding:
        from .dashboard import launch_dashboard
        launch_dashboard(report)
    return model, metrics
