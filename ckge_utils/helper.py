"""Persistence and historical evaluation."""
import os
import pickle

import torch
from pykeen.evaluation import RankBasedEvaluator
from .snapshots import create_triples_factory


def evaluate(model, tests, filters):
    """Evaluate every historical test split over the current vocabulary."""
    return [RankBasedEvaluator().evaluate(
        model, mapped_triples=test.mapped_triples, additional_filter_triples=filters, use_tqdm=False
    ).to_dict() for test in tests]


def save_snapshot(model, train_tf, snapshot_dir):
    """
    Saves the trained embeddings and the mapping dictionaries after training a CKGE model in 
    a snapshot.

    Args:
        model (PyKEEN model): trained PyKEEN model
        train_tf (TripleFactory): TripleFactory used for training
        snapshot_dir (str): directory where to save the trained dir
    
    """
    save_dir = os.path.join(snapshot_dir, "trained_model")
    os.makedirs(save_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(save_dir, "model_state.pt"))
    with open(os.path.join(save_dir, "entity_to_id.pkl"), "wb") as f:
        pickle.dump(train_tf.entity_to_id, f)
    with open(os.path.join(save_dir, "relation_to_id.pkl"), "wb") as f:
        pickle.dump(train_tf.relation_to_id, f)




def get_metrics(number_snapshots, test_list, total_results):
    """Aggregate realistic tail ranks, excluding undefined retention ratios."""
    n = number_snapshots
    if not n or len(test_list) != n or len(total_results) != n:
        raise ValueError("Inconsistent history")
    sizes = [len(t.mapped_triples) for t in test_list]
    if min(sizes) == 0:
        raise ValueError("Empty evaluation split")
    result = {}
    for key, name in (("inverse_harmonic_mean_rank", "mrr"), ("hits_at_1", "hits@1"),
                      ("hits_at_3", "hits@3"), ("hits_at_10", "hits@10")):
        final = [row["tail"]["realistic"][key] for row in total_results[n-1]]
        result[name] = sum(w*x for w, x in zip(sizes, final, strict=True)) / sum(sizes)
        if name in ("mrr", "hits@3"):
            suffix = "mrr" if name == "mrr" else "h3"
            initial = [total_results[i][i]["tail"]["realistic"][key] for i in range(n)]
            valid = [i for i in range(n-1) if initial[i] > 0]
            denominator = sum(sizes[i] for i in valid)
            result["macro_new_"+suffix] = sum(initial[1:]) / (n-1) if n > 1 else None
            result["new_"+suffix] = (
                sum(sizes[i]*initial[i] for i in range(1, n)) / sum(sizes[1:]) if n > 1 else None
            )
            result["cf_"+suffix] = sum(sizes[i]*final[i]/initial[i] for i in valid) / denominator if valid else None
            result["acf_"+suffix] = sum(
                sizes[i]*(final[i]/initial[i]-1)/(n-1-i) for i in valid
            ) / denominator if valid else None
    result["new_cf"] = result["cf_h3"]
    return result
