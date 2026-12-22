# Continual knowledge graph embeddings with PyKEEN

## Run a five-snapshot experiment

~~~python
from ckge_utils import train_CKGE

model, summary = train_CKGE(
    embedding_model="DistMult",
    dataset_name="FBinc-S",
    number_snapshots=5,
    embedding_dimension=16,
    lr_0=0.001, lr_inc=0.001,
    epochs_0=1, epochs_inc=1,
    random_seed=42,
    initialization_args={"method": "random"},
    device="cpu",
)
print(summary)
~~~

The dataset should have snapshots 0 through N. Each data/DATASET/STEP directory contains train.txt, valid.txt and test.txt. Each line contains a head, relation and tail separated by tabs, without a header. Training files are updates. Validation and test labels must already occur in training by that step. Supply your own dataset in the same layout.

## Fine-tuning and episodic memory replay (EMR)

The default `strategy="fine_tune"` preserves the original workflow. To replay up to k past training triples per update, add the following arguments to the same call.

~~~python
model, summary = train_CKGE(
    embedding_model="DistMult", dataset_name="FBinc-S", number_snapshots=5,
    embedding_dimension=16, lr_0=0.001, lr_inc=0.001,
    epochs_0=1, epochs_inc=1, random_seed=42, device="cpu",
    strategy="emr", strategy_kwargs={"memory_size": k},
)
print(summary.attrs["ckge_report"]["emr"])
~~~

## Online elastic weight consolidation (EWC)

Use `strategy="ewc"` to penalize changes to important historical parameters. This example uses a small sample for a quick run. Tune the penalty strength for the chosen model, score scale and weighting.

~~~python
model, summary = train_CKGE(
    embedding_model="DistMult", dataset_name="FBinc-S", number_snapshots=5,
    embedding_dimension=16, lr_0=0.001, lr_inc=0.0005,
    epochs_0=1, epochs_inc=2, random_seed=11, device="cpu",
    strategy="ewc",
    strategy_kwargs=dict(ewc_lambda=1000.0, decay=1.0, fisher_estimator="pairwise",
                         fisher_samples=32, num_negatives=2, temperature=1.0,
                         weighting="snapshot"),
)
print(summary.attrs["ckge_report"]["ewc"])
~~~



## LKGE with TransE

[LKGE (Cui et al., AAAI 2023)](https://arxiv.org/abs/2211.15845) uses the TransE translation identity for reconstruction and transfer. Choose `embedding_model="TransE"` or pass the PyKEEN TransE class. Selecting another resolved model issues a warning and raises `ValueError` before dataset loading or training.

~~~python
from ckge_utils import train_CKGE, metric_pyramid

model, summary = train_CKGE(
    embedding_model="TransE", dataset_name="FBinc-S", number_snapshots=5,
    embedding_dimension=16, lr_0=0.001, lr_inc=0.0005,
    epochs_0=1, epochs_inc=2, random_seed=11, device="cpu",
    strategy="lkge",
    strategy_kwargs=dict(regular_weight=0.01, reconstruct_weight=0.1,
                         embedding_transfer=True, reconstruction_reduction="mean"),
)
print(metric_pyramid(summary, "mrr"))
print(summary.attrs["ckge_report"]["lkge"])
~~~

## IncDE with TransE

[IncDE (Liu et al., AAAI 2024)](https://ojs.aaai.org/index.php/AAAI/article/view/28722) learns new triples in order of their distance from historical entities. This integration uses PyKEEN TransE. Other resolved models issue a warning and raise `ValueError` before dataset access. Install the project dependencies including NetworkX before running the example.

~~~python
from ckge_utils import train_CKGE, metric_pyramid

model, summary = train_CKGE(
    embedding_model="TransE", dataset_name="FBinc-S", number_snapshots=5,
    embedding_dimension=16, lr_0=0.001, lr_inc=0.0005,
    epochs_0=1, epochs_inc=3, random_seed=11, device="cpu",
    strategy="incde",
    strategy_kwargs=dict(layer_size=32, batch_size=8, warmup_epochs=1,
                         distill_weight=0.01),
)
print(metric_pyramid(summary, "mrr"))
print(summary.attrs["ckge_report"]["incde"])
~~~


## FastKGE with TransE

[Fast and Continual Knowledge Graph Embedding via Incremental LoRA](https://github.com/seukgcode/FastKGE) (Liu et al., IJCAI 2024) trains only the groups of embeddings added at each update. This integration supports PyKEEN TransE. Selecting a different resolved model emits a warning and raises `ValueError` before dataset access.

~~~python
from ckge_utils import train_CKGE, metric_pyramid

model, summary = train_CKGE(
    embedding_model="TransE", dataset_name="FBinc-S", number_snapshots=5,
    embedding_dimension=16, lr_0=0.001, lr_inc=0.0005,
    epochs_0=1, epochs_inc=3, random_seed=11, device="cpu",
    strategy="fastkge",
    strategy_kwargs=dict(entity_layers=2, entity_rank=2, relation_rank=2,
                         adaptive_rank=True),
)
print(metric_pyramid(summary, "mrr"))
for step in summary.attrs["ckge_report"]["fastkge"]:
    print(step)
~~~

## Add a KGE model

### Use an existing PyKEEN model

Pass a resolver name such as `"TransR"` or the class itself as `embedding_model`. No entry in a CKGE registry is required. In the example above, change the model and supply the extra options as follows.

~~~python
from pykeen.models import TransR

model, summary = train_CKGE(
    embedding_model=TransR, embedding_dimension=16,
    model_kwargs={"relation_dim": 8},
    dataset_name="FBinc-S", number_snapshots=2,
    lr_0=0.001, lr_inc=0.001, epochs_0=1, epochs_inc=1,
    random_seed=42, device="cpu",
)
~~~

The constructor receives `triples_factory`, `embedding_dim`, `random_seed` and, on releases that require it, `use_inverse_triples`. Use the runner's `inverse_triples` argument for inverse training. Keep those reserved keys out of `model_kwargs`. Supply extra constructor options there, using the same dimensions, interaction and representation order at every step. The runner deep-copies these options for each construction. Prefer simple serializable settings. Reports record the class name and options, with complex objects converted to descriptive strings. Keep the source of custom classes for reloading.

### Supply a local model class

Here is a minimal model using PyKEEN's translation interaction with Euclidean distance. Define it before calling the runner. Pass the class object directly, without registering its name or editing PyKEEN.

~~~python
from pykeen.models import ERModel
from pykeen.nn.modules import TransEInteraction

class L2Translation(ERModel):
    def __init__(self, *, embedding_dim, **kwargs):
        super().__init__(
            interaction=TransEInteraction,
            interaction_kwargs={"p": 2},
            entity_representations_kwargs={"shape": embedding_dim},
            relation_representations_kwargs={"shape": embedding_dim},
            **kwargs,
        )

model, summary = train_CKGE(
    embedding_model=L2Translation, embedding_dimension=16,
    dataset_name="FBinc-S", number_snapshots=2,
    lr_0=0.001, lr_inc=0.001, epochs_0=1, epochs_inc=0,
    random_seed=42, device="cpu",
)
~~~

For an existing class with another constructor signature, write a small subclass that maps `embedding_dim` to the required argument and forwards the remaining keywords. For a new scoring function, implement a PyKEEN interaction and declare the corresponding representation shapes. A multi-table model can supply a list of representation configurations in the order expected by its interaction. Configure native initializers, constraints and regularizers in that constructor.


## Explore results without retraining

~~~python
from ckge_utils import metric_pyramid, launch_dashboard

history = metric_pyramid(summary, "mrr")
print(history)
print(metric_pyramid(summary, "hits@3", side="both").iloc[-1])
dashboard = launch_dashboard(summary, prevent_thread_lock=True)
# dashboard.close()  # Stop the local server when finished.
~~~


## Outputs

* results/ contains JSON with losses, full-precision metrics and a triangular evaluation history. The returned summary also retains full precision.
* Each snapshot receives a trained_model/ directory with model_state.pt, entity_to_id.pkl and relation_to_id.pkl. Only load trusted files. Reruns can replace these files and reports with matching names.

The summary uses realistic tail ranks. MRR averages reciprocal ranks and Hits@K counts the fraction of correct answers in the top K. Final values weight each split by test size. Ω_new weights each new split's first evaluation after step zero. ACF averages relative changes from first to final performance per elapsed step, weighted by historical test size. Negative ACF indicates deterioration. Splits with zero initial scores are excluded from ratios.

The code is distributed under the [MIT license](LICENSE).
