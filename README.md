# SCARA

**Source- and Control-Anchored Response Adaptation for cross-context perturbation prediction**

SCARA predicts a population of perturbed cells in a target context where the query response is unmeasured. It uses responses to the same perturbation in eligible source contexts, untreated target cells and a target training panel of other perturbations. Its output is a cell-by-gene matrix in processed log1p expression. Equal predicted means can yield different expressing fractions and positive-expression distributions, which affect differential-expression (DE) recovery.

## Method

1. **Construct response references.** Aggregate source responses and fit separate mean-shift and marginal-shape adapters on the target training panel. Untreated cells define a curve relating mean expression to expressing fraction in the target context. The shape adapter estimates an expressing-fraction residual and positive-expression quantiles.
2. **Select an anchor and adaptation strength.** For each gene, the router chooses one of four combinations of mean endpoint and expressing-fraction rule. The mean is either the source-transferred mean or the panel-adapted mean. The expressing-fraction rule uses either the target-control curve or the curve with the learned residual. A shared scorer compares nine steps from the selected anchor toward the panel-adapted mean using the expressing fraction, moments and control-relative ranks of each finite realization.
3. **Generate the cell population.** Select a feasible number of expressing cells, interpolate the positive quantiles and scale the positive values to match the chosen mean under an expression cap. Assign the positive values in target-control expression order for each gene, with deterministic tie breaking.

Decision targets use predictions from five training folds held out by perturbation identity. Checkpoints are selected on a separate validation split. See Sections 2 and 3 and Figure 2 of the manuscript.

## Paper benchmarks

The primary results use seed 42 on fixed splits. Table 1 reports PBMC and Nadig. Figure 3 and the complete dataset-specific supplementary tables cover the three additional benchmarks.

| Dataset | Perturbation screen | AUPRC ↑ | PDCorr ↑ | MSE ↓ |
|---|---|---:|---:|---:|
| PBMC | Cytokine stimulation across donors | 0.790 | 0.896 | 9.25e-5 |
| Nadig | Genetic perturbations transferred to HepG2 | 0.458 | 0.466 | 6.78e-3 |
| SciPlex3 | Highest-dose compounds across cell lines | 0.171 | 0.483 | 9.38e-4 |
| Frangieh21 | Genetic perturbations transferred to melanoma co-culture | 0.051 | 0.297 | 1.81e-3 |
| OP3 | Compounds transferred to B and myeloid cells | 0.268 | 0.557 | 6.05e-3 |

SCARA has higher AUPRC and lower MSE than direct transfer on all five benchmarks. At fixed predicted means on PBMC, Nadig and OP3, adapting marginal shape improves AUPRC and lowers marginal Wasserstein error. The expressing fraction accounts for most of the AUPRC gain in these comparisons.

## Environment

The paper runtime used Linux x86-64, Python 3.12.4 and PyTorch 2.9.1 with CUDA 12.8. Training uses CUDA by default. Generation and evaluation run on CPU. Install and check the pinned environment from this directory.

~~~bash
python -m pip install --no-deps -r requirements.txt
python -m scara.environment
~~~

The environment check validates the Cell-Eval and numerical-library package versions. The benchmark used SciPy 1.15.3. The dependency metadata for `pdex` and `numba-mwu` requests SciPy ≥1.17.1, which is why the installation command uses the full lock with `--no-deps`.

## Inputs

Provide a processed log1p H5AD in the registered row order, an `observations/` directory for fitting and a `queries/` directory for prediction. All files with integer cell indices use the H5AD row order.

- `observations/raw/` holds observed source descriptors, train targets, control means, source indices and training keys. `responses/` holds formal-train response summaries. `groups.json` maps each descriptor to eligible source groups. `controls.npz` contains the formal-training control curves and gene axis.
- `observations/design/` holds the training gene axis, response and control row rosters, router features and direct-reference costs, training identities, their matched controls for computing the step scorer's DE risk and per-fold risk scales. The fit rebuilds the full and held-identity response bases and adapters, router proposal costs, and strength labels.
- `queries/axis.npz` contains the gene columns, gene names and evaluation control row IDs with context labels. `roster.json` records the dataset, split, control label and each population file and count. Each population NPZ contains its query key, identity and contexts, source descriptor and residual, target basal mean, source-coverage flag, router features for covered queries, and separate target, anchor and feature-control row IDs.

Prepare these inputs from the registered split and processed observations before running the commands below. Pass the prepared input paths on the command line.

The public study sources are listed below. Supplementary Section B specifies the processed benchmark populations, splits and controls needed here.

- **PBMC** uses the Parse Biosciences cytokine screen and the PerturbDiff 2,000-gene panel. [Parse dataset](https://www.parsebiosciences.com/datasets/10-million-human-pbmcs-in-a-single-experiment/) · [PerturbDiff data release](https://huggingface.co/datasets/katarinayuan/PerturbDiff_data)
- **Nadig** combines the Replogle K562 and RPE1 screens with the Nadig Jurkat and HepG2 screens. [Genome-wide Perturb-seq](https://gwps.wi.mit.edu/) · [GSE264667](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE264667)
- **SciPlex3** uses the highest-dose subset from the SciPlex screen. [GSE139944](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE139944) · [GSM4150378](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4150378)
- **Frangieh21** uses the melanoma Perturb-CITE-seq screen. [SCP1064](https://singlecell.broadinstitute.org/single_cell/study/SCP1064)
- **OP3** uses the chemical perturbation screen. The published main split includes six test pairs with one training cell each. [GSE279945](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE279945)

## Configuration

Each dataset JSON in `configs/` records the validation-selected optimizer steps in `updates`, which `fit_pipeline.py` reads for a fresh fit. The other fields document the fixed seed, gene count and expected test coverage, including the control label to pass to the evaluator. The split and row indices come from the prepared inputs. The files under `configs/sampling/` record training identity order, fold assignments and population sampling seeds for the five benchmark fits. New identities and populations use deterministic defaults.

The evaluator uses `metrics.json` to name the 13 reported metrics. The optional `python -m scara.environment` check uses `evaluation-runtime.json` to verify the Cell-Eval and numerical-library package versions.

## Fit, generate and score

Run the following commands from this directory to fit, generate and score SciPlex3.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 POLARS_MAX_THREADS=1
python fit_pipeline.py sciplex3 /path/to/observations /path/to/srivatsan20_highest_dose_processed.h5ad work/sciplex3-fit --device cuda:0
python -m scara.generate work/sciplex3-fit /path/to/queries /path/to/srivatsan20_highest_dose_processed.h5ad work/sciplex3-cells
python -m scara.evaluate cells sciplex3 work/sciplex3-cells/pred_adata.h5ad work/sciplex3-cells/real_adata.h5ad --control control --out work/sciplex3-eval
~~~

The generator writes paired H5AD files. The evaluator writes `units.csv` and `summary.csv`. Use new output directories and allow scratch space for both dense H5ADs. PBMC alone has 2,260,453 target cells and 235,478 shared controls.

The SciPlex3 check refitted the four components and reproduced all 13 metrics in the supplementary SciPlex3 benchmark table over the complete 86-population test set.

| Dataset | Test populations | Evaluation units | Control label | Mean / shape / router / strength updates |
|---|---:|---:|---|---|
| pbmc | 4,452 | 62 | `PBS` | 2000 / 4000 / 2000 / 4000 |
| nadig | 380 | 380 | `non-targeting` | 6000 / 2000 / 1000 / 4000 |
| sciplex3 | 86 | 86 | `control` | 4000 / 2000 / 400 / 400 |
| frangieh21 | 87 | 87 | `control` | 2000 / 8000 / 400 / 2000 |
| op3 | 144 | 144 | `Dimethyl Sulfoxide` | 2000 / 6000 / 400 / 4000 |

The fixed-config fit uses the update counts already selected on validation. For individual trajectories, use `python train.py DATASET {mean,shape,router,scorer} --help`. Given native validation metrics, `python train.py sciplex3 select validation.json mean` reproduces the ranking rule. The JSON maps each candidate update to a dictionary of metric values. Mean and shape candidates are 2000, 4000, 6000 and 8000. Router and strength candidates are 400, 1000, 2000 and 4000. Use the equal-context summary for OP3 adapters. Use the identity-level mean of validation units for decision selection and for the SciPlex3 and Frangieh21 adapters.

Set `--workers` on `fit_pipeline.py` to build complete-identity strength labels in parallel. Each worker uses its own read-only H5AD handle. Size the worker count for available memory and set numerical-library thread counts to one per worker.

For paper test metrics, use the evaluator's default scoring. Real and predicted populations are tested separately against matched controls using Wilcoxon rank-sum tests with Benjamini–Hochberg correction. AUPRC and AUROC rank predicted adjusted p-values in the Cell-Eval Float32 coordinate with the fixed floor removed. Missing predicted q-values receive 1. Zeros share the highest rank. Real q-values below 0.05 define positive labels. Use `--native` for the original validation ranking. The strength scorer's training risk also uses the native AUPRC floor. PBMC and Nadig give equal weight to perturbation identities. The three additional benchmarks average within each context before giving contexts equal weight.

## Implementation

| Stage | Source |
|---|---|
| Responses, control expressing fractions, bases and adapters | `scara/prepare.py`, `scara/adapters.py`, `scara/fit_adapters.py` |
| Routing, candidate marginals and strength scoring | `scara/router_targets.py`, `scara/decisions.py`, `scara/fit_decisions.py` |
| Training labels and checkpoint ranking | `scara/labels.py`, `scara/objectives.py`, `scara/selection.py` |
| Population generation | `scara/marginals.py`, `scara/predict.py`, `scara/generate.py`, `scara/io.py` |
| Evaluation | `scara/de.py`, `scara/bulk.py`, `scara/measure.py`, `scara/evaluate.py` |

## License

The SCARA software and its documentation are released under the [MIT License](LICENSE). The benchmark datasets are subject to their respective source terms.

