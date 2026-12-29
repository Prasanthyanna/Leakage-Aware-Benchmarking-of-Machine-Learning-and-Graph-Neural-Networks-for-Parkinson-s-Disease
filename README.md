# Leakage-Aware Benchmarking of Machine Learning and Graph Neural Networks for Parkinson's Disease

Research code and archived experimental results accompanying the revised manuscript submitted to the Diyala Journal of Engineering Sciences. This repository is a research artifact, not a clinical diagnostic tool.

## Authors

Yanna Prasanth and M. Kavitha, Department of Computer Science and Engineering, Koneru Lakshmaiah Education Foundation, India.

## Files

| File | What it is |
| --- | --- |
| `parkinsons_leakage_benchmark.py` | The full experiment pipeline: clinical diagnosis experiments, voice telemonitoring experiments and the result figures. |
| `notebooks/kaggle_run_clinical.ipynb` | The Kaggle notebook run that produced the clinical results, with its printed output. Its single code cell is the same script with `PART = "clinical"`. |
| `requirements.txt` | Python packages used by the script. |
| `revision_outputs/` | Archived clinical and voice CSV results and five native PNG figures, merged from the two supplied run-output archives. |

## Data

Both datasets are public and are read from Kaggle input paths set in the CONFIG block at the top of the script:

- Clinical cohort (2,105 records, 32 predictors): [Kaggle dataset chongdehuang/parkinson](https://www.kaggle.com/datasets/chongdehuang/parkinson), file `parkinsons_disease_data.csv`. The acquisition and label-generation process is not independently documented in the supplied material; treat this as a presumed-synthetic or heavily processed methodological benchmark.
- Voice telemonitoring cohort (5,875 recordings from 42 subjects): [Kaggle dataset glowstudygram/parkinsons-disease-telemonitoring-dataset](https://www.kaggle.com/datasets/glowstudygram/parkinsons-disease-telemonitoring-dataset), file `parkinsons_telemonitoring.csv`. The data were first described by Tsanas et al. (2010); see also the [UCI Parkinsons Telemonitoring dataset](https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring). Raw datasets are not redistributed here; consult each source’s access conditions and license.

To run outside Kaggle, download the two CSV files and change `CLIN` and `TELE` in the CONFIG block to their local paths.

## How to run

```
pip install -r requirements.txt
python parkinsons_leakage_benchmark.py
```

There are no command-line arguments. Settings are in the CONFIG block at the top of the script:

- `PART`: `"all"` runs everything; `"clinical"` or `"voice"` runs one part; `"figures"` only redraws the figures from CSV files already in the output folder. Figures are always drawn at the end of a run.
- `REPS`: repeats of 5-fold cross-validation (5 in the paper).
- `JOBS`: number of parallel worker processes (all CPU cores by default).
- `USE_GPU`: off by default, because the datasets are small.
- `SEED`: 42; repeat `r` uses seed 42 + r.

A run saves its progress after every batch in a folder named `<OUT>_cache`, so an interrupted run continues where it stopped. Delete that folder after changing any setting.

## What it does

- **Clinical diagnosis**: majority class, logistic regression, k-NN, MLP, XGBoost, Random Forest, GCN and two hybrid models (XGBoost posterior as a GCN node feature, in-sample and out-of-fold), on three feature sets (all 32 features, without clinical scores, without clinical scores and motor signs). Five repeats of stratified 5-fold cross-validation, nested 3-fold tuning of individual model families with eight configurations per model, corrected resampled t-tests with Holm adjustment. The archived hybrid uses out-of-fold outer-training probabilities generated before subsequent inner GCN validation, and reuses the unaugmented GCN grid; it is not an independently tuned fully nested stacking experiment. Also a feature-group ablation, a score-permutation control, a graph-construction study, and SHAP versus GCN/MLP gradient saliency agreement.
- **Voice telemonitoring**: total UPDRS and its change from each subject's first recording. Random versus subject-wise 5-fold splits with the original model settings, nested subject-wise tuning of seven regressors (plus a zero-change baseline for the change target), per-subject errors and Wilcoxon tests, subject-identity diagnostics, fold composition, and the graph-construction study.

## Outputs

All outputs go to the folder set by `OUT` (default `revision_outputs`), which is also zipped at the end:

- Clinical: `clinical_descriptives`, `clinical_main` (+ `_folds`, `_tests`), `clinical_score_drop`, `clinical_ablation` (+ `_folds`), `clinical_graph_A`, `clinical_graph_B`, `clinical_xai_importance`, `clinical_xai_agreement`, `clinical_xai_ranks` (all `.csv`).
- Voice: `voice_variance_shares`, `voice_identity`, `voice_fold_composition`, `voice_fixed_{total,delta}_{random,group}` (+ `_folds`), `voice_nested_{total_all19,total_acoustic16,delta_all19}` (+ `_folds`, `_subjects`, `_tests`), `voice_graph_{total,delta}` (+ `_folds`) (all `.csv`).
- Figures (600 dpi, in `figures/`): `fig_clinical_main.png`, `fig_clinical_ablation.png`, `fig_xai_agreement.png`, `fig_voice_protocols.png`, `fig_voice_subject_errors.png`.

The pipeline diagram and the other descriptive figures in the paper are not made by this script.


## Archived experiment snapshot

The Python script, notebook (including its original execution output), requirements and all result CSV/PNG files are the supplied research artifacts. No models were retrained or result values altered for this repository. The clinical and voice outputs share the `revision_outputs/` directory so that the existing plotting code can read both when `PART = "figures"`. Before running a new experiment, set `OUT` to a new directory; otherwise new runs may overwrite archived results. To regenerate only the five supported figures, set `PART = "figures"` and `OUT = "revision_outputs"` (copy the archived results first if preservation is required).

The supplied requirements are not pinned; reproducibility may depend on dataset versions, Python and package versions, and compute environment. The repository does not include raw records, training checkpoints, reviewer correspondence, or the manuscript. Subject-level CSV outputs use the public voice dataset’s numeric subject identifiers and per-subject summary errors only.

## Use and citation

Cite the accompanying manuscript by its title and cite this repository/commit as the associated research artifact. Journal publication metadata should be added once available. No separate open-source license has been selected by the authors; third-party datasets retain their respective terms.
