# EEG Entropy Biomarkers for Differentiating Major Depressive Disorder and Bipolar Disorder

Research implementation of selected methods from the following article.

> **Hwang, H.-H.**, Choi, K.-M., Lee, H.-A., Kim, S., & Kim, J. S. (2026). Machine learning–based differentiation of major depressive disorder and bipolar disorder using entropy-derived EEG biomarkers in drug-naïve patients. *CNS Spectrums*, 31(1), e40. [https://doi.org/10.1017/S1092852926100923](https://doi.org/10.1017/S1092852926100923)

## Scope and data handling

For research only. The examples generate synthetic data. No clinical data, model artifacts or rights to access or redistribute participant data are included. Refer to the article's data availability statement. Use only authorized, trusted local files. Keep participant codes, inputs, logs, workbooks and predictions in restricted storage outside this project.

## Python setup

Validated with CPython 3.12.10 on Windows. In a fresh virtual environment, run these commands from the project root. The pins reflect the validation environment and may differ from the original study.

```bash
python -m pip install -r requirements.txt
python -m pip check
python examples/demo_synthetic.py
python examples/test_safeguards.py
```

## MATLAB workflow

Use MATLAB R2024b, Statistics and Machine Learning Toolbox, Signal Processing Toolbox and Wavelet Toolbox. Parallel Computing Toolbox is optional for parallel execution. Install [EEGLAB](https://sccn.ucsd.edu/eeglab/) with Curry import, clean_rawdata including clean_asr, extended Infomax and ICLabel separately.

Run the statistical check from the project root.

```matlab
addpath(genpath(fullfile(pwd,'matlab')))
test_entropy_statistics()
test_entropy_provenance()
test_entropy_alignment()
```

For authorized analyses, initialize EEGLAB and switch to a fresh private directory after setting the path. Provide a verified 62-channel montage in `resources/channel_locations_62ch.ced` and eyes-open 1 kHz Curry recordings in `data/raw_eeg/MDD`, `data/raw_eeg/ConvertedBD` and `data/raw_eeg/DiagnosedBD`. In `data/features/participants.xlsx` supply one row per participant. `ID` is the unique basename without extension. `Group` is 0 for stable MDD, 1 for converted BD II or 2 for diagnosed BD. `BDI` is the baseline score.

```matlab
preprocess_resting_eeg_no_filter()
extract_clean30s_segments_qc()
compute_band_scale_mse('segment')
compute_cross_sample_entropy()
assemble_entropy_features()
wild_bootstrap_ancova('specific')
segment_sensitivity()
```

- Use a fresh private directory for each extraction. The QC stage stops if a target segment file already exists. Both feature files store a SHA-256 digest of the full QC MAT file, computed with the MATLAB JVM. Feature reuse and table assembly require matching digests. If a digest is missing or the source changed, preserve the previous files separately and regenerate both feature families from the current QC file. Keep input files unchanged during a run.
- Preprocessing removes DC offsets and uses ASR, wavelet artifact subtraction, extended Infomax, ICLabel and common average reference. Check acquisition filters, channel order, QC and removal thresholds on authorized data.
- Each accepted 30 s segment yields 24 regional band-scale sample entropy measures and 21 cross-sample entropy measures from 15 disjoint 2 s epochs. Sample entropy uses dimension 2, scales 1–70 and tolerance 0.15 times the segment SD. `'scale'` requests the coarse-grained SD instead. The paper leaves the reference SD ambiguous. Keep conventions separate. The assembler checks alignment and writes participant medians to `subject_features.xlsx` and segment rows to `segment_features.xlsx`.
- BDI-adjusted ANCOVA uses 20,000 Mammen wild bootstrap draws, a global sum of F statistics and within-feature Holm adjustment. The default pairwise null allows the third group to differ. The `'global'` option imposes the stronger omnibus null for comparison.
- To run `wild_bootstrap_spearman_correlation()` after ANCOVA, include `SAI_total`, `TAI_total`, `attentional impulsivity`, `non-planning impulsivity`, `motor impulsivity` and `BIS` in the register before assembly. Screening and correlations share the cohort. Treat correlations as exploratory.

## Classification

The reduced synthetic example calls the production RBF-SVM pipeline with ANOVA selection and SMOTE. For an analysis using the study’s cross-validation and search budgets, replace `../private` with the restricted analysis path. The full run is computationally expensive.

```bash
python python/eeg_ml_pipeline.py --help
python python/eeg_ml_pipeline.py --subject_input ../private/data/features/subject_features.xlsx --id_col ID --label_col Group --bdi_col BDI --feature_regex "^(MSE_|CSE_)" --run_all_tasks --run_bdi_compare --outer_splits 5 --outer_repeats 20 --inner_splits 5 --n_iter 60 --n_boot 2000 --run_permutation --n_permutations 200 --perm_stats pooled_balanced_accuracy --output_dir ../private/results_entropy
```

This command uses pooled participant-level balanced accuracy for the permutation test. The alias `balanced_accuracy` selects the same statistic. To test the arithmetic mean of the outer-fold balanced accuracies, use `--perm_stats mean_balanced_accuracy`. The two statistics can differ. Confirm the original statistic against the study analysis log before comparing p-values.

The combined flags compare EEG alone, EEG with BDI and BDI alone for the spectrum and diagnosed comparisons. The conversion comparison uses EEG alone. Other hypotheses require explicit task and BDI settings. The seven families are RBF and linear SVM, logistic and ridge classifiers, LDA, random forest and MLP. The default search compares all features, ANOVA F ranking and logistic RFE with a 10% step. Resampling candidates are none, SMOTE and Borderline-SMOTE. The inner criterion is AUC. Pooled balanced accuracy, AUC, accuracy, sensitivity, specificity and F1 contribute equally to the composite mean rank. Ties use higher AUC and then model name.

For supplementary analyses use `--run_ablation`, `--run_shap` or `--seeds 0,1,2,3,4,5,6,7,8,9`. Use `--segment_input ../private/data/features/segment_features.xlsx --segment_strategy random_sample --segment_k 100 --run_segment_robustness` for sensitivity to segment choice. The first segment draw determines the model family unless you specify one with `--models`. To evaluate the winner from the primary subject analysis, pass its name as the only model. Across segment draws, the outer folds, search seed and bootstrap seed stay fixed. Each draw is tuned separately on its training data. When both tables are supplied, enable `--validate_subject_segment_alignment`. Use full permutations for inference. The fixed variant is approximate.

The optional `--auto_test_combinations` comparison requires every family in `--combo_models` to be available and included in `--models`. With one predictor, such as BDI alone, the default comparison omits only RFE because it requires at least two predictors.

## Interpretation and safeguards

- Fold and seed summaries report sample standard deviations only when at least two values are finite. Undefined values appear as blank cells in the exported workbooks.
- Use an empty output directory per analysis and prespecified numeric predictors only. Exclude identifiers, follow-up outcomes and label-derived measures. Do not screen predictors or participants using group differences before cross-validation.
- With the optional `--selector var`, the variance threshold is fitted after median imputation and before standardization in each training partition. Thresholds refer to the original predictor units squared. The default selector search does not include this option.
- A participant key keeps all repeated records in the same inner and outer partitions. Imputation, scaling, selection, resampling and tuning use training data. Calibration maximizes Youden's J on inner validation scores. Incomplete candidates are discarded. Failed calibration or an entirely failed search stops the analysis.
- Repeated out-of-fold scores are averaged per participant. Majority voting assigns ties to the positive class. Decision-function scores are transformed margins and should not be interpreted as probabilities. RBF-SVM probability calibration and MLP early stopping are disabled to avoid internal row-wise holdouts after resampling. Bootstrap intervals condition on the predictions and require at least 50 valid replicates. They omit uncertainty from refitting.
- Ranking candidates on pooled predictions is exploratory. A selected winner can have optimistic performance. Full permutations repeat tuning within that family or configuration. The raw Monte Carlo p-value is conditional on the choice. A Bonferroni bound covers screened candidates per prespecified metric only. It does not cover other outcomes, feature sets or seeds. The selection over families is not repeated under the null. Use a prespecified analysis or independent validation for confirmation.
- SHAP values describe a full-data refit. They have no causal interpretation. XGBoost is an optional, untested extension requiring separate installation and explicit selection. Class weights are never estimated from the full outcome vector.
- Check the effective split counts, fold metrics, warnings, predictions and summaries. Run-local keys must not be used to join independent runs. All outputs remain sensitive.

## Methodological Attribution

- Multiscale sample entropy follows Costa et al. (2005) and Richman & Moorman (2000).
- The vectorized cross-sample entropy (`fast_cse`) implementation follows the mathematical formulation of Richman & Moorman (2000) and McCamley et al. (2015/2020).
- Restricted-residual wild bootstrap inference follows Davidson & Flachaire (2008) and Mammen (1993).

## Citation

```bibtex
@article{hwang2026cns,
  author  = {Hwang, Hyeon-Ho and Choi, Kang-Min and Lee, Hyeon-Ah and Kim, Sungkean and Kim, Ji Sun},
  title   = {Machine learning--based differentiation of major depressive disorder and bipolar disorder using entropy-derived {EEG} biomarkers in drug-naïve patients},
  journal = {CNS Spectrums},
  year    = {2026},
  volume  = {31},
  number  = {1},
  pages   = {e40},
  doi     = {10.1017/S1092852926100923}
}
```

## License

The [MIT License](LICENSE) covers this project’s original source. External tools, articles and data retain their respective terms. See [CITATION.cff](CITATION.cff).
