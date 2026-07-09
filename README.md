# U-Fiber Fractional Anisotropy for Identifying AVLT-Defined Cognitive Impairment in Relapsing-Remitting Multiple Sclerosis: A Pilot Machine Learning Study Using Nested Cross-Validation  

This repository contains the code and benchmarking workflow developed to identify cognitive impairment in Relapsing-Remitting Multiple Sclerosis (RRMS) using diffusion MRI-derived fractional anisotropy (FA) biomarkers from subcortical U-fiber white matter.

To prevent data leakage and optimistic performance bias, the pipeline systematically compares multiple machine learning pipelines wrapped inside a strictly nested, repeated stratified cross-validation (CV) framework.

The pipeline evaluates classification feasibility across three clinical tasks:
* Task A (Multiclass): Healthy Controls with Preserved Cognition (HC-CP) vs. RRMS Patients with Preserved Cognition (RRMS-CP) vs. RRMS Patients with Cognitive Impairment (RRMS-CI).
* Task B (Binary Disease Discrimination): HC-CP vs. all RRMS patients.
* Task C (Binary Cognitive Stratification): RRMS-CP vs. RRMS-CI.

Cognitive status is defined using Auditory Verbal Learning Test (AVLT) z-scores, and microstructural superficial white-matter integrity is quantified using mean FA values extracted from 100 U-fiber tracts defined by the LNAO-SWM79 atlas.

---

## Objective

To evaluate the predictive boundaries and diagnostic utility of subcortical U-fiber FA values for identifying cognitive impairment in RRMS. This framework contrasts robust disease-level detection with the challenge of subtle, patient-specific cognitive stratification, highlighting the importance of rigorous machine learning benchmarking and explainable AI (SHAP) in neuroimaging.

---

## Methods Summary

### Cohort and Clinical Data
* Total Subjects: 93 participants.
    * HC-CP: 35 cognitively preserved healthy controls.
    * RRMS-CP: 27 cognitively preserved patients (AVLT z-score >= -1.5).
    * RRMS-CI: 31 cognitively impaired patients (AVLT z-score < -1.5).
* Cognitive Assessment: Auditory Verbal Learning Test (AVLT).
* Clinical Status: No significant differences in physical disability (EDSS, p = 0.258) or disease duration existed between the patient subgroups, highlighting that cognitive decline can occur independently of physical disability.

### MRI Acquisition and Processing
* MRI Scanner: Philips Ingenia 3T (16-channel head coil).
* Acquisition Protocol: 3D T1-weighted morphological imaging and a 15-direction diffusion tensor imaging (DTI) sequence, representing a clinically feasible protocol (< 45 min).
* Software Tools: FA maps computed in DSI Studio; spatial normalization, co-registration, and inverse normalization of atlas masks performed in SPM12 (MATLAB 2025a).
* Feature Extraction: Mean FA values extracted from 100 superficial white matter (SWM) U-fiber regions defined by the LNAO-SWM79 atlas, thresholded at FA > 0.2 to avoid partial volume effects.

---

## Machine Learning Pipeline

The analytical workflow was structured around a rigorous, repeated stratified nested cross-validation framework consisting of 10 outer repetitions of 5-fold cross-validation to guarantee unbiased evaluation. In each outer iteration, the training partition was passed into an inner 3-fold stratified cross-validation loop responsible for execution of pipeline steps, where data scaling via StandardScaler was strictly computed on the training fold to prevent leakage. Feature selection was then performed using one of five methodologies—Sequential Forward Selection, Least Absolute Shrinkage and Selection Operator, Recursive Feature Elimination, Mutual Information, or SelectFromModel—simultaneously with hyperparameter grid search optimization. Finally, the optimized model was evaluated on the held-out outer test fold using metrics such as balanced accuracy, F1-macro score, ROC-AUC, and the Matthews Correlation Coefficient, followed by statistical validation via permutation testing and global interpretability analysis with TreeSHAP.



---

### Evaluated Pipelines
We systematically compare combinations of feature selectors and classification models to identify the optimal mapping:
1. SFS + Random Forest: Sequential Forward Selection (using a fast Decision Tree engine) paired with an RF classifier.
2. LASSO + Logistic Regression: Embedded L1 regularization with a linear Logistic Regression classifier.
3. RFE (SVM) + SVM (RBF): Recursive Feature Elimination with a linear SVM, classifying via a non-linear Radial Basis Function (RBF) kernel SVM.
4. Mutual Information + Random Forest: Non-parametric filter-based k-best feature selection paired with a Random Forest.
5. SelectFromModel (RF) + Random Forest: Tree-based Gini feature importance reduction paired with a Random Forest.

---

## Key Results

The framework reveals a major performance dichotomy between macro-level disease detection (Task B) and subtle micro-level cognitive stratification (Task C):

### Task B: HC-CP vs. RRMS (General Disease Discrimination)
* Performance: Achieved robust and highly generalizable performance. The top-performing pipeline (LASSO + Logistic Regression) achieved a balanced accuracy of 76.96% [95% CI: 73.3%-79.9%] and an outstanding mean ROC-AUC of 0.8596 +- 0.1010. The SelectFromModel(RF) + RF pipeline achieved a balanced accuracy of 77.48% [95% CI: 74.6%-80.1%] and a mean ROC-AUC of 0.8581 +- 0.0766.
* Significance: Permutation testing strongly validated these results (p = 0.0010), confirming that the models exploit true, stable pathological features.
* Biomarkers: SHAP analysis showed that widespread FA reductions in frontal and parietal association tracts drive disease discrimination.

### Task C: RRMS-CP vs. RRMS-CI (Cognitive Stratification)
* Performance: Classification remained modest under strict nested cross-validation. The top-performing pipeline (SFS + RF) yielded a balanced accuracy of 60.61% [95% CI: 57.1%-64.9%] and a mean ROC-AUC of 0.6138 +- 0.1616.
* Significance: Permutation testing resulted in a non-significant empirical p-value (p = 0.3656), indicating that U-fiber FA features in isolation provide limited discriminative power for patient-level cognitive categorization.
* Biomarkers: SHAP analysis identified localized reductions in temporoparietal and occipital SWM tracts as candidate drivers, pointing to networks implicated in processing speed and episodic memory. However, low Jaccard stability indices (0.075 to 0.242) reflect high inter-patient microstructural heterogeneity.

---

## Interpretability and Clustering

* Explainable AI (SHAP): TreeSHAP was used to calculate global mean absolute SHAP values to rank tract importance. Beeswarm summary plots reveal the directional impact of microstructural degradation: lower FA values correspond to higher probability scores for both MS pathology (Task B) and cognitive impairment (Task C).
* Hierarchical Clustering: Pearson correlation and average-linkage agglomerative clustering confirm that SWM tracts are organized in coherent regional networks rather than isolated alterations, demonstrating that MS acts as a system-wide network disruption.

---
## Performance Results and Model Validation

### Figure 2: Multiclass Classification ROC Curves

![Multiclass Classification ROC Curves](Figure_2.png)

One-vs-Rest (OvR) Receiver Operating Characteristic (ROC) curves for the evaluated multiclass classification pipelines (Task A: HC-CP vs. RRMS-CP vs. RRMS-CI). Performance curves are detailed for the (A) Baseline Stratified Dummy, (B) LASSO + Logistic Regression, (C) SFS + Random Forest, (D) Mutual Information + Random Forest, (E) SelectFromModel(RF) + Random Forest, and (F) RFE (SVM) + SVM (RBF) pipelines. Individual area under the curve (AUC) values for each diagnostic category are provided within the respective plot legends.

---

### Figure 3: Binary Classification ROC Curves

![Binary Classification ROC Curves](Figure_3.png)

Receiver Operating Characteristic (ROC) curves for Binary Classification Pipelines. (A) Combined cross-validation ROC curves for Task B (HC-CP vs. RRMS), displaying the performance of the evaluated pipelines against the random baseline. (B) Combined cross-validation ROC curves for Task C (RRMS-CP vs. RRMS-CI patients). Shaded areas or error bars denote the variation across cross-validation folds.

---

## Repository Contents

* codes - Main machine learning pipeline implementing repeated stratified nested CV, Intel Extension for Scikit-learn patches, and SHAP explanations.
* dataset - Processed dataset with FA features and AVLT scores.
* results-images - Result images, fold-wise ROC curves, permutation distributions, and SHAP beeswarm plots.
* requirements.txt - Python dependencies.


---

## Reproducibility

* Pipeline developed in Python 3.13.
* All random seeds fixed across models (random_state=42).
* Utilizes the Intel Extension for Scikit-learn (sklearnex) patch to accelerate multi-core nested cross-validation sweeps.
* All model outputs and metrics exported to CSV.

> MRI scans and clinical datasets are restricted under local institutional ethics guidelines. For access inquiries or clinical questions, please contact Ethel Ciampi (ethelciampi@gmail.com).

---

## How to Run

1. Clone the repository:
```bash
git clone https://github.com/pamelaFranco/AVLT_ML
cd AVLT_ML
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the pipeline:
```bash
python MS_code.py
```

---

## License

MIT License

---

## Acknowledgements

This work is supported by the National Agency for Research and Development (ANID), project ICN2021_004 of the Millennium Science Initiative Program. 