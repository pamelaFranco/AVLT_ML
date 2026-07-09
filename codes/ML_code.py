# U-Fiber Fractional Anisotropy for Identifying AVLT-Defined Cognitive Impairment in Relapsing-Remitting Multiple Sclerosis: A Pilot Machine Learning Study Using Nested Cross-Validation  
# Author:      Dr. Pamela Franco
# Time-stamp:  2026-07-09
# E-mail:      pamela.franco@unab.cl /pafranco@uc.cl
# Python 3.13 compatible
###############################################################################
############################################
# 0. INTEL HARDWARE ACCELERATION (CRITICAL)
############################################
from sklearnex import patch_sklearn
patch_sklearn()

############################################
# 1. STANDARD IMPORTS & CONFIGURATION
############################################
import numpy as np
import pandas as pd
import warnings
import matplotlib.pyplot as plt
import os
import re
from matplotlib.gridspec import GridSpec
import shap
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import SelectFromModel, SelectKBest, mutual_info_classif, RFE, SequentialFeatureSelector
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold, RepeatedStratifiedKFold, permutation_test_score
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, 
                             roc_auc_score, matthews_corrcoef, roc_curve, auc, 
                             confusion_matrix, brier_score_loss)

warnings.filterwarnings('ignore')

############################################
# 2. FILE PATHS & INITIAL CONFIGURATION
############################################
data_path = r"C:\Users\pfran\Desktop\AVLTS\dataset\MS_new_data.csv"
output_folder = r"C:\Users\pfran\Desktop\AVLTS\codes\images"

if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# Aesthetic configurations for high-impact scientific journals
plt.rcParams['text.usetex'] = True  
plt.rcParams['font.family'] = 'serif'
plt.rcParams['figure.figsize'] = [10, 8]


############################################
# 3. STABILITY, CALIBRATION & STATISTICAL SUPPORT
############################################

def calculate_jaccard_stability(features_per_fold):
    """Calculates the Jaccard Stability Index across cross-validation iterations."""
    scores = []
    n_folds = len(features_per_fold)
    if n_folds < 2:
        return 0.0
    for i in range(n_folds):
        for j in range(i + 1, n_folds):
            set_i = set(features_per_fold[i])
            set_j = set(features_per_fold[j])
            if not set_i and not set_j: 
                continue
            scores.append(len(set_i.intersection(set_j)) / len(set_i.union(set_j)))
    return np.mean(scores) if scores else 0.0


def compute_bootstrap_ci(metrics_list, alpha=0.05, num_bootstraps=1000):
    """Computes empirical 95% Confidence Intervals using bootstrapping."""
    bootstrapped_means = []
    np.random.seed(42)
    n = len(metrics_list)
    if n == 0:
        return np.nan, np.nan
    for _ in range(num_bootstraps):
        sample = np.random.choice(metrics_list, size=n, replace=True)
        bootstrapped_means.append(np.mean(sample))
    lower = np.percentile(bootstrapped_means, (alpha / 2) * 100)
    upper = np.percentile(bootstrapped_means, (1 - alpha / 2) * 100)
    return lower, upper


def plot_multiclass_ovr_roc(task_name, model_name, y_true, y_proba, classes, output_path):
    """Generates robust One-vs-Rest (OvR) ROC curves for multi-class scenarios."""
    from sklearn.preprocessing import label_binarize
    y_true_bin = label_binarize(y_true, classes=np.unique(y_true))
    n_classes = y_true_bin.shape[1]
    
    if n_classes <= 1:
        return

    plt.figure(figsize=(8, 6))
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_proba[:, i])
        roc_auc = auc(fpr, tpr)
        clean_label = str(classes[i]).replace('_', '\\_').replace('-', '\\-')
        plt.plot(fpr, tpr, lw=2, label=f'{clean_label} vs Rest (AUC = {roc_auc:.2f})')
        
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(f'OvR ROC Curve - {model_name}\n({task_name})', fontsize=14)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    
    clean_task = task_name.lower().replace(' ', '_')
    clean_model = model_name.lower().replace(' ', '_').replace('+', '').replace('(', '').replace(')', '')
    plt.savefig(os.path.join(output_path, f"roc_ovr_{clean_task}_{clean_model}.png"), bbox_inches='tight', dpi=300)
    plt.close()


def plot_roc_curves_combined(task_name, model_roc_data, output_path):
    """Combines binary ROC curve panels for a clean multi-pipeline comparison."""
    fig = plt.figure(figsize=(14, 10))
    gs = GridSpec(2, 2, figure=fig, hspace=0.3)
    
    ax_comp = fig.add_subplot(gs[:, 0])
    colors_cycle = ['b', 'g', 'r', 'm', 'c', 'y']
    best_pipeline = None
    best_auc = -1.0
    mean_fpr = np.linspace(0, 1, 100)
    
    for i, (model_name, fold_data) in enumerate(model_roc_data.items()):
        color = colors_cycle[i % len(colors_cycle)]
        tprs = []
        aucs = []
        for fpr, tpr, roc_auc in fold_data:
            tprs.append(np.interp(mean_fpr, fpr, tpr))
            aucs.append(roc_auc)
            
        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0  
        mean_auc = np.mean(aucs)
        
        ax_comp.plot(mean_fpr, mean_tpr, color=color, label=f'{model_name} (Mean AUC = {mean_auc:.2f})', lw=2)
        if mean_auc > best_auc:
            best_auc = mean_auc
            best_pipeline = model_name
            best_model_folds = fold_data

    ax_comp.plot([0, 1], [0, 1], linestyle='--', color='k', label='Chance (AUC=0.5)')
    ax_comp.set_xlabel(r'False Positive Rate (\textit{1 - Specificity})', fontsize=14)
    ax_comp.set_ylabel(r'True Positive Rate (\textit{Sensitivity})', fontsize=14)
    ax_comp.set_title(f'Mean ROC Curves - {task_name}', fontsize=16)
    ax_comp.legend(loc='lower right', fontsize=11)
    ax_comp.grid(True)
    
    if best_pipeline:
        ax_best = fig.add_subplot(gs[0, 1])
        tprs_best = []
        for fold, (fpr, tpr, roc_auc) in enumerate(best_model_folds[:10], 1):
            ax_best.plot(fpr, tpr, label=f'Iter {fold} (AUC = {roc_auc:.2f})', lw=1, alpha=0.5)
            tprs_best.append(np.interp(mean_fpr, fpr, tpr))
        
        for fpr, tpr, roc_auc in best_model_folds[10:]:
            tprs_best.append(np.interp(mean_fpr, fpr, tpr))
            
        mean_tpr_best = np.mean(tprs_best, axis=0)
        mean_tpr_best[-1] = 1.0
        
        ax_best.plot(mean_fpr, mean_tpr_best, color='k', linestyle='--', label='Mean ROC', lw=2)
        ax_best.plot([0, 1], [0, 1], color='gray', lw=1, alpha=0.5)
        ax_best.set_xlabel(r'False Positive Rate', fontsize=12)
        ax_best.set_ylabel(r'True Positive Rate', fontsize=12)
        ax_best.set_title(f'Best Model ({best_pipeline}) Folds', fontsize=14)
        ax_best.legend(loc='lower right', fontsize=10)
        ax_best.grid(True)
        
    ax_info = fig.add_subplot(gs[1, 1])
    ax_info.axis('off')
    ax_info.text(0.5, 0.5, f"Stratified Evaluation:\n\\textbf{{{task_name}}}\n\nAll pipelines evaluated\nvia Repeated Nested CV\n(5 Folds x 10 Reps).", 
                 ha='center', va='center', wrap=True, fontsize=16)

    plt.savefig(os.path.join(output_path, f"roc_{task_name.lower().replace(' ', '_')}_combined.png"), bbox_inches='tight', dpi=300)
    plt.close()


def plot_permutation_scores(score, permutation_scores, pvalue, task_name, model_name, output_path):
    """Plots and saves the permutation test results against the true empirical score."""
    plt.figure(figsize=(8, 6))
    plt.hist(permutation_scores, 30, label='Permutation Scores', color='lightgray', edgecolor='black', alpha=0.7)
    plt.axvline(score, color='red', linestyle='--', lw=2, label=f'Real Score (Bal. Acc = {score:.4f})')
    plt.title(f"Permutation Test Significance\n{model_name} ({task_name})\np-value = {pvalue:.4f}", fontsize=14)
    plt.xlabel("Balanced Accuracy Score", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.legend(loc="upper left")
    plt.grid(True, alpha=0.3)
    
    clean_task = task_name.lower().replace(' ', '_')
    plt.savefig(os.path.join(output_path, f"permutation_test_{clean_task}.png"), bbox_inches='tight', dpi=300)
    plt.close()


# ==========================================
# 4. TUNING AND HYPERPARAMETER GRIDS
# ==========================================
rf_param_grid = {
    'selector__max_features': [5, 10, 15],
    'classifier__n_estimators': [200], 
    'classifier__max_depth': [4, 8, None],
    'classifier__min_samples_leaf': [1, 2],
    'classifier__class_weight': ['balanced'] 
}

svm_param_grid = {
    'selector__max_features': [5, 10, 15],
    'classifier__C': [0.1, 1, 10],
    'classifier__gamma': ['scale'],
    'classifier__class_weight': ['balanced']
}

lr_param_grid = {
    'selector__max_features': [5, 10, 15],
    'classifier__C': [0.05, 0.5, 5],
    'classifier__class_weight': ['balanced']
}

sfs_rf_param_grid = {
    'selector__n_features_to_select': [5, 10, 15],
    'classifier__n_estimators': [200],
    'classifier__max_depth': [5, None],
    'classifier__class_weight': ['balanced']
}

experiments = {
    "Baseline (Stratified Dummy)": {
        "selector": SelectKBest(score_func=mutual_info_classif, k='all'),
        "classifier": DummyClassifier(strategy="stratified", random_state=42),
        "param_grid": {}
    },
    "SFS + Random Forest": {
        # Accelerated SFS greedy search via DecisionTreeClassifier; final scoring uses robust RandomForest.
        "selector": SequentialFeatureSelector(
            DecisionTreeClassifier(max_depth=4, class_weight='balanced', random_state=42), 
            direction='forward', scoring='balanced_accuracy', cv=2, n_jobs=2
        ),
        "classifier": RandomForestClassifier(random_state=42),
        "param_grid": sfs_rf_param_grid
    },
    "SelectFromModel(RF) + Random Forest": {
        "selector": SelectFromModel(RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, n_jobs=2), threshold=-np.inf),
        "classifier": RandomForestClassifier(random_state=42),
        "param_grid": rf_param_grid
    },
    "LASSO + Logistic Regression": {
        "selector": SelectFromModel(LogisticRegression(penalty='l1', solver='liblinear', random_state=42), threshold=-np.inf),
        "classifier": LogisticRegression(max_iter=2000, random_state=42),
        "param_grid": lr_param_grid
    },
    "Mutual Information + Random Forest": {
        "selector": SelectKBest(score_func=mutual_info_classif),
        "classifier": RandomForestClassifier(random_state=42),
        "param_grid": {**rf_param_grid, 'selector__k': rf_param_grid.get('selector__max_features')}
    },
    "RFE(SVM) + SVM (RBF)": {
        "selector": RFE(estimator=SVC(kernel="linear"), step=2),
        "classifier": SVC(kernel="rbf", probability=True, random_state=42),
        "param_grid": {**svm_param_grid, 'selector__n_features_to_select': svm_param_grid.get('selector__max_features')}
    }
}

experiments["Mutual Information + Random Forest"]["param_grid"].pop('selector__max_features', None)
experiments["RFE(SVM) + SVM (RBF)"]["param_grid"].pop('selector__max_features', None)


# ==========================================
# 5. NESTED CV ENGINE WITH SCIENTIFIC CONTROLS
# ==========================================

def run_nested_cv_evaluation(X, y, feature_names, class_names, task_name="Task", output_path=output_folder):
    """
    Executes rigorous Repeated Nested CV optimization (5 folds x 10 repetitions).
    Tracks calibration via Brier Score and calculates 95% Confidence Intervals.
    """
    cv_outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    cv_inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    
    global_results = {}
    model_roc_storage = {}  
    raw_fold_scores_for_stats = {} 
    
    best_overall_score = -1.0
    best_pipeline_name = None
    best_pipeline_obj = None
    best_pipeline_grid = None
    
    is_binary = len(np.unique(y)) == 2
    total_expected_folds = cv_outer.get_n_splits(X, y)

    for exp_name, config in experiments.items():
        print(f"  -> Processing Pipeline: {exp_name}")
        
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('selector', config["selector"]),
            ('classifier', config["classifier"])
        ])
        
        outer_accuracies = []
        outer_balanced_acc = []
        outer_f1_macro = []
        outer_mcc = []
        outer_roc_auc = []
        outer_brier = []
        selected_features_all_folds = []
        roc_data_folds = []  
        best_params_folds = []
        
        all_y_true = []
        all_y_pred = []
        all_y_proba = []

        for fold, (train_idx, test_idx) in enumerate(cv_outer.split(X, y), 1):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            grid_search = GridSearchCV(estimator=pipeline, param_grid=config["param_grid"],
                                       cv=cv_inner, scoring='balanced_accuracy', n_jobs=4)
            
            grid_search.fit(X_train, y_train)
            best_pipeline = grid_search.best_estimator_
            best_params_folds.append(grid_search.best_params_)
            
            try:
                support = best_pipeline.named_steps['selector'].get_support(indices=True)
                selected_features_all_folds.append(support)
            except AttributeError:
                pass
            
            y_pred = best_pipeline.predict(X_test)
            
            outer_accuracies.append(accuracy_score(y_test, y_pred))
            outer_balanced_acc.append(balanced_accuracy_score(y_test, y_pred))
            outer_f1_macro.append(f1_score(y_test, y_pred, average='macro'))
            outer_mcc.append(matthews_corrcoef(y_test, y_pred))
            
            all_y_true.extend(y_test)
            all_y_pred.extend(y_pred)
            
            if hasattr(best_pipeline, "predict_proba"):
                y_proba = best_pipeline.predict_proba(X_test)
                all_y_proba.extend(y_proba)
                
                if is_binary:
                    fpr, tpr, _ = roc_curve(y_test, y_proba[:, 1])
                    current_auc = auc(fpr, tpr)
                    roc_data_folds.append((fpr, tpr, current_auc))
                    outer_roc_auc.append(current_auc)
                    outer_brier.append(brier_score_loss(y_test, y_proba[:, 1]))
                else:
                    outer_roc_auc.append(roc_auc_score(y_test, y_proba, multi_class='ovo'))
                    outer_brier.append(np.nan)
            else:
                outer_roc_auc.append(np.nan)
                outer_brier.append(np.nan)
                
        mean_bal_acc = np.mean(outer_balanced_acc)
        raw_fold_scores_for_stats[exp_name] = outer_balanced_acc
        
        if mean_bal_acc > best_overall_score and exp_name != "Baseline (Stratified Dummy)":
            best_overall_score = mean_bal_acc
            best_pipeline_name = exp_name
            best_pipeline_obj = pipeline
            best_pipeline_grid = config["param_grid"]

        print(f"    Confusion Matrix for [{exp_name}]:")
        cm = confusion_matrix(all_y_true, all_y_pred)
        cm_df = pd.DataFrame(cm, index=[f"True_{c}" for c in class_names], columns=[f"Pred_{c}" for c in class_names])
        print(cm_df)
        
        if not is_binary and hasattr(best_pipeline, "predict_proba"):
            plot_multiclass_ovr_roc(task_name, exp_name, np.array(all_y_true), np.array(all_y_proba), class_names, output_path)

        jaccard_stability = calculate_jaccard_stability(selected_features_all_folds)
        
        acc_low, acc_high = compute_bootstrap_ci(outer_accuracies)
        bal_low, bal_high = compute_bootstrap_ci(outer_balanced_acc)
        f1_low, f1_high = compute_bootstrap_ci(outer_f1_macro)
        
        persistence_report = ""
        flat_features = [feat for fold_list in selected_features_all_folds for feat in fold_list]
        unique_feats, counts = np.unique(flat_features, return_counts=True)
        
        high_persistence_threshold = int(total_expected_folds * 0.8)
        max_persistence_threshold = total_expected_folds
        
        persistent_max = unique_feats[counts == max_persistence_threshold]
        persistent_high = unique_feats[counts >= high_persistence_threshold]
        persistence_report = f"{max_persistence_threshold}/{max_persistence_threshold} runs: {len(persistent_max)} feats | >=80% runs: {len(persistent_high)} feats"

        global_results[exp_name] = {
            "Accuracy": f"{np.mean(outer_accuracies):.4f} [95% CI: {acc_low:.3f}-{acc_high:.3f}]",
            "Balanced Acc": f"{mean_bal_acc:.4f} [95% CI: {bal_low:.3f}-{bal_high:.3f}]",
            "F1 Macro": f"{np.mean(outer_f1_macro):.4f} [95% CI: {f1_low:.3f}-{f1_high:.3f}]",
            "ROC-AUC": f"{np.nanmean(outer_roc_auc):.4f} ± {np.nanstd(outer_roc_auc):.4f}",
            "MCC": f"{np.mean(outer_mcc):.4f} ± {np.std(outer_mcc):.4f}",
            "Brier Score": f"{np.nanmean(outer_brier):.4f}" if is_binary else "N/A",
            "Jaccard Stability": f"{jaccard_stability:.4f}",
            "Biomarker Persistence": persistence_report,
            "Best Params (Last Fold)": str(best_params_folds[-1])
        }
        
        if is_binary and len(roc_data_folds) == total_expected_folds:
             model_roc_storage[exp_name] = roc_data_folds

    if is_binary and model_roc_storage:
        plot_roc_curves_combined(task_name, model_roc_storage, output_path=output_path)
        
    # ==========================================
    # GLOBAL SHAP MAP & PERMUTATION SIGNIFICANCE
    # ==========================================
    if best_pipeline_name and best_pipeline_obj and ("Random Forest" in best_pipeline_name):
        print(f"\n  [SCIENTIFIC RIGOR] Generating Global SHAP and 1000-Permutation Test for top model: {best_pipeline_name}")
        
        final_grid = GridSearchCV(estimator=best_pipeline_obj, param_grid=best_pipeline_grid, cv=cv_inner, scoring='balanced_accuracy', n_jobs=4)
        final_grid.fit(X, y)
        final_model = final_grid.best_estimator_
        
        try:
            scaler_step = final_model.named_steps['scaler']
            selector_step = final_model.named_steps['selector']
            classifier_step = final_model.named_steps['classifier']
            
            X_transformed = selector_step.transform(scaler_step.transform(X))
            selected_indices = selector_step.get_support(indices=True)
            selected_feat_names = [feature_names[i] for i in selected_indices]
            
            # --- FIX SHAP PLOT DISTORTION AND LATEX CONFLICTS ---
            clean_feat_names = [
                name.replace('_', '\\_').replace('-', '\\-').replace(' ', '\\ ') 
                for name in selected_feat_names
            ]
            
            explainer = shap.TreeExplainer(classifier_step)
            shap_values = explainer.shap_values(X_transformed)
            
            # Safely handle the output shape to guarantee standard beeswarm plots over interaction panels
            if isinstance(shap_values, list):
                shap_data = shap_values[0] if len(shap_values) > 1 else shap_values[0]
            elif len(shap_values.shape) == 3:
                shap_data = shap_values[:, :, 0]
            else:
                shap_data = shap_values
                
            clean_task_name = task_name.lower().replace(' ', '_')
            
            # Optimized figure setup preventing name clipping or multi-panel splitting
            plt.figure(figsize=(11, 7))
            shap.summary_plot(
                shap_data, 
                X_transformed, 
                feature_names=clean_feat_names, 
                plot_type="dot", 
                show=False
            )
            plt.title(f"Global SHAP Impact \\newline \\small{{({task_name} - {best_pipeline_name})}}", fontsize=14, pad=20)
            plt.xlabel("SHAP value (impact on model output)", fontsize=12)
            plt.tight_layout()
            plt.savefig(os.path.join(output_path, f"shap_global_{clean_task_name}.png"), bbox_inches='tight', dpi=300)
            plt.close()
            
            # Bar chart generation
            if isinstance(shap_values, list):
                mean_shap_impact = np.mean(np.abs(shap_values[0]), axis=0)
            elif len(shap_values.shape) == 3:
                mean_shap_impact = np.mean(np.abs(shap_values[:, :, 0]), axis=0)
            else:
                mean_shap_impact = np.mean(np.abs(shap_values), axis=0)
                
            plt.figure(figsize=(8, 6))
            shap_df = pd.DataFrame({'Feature': clean_feat_names, 'Mean_Abs_SHAP': mean_shap_impact})
            shap_df = shap_df.sort_values(by='Mean_Abs_SHAP', ascending=False).head(15)
            
            plt.barh(shap_df['Feature'][::-1], shap_df['Mean_Abs_SHAP'][::-1], color='dodgerblue', edgecolor='black')
            plt.xlabel("Mean $|\\text{SHAP}|$ Value (Impact on Model Output)", fontsize=12)
            plt.title(f"Top 15 Feature Importances - {best_pipeline_name}", fontsize=14)
            plt.grid(True, alpha=0.3, axis='x')
            plt.savefig(os.path.join(output_path, f"shap_bar_{clean_task_name}.png"), bbox_inches='tight', dpi=300)
            plt.close()
            
            all_feats_mapped = pd.DataFrame({'Selection Frequency': counts}, index=[feature_names[i] for i in unique_feats])
            all_feats_mapped['Selection Ratio'] = all_feats_mapped['Selection Frequency'] / total_expected_folds
            
            shap_impact_map = pd.DataFrame({'Mean |SHAP|': mean_shap_impact}, index=selected_feat_names)
            biomarker_table = all_feats_mapped.join(shap_impact_map, how='left').fillna(0.0)
            biomarker_table = biomarker_table.sort_values(by=['Selection Frequency', 'Mean |SHAP|'], ascending=False)
            
            biomarker_table.to_csv(os.path.join(output_path, f"biomarker_stability_{clean_task_name}.csv"), index_label="U_Fiber_Biomarker")
            print("    -> Unified global summary plots and stability-importance tables generated and saved.")
            
        except Exception as e:
            print(f"    -> Warning inside Global SHAP: {e}")
            
        print("    -> Computing Permutation Test (n_permutations=1000)...")
        try:
            cv_perm = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            score, permutation_scores, pvalue = permutation_test_score(
                final_model, X, y, scoring="balanced_accuracy", cv=cv_perm, n_permutations=1000, n_jobs=-1, random_state=42
            )
            print(f"    -> [SIGNIFICANCE RESULT] Real Balanced Acc: {score:.4f} | Empirical P-Value: {pvalue:.4f}")
            
            plot_permutation_scores(score, permutation_scores, pvalue, task_name, best_pipeline_name, output_path)
            
            for exp in global_results:
                if exp == best_pipeline_name:
                    global_results[exp]["Permutation P-Value"] = f"{pvalue:.4f}"
        except Exception as e:
            print(f"    -> Warning inside Permutation Test: {e}")

    for exp in global_results:
        if "Permutation P-Value" not in global_results[exp]:
            global_results[exp]["Permutation P-Value"] = "N/A"

############################################
# OMNIBUS PIPELINE STATISTICAL COMPARISONS
############################################
    print("\n  [STATISTICAL SIGNIFICANCE ENGINE] Running multi-pipeline variance tests...")
    try:
        pipeline_names_ordered = [name for name in raw_fold_scores_for_stats.keys() if name != "Baseline (Stratified Dummy)"]
        arrays_for_test = [raw_fold_scores_for_stats[name] for name in pipeline_names_ordered]
        
        if len(arrays_for_test) > 1:
            stat_f, p_f = friedmanchisquare(*arrays_for_test)
            print(f"    Omnibus Friedman Test across pipelines: Chi2={stat_f:.4f}, p-value={p_f:.4f}")
            
            if best_pipeline_name and best_pipeline_name in pipeline_names_ordered:
                best_scores = raw_fold_scores_for_stats[best_pipeline_name]
                print(f"    Paired Wilcoxon Signed-Rank Tests (vs. Best Pipeline: {best_pipeline_name}):")
                for name in pipeline_names_ordered:
                    if name == best_pipeline_name:
                        continue
                    comp_scores = raw_fold_scores_for_stats[name]
                    stat_w, p_w = wilcoxon(best_scores, comp_scores)
                    print(f"      * {best_pipeline_name} vs {name} -> p-value = {p_w:.4f}")
    except Exception as e:
        print(f"    -> Cross-pipeline inference skipped: {e}")

    return pd.DataFrame(global_results).T


############################################
# 6. COHORT INGESTION & PIPELINE RUNTIME
############################################

if __name__ == "__main__":
    print(f"--- Visualizations Target Directory: {output_folder} ---")
    print(f"--- Ingesting Patient Data From: {data_path} ---\n")
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"The data path could not be found: {data_path}.")
        
    df_real = pd.read_csv(data_path)
    
    if 'Label' not in df_real.columns:
        raise KeyError("Your CSV must include a 'Label' column containing classification markers.")
        
    X_features = df_real.drop(columns=['Label'])
    X_features = X_features.rename(columns=lambda x: re.sub(r'[^*A-Za-z0-9_ ]+', '', x))
    feature_names = list(X_features.columns)
    
    X_data = X_features.values
    y_data = df_real['Label'].values
    
    all_tasks_summary = []

    # TASK A: MULTI-CLASS
    print("=== EXECUTING TASK A: MULTI-CLASS CLINICAL COHORTS ===")
    y_a = y_data.astype(int)
    class_map_a = ['HC_CP', 'RRMS_CP', 'RRMS_CI']
    
    results_task_a = run_nested_cv_evaluation(X_data, y_a, feature_names, class_names=class_map_a, task_name="Task A Multiclass")
    results_task_a['Task'] = "Task A Multiclass"
    all_tasks_summary.append(results_task_a)
    print("\n[SUMMARY METRICS FOR TASK A]")
    print(results_task_a.to_string())
    print("-" * 100)

    # TASK B: BINARY 1
    print("\n=== EXECUTING TASK B: BINARY COHORT POOLING (HC vs. MS Group) ===")
    y_b = np.array([0 if val == 0 else 1 for val in y_data])
    class_map_b = ['HC_CP', 'MS_Group']
    
    results_task_b = run_nested_cv_evaluation(X_data, y_b, feature_names, class_names=class_map_b, task_name="Task B HC vs MS")
    results_task_b['Task'] = "Task B HC vs MS"
    all_tasks_summary.append(results_task_b)
    print("\n[SUMMARY METRICS FOR TASK B]")
    print(results_task_b.to_string())
    print("-" * 100)

    # TASK C: BINARY 2
    print("\n=== EXECUTING TASK C: BINARY COMPARISON (RRMS_CP vs. RRMS_CI) ===")
    valid_indices_c = [i for i, val in enumerate(y_data) if val != 0]
    X_c = X_data[valid_indices_c]
    y_data_c = y_data[valid_indices_c]
    
    y_c = np.array([0 if val == 1 else 1 for val in y_data_c])
    class_map_c = ['RRMS_CP', 'RRMS_CI']
    
    results_task_c = run_nested_cv_evaluation(X_c, y_c, feature_names, class_names=class_map_c, task_name="Task C CP vs CI")
    results_task_c['Task'] = "Task C CP vs CI"
    all_tasks_summary.append(results_task_c)
    print("\n[SUMMARY METRICS FOR TASK C]")
    print(results_task_c.to_string())
    print("=" * 100)
    
    # EXPORT GENERAL DATA REPORT
    df_final_csv = pd.concat(all_tasks_summary, axis=0)
    cols = ['Task'] + [col for col in df_final_csv.columns if col != 'Task']
    df_final_csv = df_final_csv[cols]
    
    csv_output_path = os.path.join(output_folder, "pipeline_metrics_report.csv")
    df_final_csv.to_csv(csv_output_path, index_label="Pipeline")
    
    print(f"\nPROCESSING EXECUTED SUCCESSFULLY.")
    print(f"-> Metrics report exported to: {csv_output_path}")
    print(f"-> All figures (.png) exported to: {output_folder}")