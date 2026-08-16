# Enhancing Transparency in AI-Driven Credit Scoring: A Comparative Approach Using SHAP and LIME

## 1. Title
**Enhancing Transparency in AI-Driven Credit Scoring: A Comparative Approach Using SHAP and LIME**

## 2. Author
**Esther**

## 3. Project Overview
This project investigates explainable AI (XAI) in credit scoring by comparing **SHAP** and **LIME** explanations generated from the same **XGBoost mortgage-default model**. The study evaluates predictive reliability, explanation agreement, stability, temporal robustness, subgroup consistency, and practical usefulness for transparent credit-risk decision-making.

## 4. Research Aim
To evaluate the effectiveness of SHAP and LIME in improving the **transparency, interpretability, and trustworthiness** of AI-driven credit-scoring models and to develop recommendations for explainable decision-making in financial services.

## 5. Research Objectives
- Evaluate SHAP for explaining AI-driven credit decisions.
- Evaluate LIME for applicant-level credit explanations.
- Compare the strengths and limitations of SHAP and LIME for transparent, fair, and trustworthy credit scoring.
- Assess explanation agreement, stability, temporal robustness, and subgroup performance.

## 6. Dataset Name
**Credit scoring with class imbalance data: An out-of-sample and out-of-time perspective**  
Mendeley Data, Version 3: https://data.mendeley.com/datasets/bzr2rxttvz/3  
DOI: **10.17632/bzr2rxttvz.3**

The dataset contains mortgage-default data for **12-, 36-, and 60-month performance windows**, with training, out-of-sample (OOS), and out-of-time (OOT) samples.

## 7. Technologies Used
- Python
- Jupyter Notebook
- pandas
- NumPy
- scikit-learn
- XGBoost
- Optuna
- SHAP
- LIME
- imbalanced-learn
- SciPy
- Matplotlib
- joblib

## 8. Data Preprocessing
- Removed **Loanref** from modelling features and used **DFlag** as the binary target.
- Checked schema consistency, missing values, duplicates, and split overlap.
- Aligned numerical and one-hot encoded features across datasets.
- Used XGBoost's native handling of missing values.
- Applied stratified development/validation splitting.
- Preserved OOS and OOT datasets as external test sets.
- Managed severe class imbalance using class weighting and controlled resampling methods.
- Used leakage-safe out-of-fold predictions for threshold analysis.

## 9. Evaluation Metrics
### Predictive Performance
- ROC-AUC
- PR-AUC
- Precision
- Recall
- F1-score
- Accuracy
- Balanced Accuracy
- Brier Score
- Log Loss

### Explainability
- Pearson correlation
- Spearman correlation
- Kendall's tau
- Directional agreement
- Attribution distance
- Explanation stability
- Explanation sparsity
- Computational efficiency
- Subgroup consistency

## 10. Experimental Results
- **Global SHAP–LIME agreement:** Pearson = **0.7669**, Spearman = **0.7669**, Kendall's tau = **0.6242**.
- **Mean local agreement:** Pearson = **0.1945**, Kendall's tau = **0.0408**.
- **Directional agreement:** **0.3333**.
- SHAP showed strong temporal feature-ranking stability, with Kendall's tau between **0.8911 and 0.9145**.
- LIME produced shorter applicant-level explanations but was more sensitive to perturbation settings and local surrogate fidelity.
- Results support **complementary use** rather than treating SHAP and LIME as interchangeable explanation methods.

## 11. Performance
At the 0.50 threshold, the tuned explanation model achieved:

| Split | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| OOS | 0.7386 | 0.0105 | 0.0073 | 0.4497 | 0.0143 |
| OOT | 0.6911 | 0.0054 | 0.0059 | 0.3909 | 0.0117 |

Because defaults represent only about **0.26%** of FM12 observations, PR-AUC and recall are more informative than accuracy alone. Performance declined on OOT data, indicating temporal distribution shift.

## 12. Prototype
The prototype is a reproducible **credit-scoring evaluation pipeline** with the following modules:

`Data Ingestion → Data Quality Checks → XGBoost Modelling → Validation → SHAP → LIME → Comparison → Temporal/Subgroup Robustness → Governance Recommendations`

The prototype supports:
- Mortgage-default prediction
- SHAP global and local explanations
- LIME applicant-level explanations
- OOS/OOT evaluation
- Temporal monitoring
- Subgroup analysis
- Export of tables, figures, and serialised models

---

## Dataset Reference
Mushava, J. (2023). *Credit scoring with class imbalance data: An out-of-sample and out-of-time perspective*. Mendeley Data, Version 3. https://doi.org/10.17632/bzr2rxttvz.3
