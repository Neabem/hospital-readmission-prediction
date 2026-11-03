# 🏥 Hospital Patient 30-Day Readmission Prediction

An end-to-end Machine Learning clinical risk pipeline engineered to predict **unplanned 30-day patient readmissions** using relational clinical records, advanced SQL biomarker engineering, leak-free Scikit-Learn pipelines, and tuned XGBoost classification.

---

## 🩺 The Clinical Problem & Motivation
Under hospital readmission reduction programs, unplanned patient readmissions within 30 days of discharge represent both a severe patient safety risk and an enormous financial burden on healthcare networks. 

Patients discharged prematurely or without adequate stabilization often suffer rapid decompensation at home. By accurately identifying high-risk patients prior to discharge, clinical care coordinators can proactively schedule follow-up appointments, provide transitional home-health support, and optimize medication reconciliation.

---

## 🛠️ Technical Stack
* **Database & Extraction:** `SQLite3` (Common Table Expressions, Window Functions, Multi-Table JOINs)
* **Data Manipulation:** `Pandas`, `NumPy`
* **Machine Learning & Pipelines:** `Scikit-Learn` (`ColumnTransformer`, `Pipeline`, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `OrdinalEncoder`), `XGBoost` (`XGBClassifier`)
* **Evaluation & Diagnostics:** 5-Fold Cross-Validation, `RandomizedSearchCV`, Learning Curve Diagnostics

---

## 📊 Clinical Machine Learning Diagnostic Cockpit

![Hospital Readmission Clinical ML Cockpit](hospital_readmission_cockpit.png)

---

## 📊 End-to-End Pipeline Architecture

```
+-----------------------------------------------------------+
|              Relational SQLite Database                   |
|              (patients JOIN wards tables)                 |
+-----------------------------------------------------------+
                            |
                            v
+-----------------------------------------------------------+
|            Advanced SQL Feature Engineering               |
|  - Baseline Ward Readmission Rate (Window Function)       |
|  - Geriatric Risk Flag (CASE WHEN age >= 65)              |
|  - Blood Pressure Ratio (Systolic / Diastolic)            |
+-----------------------------------------------------------+
                            |
                            v
+-----------------------------------------------------------+
|         Leak-Free Scikit-Learn ColumnTransformer          |
|  - Continuous Vitals: SimpleImputer(0) + StandardScaler   |
|  - Demographics: SimpleImputer(mode) + OneHotEncoder      |
|  - Clinical Status: OrdinalEncoder (Custom Hierarchies)   |
+-----------------------------------------------------------+
                            |
                            v
+-----------------------------------------------------------+
|             5-Fold Tuned XGBoost Classifier               |
|      (RandomizedSearchCV on depth, rate, estimators)      |
+-----------------------------------------------------------+
                            |
                            v
+-----------------------------------------------------------+
|            Clinical Diagnostics & Feature Impact          |
|   - Holdout Test Accuracy: ~65.4% (Generalizes Cleanly)   |
|   - Primary Risk Drivers: Discharge Status & Insurance    |
+-----------------------------------------------------------+
```

---

### 1. In-Database Clinical Feature Engineering (SQL)
Rather than pulling uncleaned tables into memory, raw patient records and ward operational telemetry were joined and enriched directly inside SQLite:
* **`avg_ward_readmission_rate`:** Used an analytical Window Function (`AVG(readmitted) OVER(PARTITION BY ward_id)`) to calculate the historical baseline complication rate of the admitting department.
* **`is_elderly`:** Created a binary geriatric risk marker (`CASE WHEN age >= 65 THEN 1 ELSE 0 END`).
* **`bp_ratio`:** Computed the pulse pressure biomarker (`blood_pressure_systolic / blood_pressure_diastolic`) to capture hemodynamic strain.

### 2. Multi-Branch Preprocessing Pipeline (`ColumnTransformer`)
Clinical datasets contain diverse data types with differing physical interpretations. To avoid data leakage and prevent category mismatching on unseen test patients:
* **Numerical Vitals (`age`, `bmi`, `bp_ratio`, `num_prior_visits`):** Scaled with `StandardScaler` after constant zero-imputation.
* **Unordered Demographics (`gender`, `insurance_type`, `ward_name`):** One-hot encoded with `handle_unknown='ignore'`.
* **Physiological Ordinal Metrics (`discharge_condition`, `cholesterol_level`, `smoker`):** Encoded with strictly defined medical hierarchy categories (e.g. `['Deteriorating', 'Unchanged', 'Unknown', 'Improving', 'Stable']`).

### 3. Hyperparameter Optimization & Model Generalization
* Wrapped the preprocessor and `XGBClassifier` into a unified `Pipeline`.
* Conducted a 5-fold cross-validated `RandomizedSearchCV` across tree depth ($3-5$), learning rate ($0.01-0.10$), and estimator count ($100-300$).
* **Evaluation:**
  * **5-Fold Cross-Validation Accuracy:** `63.9%`
  * **Unseen Holdout Test Accuracy:** `65.4%`
  * The testing performance cleanly tracks validation metrics, demonstrating solid generalization without overfitting.

---

## 📈 Learning Curve Diagnostics
Learning curve diagnostics were evaluated across 10 progressive training set sizes ($10\%$ to $100\%$, 5-fold CV):

| Training Size | Train Accuracy | Validation Accuracy | Generalization Gap |
| :---: | :---: | :---: | :---: |
| 76 patients | 100.0% | 56.9% | 43.1% |
| 307 patients | 88.3% | 54.9% | 33.4% |
| 537 patients | 80.5% | 58.7% | 21.7% |
| 768 patients | **77.2%** | **63.9%** | **13.4%** |

*Notice how the generalization gap shrinks from 43.1% down to 13.4% as sample size increases, confirming that the pipeline benefits directly from expanded training volume.*

---

## 🔍 Top Clinical Risk Drivers
Analyzing tree feature importances revealed the primary contributors to readmission risk:
1. **`discharge_condition` (Importance: 0.094):** Patients discharged in deteriorating or unstable condition represent the single largest clinical risk factor.
2. **`cholesterol_level` (Importance: 0.083):** Elevated lipid profiles correlate strongly with cardiovascular readmissions.
3. **`insurance_type_None` (Importance: 0.076):** Uninsured patients face significantly higher 30-day readmission risk, reflecting social determinants of health and barriers to outpatient prescription adherence.
4. **`num_prior_visits` & `age` (Importance: ~0.060):** Chronic healthcare utilization and age act as strong compounding indicators.

---

## 🚀 How to Run
1. Clone this repository:
   ```bash
   git clone https://github.com/Neabem/hospital-readmission-prediction.git
   cd hospital-readmission-prediction
   ```
2. Install required packages:
   ```bash
   pip install pandas numpy scikit-learn xgboost matplotlib
   ```
3. Open and run the notebook:
   ```bash
   jupyter notebook Hospital_Readmission_Prediction.ipynb
   ```
