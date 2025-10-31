# DA5401 A7 — Multi-Class Model Selection using ROC & PRC  
**Name:** Nitesh Kumar Shah • **Roll No.:** ID25M806

---

## Dataset: Landsat Satellite Image (sat.trn / sat.tst)

### File Names
- `sat.trn` — training set  
- `sat.tst` — test set  

> **Important:** **Do not use cross-validation** with this dataset. Train **once** on `sat.trn` and test **once** on `sat.tst`.

### Purpose
Predict the **central pixel’s class** using multi-spectral values from a **3×3** pixel neighbourhood.

### Problem Type
- **Classification** (6 decision classes present: 1, 2, 3, 4, 5, 7; **no class 6** examples)

### Description
- Each record: **36 attributes** = 4 spectral bands × 9 pixels (3×3 neighbourhood), values in **[0, 255]**.  
- Neighbourhood is read **left→right, top→bottom**; attributes **17–20** are the central pixel’s four bands.  
- Data is **randomized** and some lines removed (cannot reconstruct the original image).  
- Pixel resolution ≈ **80 m × 80 m**; Landsat MSS uses 4 bands (green, red, two NIR).

### Classes
| Code | Class                        |
|:---:|------------------------------|
|  1  | red soil                     |
|  2  | cotton crop                  |
|  3  | grey soil                    |
|  4  | damp grey soil               |
|  5  | soil with vegetation stubble |
|  7  | very damp grey soil          |

### Sizes
- **Training:** 4,435 samples  
- **Test:** 2,000 samples

---

## Assignment Objective
Use the **UCI Landsat** dataset to compare at least **six** classifier types via **multi-class ROC** and **Precision-Recall** (PRC) analyses (OvR). Determine best/worst models, emphasizing **threshold-dependent** behavior, not just accuracy.

### Model Classes to Compare (≥ 6)
1. **KNN** — `sklearn.neighbors.KNeighborsClassifier` (Moderate/Good)  
2. **Decision Tree** — `sklearn.tree.DecisionTreeClassifier` (Moderate)  
3. **Dummy (prior)** — `sklearn.dummy.DummyClassifier(strategy="prior")` (Baseline; may show AUC < 0.5 on some classes)  
4. **Logistic Regression** — `sklearn.linear_model.LogisticRegression` (Good baseline)  
5. **Gaussian Naive Bayes** — `sklearn.naive_bayes.GaussianNB` (Varies/Poor on complex data)  
6. **SVC** — `sklearn.svm.SVC(probability=True)` (Good; **probability=True** required for ROC/PRC)


## Tasks

### Part A — Data Preparation & Baseline **[5]**
1. **Load & Prepare:** Load `sat.trn` and `sat.tst`. **Standardize** features (fit on train; transform train & test).  
2. **Train/Test:** Use the **provided** split (no resplitting).  
3. **Train Models:** Fit all six models on the **training** set.  
   - `DummyClassifier(strategy="prior")`  
   - `SVC(probability=True)`  
4. **Baseline Metrics:** On the **test** set, compute **Overall Accuracy** and **Weighted F1** for all models.  
   - Briefly note which models underperform.

### Part B — Multi-Class ROC Analysis **[20]**
1. **Method (OvR) [3]:** Explain **One-vs-Rest** ROC/AUC: for each class, treat it as positive vs. the rest as negative; compute per-class ROC & AUC; then **macro** (unweighted mean) or **weighted** (support-weighted) averaging across classes.  
2. **Plot ROC [12]:** Produce a **single figure** overlaying **macro-averaged** ROC curves for the six models; include **AUC** in the legend.  
3. **Interpretation [5]:**  
   - Identify the **highest macro-AUC** model.  
   - Identify any model(s) with **AUC < 0.5** and explain: AUC < 0.5 implies **systematic misranking** (worse than random), often due to **severe bias**, **class imbalance mishandling**, or **model/feature mismatch**.

### Part C — Precision-Recall (PRC) Analysis **[20]**
1. **Why PRC? [3]:** PRC emphasizes positive class performance and is **more informative under class imbalance** (precision penalizes false positives, recall tracks coverage of positives).  
2. **Plot PRC [12]:** Produce a **single figure** with **macro-averaged** PRC curves for all six models; report **Average Precision (AP)** per model in the legend.  
3. **Interpretation [5]:**  
   - Identify the **highest macro-AP** model.  
   - For the worst model, discuss why the PR curve can **drop steeply** as recall increases (model starts retrieving many false positives to gain recall, thus precision collapses).

### Part D — Final Recommendation **[5]**
1. **Synthesis:** Compare rankings by **Weighted F1**, **ROC-AUC**, and **PRC-AP**. Note any **disagreements** and explain trade-offs (e.g., a model may rank high by AUC yet low by AP if it ranks positives well overall but still suffers poor precision at actionable thresholds).  
2. **Recommendation:** Choose a **best model** for this task, justifying with **curve-based** evidence and the **precision/recall balance** appropriate for the application.


---

## Evaluation Criteria
- Correct training/evaluation of all models (esp. **SVC with probabilities**).  
- Accurate **multi-class ROC/PRC** implementation and averaging.  
- High-quality, clearly labeled **ROC** and **PRC** plots.  
- Solid understanding of **AUC**, **Average Precision**, threshold effects, and **worse-than-random** behavior.

---

## Practical Notes
- **Standardization:** Use `StandardScaler().fit(X_train)`; then transform both train and test.  
- **Probability Scores:** For ROC/PRC use **`predict_proba`** (or **`decision_function`** where appropriate).  
- **Averaging Choice:** Prefer **macro-average** to treat classes equally; optionally add **weighted** for support sensitivity.  
- **Reproducibility:** Set `random_state` where applicable; fix versions if needed.  
- **No CV:** Respect the dataset instruction—**train on `sat.trn` and evaluate once on `sat.tst`**.


