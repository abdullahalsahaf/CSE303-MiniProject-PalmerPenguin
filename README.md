# Penguin Species Classification

**CSE303: Statistics for Data Science — Mini Project (Fall 2026)**  
Department of Computer Science and Engineering, East West University  
**Section:** 09 | **Instructor:** Rafi Hassan Chowdhury

This project predicts the species of a penguin (**Adelie**, **Chinstrap**, or **Gentoo**) from its body measurements and descriptive attributes using an extended Palmer Penguins dataset (3,430 observations). It follows a reproducible, leak-free machine learning pipeline—from exploratory data analysis and preprocessing to baseline benchmarking, six-model comparison, validation-based hyperparameter tuning, and error analysis.

---

## Repository Structure

```text
.
├── dataset/
│   └── palmerpenguins_extended.csv     # Extended Palmer Penguins dataset (3,430 rows, 11 columns)
├── output/                             # Generated EDA and evaluation plots
│   ├── fig1_class_balance.png
│   ├── fig2_correlation_heatmap.png
│   ├── fig3_boxplot_body_mass.png
│   ├── fig4_scatter_flipper_mass.png
│   ├── fig5_confusion_matrix.png
│   └── fig6_feature_importance.png
├── CSE303_ProjectCode_G7.ipynb         # Complete Python notebook (EDA, preprocessing, modeling, tuning)
├── CSE303_ProjectReport_G7.pdf         # Final IEEE-format project report
└── README.md                           # Project documentation
```

---

## Dataset Overview

| Attribute | Details |
| :--- | :--- |
| **File** | `dataset/palmerpenguins_extended.csv` |
| **Shape** | 3,430 rows × 11 columns |
| **Numerical Features (5)** | `bill_length_mm`, `bill_depth_mm`, `flipper_length_mm`, `body_mass_g`, `year` |
| **Categorical Features (5)** | `island`, `sex`, `diet`, `life_stage`, `health_metrics` |
| **Target Variable** | `species` — Adelie (1,560 / 45.5%), Gentoo (1,247 / 36.4%), Chinstrap (623 / 18.2%) |
| **Missing Values / Duplicates** | 0 / 0 |

The original Palmer Penguins dataset (344 penguins) was collected at Palmer Station, Antarctica LTER. This project uses an extended version of that dataset (`palmerpenguins_extended.csv`).

---

## Project Workflow

1. **Data Loading & Inspection**
   - Verified dataset dimensions, data types, missing values (none), and duplicate rows (none).
   - Computed species-wise mean morphological measurements and performed IQR outlier detection (22–56 outliers per morphological feature; retained as plausible extreme values).

2. **Exploratory Data Analysis (EDA)**
   - Analyzed class imbalance, feature scales, and correlations (`flipper_length_mm` and `body_mass_g` show the strongest correlation at `0.79`; `year` shows near-zero correlation).
   - Generated four EDA plots saved in `output/` (`fig1_class_balance.png` through `fig4_scatter_flipper_mass.png`).

3. **Stratified Splitting & Leak-Free Preprocessing**
   - **Train/Test Split:** 80% training (2,744 rows) / 20% held-out test (686 rows), stratified by `species` with `random_state=42`.
   - **Validation Split:** Secondary 75/25 stratified split of the training set (2,058 fitting / 686 validation) used exclusively for hyperparameter tuning.
   - **Transformations:** `StandardScaler` for numerical features and `OneHotEncoder(drop='first', handle_unknown='ignore')` for categorical features (15 total encoded features), fitted on training data only to prevent data leakage.

4. **Baseline & Six-Model Comparison**
   - Benchmarked a most-frequent-class `DummyClassifier` against six standard classifiers: Logistic Regression, SVM, Random Forest, Decision Tree, K-Nearest Neighbors (KNN), and Gaussian Naive Bayes.

5. **Validation-Based Hyperparameter Tuning**
   - Tuned **Logistic Regression** (`C ∈ {0.01, 0.1, 1, 10, 100}`) and **Random Forest** (`n_estimators ∈ {50, 100}`, `max_depth ∈ {4, 6, 8, 10, 12}`) using explicit loops scored by weighted F1-score on the validation set.
   - Selected **Logistic Regression (`C = 10`)** (validation weighted F1: `0.8753`) over tuned Random Forest (`0.8159`).

6. **Final Evaluation & Error Analysis**
   - Refitted the selected Logistic Regression (`C = 10`) model on the full training set and evaluated it once on the held-out test set.
   - Generated the confusion matrix (`output/fig5_confusion_matrix.png`) and Random Forest feature importance chart (`output/fig6_feature_importance.png`).

---

## Results (Held-Out Test Set — 686 Rows)

### Model Comparison (Before Tuning)

| Model | Accuracy | Weighted Precision | Weighted Recall | Weighted F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **0.8746** | **0.8779** | **0.8746** | **0.8738** |
| SVM | 0.8382 | 0.8417 | 0.8382 | 0.8369 |
| Random Forest | 0.8236 | 0.8242 | 0.8236 | 0.8218 |
| Decision Tree | 0.7595 | 0.7582 | 0.7595 | 0.7588 |
| KNN | 0.7449 | 0.7419 | 0.7449 | 0.7419 |
| Gaussian Naive Bayes | 0.6983 | 0.8092 | 0.6983 | 0.6576 |
| Baseline (`DummyClassifier`) | 0.4548 | 0.2069 | 0.4548 | 0.2844 |

### Final Tuned Model: Logistic Regression (`C = 10`)

- **Test Accuracy:** `0.8776` (~42 percentage points above baseline)
- **Weighted F1-Score:** `0.8768` | **Macro F1-Score:** `0.8667`

| Species | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Adelie | 0.91 | 0.81 | 0.86 | 312 |
| Chinstrap | 0.77 | 0.85 | 0.81 | 125 |
| Gentoo | 0.90 | 0.98 | 0.94 | 249 |

- **Key Findings:** Gentoo is classified most accurately (98% recall, 0.94 F1). Most misclassifications occur between Adelie and Chinstrap (32 Adelie predicted as Chinstrap; 19 Chinstrap predicted as Adelie) and between Adelie and Gentoo (27 Adelie predicted as Gentoo). Zero Chinstrap–Gentoo confusion occurred.
- **Top Features (Random Forest):** `island_Dream`, `body_mass_g`, `bill_depth_mm`, and `bill_length_mm`.

---

## How to Reproduce

### Option 1: Run Locally

1. Install Python 3.9+ and the required dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn "scikit-learn>=1.2" jupyter
   ```
2. Launch Jupyter Notebook in the project root:
   ```bash
   jupyter notebook CSE303_ProjectCode_G7.ipynb
   ```
3. Run all cells. *(Note: Update the CSV path in Cell 2 to `'dataset/palmerpenguins_extended.csv'` if running directly from the repository root.)*

### Option 2: Google Colab

1. Upload `CSE303_ProjectCode_G7.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Upload `dataset/palmerpenguins_extended.csv` to the Colab **Files** panel.
3. Select **Runtime → Run all** to reproduce all tables and regenerate the six plots.

---

## Team Members & Contributions

| Name | Student ID | Main Contributions |
| :--- | :--- | :--- |
| **Tajdid Ahmmed** | 2024-3-60-269 | Baseline & 6-model comparison, objective write-up, limitations, conclusion |
| **Abdullah Al Sahaf** | 2024-3-60-499 | Data loading, IQR outlier analysis, stratified splits, leak-free preprocessing |
| **Maliha Darimi Nowshin** | 2024-3-60-522 | Hyperparameter tuning, final evaluation, confusion matrix, feature importance |
| **Ronok Jahan Tania** | 2024-3-60-643 | Library imports, summary statistics, EDA plots |

*All members contributed to the IEEE report (`CSE303_ProjectReport_G7.pdf`), presentation slides, and GitHub documentation.*

---

## Limitations

- **Class Imbalance:** Chinstrap makes up only 18.2% of the dataset, which lowers its precision relative to overall accuracy.
- **Single Split:** All metrics are based on a single stratified split (`random_state=42`); repeated splits or k-fold cross-validation would provide tighter variance estimates.
- **Dataset Provenance:** The construction method of the extended CSV file is undocumented, so real-world ecological generalization is not verified.

---

## References

1. K. B. Gorman, T. D. Williams, and W. R. Fraser, "Ecological sexual dimorphism and environmental variability within a community of Antarctic penguins (genus *Pygoscelis*)," *PLoS ONE*, vol. 9, no. 3, e90081, 2014. https://doi.org/10.1371/journal.pone.0090081
2. A. M. Horst, A. P. Hill, and K. B. Gorman, "palmerpenguins: Palmer Archipelago (Antarctica) penguin data," R package version 0.1.0, 2020. https://allisonhorst.github.io/palmerpenguins/
3. F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011. https://jmlr.org/papers/v12/pedregosa11a.html