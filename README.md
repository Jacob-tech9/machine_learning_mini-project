# SetaLens — Mushroom Classification Using Machine Learning

## Table of Contents

- [Team Members](#team-members)
- [Business Overview](#business-overview)
- [Business Questions](#business-questions)
- [Dataset](#dataset)
- [Data Preparation](#data-preparation)
- [Machine Learning Analysis](#machine-learning-analysis)
- [Model Comparison and Key Findings](#model-comparison-and-key-findings)
- [Limitations](#limitations)
- [Business Recommendations and Next Steps](#business-recommendations-and-next-steps)
- [Presentation](#presentation)
- [Dashboard](#how-to-run-dasboard-in-streamlit)
- [Repository Structure](#repository-structure)
- [How to Run the Project](#how-to-run-the-project)



## Team Members

- Marta
- Preeti
- Jacob
- Justine

## Business Overview

SetaLens is a mobile application concept designed to help mushroom foragers identify potentially poisonous mushrooms. Distinguishing edible from poisonous mushrooms can be challenging, particularly for inexperienced foragers, and incorrect identification can have serious health consequences.

The proposed application combines image recognition, contextual information and user-confirmed characteristics in three steps:

1. **Snap & Scan:** Photograph a mushroom to identify visible characteristics and collect contextual information.
2. **Review & Confirm:** Review the detected characteristics and provide additional details where necessary.
3. **Get Results:** Receive a classification with appropriate uncertainty and safety guidance.

This project evaluates the feasibility of the machine learning classification component. Image recognition and mobile application development are outside the current scope.

## Business Questions

- Can machine learning distinguish edible from poisonous mushrooms using ten selected characteristics?
- Which classification algorithm achieves the strongest predictive performance while minimising safety-critical errors?
- How do preprocessing and hyperparameter tuning affect model performance?
- What further development and validation are required before launching SetaLens?

## Dataset

The project uses the [Secondary Mushroom Dataset](https://archive.ics.uci.edu/dataset/848/secondary+mushroom+dataset), created by Dennis Wagner in 2020. The [original data repository](https://mushroom.mathematik.uni-marburg.de/files/) contains the source data and simulation scripts.

| Dataset | Description |
|---|---|
| Primary | 173 species, with documented categorical characteristics and numerical measurement ranges |
| Secondary | 61,069 hypothetical mushrooms, generated from 173 species (353 observations per species) |

The secondary dataset contains 20 original features. Ten were selected for their relevance to classification and the proposed product experience.

| Type | Selected features |
|---|---|
| Numerical | `cap-diameter` (cm), `stem-height` (cm), `stem-width` (mm) |
| Categorical | `cap-color`, `cap-shape`, `does-bruise-or-bleed`, `gill-color`, `has-ring`, `season`, `habitat` |
| Target | `class`: edible (`e`) or poisonous (`p`) |

The poisonous category also includes mushrooms of unknown edibility or not recommended for consumption, as defined in the original dataset documentation. The class distribution is approximately 45% edible and 55% poisonous.

## Data Preparation

- Load and inspect the primary and secondary datasets, including column names, data types and missing values.
- Select the secondary dataset for model development and retain the ten selected features and target variable.
- Confirm that the selected columns contain no missing values and export `cleaned_dataframe.csv`.
- Remove the exported index column and, in the KNN and Decision Tree notebooks, 166 exact duplicate observations before splitting the data.
- Apply a stratified 80/20 train-test split with `random_state=0`.
- Use One-Hot Encoding for categorical features and StandardScaler for numerical features in the KNN and Logistic Regression pipelines. Decision Tree does not require scaling.

The cleaned export contains 61,069 observations before duplicate removal. KNN and Decision Tree use 60,903 records after deduplication; Logistic Regression retains the original 61,069 observations.

## Machine Learning Analysis

Three supervised classification algorithms were evaluated using scikit-learn. In addition to accuracy, the analysis considers macro F1, poisonous recall, edible precision and confusion matrices.

**Safety-critical errors** are poisonous mushrooms incorrectly classified as edible. These have potentially much more serious consequences than edible mushrooms incorrectly classified as poisonous.

### K-Nearest Neighbors (KNN)

KNN classifies mushrooms based on similarities to neighbouring observations. StandardScaler improved test accuracy from 98.94% to 99.22% and reduced safety-critical errors from 63 to 46 (approximately 27%).

GridSearchCV with five-fold cross-validation evaluated four values of K using accuracy:

| K | Mean CV accuracy |
|---:|---:|
| 3 | 99.07% |
| 5 | 98.92% |
| 7 | 98.79% |
| 11 | 98.40% |

Although K = 3 achieved the highest CV accuracy, K = 5 was selected because it incorrectly classified one fewer poisonous mushroom as edible on the test set (46 versus 47). This is a provisional safety-driven choice, requiring independent validation because test results influenced selection.

The selected model achieved 99.36% training accuracy and 99.21% macro F1. The training-test accuracy gap was only 0.14 percentage points.

### Decision Tree
The depth-five baseline achieved 68.22% test accuracy, indicating underfitting. GridSearchCV evaluated 36 configurations using five-fold stratified cross-validation and selected max_depth=None, min_samples_leaf=1 and class_weight="balanced".

The tuned tree achieved 98.01% test accuracy, 98.0% poisonous recall and 0.9792 CV balanced accuracy. Poisonous mushrooms classified as edible decreased from 1,900 to 135. Training accuracy reached 100%, suggesting some overfitting. Grid search took 57.73 seconds.

Stem width, stem height and cap diameter had the highest feature importances.

### Logistic Regression

Logistic Regression provides a linear classification baseline. Its original training and test accuracies were 68.87% and 69.39%, suggesting underfitting rather than substantial overfitting.

Hyperparameter tuning evaluated regularisation strength (`C`) and class weights. Although test accuracy improved to 70.31% and macro F1 increased from 68.76% to 70.32%, poisonous recall decreased from 75.29% to 70.04%, resulting in 356 additional safety-critical errors.

## Model Comparison and Key Findings

| Test metric | KNN (K = 5) | Tuned Decision Tree | Tuned Logistic Regression |
|---|---:|---:|---:|
| Accuracy | **99.22%** | 98.01% | 70.31% |
| Poisonous recall | **99.32%** | 98.00% | 69.55% |
| Poisonous predicted as edible | **46** | 135 | 2,0541 |
| Test observations | 12,181 | 12,181 | 12,181 |

KNN is the preferred candidate for further development based on its observed performance. The Decision Tree also performed strongly after tuning, while Logistic Regression struggled to capture the more complex relationships in the data.

The results demonstrate that preprocessing and hyperparameter selection can substantially affect classification performance, and that improving overall accuracy does not necessarily reduce safety-critical errors.

The comparison is indicative rather than fully controlled because duplicate handling and tuning metrics differ across notebooks. Even the strongest model makes potentially dangerous errors and is not validated for consumption decisions.

## Limitations

- **Simulated dataset:** Artificially generated observations may not capture the natural variability of real-world mushrooms.
- **Limited species coverage:** Only 173 species are represented, leaving performance on unseen species uncertain.
- **Potential data similarity:** Highly similar simulated observations may appear across training and test sets even after exact duplicates are removed, potentially inflating performance.
- **Single data source:** Performance on independent datasets remains unverified.

## Business Recommendations and Next Steps

1. **Expand and diversify the dataset.** Incorporate expert-verified real-world observations and increase species coverage.

2. **Strengthen model reliability.** Standardise evaluation across models, prioritise poisonous recall and edible precision, introduce inconclusive predictions and validate performance independently with mycologists.

3. **Develop a functional prototype.** Integrate image recognition, contextual information and user-confirmed characteristics with the classification component.

4. **Launch a controlled beta.** Following independent validation and expert review, release an educational identification-support product that clearly communicates uncertainty and does not provide consumption approval.

5. **Learn, iterate and scale.** Gather user feedback and expert-verified observations, monitor safety-critical errors and progressively expand availability as reliability and usability improve.

## Presentation

The `slides/` directory contains the project presentation, covering the business concept, proposed user journey, dataset, model results, limitations and product development recommendations.

## Dashboard(Streamlit)

The interactive Streamlit dashboard compares all three models using performance metrics, confusion matrices, missed poisonous mushrooms and runtime, and displays feature importance for the decision tree.

Run it from the project root using the command - streamlit run streamlit_app.py

## Repository Structure

```text
machine_learning_mini-project/
├── data/
│   ├── raw/                              # Original datasets and documentation
│   │   ├── primary_data.csv              # Species-level mushroom data
│   │   ├── primary_data_meta.txt         # Primary dataset documentation
│   │   ├── secondary_data.csv            # Simulated mushroom observations
│   │   └── secondary_data_meta.txt       # Secondary dataset documentation
│   └── clean/                            # Processed data
│       └── cleaned_dataframe.csv         # Cleaned dataset for model training
├── figures/                              # Visualisations and supporting graphics
├── models/                               # Machine learning model outputs
├── notebooks/
│   ├── data_cleanup.ipynb                # Data exploration, cleaning and feature selection
│   ├── KNN_model.ipynb                   # KNN training, tuning and evaluation
│   ├── DT_model.ipynb                    # Decision Tree training, tuning and evaluation
│   └── logistic_regression_model.ipynb   # Logistic Regression training, tuning and evaluation
├── slides/                               # Final project presentation
├── config.yaml                           # Project configuration and data paths
├── pyproject.toml                        # Python project configuration and dependencies
├── uv.lock                               # Locked dependencies for reproducibility
└── README.md                             # Project documentation
└── streamlit_app.py                      # Streamlit dashboard comparing the three models
```

## How to Run the Project

1. Clone the repository and navigate to its root directory.

2. Install the locked dependencies and launch Jupyter:

   ```bash
   uv sync --locked
   uv run jupyter notebook
   ```

3. Run `notebooks/data_cleanup.ipynb`. Ensure the raw datasets are in `data/raw/` and move the exported `cleaned_dataframe.csv` to `data/clean/` if necessary.

4. Run the KNN, Decision Tree and Logistic Regression notebooks independently from the `notebooks/` directory to reproduce the model analysis.

5. Review the classification reports, confusion matrices and cross-validation results.

The main Python libraries used are pandas, NumPy, scikit-learn, Matplotlib and Seaborn.

---

*Developed as part of the Ironhack Data Analytics Bootcamp. SetaLens is an educational product concept, not a validated mushroom identification or consumption safety system. Its predictions must not be used to determine whether a mushroom is safe to consume.*
