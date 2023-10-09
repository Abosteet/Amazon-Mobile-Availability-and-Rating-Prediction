# Amazon Mobile Availability and Rating Prediction 📱

> A dual-task machine learning project that predicts Amazon mobile product availability status using 11 classification models and product rating using 7 regression models, built on an Amazon mobile dataset with extensive feature engineering and preprocessing.

---

## 📌 Overview

This project tackles two prediction tasks simultaneously on Amazon mobile product data: classifying whether a product is in stock or out of stock, and predicting product ratings. The dataset required extensive preprocessing due to the raw nature of the data, including custom transformations for price, RAM, dimensions, and review ratings.

The classification pipeline includes K-Fold cross-validation, ensemble techniques (Voting, Bagging, Stacking), and Grid Search hyperparameter tuning. The regression pipeline covers seven models with data-driven hyperparameter selection using error rate plots.

---

## 🔍 Key Results

### Classification (Target: `availability_status`)

| Model | Validation Method | Notes |
|-------|------------------|-------|
| SVC | 6-Fold Cross Validation | Optimal folds selected data-driven |
| KNN | 6-Fold Cross Validation | Best n_neighbors selected via error rate plot |
| Decision Tree | 6-Fold Cross Validation | Best max_depth selected via error rate plot |
| Logistic Regression | 6-Fold Cross Validation | C=1000, max_iter=10000 |
| Random Forest | 6-Fold Cross Validation | Best n_estimators selected via error rate plot |
| Voting Classifier | Train/Test Split (80/20) | Combines SVM, Decision Tree, LR, KNN |
| Bagging Classifier | Train/Test Split (80/20) | Best base estimator and n_estimators selected data-driven |
| Stacking Classifier | Train/Test Split (80/20) | Best final estimator selected data-driven |
| Naive Bayes | Train/Test Split (80/20) | GaussianNB |
| Random Forest + Grid Search | Train/Test Split (80/20) | n_estimators, max_depth, min_samples_split tuned |
| Gradient Boosting | Train/Test Split (80/20) | 1500 estimators, learning rate 0.25 |

### Regression (Target: `rating`)

| Model | Metrics | Notes |
|-------|---------|-------|
| SVR | MAE, MSE, RMSE | RBF kernel |
| KNN Regressor | MAE, MSE, RMSE | Best n_neighbors selected via error rate plot |
| Decision Tree Regressor | MAE, MSE, RMSE | Best max_depth selected via error rate plot |
| Linear Regression | MAE, MSE, RMSE | Baseline model |
| Polynomial Regression | MAE, MSE, RMSE | Best degree selected via error rate plot |
| Random Forest Regressor | MAE, MSE, RMSE | Best n_estimators and max_depth selected data-driven |
| Gradient Boosting Regressor | MAE, MSE, RMSE | Default parameters |

---

## ⚙️ Project Pipeline

### 1. Data Preprocessing
- Dropped unnamed index column and rows with null values
- **Price:** Stripped currency symbols and converted to float
- **Rating:** Removed "out of 5 stars" suffix and converted to float
- **Total Reviews:** Removed "ratings" suffix and converted to float
- **Availability Status:** Normalized inconsistent labels to "In stock" / "Out of stock"
- **RAM:** Converted mixed GB/MB values to unified MB numeric format
- **Product Dimensions:** Parsed L x W x H string and computed product volume in cm³
- **Weight:** Stripped "Grams" suffix and converted to float
- **Form Factor:** Consolidated inconsistent category labels and removed Feature Phone entries
- **Reviews Rating:** Parsed multiple rating values and summed them per product

### 2. Exploratory Data Analysis
- Univariate analysis with count plots and pie charts for low-cardinality features
- Feature vs `availability_status` count plots
- Country of origin vs availability analysis
- Scatter plots of rating vs price, total reviews, RAM, weight, batteries, battery power, product volume, and reviews rating split by availability and country
- Distribution histograms for all numeric features
- Correlation heatmap
- Automated EDA report using pandas-profiling

### 3. Data Preparation
- Label Encoding for all categorical columns
- IQR-based outlier capping for all non-target columns
- Dropped columns with a single unique value after outlier handling
- Oversampling minority class using `resample` to balance availability status
- Standard Scaling applied before model training

### 4. Optimal Fold Selection
- Tested K-Fold cross-validation from 2 to 10 folds using Random Forest
- Plotted overall accuracy per number of folds to select optimal split

### 5. Classification Models
- Decision Tree visualization using sklearn tree plotter
- Implemented Voting, Bagging, and Stacking ensemble classifiers with data-driven estimator selection
- Random Forest with Grid Search (n_estimators, max_depth, min_samples_split)
- Gradient Boosting with custom parameters

### 6. Regression Models
- Data-driven hyperparameter selection for KNN, Decision Tree, Polynomial, and Random Forest regressors using error rate plots
- Decision Tree regression visualization

---

## 🛠️ Tools and Libraries

| Tool | Usage |
|------|-------|
| **pandas** | Data loading, cleaning, and manipulation |
| **numpy** | Numerical operations |
| **matplotlib / seaborn / plotly** | Data visualization |
| **scikit-learn** | Models, cross-validation, ensemble methods, scaling, and metrics |
| **pandas-profiling** | Automated EDA report generation |

---

## 📂 Dataset

This project uses the **Amazon Mobile** dataset from Kaggle.

🔗 [View Dataset on Kaggle](https://www.kaggle.com/datasets/daishinkan002/amazon-mobile-dataset?select=Amazon_Mobile_Data.csv)
