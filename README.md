# Mean and Median Imputation Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Preprocessing-orange)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-purple)
![Status](https://img.shields.io/badge/Project-Machine%20Learning-green)

## Project Overview

Missing values are a common problem in real-world datasets. They can affect statistical analysis, reduce the amount of usable data, and prevent machine learning algorithms from working correctly.

One way to handle missing numerical values is **statistical imputation**, where missing entries are replaced with representative values calculated from the available data.

This project explores two widely used techniques:

- **Mean Imputation:** Replaces missing values with the average of the available observations.
- **Median Imputation:** Replaces missing values with the middle value of the available observations.

Using Python and Scikit-learn's `SimpleImputer`, this project demonstrates how both techniques can be applied to numerical features in the Titanic toy dataset (`titanic_toy.csv`).

The focus is not only on filling missing values but also on understanding how different imputation strategies affect feature distributions, variance, and relationships between variables.

## Objectives

The main objectives of this project are:

1. Identify missing values in numerical features.
2. Understand the difference between mean and median imputation.
3. Apply both strategies using Scikit-learn.
4. Compare feature distributions before and after imputation.
5. Examine changes in variance and standard deviation.
6. Understand how statistical imputation can affect relationships between features.
7. Learn why the choice of imputation strategy matters during machine learning preprocessing.

## Dataset

This project uses the **Titanic Toy Dataset**, stored as:

`titanic_toy.csv`

The analysis focuses on numerical features such as:

- `Age`
- `Fare`

These features provide an opportunity to compare imputation strategies across numerical variables with potentially different distribution characteristics.

## Understanding Mean and Median Imputation

### 1. Mean Imputation

Mean imputation replaces missing values with the arithmetic average of the observed values.

Mathematical representation:

\[
\mu = \frac{1}{n}\sum_{i=1}^{n}x_i
\]

Where:
- \(\mu\) represents the mean.
- \(x_i\) represents an observed value.
- \(n\) represents the number of observed values.

**When is it useful?**

- Numerical features with approximately symmetric distributions.
- Data without substantial outlier influence.
- Situations where the mean is a meaningful measure of central tendency.

**Limitations:**

- Sensitive to extreme values and outliers.
- Can distort skewed distributions.
- Often reduces the variance of the imputed feature.
- Does not account for relationships between multiple features.

### 2. Median Imputation

Median imputation replaces missing values with the middle value after sorting the observed values.

For an ordered dataset:

\[
x_1 \leq x_2 \leq \dots \leq x_n
\]

The median is the middle observation for an odd number of values, or the average of the two middle observations for an even number of values.

**When is it useful?**

- Numerical features with skewed distributions.
- Datasets containing outliers.
- Situations where the mean may not represent the typical observation.

**Limitations:**

- Does not preserve the original distribution automatically.
- Can reduce feature variance.
- Does not capture relationships between variables.
- May introduce bias depending on the missingness mechanism.

## Mean vs Median Imputation

| Comparison | Mean Imputation | Median Imputation |
|---|---|---|
| Replacement value | Arithmetic average | Middle observation |
| Outlier sensitivity | High | Low |
| Suitable distribution | Approximately symmetric | Skewed distributions |
| Computational complexity | Low | Low |
| Variance impact | Often reduces variance | Often reduces variance |
| Main advantage | Simple and interpretable | Robust to outliers |

**Important:** Neither method is universally better. The appropriate strategy depends on the distribution, outliers, missingness mechanism, and the objective of the analysis.

## Missing Data Mechanisms

Understanding why values are missing is important before selecting an imputation technique.

### MCAR — Missing Completely At Random

The probability of a value being missing is unrelated to observed or unobserved data.

### MAR — Missing At Random

The probability of missingness depends on other observed variables, but not on the missing value itself after accounting for those variables.

### MNAR — Missing Not At Random

The probability of missingness depends on the missing value itself or other unobserved information.

Mean and median imputation are simple baseline methods. Under MCAR, they can be useful for preserving records, although they do not eliminate all statistical distortion. Under MAR or MNAR, they may introduce additional bias.

## Implementation Workflow

The project follows a practical preprocessing and statistical comparison workflow.

### Step 1: Data Loading

Load the Titanic toy dataset using Pandas and inspect its structure.

```python
import pandas as pd

df = pd.read_csv("titanic_toy.csv")

print(df.head())
print(df.info())
```

### Step 2: Missing Value Analysis

Identify missing values and calculate the percentage of missing observations in each column.

```python
missing_percentage = df.isnull().mean() * 100

print(missing_percentage)
```

This helps identify which numerical features require imputation.

### Step 3: Train-Test Split

Separate the dataset into training and testing subsets before calculating imputation statistics.

```python
from sklearn.model_selection import train_test_split

X_train, X_test = train_test_split(
    df,
    test_size=0.2,
    random_state=42
)
```

The imputer should be fitted using training data only. The learned statistics are then applied to the test data.

### Step 4: Mean Imputation

Use Scikit-learn's `SimpleImputer` with the mean strategy.

```python
from sklearn.impute import SimpleImputer

mean_imputer = SimpleImputer(strategy="mean")

X_train_mean = mean_imputer.fit_transform(X_train)
X_test_mean = mean_imputer.transform(X_test)
```

### Step 5: Median Imputation

Apply median imputation using a separate imputer.

```python
median_imputer = SimpleImputer(strategy="median")

X_train_median = median_imputer.fit_transform(X_train)
X_test_median = median_imputer.transform(X_test)
```

The examples above illustrate the imputation pattern. In practice, select only the intended numerical columns and preserve the corresponding feature names when integrating the transformations into a complete preprocessing workflow.

### Step 6: Distribution Comparison

Visualize the original and imputed feature distributions using histograms and Kernel Density Estimate (KDE) plots.

The comparison helps identify:

- Changes in distribution shape.
- Artificial concentration around the replacement value.
- Differences between mean and median imputation.
- Potential changes in the spread of observations.

### Step 7: Variance Analysis

Variance measures how widely observations are spread around their mean.

\[
\sigma^2 = \frac{1}{n}\sum_{i=1}^{n}(x_i-\mu)^2
\]

Compare the variance before and after imputation to understand whether the replacement strategy has reduced the feature's variability.

### Step 8: Correlation Analysis

Correlation analysis can help examine whether relationships between numerical features change after imputation.

Pearson correlation is calculated as:

\[
r = \frac{\operatorname{Cov}(X,Y)}
{\sigma_X\sigma_Y}
\]

Compare correlation matrices before and after imputation where appropriate.

## Statistical Considerations

### Variance Shrinkage

When missing observations are replaced with the same fixed value, multiple data points become concentrated at the mean or median.

This often reduces the variance of the imputed feature and can affect its relationship with other variables.

### Distribution Distortion

Mean and median imputation do not reconstruct the original missing observations. Instead, they introduce repeated replacement values.

Consequently, the resulting distribution may differ from the original underlying distribution.

### Data Leakage Prevention

A critical preprocessing rule is to calculate imputation statistics using training data only.

Fitting an imputer on the complete dataset before splitting can expose the training process to information from the test set.

Using `fit_transform()` on training data and `transform()` on test data helps prevent this form of leakage.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data loading and manipulation |
| NumPy | Numerical computations |
| Scikit-learn | Mean and median imputation |
| Matplotlib | Data visualization |
| Seaborn | Distribution and statistical plots |
| Jupyter Notebook | Interactive analysis environment |

## Repository Structure

```text
Mean-Median-Imputation-Using-ML/
│
├── Mean-Median-Imputation-Using-ML.py
├── titanic_toy.csv
└── README.md
```

*Update the source filename and repository structure above if the committed files use different names.*

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/mani787060/Mean-Median-Imputation-Using-ML.git

cd Mean-Median-Imputation-Using-ML
```

### 2. Install Dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

### 3. Run the Project

If the source is a Python script:

```bash
python Mean-Median-Imputation-Using-ML.py
```

If you are working with a Jupyter Notebook version, launch:

```bash
jupyter notebook
```

## Key Learnings

Through this project, you can understand:

- How missing numerical values can be handled using statistical imputation.
- How mean and median differ as measures of central tendency.
- Why median imputation is generally more robust to outliers.
- How imputation can affect variance and distribution shape.
- Why the missingness mechanism matters when selecting a preprocessing strategy.
- How to avoid data leakage during preprocessing.
- Why statistical evaluation is important after handling missing values.

## Conclusion

Mean and median imputation are simple but important techniques in machine learning preprocessing.

Mean imputation is generally useful for approximately symmetric numerical data, while median imputation is often preferable when the feature contains outliers or is heavily skewed.

However, filling missing values does not guarantee that the original data distribution or statistical relationships will be preserved.

The key takeaway is that **data imputation should be treated as an important statistical decision, not just a method for replacing missing values.**

---

**Author:** [Mani Ratan](https://github.com/mani787060)

**GitHub Repository:** [Mean-Median-Imputation-Using-ML](https://github.com/mani787060/Mean-Median-Imputation-Using-ML)
