<div align="center">

# Principal Component Analysis (PCA)
### A practical study using the Iris dataset

<p>
  <a href="https://mouadmezgueldi.github.io/pca-presentation/#slide-1">
    <img src="https://img.shields.io/badge/OPEN%20PRESENTATION-2563EB?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Open presentation">
  </a>
  <a href="https://github.com/MouadMezgueldi/pca-presentation">
    <img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub repository">
  </a>
</p>

**Understanding dimensionality reduction, explained variance, and classification using PCA.**

</div>

---

## About the project

This project presents a practical application of **Principal Component Analysis (PCA)** using the Iris dataset.

PCA is a dimensionality-reduction technique that transforms a set of possibly correlated features into a smaller set of new variables called *principal components*. These components are ordered according to the amount of variance they explain.

The objective of this project is to explore the dataset, apply PCA, visualize the observations in a two-dimensional space, interpret the principal components, and evaluate the effect of dimensionality reduction on a classification task.

## Presentation

The companion slide presentation is available online:

<div align="center">

### [View the PCA presentation →](https://mouadmezgueldi.github.io/pca-presentation/#slide-1)

</div>

## Dataset

The analysis uses the classic **Iris dataset**, which contains measurements of three Iris species.

| Dataset property | Value |
|---|---:|
| Observations | 150 |
| Numerical features | 4 |
| Classes | 3 |
| Samples per class | 50 |

The four input features are:

- Sepal length
- Sepal width
- Petal length
- Petal width

The target classes are **Setosa**, **Versicolor**, and **Virginica**.

## Methodology

The notebook follows these main steps:

1. **Explore the data** — inspect the class distribution, feature distributions, and correlations.
2. **Standardize the features** — scale the input variables before PCA.
3. **Apply PCA** — transform the standardized features into principal components.
4. **Study explained variance** — determine how much of the original variance is retained.
5. **Visualize the projection** — represent the observations using the first two principal components.
6. **Interpret the components** — examine the principal-axis coefficients and their relationship with the original features.
7. **Compare classifiers** — evaluate Logistic Regression using either the four original features or the two PCA components.

## Key results

### Explained variance

On the full dataset, the first two principal components retain **95.81%** of the total variance.

| Principal component | Explained variance |
|---|---:|
| PC1 | 72.96% |
| PC2 | 22.85% |
| **PC1 + PC2** | **95.81%** |

This means that the four-dimensional feature space can be projected into two dimensions while preserving most of its total variance.

### Classification comparison

The notebook also compares two Logistic Regression pipelines using the same stratified train/test split:

| Model | Input dimensions | Test accuracy |
|---|---:|---:|
| Classical model | 4 original features | 91.11% |
| PCA model | 2 principal components | 88.89% |

The PCA-based model reduces the number of input dimensions by **50%**. On this split, its test accuracy is **2.22 percentage points** lower than the classical model.

The results show that PCA can provide a more compact representation while retaining good classification performance. However, retaining a high percentage of variance does not guarantee identical classification accuracy.

> **Evaluation note:** The reported classification scores come from one train/test split. They are useful for comparing the two approaches in this experiment, but they should not be treated as definitive estimates of generalization performance.

## Repository structure

After adding the notebook, the project is organized as follows:

```text
pca-presentation/
├── index.html
├── notebook/
│   ├── PCA_Iris_Practical_Comparaison.ipynb
│   └── requirements.txt
└── README.md
```

The notebook should be placed in the `notebook/` directory. The presentation source is in `index.html` and is published through GitHub Pages.

## Running the notebook

### 1. Clone the repository

```bash
git clone https://github.com/MouadMezgueldi/pca-presentation.git
cd pca-presentation
```

### 2. Install the dependencies

```bash
python -m pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### 3. Launch Jupyter

```bash
jupyter lab
```

Open the notebook from the `notebook/` directory and run its cells.

## Technologies used

- **Python** — data analysis and machine learning
- **Jupyter Notebook** — interactive analysis
- **NumPy** and **Pandas** — numerical operations and data handling
- **Matplotlib** and **Seaborn** — data visualization
- **Scikit-learn** — standardization, PCA, and Logistic Regression
- **HTML, CSS, and JavaScript** — presentation

---

<div align="center">

**Principal Component Analysis · Iris Dataset · Dimensionality Reduction**

<sub>Academic practical project</sub>

</div>
