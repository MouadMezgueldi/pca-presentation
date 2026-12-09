"""
Fonctions utilitaires pour le mini-projet PCA sur le jeu de données Iris.

Placer helper.py dans le même dossier que le notebook.
Dépendances : numpy, pandas, matplotlib, scikit-learn.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


def load_iris_data():
    """Charge Iris et retourne (X, y, feature_names, target_names, df)."""
    iris = load_iris(as_frame=True)
    X = iris.data.copy()
    y = iris.target.copy()
    df = X.copy()
    df["species"] = y.map(dict(enumerate(iris.target_names)))
    return X, y, list(iris.feature_names), list(iris.target_names), df


def plot_feature_distributions(X, figsize=(11, 7)):
    """Affiche un histogramme par variable."""
    axes = X.hist(figsize=figsize, bins=18, edgecolor="black")
    plt.suptitle("Distribution des variables Iris", y=1.02, fontsize=14)
    plt.tight_layout()
    plt.show()


def plot_correlation_matrix(X, figsize=(7, 6)):
    """Affiche la matrice de corrélation sans dépendance à seaborn."""
    corr = X.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=figsize)
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=35, ha="right")
    ax.set_yticklabels(corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(image, ax=ax, label="Corrélation")
    ax.set_title("Matrice de corrélation des variables")
    fig.tight_layout()
    plt.show()
    return corr


def standardize_features(X):
    """Standardise les variables et retourne (X_scaled, scaler)."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
    return X_scaled, scaler


def fit_pca(X_scaled, n_components=None):
    """Ajuste une PCA et retourne (pca, scores)."""
    pca = PCA(n_components=n_components)
    scores = pca.fit_transform(X_scaled)
    return pca, scores


def plot_explained_variance(pca, figsize=(10, 4)):
    """Trace variance expliquée par composante et variance cumulée."""
    ratios = pca.explained_variance_ratio_
    cumulative = np.cumsum(ratios)
    components = np.arange(1, len(ratios) + 1)

    fig, axes = plt.subplots(1, 2, figsize=figsize)
    axes[0].bar(components, ratios * 100, edgecolor="black")
    axes[0].set_title("Variance expliquée par composante")
    axes[0].set_xlabel("Composante principale")
    axes[0].set_ylabel("Variance expliquée (%)")
    axes[0].set_xticks(components)

    axes[1].plot(components, cumulative * 100, marker="o")
    axes[1].axhline(90, linestyle="--", linewidth=1, label="90 %")
    axes[1].axhline(95, linestyle=":", linewidth=1, label="95 %")
    axes[1].set_title("Variance expliquée cumulée")
    axes[1].set_xlabel("Nombre de composantes")
    axes[1].set_ylabel("Variance cumulée (%)")
    axes[1].set_ylim(0, 105)
    axes[1].set_xticks(components)
    axes[1].legend()

    fig.tight_layout()
    plt.show()
    return pd.DataFrame({
        "Composante": [f"PC{i}" for i in components],
        "Variance expliquée (%)": ratios * 100,
        "Variance cumulée (%)": cumulative * 100,
    })


def plot_pca_projection(scores, y, target_names, figsize=(8, 6)):
    """Affiche les observations sur PC1 et PC2, avec une couleur par espèce."""
    scores = np.asarray(scores)
    y = np.asarray(y)

    fig, ax = plt.subplots(figsize=figsize)
    markers = ["o", "s", "^"]
    for class_id, name in enumerate(target_names):
        mask = y == class_id
        ax.scatter(
            scores[mask, 0],
            scores[mask, 1],
            label=name,
            alpha=0.8,
            s=45,
            marker=markers[class_id % len(markers)],
            edgecolors="black",
            linewidths=0.3,
        )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Projection du jeu Iris sur les deux premières composantes")
    ax.legend(title="Espèce")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    plt.show()


def get_component_loadings(pca, feature_names):
    """Retourne les coefficients des variables dans chaque composante."""
    return pd.DataFrame(
        pca.components_.T,
        index=feature_names,
        columns=[f"PC{i+1}" for i in range(pca.n_components_)],
    )


def plot_component_loadings(loadings, figsize=(8, 5)):
    """Visualise les contributions signées des variables aux composantes."""
    fig, ax = plt.subplots(figsize=figsize)
    image = ax.imshow(loadings.values, cmap="coolwarm", aspect="auto", vmin=-1, vmax=1)
    ax.set_xticks(range(loadings.shape[1]))
    ax.set_xticklabels(loadings.columns)
    ax.set_yticks(range(loadings.shape[0]))
    ax.set_yticklabels(loadings.index)
    for i in range(loadings.shape[0]):
        for j in range(loadings.shape[1]):
            ax.text(j, i, f"{loadings.iloc[i, j]:.2f}", ha="center", va="center")
    fig.colorbar(image, ax=ax, label="Coefficient")
    ax.set_title("Coefficients des variables dans les composantes")
    fig.tight_layout()
    plt.show()


def print_pca_summary(pca):
    """Affiche un résumé compact de la PCA."""
    ratios = pca.explained_variance_ratio_
    print(f"Nombre de composantes : {pca.n_components_}")
    for i, ratio in enumerate(ratios, start=1):
        print(f"PC{i}: {ratio:.4f} ({ratio*100:.2f} %) "
              f"| cumulée: {np.sum(ratios[:i])*100:.2f} %")
