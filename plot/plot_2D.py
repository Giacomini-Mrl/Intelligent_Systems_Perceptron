from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

PATH = Path(__file__).resolve().parent.parent / "perceptron" 

def plot_2d_dataset(filename):

    df = pd.read_csv(filename, header=None)

    if df.shape[1] != 3:
        raise ValueError(
            f"Expected 3 columns (x1, x2, target), got {df.shape[1]}"
        )

    X = df.iloc[:, :2]
    y = df.iloc[:, 2]

    classes = sorted(y.unique())

    if len(classes) != 2:
        raise ValueError("Dataset must contain exactly two classes.")

    colors = ["tab:blue", "tab:red"]

    plt.figure(figsize=(12, 8))

    for label, color in zip(classes, colors):
        mask = y == label

        plt.scatter(
            X.loc[mask, 0],
            X.loc[mask, 1],
            color=color,
            label=f"Class {label}",
            alpha=0.7,
            s=35
        )

    plt.title(Path(filename).stem)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_2d_comparison(original_file, output_file):

    # Read original dataset
    original = pd.read_csv(original_file, header=None)
    original = original.apply(pd.to_numeric, errors="coerce")

    if original.shape[1] != 3 or original.isna().any().any():
        raise ValueError("Original dataset must contain 3 numeric columns.")

    X = original.iloc[:, :2].to_numpy()
    y_true = original.iloc[:, 2].to_numpy()

    # Read perceptron output
    output = pd.read_csv(output_file, header=None)
    output = output.apply(pd.to_numeric, errors="coerce")
    output = output.dropna(how="all")

    if output.isna().any().any():
        raise ValueError("Output dataset contains invalid values.")

    y_pred = output.iloc[:, -1].to_numpy()

    if len(y_true) != len(y_pred):
        raise ValueError(
            f"Different number of samples: "
            f"original={len(y_true)}, predictions={len(y_pred)}"
        )

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Target must contain only 0 and 1.")

    if not np.isin(y_pred, [0, 1]).all():
        raise ValueError("Predictions must contain only 0 and 1.")

    if len(np.unique(y_true)) != 2:
        raise ValueError("Original dataset must contain both classes.")

    # Classification metrics (scikit-learn)
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_pred)

    errors = y_true != y_pred

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    colors = {0: "tab:blue", 1: "tab:orange"}

    # Ground truth
    for label, color in colors.items():
        mask = y_true == label

        axes[0].scatter(
            X[mask, 0], X[mask, 1],
            color=color,
            label=f"Class {label}",
            alpha=0.7,
            s=30
        )

    axes[0].set_title("Ground Truth")

    # Predictions
    for label, color in colors.items():
        mask = y_pred == label

        axes[1].scatter(
            X[mask, 0], X[mask, 1],
            color=color,
            label=f"Class {label}",
            alpha=0.7,
            s=30
        )

    # Highlight misclassified samples
    axes[1].scatter(
        X[errors, 0], X[errors, 1],
        color="red",
        marker="x",
        s=50,
        linewidths=1.5,
        label="Misclassified"
    )

    axes[1].set_title(f"Perceptron Prediction ({accuracy*100:.2f}%)")

    for ax in axes:
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")
        ax.legend()
        ax.grid(alpha=0.3)

    fig.suptitle(Path(original_file).stem)
    plt.tight_layout()
    plt.show()

    # Print metrics
    print(f"\nResults: {Path(original_file).stem}")
    print("-" * 35)
    print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"ROC AUC:   {auc:.4f}")
    print("-" * 35)
    print(f"Correct predictions:    {np.sum(~errors)}/{len(errors)}")
    print(f"Misclassified samples:  {np.sum(errors)}/{len(errors)}")


def metrics(filename):
    output = pd.read_csv(filename, header=None)
    output = output.apply(pd.to_numeric, errors="coerce")
    output = output.dropna(how="all")

    y_true = output.iloc[:, -2].to_numpy()
    y_pred = output.iloc[:, -1].to_numpy()

    errors = y_true != y_pred

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_pred)

    print(f"\nResults: {Path(filename).stem}")
    print("-" * 35)
    print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"ROC AUC:   {auc:.4f}")
    print("-" * 35)
    print(f"Correct predictions:    {np.sum(~errors)}/{len(errors)}")
    print(f"Misclassified samples:  {np.sum(errors)}/{len(errors)}")

#plot_2d_comparison(PATH / "ionosphere.csv", PATH / "ionosphere_out.csv")

#metrics(PATH/ "ionosphere_out.csv")

#plot_2d_dataset(PATH / "ionosphere.csv")  