from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
    """
    Compare the original 2D dataset with perceptron predictions.

    Original CSV:
        x1, x2, target

    Output CSV:
        x1, x2, target, prediction
    OR:
        prediction (only)
    """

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

    # Remove possible header row, such as "Node 1 output"
    output = output.dropna(how="all")

    if output.isna().any().any():
        raise ValueError("Output dataset contains invalid values.")

    # Predictions may be stored alone or as the last column
    y_pred = output.iloc[:, -1].to_numpy()

    if len(y_true) != len(y_pred):
        raise ValueError("Original and output datasets have different row counts.")

    if not np.isin(y_pred, [0, 1]).all():
        raise ValueError("Predictions must contain only 0 and 1.")

    # Classification results
    errors = y_true != y_pred
    accuracy = np.mean(~errors) * 100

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
        s=30,
        linewidths=1,
        alpha = 0.7,
        label="Misclassified"
    )

    axes[1].set_title(f"Perceptron Prediction ({accuracy:.2f}% accuracy)")

    for ax in axes:
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")
        ax.legend()
        ax.grid(alpha=0.3)

    fig.suptitle(Path(original_file).stem)
    plt.tight_layout()
    plt.show()

    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Correct predictions: {np.sum(~errors)}/{len(errors)}")
    print(f"Misclassified samples: {np.sum(errors)}/{len(errors)}")


plot_2d_comparison(PATH / "random_classification.csv", PATH / "random_classification_out.csv")

plot_2d_dataset(PATH / "random_classification.csv")  