from pathlib import Path
import argparse

import numpy as np
from sklearn.datasets import make_blobs, make_classification, make_circles, make_gaussian_quantiles, make_moons

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "perceptron"

def save_dataset(name, X, y, output_dir):
    data = np.column_stack((X, y))
    output_file = output_dir / f"{name}.csv"
    np.savetxt(output_file, data, delimiter=",", fmt="%.8f")

def main():
    parser = argparse.ArgumentParser(description="Generate 2D binary toy datasets.")
    parser.add_argument("--samples", type=int, default=500,
                        help="Samples per dataset (default: 500).")
    parser.add_argument("--seed", type=int, default=666,
                        help="Random seed (default: 666).")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help="Destination directory (default: sibling ../perceptron).")
    args = parser.parse_args()

    if args.samples < 4:
        parser.error("--samples must be at least 4.")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    n = args.samples
    seed = args.seed

    # Two well-separated Gaussian clusters.
    X, y = make_blobs(
        n_samples=n,
        centers=[(-1.8, 0.0), (1.8, 0.0)],
        cluster_std=0.6,
        random_state=seed,
    )
    save_dataset("gaussian_blobs", X, y, output_dir)

    # Two overlapping Gaussian clusters.
    X, y = make_blobs(
        n_samples=n,
        centers=[(-0.65, 0.0), (0.65, 0.0)],
        cluster_std=0.9,
        random_state=seed,
    )
    save_dataset("gaussian_overlap", X, y, output_dir)

    # Non-linearly separable concentric circles.
    X, y = make_circles(
        n_samples=n,
        factor=0.5,
        noise=0.075,
        random_state=seed,
    )
    save_dataset("circles", X, y, output_dir)

    # Two interleaving half circles.
    X, y = make_moons(
        n_samples=n,
        noise=0.2,
        random_state=seed,
    )
    save_dataset("moons", X, y, output_dir)

    # Gaussian data divided into two classes by quantiles (curved boundary).
    X, y = make_gaussian_quantiles(
        n_samples=n,
        n_features=2,
        n_classes=2,
        random_state=seed,
    )
    save_dataset("gaussian_quantiles", X, y, output_dir)

    # General random binary classification dataset in two dimensions.
    X, y = make_classification(
        n_samples=n,
        n_features=2,
        n_informative=2,
        n_redundant=0,
        n_repeated=0,
        n_classes=2,
        n_clusters_per_class=1,
        class_sep=1.5,
        flip_y=0.02,
        random_state=seed,
    )
    save_dataset("random_classification", X, y, output_dir)

if __name__ == "__main__":
    main()
