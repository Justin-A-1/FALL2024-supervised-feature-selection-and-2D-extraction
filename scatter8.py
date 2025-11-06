import sys
import numpy as np

def parse_arguments():
    """Parse command-line arguments."""
    if len(sys.argv) != 4:
        print(f"Usage: python3 {sys.argv[0]} datafile labelsfile outputfile")
        sys.exit(1)
    return sys.argv[1], sys.argv[2], sys.argv[3]

def load_data(datafile, labelsfile):
    """Load data and labels, ensuring they have matching dimensions."""
    try:
        data = np.loadtxt(datafile, delimiter=',')
    except Exception as e:
        print(f"Error loading data file '{datafile}': {e}")
        sys.exit(1)

    try:
        labels = np.loadtxt(labelsfile, delimiter=',')
    except Exception as e:
        print(f"Error loading labels file '{labelsfile}': {e}")
        sys.exit(1)

    if data.shape[0] != labels.shape[0]:
        print("Error: The number of data items and labels must match.")
        sys.exit(1)
    return data, labels

def maximize_scatter_ratio(data, labels):
    """
    Reduce data dimensionality to 2 by maximizing the ratio of
    between-class scatter to within-class scatter.
    """
    classes = np.unique(labels)
    num_features = data.shape[1]
    overall_mean = np.mean(data, axis=0)
    Sw = np.zeros((num_features, num_features))
    Sb = np.zeros((num_features, num_features))

    # Compute Sw and Sb without normalization
    for cls in classes:
        class_data = data[labels == cls]
        class_mean = np.mean(class_data, axis=0)
        n_c = class_data.shape[0]
        # Within-class scatter
        centered_class_data = class_data - class_mean
        Sw += centered_class_data.T @ centered_class_data
        # Between-class scatter
        mean_diff = (class_mean - overall_mean).reshape(-1, 1)
        Sb += n_c * (mean_diff @ mean_diff.T)

    # Regularize Sw to ensure it is invertible
    Sw += 1e-6 * np.eye(num_features)

    # Solve the generalized eigenvalue problem for (Sb, Sw)
    eigvals, eigvecs = np.linalg.eig(np.linalg.inv(Sw) @ Sb)

    eigvals = eigvals.real
    eigvecs = eigvecs.real

    # Since we aim to maximize the ratio, select eigenvectors with largest eigenvalues
    sorted_indices = np.argsort(eigvals)[::-1]
    selected_components = eigvecs[:, sorted_indices[:2]]

    # Project data onto selected components
    reduced_data = data @ selected_components
    return reduced_data

def main():
    datafile, labelsfile, outputfile = parse_arguments()
    data, labels = load_data(datafile, labelsfile)
    reduced_data = maximize_scatter_ratio(data, labels)
    np.savetxt(outputfile, reduced_data, delimiter=',')

if __name__ == '__main__':
    main()
