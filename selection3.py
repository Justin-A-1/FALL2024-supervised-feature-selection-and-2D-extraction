import sys
import numpy as np

def parse_arguments():
    """Parse command-line arguments."""
    if len(sys.argv) != 4:
        print(f"Usage: python3 {sys.argv[0]} datafile labelsfile outputfile")
        sys.exit(1)
    datafile = sys.argv[1]
    labelsfile = sys.argv[2]
    outputfile = sys.argv[3]
    return datafile, labelsfile, outputfile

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

    # Ensure labels are integer-encoded
    labels = labels.astype(int)

    return data, labels

def compute_linear_discriminant_weights(data, labels):
    """
    Compute weights of a linear discriminant for feature ranking.
    """
    classes = np.unique(labels)
    num_features = data.shape[1]
    overall_mean = np.mean(data, axis=0)

    Sw = np.zeros((num_features, num_features))
    Sb = np.zeros((num_features, num_features))

    # Compute within-class scatter matrix (Sw) and between-class scatter matrix (Sb)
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

    # Solve for linear discriminant weights
    # We can use the eigenvector corresponding to the largest eigenvalue of Sw^-1 * Sb
    eigvals, eigvecs = np.linalg.eig(np.linalg.inv(Sw) @ Sb)
    eigvecs = eigvecs.real
    eigvals = eigvals.real

    # Select the eigenvector with the largest eigenvalue
    idx = np.argmax(eigvals)
    w = eigvecs[:, idx]

    # Absolute value of weights for ranking
    feature_importance = np.abs(w)

    return feature_importance

def recursive_feature_elimination(data, labels, num_features_to_select=2):
    """
    Perform recursive feature elimination using a linear discriminant.
    """
    num_features = data.shape[1]
    selected_features = np.arange(num_features)

    while len(selected_features) > num_features_to_select:
        # Compute weights for current set of features
        current_data = data[:, selected_features]
        weights = compute_linear_discriminant_weights(current_data, labels)

        # Find the least important feature
        least_important_feature = np.argmin(weights)

        # Remove the least important feature from the selected features
        selected_features = np.delete(selected_features, least_important_feature)

    # Reduce data to selected features
    reduced_data = data[:, selected_features]
    return reduced_data

def main():
    datafile, labelsfile, outputfile = parse_arguments()
    data, labels = load_data(datafile, labelsfile)
    reduced_data = recursive_feature_elimination(data, labels)
    np.savetxt(outputfile, reduced_data, delimiter=',')

if __name__ == '__main__':
    main()
