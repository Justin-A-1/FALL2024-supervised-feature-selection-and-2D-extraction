import sys
import numpy as np

def parse_arguments():
    """Parse command-line arguments and return datafile, labelsfile, and outputfile."""
    if len(sys.argv) != 4:
        print(f"Usage: python3 {sys.argv[0]} datafile labelsfile outputfile")
        sys.exit(1)
    return sys.argv[1], sys.argv[2], sys.argv[3]

def load_data(datafile, labelsfile):
    """Load data and labels from files, performing error handling."""
    try:
        data = np.loadtxt(datafile, delimiter=',')
        labels = np.loadtxt(labelsfile, delimiter=',')
        if data.shape[0] != labels.shape[0]:
            print("Error: The number of data items and labels must match.")
            sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
    return data, labels

def maximize_between_class_scatter(data, labels):
    """Reduce data dimensionality to 2 by maximizing the between-class scatter."""
    classes = np.unique(labels)
    num_features = data.shape[1]
    overall_mean = np.mean(data, axis=0)
    Sb = np.zeros((num_features, num_features))

    # Compute between-class scatter matrix without normalization
    for cls in classes:
        class_data = data[labels == cls]
        class_mean = np.mean(class_data, axis=0)
        n_c = class_data.shape[0]
        mean_diff = (class_mean - overall_mean).reshape(-1, 1)
        Sb += n_c * (mean_diff @ mean_diff.T)

    # Since we aim to maximize Sb, select eigenvectors corresponding to largest eigenvalues
    eigenvalues, eigenvectors = np.linalg.eigh(Sb)
    sorted_indices = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, sorted_indices]
    selected_components = eigenvectors[:, :2]

    # Project the original data onto the selected components
    reduced_data = data @ selected_components
    return reduced_data

def main():
    datafile, labelsfile, outputfile = parse_arguments()
    data, labels = load_data(datafile, labelsfile)
    reduced_data = maximize_between_class_scatter(data, labels)
    np.savetxt(outputfile, reduced_data, delimiter=',')

if __name__ == '__main__':
    main()
