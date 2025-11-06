import sys
import numpy as np

def parse_arguments():
    if len(sys.argv) != 4:
        print(f"Usage: python3 {sys.argv[0]} datafile labelsfile outputfile")
        sys.exit(1)
    return sys.argv[1], sys.argv[2], sys.argv[3]

def load_data(datafile, labelsfile):
    try:
        data = np.loadtxt(datafile, delimiter=',')
        labels = np.loadtxt(labelsfile, delimiter=',')
        if data.shape[0] != labels.shape[0]:
            raise ValueError("The number of data items and labels must match.")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
    return data, labels

def maximize_within_class_scatter(data, labels):
    """Reduce data dimensionality to 2 by maximizing the within-class scatter."""
    classes = np.unique(labels)
    num_features = data.shape[1]
    Sw = np.zeros((num_features, num_features))

    # Compute within-class scatter matrix without normalization
    for cls in classes:
        class_data = data[labels == cls]
        class_mean = np.mean(class_data, axis=0)
        centered_class_data = class_data - class_mean
        # Accumulate the scatter matrix directly
        Sw += centered_class_data.T @ centered_class_data

    # Since we aim to maximize Sw, select eigenvectors corresponding to largest eigenvalues
    eigenvalues, eigenvectors = np.linalg.eigh(Sw)
    sorted_indices = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, sorted_indices]
    selected_components = eigenvectors[:, :2]

    # Project the original data onto the selected components
    reduced_data = data @ selected_components
    return reduced_data

def main():
    datafile, labelsfile, outputfile = parse_arguments()
    data, labels = load_data(datafile, labelsfile)
    reduced_data = maximize_within_class_scatter(data, labels)
    np.savetxt(outputfile, reduced_data, delimiter=',')

if __name__ == '__main__':
    main()
