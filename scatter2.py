import sys
import numpy as np

def parse_arguments():
    """Parse command-line arguments and return datafile, labelsfile, and outputfile."""
    if len(sys.argv) != 4:
        print(f"Usage: python3 {sys.argv[0]} datafile labelsfile outputfile")
        sys.exit(1)
    datafile = sys.argv[1]
    labelsfile = sys.argv[2]
    outputfile = sys.argv[3]
    return datafile, labelsfile, outputfile

def load_data(datafile, labelsfile):
    """Load data and labels from files, performing error handling."""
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

def maximize_mixture_scatter(data, labels):
    """Reduce data dimensionality to 2 by maximizing the mixture-class scatter."""
    mean_vector = np.mean(data, axis=0)
    centered_data = data - mean_vector
    covariance_matrix = np.cov(centered_data, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)
    # Sort eigenvalues and eigenvectors in descending order
    sorted_indices = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, sorted_indices]
    # Select eigenvectors corresponding to the largest eigenvalues
    selected_components = eigenvectors[:, :2]
    reduced_data = centered_data @ selected_components
    return reduced_data

def main():
    datafile, labelsfile, outputfile = parse_arguments()
    data, labels = load_data(datafile, labelsfile)
    reduced_data = maximize_mixture_scatter(data, labels)
    np.savetxt(outputfile, reduced_data, delimiter=',')

if __name__ == '__main__':
    main()
