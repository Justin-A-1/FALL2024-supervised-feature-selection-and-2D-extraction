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

    return data, labels

def compute_pearson_correlation(data, labels):
    """
    Compute the Pearson correlation coefficient between each feature and the labels.
    """
    num_features = data.shape[1]
    correlations = []

    mean_labels = np.mean(labels)
    std_labels = np.std(labels)

    for i in range(num_features):
        feature = data[:, i]
        mean_feature = np.mean(feature)
        std_feature = np.std(feature)

        # Compute covariance between feature and labels
        covariance = np.mean((feature - mean_feature) * (labels - mean_labels))

        # Compute Pearson correlation coefficient
        if std_feature != 0 and std_labels != 0:
            correlation = covariance / (std_feature * std_labels)
        else:
            correlation = 0  # Handle division by zero

        correlations.append(abs(correlation))

    # Convert correlations list to a numpy array
    correlations = np.array(correlations)
    # Sort the indices of correlations in descending order
    sorted_indices = np.argsort(correlations)[::-1]
    # Select the indices of the top two features
    selected_indices = sorted_indices[:2]
    # Reduce data to selected features
    reduced_data = data[:, selected_indices]
    return reduced_data

def main():
    datafile, labelsfile, outputfile = parse_arguments()
    data, labels = load_data(datafile, labelsfile)
    reduced_data = compute_pearson_correlation(data, labels)
    np.savetxt(outputfile, reduced_data, delimiter=',')

if __name__ == '__main__':
    main()
