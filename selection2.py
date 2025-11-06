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
    """Load data and labels from files, ensuring they have matching dimensions."""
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

def fisher_score_feature_selection(data, labels):
    """Select two features based on the Fisher criterion."""
    num_features = data.shape[1]
    classes = np.unique(labels)
    scores = []

    for i in range(num_features):
        numerator = 0
        denominator = 0
        overall_mean = np.mean(data[:, i])
        for cls in classes:
            class_data = data[labels == cls, i]
            class_mean = np.mean(class_data)
            class_var = np.var(class_data)
            n_c = class_data.shape[0]
            numerator += n_c * (class_mean - overall_mean) ** 2
            denominator += n_c * class_var
        # Avoid division by zero
        score = numerator / denominator if denominator != 0 else 0
        scores.append(score)
    # Convert scores list to a numpy array for indexing
    scores = np.array(scores)
    # Sort the indices of scores in descending order
    sorted_indices = np.argsort(scores)[::-1]
    # Select the indices of the top two features
    selected_indices = sorted_indices[:2]
    # Reduce the data to the selected features
    reduced_data = data[:, selected_indices]
    return reduced_data

def main():
    datafile, labelsfile, outputfile = parse_arguments()
    data, labels = load_data(datafile, labelsfile)
    reduced_data = fisher_score_feature_selection(data, labels)
    np.savetxt(outputfile, reduced_data, delimiter=',')

if __name__ == '__main__':
    main()
