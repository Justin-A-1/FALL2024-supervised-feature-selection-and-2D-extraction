Feature Selection Programs (selection1.py - selection3.py)
These programs perform supervised feature selection, reducing a dataset to two dimensions by selecting the two most informative features based on different criteria. Each script is designed to operate independently and output a 2D reduced dataset.

Programs Overview
selection1.py: Selects features based on the Pearson correlation criterion, choosing features with the highest correlation to class labels.
selection2.py: Uses the Fisher criterion to select features that maximize class separability.
selection3.py: Applies recursive elimination using a linear discriminant, iteratively removing the least informative features until only two remain.
Usage
Each program reads input data and labels, performs feature selection, and saves the reduced 2D dataset:

bash
Copy code
python3 <program>.py datafile labelsfile outputfile
datafile: CSV file of data (rows = samples, columns = features).
labelsfile: CSV file of numeric labels corresponding to each data row.
outputfile: Name for the output file with reduced 2D data.
Example:

bash
Copy code
python3 selection1.py iris_data.txt iris_labels.txt iris2d.txt
Dependencies
Python 3
NumPy: Install via pip install numpy
Assumptions
The input data is in a comma-separated format, with rows representing samples.
Labels are numeric and correspond to each row of data in labelsfile.
Each script selects the top two features according to its specific selection criterion. In-line comments within each program offer further explanations of the feature selection processes.