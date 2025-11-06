Scatter Programs (scatter1.py - scatter8.py)
This set of programs performs dimensionality reduction on a dataset by minimizing or maximizing various scatter measures, reducing data to two dimensions. Each program is implemented as a standalone Python script, using numpy for matrix operations.

Programs Overview
scatter1.py: Minimizes the mixture-class scatter, reducing overall data spread.
scatter2.py: Maximizes the mixture-class scatter, increasing overall data spread.
scatter3.py: Minimizes the within-class scatter, reducing spread within each class.
scatter4.py: Maximizes the within-class scatter, increasing spread within each class.
scatter5.py: Minimizes the between-class scatter, bringing class centers closer together.
scatter6.py: Maximizes the between-class scatter, separating class centers.
scatter7.py: Minimizes the ratio of between-class to within-class scatter, resulting in less distinct boundaries.
scatter8.py: Maximizes the ratio of between-class to within-class scatter, resulting in clearer boundaries.
Usage
Each program reads input data and labels, reduces the data dimensionality, and saves the output:

bash
Copy code
python3 <program>.py datafile labelsfile outputfile
datafile: CSV file of data (rows = samples, columns = features).
labelsfile: CSV file of numeric labels corresponding to each data row.
outputfile: Name for the output file with reduced 2D data.
Example:

bash
Copy code
python3 scatter1.py iris_data.txt iris_labels.txt iris2d.txt
Dependencies
Python 3
NumPy: Install via pip install numpy
Assumptions
Input data is formatted as comma-separated values.
Data rows align with label entries in labelsfile.
Each program operates independently and performs a specific type of scatter minimization or maximization as described. This README file and in-line code comments provide further guidance on the functionality and usage of each program.