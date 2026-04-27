# ==============================================
# Angle lines error analysis (result_analyses/main.py)
# Created by: Raphael P Ferreira
# Date: 05/03/2022      Modified: 15/11/2022
# ==============================================

# This Python file uses UTF-8 encoding
import sys
from glob import glob
import os
import numpy as np
import csv
import pandas as pd
from natsort import natsorted
#import matplotlib.pyplot as plt

print(sys.argv, len(sys.argv))

# ==============================================
# STEP 1: Load algorithm results from core/final_results.csv
# ==============================================
script_directory = os.path.dirname(os.path.abspath(__file__))
core_directory = os.path.abspath(os.path.join(script_directory, '..', 'core'))
results_file = os.path.join(core_directory, 'final_results.csv')

print("Current working directory:", os.getcwd())
print("Using core results file:", results_file)

# Load output angles computed by the algorithm
# Column 0: Figure filename, Column 1: Angle_algorithm
initial_results = pd.read_csv(results_file, header=None)
rows, cols = initial_results.shape
initial_results.columns = ['Figure', 'Angle_algorithm']

# Prepare target columns for comparison
initial_results['Angle_Specialist'] = None
initial_results['ABS ERROR'] = None
initial_results['SBU'] = None
#print(initial_results)

# ==============================================
# STEP 2: Load ground truth angles from GroundTruth/all_ground_truth.csv
# ==============================================
# Operate with absolute paths so script runs from any CWD
db_directory = os.path.abspath(os.path.join(script_directory, '..', 'GroundTruth'))
ground_truth_file = os.path.join(db_directory, 'all_ground_truth.csv')

print('Using ground truth file:', ground_truth_file)
ground_truth = pd.read_csv(ground_truth_file)
angle_ground_truth = ground_truth['Mean']

# Merge specialist ground truth into algorithm results
initial_results['Angle_Specialist'] = angle_ground_truth
initial_results['SBU'] = ground_truth['ShouldBeUsed?']

# ==============================================
# STEP 3: Compute absolute error and filter invalid rows
# ==============================================
initial_results['ABS ERROR'] = round(abs(initial_results['Angle_algorithm'] - initial_results['Angle_Specialist']), 2)

# Remove rows marked as 'no' for ShouldBeUsed
initial_results = initial_results[initial_results['SBU'] != 'no'].drop(columns=['SBU'])

index_absError = initial_results.columns.get_loc('ABS ERROR')


# ==============================================
# STEP 4: Statistics on absolute error
# ==============================================
abs_error_values = initial_results['ABS ERROR'].to_numpy()
avg_abs_err = round(np.mean(abs_error_values), 3)
std_abs_err = round(np.std(abs_error_values), 3)

# Append computed summary rows to the table for output reporting
initial_results.loc[rows + 1] = ['Average Absolute Error', '-----', '-----', avg_abs_err]
initial_results.loc[rows + 2] = ['Std dev', '-----', '-----', std_abs_err]

# ==============================================
# STEP 5: Write report CSV (absolute path under result_analyses)
# ==============================================
output_directory = os.path.abspath(script_directory)
output_file = os.path.join(output_directory, 'data_performance.csv')
print('Writing performance CSV to:', output_file)
initial_results.to_csv(output_file, index=False)


# ==============================================
# STEP 6: Print summary results to console
# ==============================================
print(" ")
print("======== Results ==========================")
print(initial_results)

# Optional: Generate a boxplot for absolute error (disabled by default)
if False:
    green_diamond = dict(markerfacecolor='g', marker='D')
    fig1, ax1 = plt.subplots()
    ax1.set_title('Absolute angle error')
    ax1.boxplot(initial_results['ABS ERROR'], flierprops=green_diamond)
    plt.show()
