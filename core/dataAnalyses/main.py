# This Python file uses the following encoding: utf-8
import sys
import numpy as np
import csv
import pandas as pd
from natsort import natsorted




#==================================================================
# Reads raw csv, inserts the header, address the index

df = pd.read_csv('label_jones.csv', sep=',', header=None, names = list(range(0,54)))
row, col = df.shape

nameCol = ['setName','object','user','date','figure','nLines']
for header in range (0, (col-len(nameCol))):
    nameCol.append('data%i'% header)

df.columns = nameCol

index_nLines = df.columns.get_loc('nLines')
col_nLines = df['nLines']
max_lines = np.max(col_nLines)

for cc in range(0,max_lines):
    # creation new column
    df['Ang_%i' % cc] = None

# creation new column
df['Average'] = None
df['Std Deviation'] = None
df['Warning List'] = None


index_average = df.columns.get_loc('Average')
index_std = df.columns.get_loc('Std Deviation')
index_wl = df.columns.get_loc('Warning List')

#==================================================================
# Calculates each angle of the nLines
#==================================================================

# - - - - Choose the coordinates system - - - - - - - -
#reference = "0to180Right"
reference = "-90to90Front"


list_angle = []
for n in range(0, row):
    nLines = df.iat[n,index_nLines]
    angle_elem = []
    for line in range(1,nLines+1):
        x1 = df.iat[n, 4 * line + 2]
        y1 = df.iat[n, 4 * line + 3]
        x2 = df.iat[n, 4 * line + 4]
        y2 = df.iat[n, 4 * line + 5]

        alfa1 = (y2 - y1)/(x2 - x1)

        #--------------------------------------
        if reference == "0to180Right":
            angle = 90 + np.arctan(alfa1)*(180/np.pi)

        #--------------------------------------
        elif reference == "-90to90Front":
            angle = np.arctan(alfa1)*(180/np.pi)
            if angle < 0:
                angle = + (angle + 90)
            else:
                angle = (angle - 90)

        #--------------------------------------
        angle_elem.append(angle)
        df.iat[n,(index_nLines + (4 * max_lines) + line)] = round(angle,2)
    df.iat[n,index_average] = round(np.mean(angle_elem),2)
    df.iat[n,index_std] = round(np.std(angle_elem),2)
    if df.iat[n,index_std] > 2.5:
        df.iat[n,index_wl] =  "yes"


vet = df['Average']
figures = df["figure"].str.split(".", n = 1, expand = True)
#print(figures)
data = list(zip(figures[0].T, vet.T))
data_ordered = natsorted(data)

print(data)

df.to_csv('labeled_full_analyses.csv')
np.savetxt('ground_truth.csv',data_ordered,fmt='%s',delimiter=',')
