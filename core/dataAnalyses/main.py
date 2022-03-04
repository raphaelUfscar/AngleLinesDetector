# This Python file uses the following encoding: utf-8
import sys
from glob import glob
import os
import numpy as np
import csv
import pandas as pd
from natsort import natsorted


# **************** START APPLICATION *******************************************************
# ******************************************************************************************

load_labelings = glob(os.path.join('label_*.csv'))  # Ants Path

n_files = len(load_labelings)
list_gt = []
i = 0
for fn in load_labelings:
    base = os.path.basename(fn)
    file_name = (os.path.splitext(base)[0])

    #==================================================================
    # Reads raw csv, inserts the header, address the index

    df = pd.read_csv(fn, sep=',', header=None, names = list(range(0,54)))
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
            line_len = np.sqrt(np.square(x2 - x1)+ np.square(y2 - y1))
            #print(line_len)

            if line_len > 200:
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


    figures = df["figure"].str.split(".", n = 1, expand = True)
    angle_avg = df['Average']
    warn_list = df['Warning List']
    data_local = list(zip(figures[0].T, angle_avg.T,warn_list.T))
    data_Local_ordered = natsorted(data_local)

    list_gt.append(data_Local_ordered)

    print("========================================")
    print(file_name)
    print("Total of Images",len(data_Local_ordered))
    print("========================================")
    print(data_Local_ordered)

    df.to_csv('full_analyse_%s.csv' % file_name)
    i += 1

print("")
print("")
print("")
print("*************************************************")
print("*************************************************")
print("Were reads %i" %i, "files")
print("*************************************************")
print("*************************************************")


array_figures = []
for af in range(0,len(list_gt[0])):
    array_figures.append(list_gt[0][af][0])
#print(array_figures)

array_data_0 = []
array_data_1 = []
array_data_2 = []
array_warn_0 = []
array_warn_1 = []
array_warn_2 = []
for a in range(0,len(list_gt)):
    for ag in range(0,len(list_gt[0])):
        if a == 0:
            array_data_0.append(list_gt[a][ag][1])
            array_warn_0.append(list_gt[a][ag][2])
        elif a == 1:
            array_data_1.append(list_gt[a][ag][1])
            array_warn_1.append(list_gt[a][ag][2])
        elif a == 2:
            array_data_2.append(list_gt[a][ag][1])
            array_warn_2.append(list_gt[a][ag][2])


#print(array_warn_0)
#print(array_warn_1)
#print(array_warn_2)

trylist = list(zip(array_figures,array_data_0,array_data_1,array_data_2,array_warn_0,array_warn_1,array_warn_2))
#print(trylist)
np.savetxt('all_ground_truth.csv',trylist,fmt='%s',delimiter=',')

#========================================================================================
#========================================================================================
#==================      WORK ON GROUND TRUTH GLOBAL     ================================
#========================================================================================
#========================================================================================

gt_global_df = pd.read_csv('all_ground_truth.csv', sep=',', header=None)
row1, col1 = gt_global_df.shape

colnames = ['figures',load_labelings[0],load_labelings[1],load_labelings[2]]
for hd in range (0, (col1-len(colnames))):
    colnames.append('warn%i'% hd)

gt_global_df.columns = colnames

gt_global_df['Std Deviation'] = None
gt_global_df['Mean'] = None
gt_global_df['ShouldBeUsed?'] = None
indexStdGlobal = gt_global_df.columns.get_loc('Std Deviation')
indexMeanGlobal = gt_global_df.columns.get_loc('Mean')
indexSBU = gt_global_df.columns.get_loc('ShouldBeUsed?')
indexWarn_0 = gt_global_df.columns.get_loc('warn0')
indexWarn_1 = gt_global_df.columns.get_loc('warn1')
indexWarn_2 = gt_global_df.columns.get_loc('warn2')

for nn in range(0,row1):
    array_gt_global = []
    sumSBU = 0
    array_gt_global.append(gt_global_df.iat[nn,1])
    array_gt_global.append(gt_global_df.iat[nn,2])
    array_gt_global.append(gt_global_df.iat[nn,3])
    #print(array_gt_global)
    gt_global_df.iat[nn,indexStdGlobal] = round(np.std(array_gt_global),3)
    gt_global_df.iat[nn,indexMeanGlobal] = round(np.mean(array_gt_global),3)
    if (gt_global_df.iat[nn,indexWarn_0] == 'yes'):
        sumSBU += 1
    if (gt_global_df.iat[nn,indexWarn_1] == 'yes'):
        sumSBU += 1
    if (gt_global_df.iat[nn,indexWarn_2] == 'yes'):
        sumSBU += 1
    if sumSBU == 1:
        if (gt_global_df.iat[nn,indexStdGlobal] > 1):
            gt_global_df.iat[nn,indexSBU] = 'no'
    if sumSBU >= 2:
        gt_global_df.iat[nn,indexSBU] = 'no'


print(gt_global_df)
gt_global_df.to_csv('all_ground_truth.csv')
