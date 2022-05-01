# Criado por: Raphael P Ferreira
# Data: 05/03/2022

# This Python file uses the following encoding: utf-8
import sys
from glob import glob
import os
import numpy as np
import csv
import pandas as pd
from natsort import natsorted
import matplotlib.pyplot as plt

os.chdir("../core")
df_fr = pd.read_csv('final_results.csv', header=None)
row,col = df_fr.shape
colm_names = ['Figure','Angle_algorithm']
df_fr.columns = colm_names
df_fr['Angle_Specialist'] = None
df_fr['ABS ERROR'] = None
df_fr['SBU'] = None
#print(df_fr)


os.chdir("../dbAnalyses")
df_ground_th = pd.read_csv('all_ground_truth.csv')
#print(df_ground_th)

angle_gt = df_ground_th['Mean']
df_fr['Angle_Specialist'] = angle_gt
warn_col = df_ground_th['ShouldBeUsed?']
df_fr['SBU'] = warn_col


df_fr['ABS ERROR'] = round(abs(df_fr['Angle_algorithm'] - df_fr['Angle_Specialist']),2)
#print(df_fr)

df_fr.drop(df_fr.index[(df_fr["SBU"] == "no")],axis=0,inplace=True) # This delets images with SBU (no)
df_fr.drop("SBU",axis=1,inplace=True)
#print(df_fr)
index_absError = df_fr.columns.get_loc('ABS ERROR')

array_sae = []
for sae in range(0,df_fr.shape[0]):
    array_sae.append(df_fr.iat[sae,index_absError])


avg_abs_err = round(np.mean(array_sae),3)
std_avg_abs_err = round(np.std(array_sae),3)
df_fr.loc[(row+1)] = ['Average Absolute Error','-----','-----',avg_abs_err]
df_fr.loc[(row+2)] = ['Std dev','-----','-----', std_avg_abs_err]

os.chdir("../result_analyses")
df_fr.to_csv('data_performance.csv')


print(" ")
print("======== Results ==========================")
print(df_fr)

green_diamond = dict(markerfacecolor='g', marker='D')
fig1, ax1 = plt.subplots()
ax1.set_title('Absolute angle error')
ax1.boxplot(df_fr['ABS ERROR'], flierprops=green_diamond)
plt.show()
