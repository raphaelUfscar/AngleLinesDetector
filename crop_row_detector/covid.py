# This Python file uses the following encoding: utf-8
import sys
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import csv
import pandas as pd
from datetime import datetime
from PySide2.QtWidgets import QApplication

#*****************************************************************************
#
#*****************************************************************************


#headers = ['Datas','CasosConfirmados-Spa','Mortes-Spa','CasosConfirmados-USA','Mortes-USA']
#df = pd.read_csv('COVID19.csv',names=headers)
df = pd.read_csv('COVID19.csv')
print(df)

#df['Data'] = df['Data'].map(lambda x: datetime.strptime(str(x), '%Y/%m/%d'))
x = df['Data']
cc_spa = df['CasosConfirmados-Spa']
cc_USA = df['CasosConfirmados-USA']

dc_spa = df['Mortes-Spa']
dc_USA = df['Mortes-USA']

# plot
plt.figure(1)
plt.title('Casos confirmados')
plt.plot(x,cc_spa,'-b',label='Spanish')
plt.plot(x,cc_USA,'-k',label='USA')
plt.xticks(x, rotation=90,fontsize = 5, va='top', ha='right')
plt.subplots_adjust(bottom=0.15)
plt.legend()


# plot
plt.figure(2)
plt.title('Mortes confirmados')
plt.plot(x,dc_spa,'-b',label='Spanish')
plt.plot(x,dc_USA,'-k',label='USA')
plt.xticks(x, rotation=90,fontsize = 5, va='top', ha='right')
plt.subplots_adjust(bottom=0.15)
plt.legend()
plt.show()



if __name__ == "__main__":
    app = QApplication([])
    # ...
    sys.exit(app.exec_())
