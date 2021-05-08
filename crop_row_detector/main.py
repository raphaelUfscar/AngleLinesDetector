# This Python file uses the following encoding: utf-8
import sys
from PySide2.QtWidgets import QApplication
import cv2
import matplotlib.pyplot as plt
import numpy as np
from tmd import *


#**************** DEFINES ****************************************
#********************************************************************

load_path = '/home/raphael/Documents/Projects/software/Python/loadImageFolder/Input_Images/'
save_path = '/home/raphael/Documents/Projects/software/Python/loadImageFolder/Output_Images/'

#**************** START PROCESS ****************************************
#********************************************************************

img_names = glob(os.path.join(load_path,'cana_*.png')) # Images Path

i = 0
for fn in img_names:
    img = cv2.imread(fn) #Ler todas as imagens na pasta e plotar
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # Converts the BGR original from openCV to the traditional RGB



    #img = np.where(img == 0, 1, img)  # Removes all zeros from the image, to allow background differentiation in future operations

    img_1 = apply_segmentation_process(img,veg_index='EXCESS_GREEN')

    img_final = split(img_1,save_path,10,1,'Teste_',i,img)

    sptools.img_show(img, "Original",img_final,"Segmetation Process")

    i += 1

