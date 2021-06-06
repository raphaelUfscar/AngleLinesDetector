<<<<<<< HEAD
# This Python file uses the following encoding: utf-8
import sys
#from PySide2.QtWidgets import QApplication
=======
>>>>>>> land_paths
import cv2
from glob import glob
import os
import tmd

# **************** DEFINES ****************************************
# ********************************************************************

load_path = '/home/raphael/Documentos/masters_degree/Projeto_Pesquisa/trail-detector/crop_row_detector/Input_Images/'
save_path = '/home/raphael/Documentos/masters_degree/Projeto_Pesquisa/trail-detector/crop_row_detector/Output_Images/'


# **************** START PROCESS ****************************************
# ********************************************************************

img_names = glob(os.path.join(load_path, 'cana_*.png'))  # Images Path

i = 0
for fn in img_names:
    img = cv2.imread(fn)  # Ler todas as imagens na pasta
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Converts BGR to RGB

    img_1 = tmd.apply_segmentation_process(img, veg_index='EXCESS_GREEN')

    img_final = tmd.split(img_1, save_path, 20, 1, 'Teste_', i, img)


    # sptools.img_show(img, "Original",img_final,"Segmetation Process")

    i += 1
