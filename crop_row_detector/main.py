
import cv2
from glob import glob
import os
import tmd
from demeter import sptools
from hough import *


# **************** DEFINES ****************************************
# ********************************************************************

load_path = '/home/raphael/Documentos/masters_degree/Projeto_Pesquisa/trail-detector/crop_row_detector/Input_Images/'
save_path = '/home/raphael/Documentos/masters_degree/Projeto_Pesquisa/trail-detector/crop_row_detector/Output_Images/'


# **************** START PROCESS ****************************************
# ********************************************************************

# img_names = glob(os.path.join(load_path, 'trilha_*.png'))  # Images Path
img_names = glob(os.path.join(load_path, 'cana_*.png'))  # Images Path
print(img_names)

i = 0
for fn in img_names:
    img = cv2.imread(fn)  # Ler todas as imagens na pasta
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Converts BGR to RGB

    img_1 = tmd.apply_segmentation_process(img, veg_index='EXCESS_GREEN',type_det = 'CROP')

    slices_vows = 10

    img_dots = tmd.split(img_1, save_path, slices_vows, 1, 'Teste_', img)

    img_lines = apply_hough_transform(img_dots, slices_vows*3)

    cv2.imwrite(save_path + 'Full_image_%02i.png' % i, cv2.cvtColor(img_lines, cv2.COLOR_RGB2BGR))
    sptools.img_show(img, "Original",img_dots, "Feature extracted",img_lines,"Hough Process")
    i += 1
