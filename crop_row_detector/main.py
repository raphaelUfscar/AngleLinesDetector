
import cv2
from glob import glob
import os
import tmd
from demeter import sptools
import common
import hough
import pca
import edge

# **************** START APPLICATION *******************************************************
# ******************************************************************************************


load_path = '/home/raphael/Documentos/masters_degree/Projeto_Pesquisa/trail-detector/crop_row_detector/Input_Images/'
save_path = '/home/raphael/Documentos/masters_degree/Projeto_Pesquisa/trail-detector/crop_row_detector/Output_Images/'

# img_names = glob(os.path.join(load_path, 'trilha_*.png'))  # Ants Path
#img_names = glob(os.path.join(load_path, 'cana_*.png'))  # Sugarcane Path
#img_names = glob(os.path.join(load_path, 'debug_*.png'))  # Debug application
img_names = glob(os.path.join(load_path, 'artigo_*.png'))  # article for discipline

i = 0
for fn in img_names:
    img = cv2.imread(fn)  # load images
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Converts BGR to RGB

    #img = cv2.resize(img,(1000,800))

    stage = 1
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # ~~~~~~~~~~~~ 1° STAGE ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    if stage == 1:
        first_stage = common.apply_segmentation_process(img, 'EXCESS_GREEN', 'CROP')
        stage = 2
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # ~~~~~~~~~~~~ 2° STAGE ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    if stage == 2:
        algorithm = 3
        # -------------------------------------------------------------------
        if algorithm == 1:
            second_stage = edge.middle_edge_detection(first_stage)
            stage = 3
        # -------------------------------------------------------------------
        elif algorithm == 2:
            slices = 20
            second_stage = tmd.split(first_stage, save_path, slices, 1, 'Teste_', img)
            stage = 3
        # -------------------------------------------------------------------
        elif algorithm == 3:
            second_stage = pca.main_pca(img, first_stage)
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # ~~~~~~~~~~~~ 3° STAGE ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    if stage == 3:
        vows = 15
        third_stage = hough.find_lines(second_stage, vows)
        cv2.imwrite(save_path + 'Full_image_%02i.png' % i, cv2.cvtColor(third_stage, cv2.COLOR_RGB2BGR))
        sptools.img_show(img, "Original", second_stage, "Feature extracted", third_stage, "Hough Process")
    i += 1


# *****************************************************************************************
# *****************************************************************************************
