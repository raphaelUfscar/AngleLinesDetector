
import cv2
from glob import glob
import os
import tmd
from demeter import sptools
import common
import hough
import pca
import projection
import pandas as pd
import numpy as np
import time
import matplotlib.pyplot as plt



# **************** START APPLICATION *******************************************************
# ******************************************************************************************

load_path = '/home/raphael/Documentos/masters_degree/Projeto_Pesquisa/trail-detector/crop_row_detector/Input_Images/'
save_path = '/home/raphael/Documentos/masters_degree/Projeto_Pesquisa/trail-detector/crop_row_detector/Output_Images/'

#img_names = glob(os.path.join(load_path, 'pca_*.png'))  # Ants Path
#img_names = glob(os.path.join(load_path, 'cana_4.png'))  # Sugarcane Path
#img_names = glob(os.path.join(load_path, 'debug_*.png'))  # Debug application
#img_names = glob(os.path.join(load_path, 'article_*.png'))  # article for discipline
img_names = glob(os.path.join(load_path, 'conf_086*.png'))  # article for discipline

i = 0
list_images = []
list_angles = []
time_process_imgs = []
for fn in img_names:
    base = os.path.basename(fn)
    file_name = (os.path.splitext(base)[0])
    list_images.append(file_name)
    print("************ NEW IMAGE", file_name, "****************************")
    start_time = time.time()
    img = cv2.imread(fn)  # load images
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Converts BGR to RGB
    [height, width, layer] = img.shape
    print("height:", height, " width:", width)

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # ~~~~~~~~~~~~ EXPERIMENTAL SETUP ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    algorithm = "PROJECTION"
    # algorithm = "MIDDLE"
    #algorithm = "HOUGH"
    #algorithm = "PCA"

    stage = 1

    img = cv2.resize(img, (int(width/4), int(height/4)))
    [height, width, layer] = img.shape
    print("height:", height, " width:", width)

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # ~~~~~~~~~~~~ 1° STAGE ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    if stage == 1:
        first_stage = common.segmentation_prcs(img, 'EXCESS_GREEN', 'CROP', 1, 'true')
        stage = 2

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # ~~~~~~~~~~~~ 2° STAGE ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    if stage == 2:
        # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
        if algorithm == "PROJECTION":
            angle_resolution = 1
            #filter = "zeros"
            filter = "savitzky"
            second_stage, angle = projection.main_projection(img, first_stage, angle_resolution, filter, debug="true1")
            list_angles.append(angle)
            final_stage = second_stage
            stage = "final"
        # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
        elif algorithm == "MIDDLE":
            slices = 20
            second_stage = tmd.split(first_stage, save_path, slices, 1, 'Teste_', img)
            stage = "final"

        # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
        elif algorithm == "PCA":
            final_stage = pca.main_pca(img, first_stage)

        # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
        elif algorithm == "HOUGH":
            vows = 200
            final_stage = hough.find_lines(first_stage, vows)
            stage = "final"

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # ~~~~~~~~~~~~ 3° STAGE ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # ~~~~~~~~~~~~ FINAL STAGE ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    if stage == "final":
        time_img = time.time() - start_time
        time_process_imgs.append(time_img)
        cv2.imwrite(save_path + file_name + '_%02i.png' % i, cv2.cvtColor(final_stage, cv2.COLOR_RGB2BGR))
        #sptools.img_show(final_stage, file_name)
    i += 1

# _______________________________________________________________________________________ #
#            EVALUETED METRICS                                                            #
# ----------------------------------------------------------------------------------------#
print("n° imagens", i)
angles_specialist = [169.9,
                     18.1,
                     172.5,
                     98.6,
                     7.6,
                     174.4,
                     98.6,
                     169.6,
                     96.5,
                     139.6,
                     170.9,
                     45,
                     177.3,
                     170.1,
                     168,
                     171.3,
                     177.9,
                     139.6,
                     175.7,
                     169.7,
                     18.1,
                     83.4,
                     176.5,
                     52.1,
                     42.6,
                     162.2,
                     172.9,
                     19.9,
                     170.9,
                     170,
                     149.8,
                     8.4,
                     9.7,
                     135,
                     173.2,
                     171.3,
                     37.9,
                     175.7,
                     170.9,
                     85.2]
data = list(zip(list_images, list_angles, angles_specialist))                             #

print("____________________________")                                                     #
mean_time = sum(time_process_imgs) / len(time_process_imgs)                               #
print(" Processing time: %.3f seconds" % mean_time)                                       #

#print("____________________________")
#  print("Average accuracy:", accuracy)                                                      #
#  accuracy = common.accuracy_calc(data)

print("____________________________")                                                     #
absolute = common.error_absolute(data)
print("Average Absolute Error:", absolute)

print("__________data__________________")
print(data)


# ----------------------------------------------------------------------------------------#
# ----------------------------------------------------------------------------------------#


#     OOOOOO    O    O     OO
#     OO        O    O     O  OO
#     OO        O O  O     O    OO
#     OOOO      O  O O     O    OO
#     O0        O   OO     O  OO
#     OOOOOO    O    O     OOO
