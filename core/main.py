
import cv2
from glob import glob
import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import time
from demeter import sptools
import projection
import common
import pca
import hough
import tmd
from natsort import natsorted


# **************** START APPLICATION *******************************************************
# ******************************************************************************************
load_path = '/home/raphael/Documentos/masters_degree/Projeto_Pesquisa/trail-detector/core/Input_Images/'
save_path = '/home/raphael/Documentos/masters_degree/Projeto_Pesquisa/trail-detector/core/Output_Images/'

#img_names = glob(os.path.join(load_path, 'pca_*.png'))  # Ants Path
#img_names = glob(os.path.join(load_path, 'cana_4.png'))  # Sugarcane Path
#img_names = glob(os.path.join(load_path, 'debug_*.png'))  # Debug application
#img_names = glob(os.path.join(load_path, 'article_*.png'))  # article for discipline
#img_names = glob(os.path.join(load_path, 'conf_086.png'))  # article for discipline
img_names = glob(os.path.join(load_path, 'conf_*.png'))  # article for discipline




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

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
    # ~~~~~~~~~~~~ EXPERIMENTAL SETUP ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #

    algorithm = "PROJECTION"
    # algorithm = "MIDDLE"
    #algorithm = "HOUGH"
    #algorithm = "PCA"

    stage = 1

    img = cv2.resize(img, (int(width/4), int(height/4)))
    [height, width, layer] = img.shape
    print("height:", height, " width:", width)

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
    # ~~~~~~~~~~~~ 1° STAGE ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
    if stage == 1:
        first_stage = common.segmentation_prcs(img, 'EXCESS_GREEN', 'CROP', 1, 'false')
        stage = 2

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~  #
    # ~~~~~~~~~~~~ 2° STAGE ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~  #
    if stage == 2:
        # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -  #
        if algorithm == "PROJECTION":

            # ----> input scan resolution [degrees]
            angle_resolution = 1

            # ----> input the desired filter
            #filter = "zeros"
            filter = "savitzky"

            # ----> input the desired coordinate system
            #coordinates = "0to180Right"
            coordinates = "-90to90Front"

            final_stage, angle = projection.main_projection(img, first_stage, angle_resolution, filter, coordinates, debug="false")
            list_angles.append(angle)
            stage = "final"
        # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -  #
        elif algorithm == "MIDDLE":
            slices = 20
            second_stage = tmd.split(first_stage, save_path, slices, 1, 'Teste_', img)
            stage = "final"

        # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -  #
        elif algorithm == "PCA":
            final_stage = pca.main_pca(img, first_stage)

        # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -  #
        elif algorithm == "HOUGH":
            vows = 200
            final_stage = hough.find_lines(first_stage, vows)
            stage = "final"


    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
    # ~~~~~~~~~~~~ FINAL STAGE ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
    if stage == "final":
        time_img = time.time() - start_time
        time_process_imgs.append(time_img)
        cv2.imwrite(save_path + file_name + '_%02i.png' % i, cv2.cvtColor(final_stage, cv2.COLOR_RGB2BGR))
        #sptools.img_show(final_stage, file_name)
    i += 1

# _______________________________________________________________________________________ #
#            EVALUETED METRICS                                                            #
# ----------------------------------------------------------------------------------------#
print("                                                  ")
print("                                                  ")
print("======== End of Processing =======================")
print(" n° imagens", i)
mean_time = sum(time_process_imgs) / len(time_process_imgs)
print(" Processing time: %.3f seconds" % mean_time)

os.chdir("dataAnalyses")
gt = pd.read_csv('ground_truth.csv', header=None)
gt.columns = ['figure','Average']
angle_gt = gt['Average']


local_results = list(zip(list_images,list_angles))
data_ordered = natsorted(local_results)
data = list(zip(data_ordered, angle_gt))

print(" ")
print("======== Absolute error ==========================")
absolute = common.error_absolute(data)
print("---> AVERAGE ABSOLUTE ERROR:", absolute)

# ----------------------------------------------------------------------------------------#
# ----------------------------------------------------------------------------------------#


#     OOOOOO    O    O     OO
#     OO        O    O     O  OO
#     OO        O O  O     O    OO
#     OOOO      O  O O     O    OO
#     O0        O   OO     O  OO
#     OOOOOO    O    O     OOO
