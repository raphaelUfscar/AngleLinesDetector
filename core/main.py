import cv2
from glob import glob
import os
import numpy as np
import time
import projection
import common
import pca
import hough
import tmd
import radon
from natsort import natsorted
import subprocess
#from demeter import sptools



# ****************    PATHS + CONFIGURATION      ******************************************
# Base directories relative to this script.
current_file_path = os.path.abspath(__file__)
parent_directory = os.path.dirname(current_file_path)
grand_directory = os.path.dirname(parent_directory)

# Dataset and output directories (relative names under `core/`).
load_path = 'Input_Images'
relative_save_path = 'Output_Images'
sinogram_path = 'Sinogram'

absolute_path = os.path.join(parent_directory, load_path)
save_path = os.path.join(parent_directory, relative_save_path)
os.makedirs(save_path, exist_ok=True)
print('Input folder:', absolute_path)
print('Output folder:', save_path)

# ****************    IMAGE INPUT SELECTION      *****************************************
# Glob pattern to find input images in the `Input_Images` folder.
# Use a narrow pattern for specific tests, or `conf_*.png` for full dataset.


#img_names = glob(os.path.join(absolute_path, 'conf_*.png'))
img_names =  glob(os.path.join(absolute_path, 'test.png'))
print(img_names)


# *************   PUBLIC RUNTIME STATE  ***********************************************
# Counters and collections used while processing all images.
image_index = 0
processed_image_names = []
detected_angles = []
image_processing_times = []
verbose = True

# *************   ALGORITHM CONFIGURATION  ********************************************
# Choose one heuristic pipeline to run (RADON is default). If you change this, ensure
# the corresponding stage assignments below are correct.
algorithm = "PROJECTION"  # options: PROJECTION, MIDDLE, HOUGH, PCA, RADON
scan_resolution = 1  # angle step divisor: step size = 1/scan_resolution degrees
image_resize_factor = 4     # downscale factor: output dimensions = original / image_resize_factor

# *************   IMAGE PROCESSING LOOP  *********************************************
print("================  START PROCESSING  ================")
for fn in img_names:
    base = os.path.basename(fn)
    file_name = (os.path.splitext(base)[0])
    processed_image_names.append(file_name)
    if(verbose):
        print("************ NEW IMAGE", file_name, "****************************")
    start_time = time.time()
    img = cv2.imread(fn)  # load images
    [height, width, layer] = img.shape
    #print("height:", height, " width:", width)

    if(algorithm == "PROJECTION"):
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Converts BGR to RGB
        process_stage = 1
    elif(algorithm == "MIDDLE"):
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Converts BGR to RGB
        process_stage = 1
    elif(algorithm == "HOUGH"):
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Converts BGR to RGB
        process_stage = 2
    elif(algorithm == "PCA"):
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Converts BGR to RGB
        process_stage = 1
    elif(algorithm == "RADON"):
        process_stage = 1

    img = cv2.resize(img, (int(width/image_resize_factor), int(height/image_resize_factor)))
    [height, width, layer] = img.shape
    #print("height:", height, " width:", width)

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
    # ~~~~~~~~~~~~ 1st STAGE: PREPROCESSING ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
    # Stage 1 prepares the input image (segmentation, cleanup, rescaling, etc.) for
    # the selected algorithm. It produces an intermediate `preprocessed_image` object.
    if process_stage == 1:
        # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -  #
        if algorithm == "PROJECTION":
            first_stage = projection.segmentation(img, 'EXCESS_GREEN', 'CROP', 1, 'false')
            process_stage = 2
        # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -  #
        elif algorithm == "MIDDLE":
            first_stage = projection.segmentation(img, 'EXCESS_GREEN', 'CROP', 1, 'false')
            process_stage = 2
        # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -  #
        elif algorithm == "PCA":
            first_stage = projection.segmentation(img, 'EXCESS_GREEN', 'CROP', 1, 'false')
            process_stage = 2
        # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -  #
        elif algorithm == "RADON":
            first_stage = radon.RadonPreProcessing(img)
            process_stage = 2

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
    # ~~~~~~~~~~~~ 2nd STAGE: PRIMARY ANGLE ESTIMATION / DETECTION ~~~~~~~~~~~~~~~~~~~~~~~ #
    if process_stage == 2:
        # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -  #
        if algorithm == "PROJECTION":            

            # ----> input the desired filter
            #filter = "zeros"
            filter = "savitzky"

            # ----> input the desired coordinate system
            #coordinates = "0to180Right"
            coordinates = "-90to90Front"

            rotation = projection.main_projection(img, first_stage, scan_resolution, filter, coordinates, debug="false")
            detected_angles.append(rotation)
            process_stage = "final"
        # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -  #
        elif algorithm == "MIDDLE":
            processed_image = tmd.split(first_stage, save_path, 80, 1, 'Teste_', img)
            hough.hough_std(processed_image)
            rotation = 0
            detected_angles.append(rotation)
            process_stage = "final"

        # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -  #
        elif algorithm == "PCA":
            processed_image, rotation = pca.main_pca(img, first_stage, plot_enabled=False)
            detected_angles.append(rotation)
            process_stage = "final"

        # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -  #
        elif algorithm == "HOUGH":
            vows = 200
            processed_image, rotation = hough.find_lines(img, vows, plot_enabled=True)
            detected_angles.append(rotation)
            process_stage = "final"

        # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -  #
        elif algorithm == "RADON":
            rotation = radon.radonProcess(first_stage, scan_resolution, sinogram_path, image_index, 'false')
            detected_angles.append(rotation)
            process_stage = "final"

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
    # ~~~~~~~~~~~~ FINAL STAGE: RESULT RENDERING AND OUTPUT ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
    # On successful detection, draw computed orientation and save the annotated image.
    if process_stage == "final":
        time_img = time.time() - start_time
        image_processing_times.append(time_img)

        annotated_image = common.draw_orientation(img, rotation)

        # Save with index suffix and in BGR pixel order for OpenCV
        output_file = os.path.join(save_path, f"{file_name}_{image_index:02d}.png")
        cv2.imwrite(output_file, cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))
        #sptools.img_show(annotated_image, file_name)
    image_index += 1

mean_time = sum(image_processing_times) / len(image_processing_times)
print("================  FINISH PROCESSING  ================")

# *************   END OF MAIN APPLICATION  ***********************************************************
# ****************************************************************************************************


# ----------------------------------------------#
#     (1)   PRINT ALL RESULTS ON TERMINAL       #
# ----------------------------------------------#
print("-------- Summary Results -----------------")
print(" N° images:", image_index)
print(" Algorithm:", algorithm)
print(" Scan Angle Resolution:", scan_resolution)
print(" Processing time: %.3f seconds" % mean_time)
print("------------------------------------------")

# ----------------------------------------------#
#     (2)   SAVE MAIN RESULTS IN A CSV FILE     #
# ----------------------------------------------#
if True:
    local_results = list(zip(processed_image_names, detected_angles))
    data_ordered = natsorted(local_results)
    results_file_path = os.path.join(parent_directory, 'final_results.csv')
    np.savetxt(results_file_path, data_ordered, fmt='%s', delimiter=',')

# ----------------------------------------------#
#     (3)   CALL RESULTS ANALYSES SCRIPT            #
# ----------------------------------------------#
if (True):
    # Construct the path to the script in the parent directory
    script_in_parent_path = os.path.join(grand_directory, 'result_analyses')
    script_in_parent_path = os.path.join(script_in_parent_path, 'main.py')
    # Execute the script in the parent directory
    subprocess.run(['python', script_in_parent_path])

