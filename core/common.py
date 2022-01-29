# Criado por: Raphael P Ferreira
# Data: 21/06/2021

import cv2
import numpy as np
from demeter import colorindex
from demeter import sptools
import matplotlib.pyplot as plt

# *****************************************************************************************
# *****************************************************************************************

def segmentation_prcs(img, veg_index='EXCESS_GREEN', type_det='CROP', kernel = 2, debug="false"):

    if veg_index == 'EXCESS_GREEN':
        imgVegIndex = colorindex.ExG(img, adjust='clip')
    elif veg_index == 'EXCESS_GREEN_RED':
        imgVegIndex = colorindex.ExGR(img, adjust='clip')

    imgVegIndex = np.array(255 * imgVegIndex, np.uint8)
    thr1, binary = cv2.threshold(imgVegIndex, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    se1 = cv2.getStructuringElement(cv2.MORPH_RECT, (1*kernel, 1*kernel))
    se3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel*3, kernel*3))
    se5 = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel*4, kernel*4))

    mask = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, se5)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, se1)

    if type_det == 'CROP':
        if debug == "true":
            sptools.img_show(img, "original", binary, "Otsu", imgVegIndex, "ExG only", mask, "Closing")
        return mask  # if crop
    elif type_det == 'LAND':
        if debug == "true":
            sptools.img_show(img, "original",  cv2.bitwise_not(imgVegIndex), "ExG only",  cv2.bitwise_not(mask), "Inversion from ExG + Closing")
        return cv2.bitwise_not(mask)  # if land


# *****************************************************************************************
# *****************************************************************************************



def edge_detection(img):
    height, width = img.shape
    img_blk = np.zeros((height, width, 1), np.uint8)  # create an empty image
    contours, hierarchy = cv2.findContours(img, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    idx = 0
    for idx in hierarchy[idx][0]:
        frame = cv2.drawContours(img_blk, contours, idx, (128, 128, 128), 2, 8, hierarchy)
    thr1, frame = cv2.threshold(frame, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    sptools.img_show(frame, "edges")
    return frame


# *****************************************************************************************
# *****************************************************************************************

def accuracy_calc(data_list):
    accur_vet = []
    for i in range(len(data_list)):
        observed = data_list[i][1]
        truth = data_list[i][2]
        diff = (observed - truth)
        percent_error = abs((diff/truth)*100)
        percent_accuracy = 100 - percent_error
        if abs(percent_accuracy) > 100:
            percent_accuracy = 0
        accur_vet.append(percent_accuracy)
        print("accuracy", data_list[i][0], ": ", percent_accuracy)

    return sum(accur_vet) / len(data_list)

# *****************************************************************************************
# *****************************************************************************************


def error_absolute(data_list):
    abs_vet = []
    for i in range(len(data_list)):
        observed = data_list[i][1]
        truth = data_list[i][2]
        diff = abs(observed - truth)
        if (diff >= 90):
            observed_adj = observed + 180
            diff = abs(observed_adj - truth)
            print("=========== absolute error > 90 ======================")
        abs_vet.append(diff)
        print("Absolute error", data_list[i][0], ": ", diff)

    std_dev = np.std(abs_vet)
    print("std dev", std_dev)

#    green_diamond = dict(markerfacecolor='g', marker='D')
#    fig1, ax1 = plt.subplots()
#    ax1.set_title('Absolute angle error')
#    ax1.boxplot(abs_vet, flierprops=green_diamond)
#    plt.show()

    return sum(abs_vet) / len(data_list)


def angles_specialist_list():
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

    return angles_specialist
