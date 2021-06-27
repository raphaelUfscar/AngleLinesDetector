# Criado por: Raphael P Ferreira
# Data: 21/06/2021

import cv2
import numpy as np
from demeter import colorindex
from demeter import sptools


# *****************************************************************************************
# *****************************************************************************************

def apply_segmentation_process(img, veg_index='EXCESS_GREEN', type_det='CROP', kernel = 1):

    if veg_index == 'EXCESS_GREEN':
        imgVegIndex = colorindex.ExG(img, adjust='clip')
    elif veg_index == 'EXCESS_GREEN_RED':
        imgVegIndex = colorindex.ExGR(img, adjust='clip')

    imgVegIndex = np.array(255 * imgVegIndex, np.uint8)
    thr1, imgVegIndex = cv2.threshold(imgVegIndex, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    se1 = cv2.getStructuringElement(cv2.MORPH_RECT, (1*kernel, 1*kernel))
    se3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel*3, kernel*3))
    se5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel*5, kernel*5))

    mask = cv2.morphologyEx(imgVegIndex, cv2.MORPH_CLOSE, se5)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, se3)

    if type_det == 'CROP':
        sptools.img_show(img, "original", imgVegIndex, "ExG only", mask, "Closing")
        return mask  # if crop
    elif type_det == 'LAND':
        #sptools.img_show(img, "original",  cv2.bitwise_not(imgVegIndex), "ExG only",  cv2.bitwise_not(mask), "Inversion from ExG + Closing")
        return cv2.bitwise_not(mask)  # if land


# *****************************************************************************************
# *****************************************************************************************
