
#
#Criado por: Raphael P Ferreira
#Data: 22/07/2020
#Função: Módulo com conjunto usual de ferramentas para o pré-processamento de imagens contendo trilhas
#Última alteração: 25/02/2021
#

import cv2,time
import numpy as np
import math
from glob import glob
import os
from demeter import colorindex
from demeter import sptools
import matplotlib.pyplot as plt

#*****************************************************************************************
#*****************************************************************************************
def get_binary_trail(img_trail):

    kernel = np.ones((5,5),np.uint8)
    trilha_rgb = cv2.resize(img_trail, (480, 290))
    trilha_gray = cv2.cvtColor(trilha_rgb,cv2.COLOR_BGR2GRAY)
    trilha_blur = cv2.GaussianBlur(trilha_gray,(7,7),0)
    trilha_canny = cv2.Canny(trilha_blur,100,100)
    trilha_dialation = cv2.dilate(trilha_canny,kernel,iterations=1)

    sptools.img_show(trilha_gray,"gray",trilha_blur,"blur",trilha_canny,"canny",trilha_dialation,"dilation")

    return 1

#*****************************************************************************************
#*****************************************************************************************

def get_other_colors(img):
    colorindex.RGBVI(img)
    sptools.img_show(img, "lab")

#*****************************************************************************************
#*****************************************************************************************

def split(img_input,save_path,vertical_slices,horizontal_slices,name,qtt,image_original):

    img_colorida = image_original.copy()
    img = img_input.copy()
    img2 = img
    height, width = img.shape

    CROP_W_SIZE  = horizontal_slices  # Number of pieces Horizontally
    CROP_H_SIZE = vertical_slices # Number of pieces Vertically to each Horizontal

    for ih in range(CROP_H_SIZE ):
        for iw in range(CROP_W_SIZE ):

            x = int(width/CROP_W_SIZE * iw)
            y = int(height/CROP_H_SIZE * ih)
            h = int(height / CROP_H_SIZE)
            w = int(width / CROP_W_SIZE )
            #print(x,y,h,w)
            img = img[y:y+h, x:x+w]

            array_draws = vertical_projection(img)
            #print(array_draws)

            for ii in range(0,array_draws.size):
                img_colorida = cv2.circle(img_colorida,(int(array_draws[ii]),int(y+(h/2))),3,0,2)

            #NAME = str(time.time())
            #cv2.imwrite(save_path + name + '%02i.png' %ih,img)
            img = img2
    cv2.imwrite(save_path + 'Full_image_%02i.png' %qtt,img2)
    #sptools.img_show(img2,"exg after slice")
    sptools.img_show(img_colorida,"exg after slice")

    return img2

#*****************************************************************************************
#*****************************************************************************************

def apply_segmentation_process(img,veg_index='EXCESS_GREEN'):

    if veg_index == 'EXCESS_GREEN':
        imgVegIndex= colorindex.ExG(img,adjust='clip')
    elif veg_index == 'EXCESS_GREEN_RED':
        imgVegIndex= colorindex.ExGR(img,adjust='clip')

    #sptools.img_show(imgVegIndex, "Saida ExG",color_map='hsv')


    imgVegIndex = np.array(imgVegIndex, np.uint8)
    thr1, imgVegIndex = cv2.threshold(imgVegIndex, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    se1 = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
    se2 = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
    mask = cv2.morphologyEx(imgVegIndex, cv2.MORPH_CLOSE, se1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, se2)



    return mask

#*****************************************************************************************
#*****************************************************************************************


def vertical_projection(img):

    img_copy = img

    (height,width) = img_copy.shape
    img_copy[img_copy == 0] = 0 # Convert black spots to ones
    img_copy[img_copy == 255] = 1 # Convert white spots to zeros

    #*************** Calculates the vertical projectior and apply the threshold

    vertical_proj = np.sum(img_copy,axis=0)
    thr_vert_proj = np.zeros(width)
    for k in range(0,width):
        if vertical_proj[k] > (0.9*height):
            thr_vert_proj[k] = vertical_proj[k]

    #*************** Calculates the differencial of the threshold vertical projection

    diff_thr_vert_proj = np.diff(thr_vert_proj,n=3)

    #*************** Calculates the threshold for the differencial **********

    thr_diff = np.zeros(width)

    diff_positive = []
    for l in range(0,(width-3)):
        if diff_thr_vert_proj[l] > (1.5*height):
            thr_diff[l] = diff_thr_vert_proj[l]
            diff_positive.append(l)

    diff_negative = []
    for m in range(0,(width-3)):
        if diff_thr_vert_proj[m] < (-1.5*height):
            thr_diff[m] = diff_thr_vert_proj[m]
            diff_negative.append(m)

    #*************** Gets the position of the borders **************

    index_pos = np.array(diff_positive)
    index_neg = np.array(diff_negative)

    if (index_neg[0] > index_pos[0]): #Make sure the first border is left crop
        index_pos = np.delete(index_pos,0)


    if (index_neg.size != index_pos.size):#Make sure that entire crop limit has been obtained
        index_neg = np.delete(index_neg, -1)


    #*************** Gets and draws the center of the crops **************
    pixel_draw_pos = np.zeros(index_neg.size)
    for p in range(0,index_neg.size):
        pixel_draw_pos[p] = int (index_neg[p] + ((index_pos[p] - index_neg[p])/2))
        img_draw = cv2.circle(img_copy,(int(pixel_draw_pos[p]),int(height/2)),3,0,1)



    #*************** Do not delete this section: It serves to evaluate the main processing **************


    plt.imshow(img_draw,cmap='gray')
    plt.plot(vertical_proj,label='vertical proj')
    plt.plot(thr_vert_proj,label='threshold')
    plt.plot(thr_diff,label='diff')
    plt.legend()
    plt.show()

    #***********************************************************************************


    img_copy[img_copy == 0] = 0 # Convert black spots to ones
    img_copy[img_copy == 1] = 255 # Convert back white to original scale
    return pixel_draw_pos



