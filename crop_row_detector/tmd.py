# Criado por: Raphael P Ferreira
# Data: 22/07/2020
# Função: Módulo com conjunto usual de ferramentas para o pré-processamento de imagens contendo trilhas
# Última alteração: 25/02/2021

import cv2
import numpy as np
from demeter import colorindex
from demeter import sptools
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import warnings

warnings.filterwarnings("ignore")


# *****************************************************************************************
# *****************************************************************************************


def apply_segmentation_process(img, veg_index='EXCESS_GREEN', type_det='CROP'):

    if veg_index == 'EXCESS_GREEN':
        imgVegIndex = colorindex.ExG(img, adjust='clip')
    elif veg_index == 'EXCESS_GREEN_RED':
        imgVegIndex = colorindex.ExGR(img, adjust='clip')

    imgVegIndex = np.array(255 * imgVegIndex, np.uint8)
    thr1, imgVegIndex = cv2.threshold(imgVegIndex, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    se1 = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    se2 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    se3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    # mask = cv2.morphologyEx(imgVegIndex, cv2.MORPH_ERODE, se1)
    mask = cv2.morphologyEx(imgVegIndex, cv2.MORPH_CLOSE, se2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, se1)

    if type_det == 'CROP':
        #sptools.img_show(img, "original", imgVegIndex, "ExG only", mask, "Closing")
        return mask  # if crop
    elif type_det == 'LAND':
        #sptools.img_show(img, "original",  cv2.bitwise_not(imgVegIndex), "ExG only",  cv2.bitwise_not(mask), "Inversion from ExG + Closing")
        return cv2.bitwise_not(mask) # if land


# *****************************************************************************************
# *****************************************************************************************


def split(img_input, save_path, vertical_slices, horizontal_slices, name, image_original):

    img = img_input.copy()
    height, width = img.shape
    img2 = img
    img_blk = np.zeros((height, width, 1), np.uint8)  # create an empty image
    img_blk.fill(255)  # fills white pixels the image created
    img_dots = img_blk

    CROP_W_SIZE = horizontal_slices  # Number of pieces Horizontally
    CROP_H_SIZE = vertical_slices  # n° of pieces Vertically to each Horizontal

    for ih in range(CROP_H_SIZE):
        for iw in range(CROP_W_SIZE):

            x = int(width/CROP_W_SIZE * iw)
            y = int(height/CROP_H_SIZE * ih)
            h = int(height / CROP_H_SIZE)
            w = int(width / CROP_W_SIZE)
            img = img[y:y+h, x:x+w]
            array_draws = vertical_projection(img)

            for ii in range(0, array_draws.size):
                #img_colorida = cv2.circle(img_colorida, (int(array_draws[ii]), int(y+(h/2))), 3, 0, 2)
                img_dots = cv2.circle(img_blk, (int(array_draws[ii]), int(y+(h/2))), 3, 0, -1, cv2.LINE_AA)

            img = img2
    return img_dots

# *****************************************************************************************
# *****************************************************************************************


def vertical_projection(img):

    img_copy = img
    (height, width) = img_copy.shape
    img_copy[img_copy == 0] = 0     # Convert black spots to ones
    img_copy[img_copy == 255] = 1   # Convert white spots to zeros

    # --------- Calculates the vertical projectior and apply the threshold

    vertical_proj = np.sum(img_copy, axis=0)  # detect the intesit of the white
    thr_vert_proj = np.zeros(width)
    for k in range(0, width):
        if vertical_proj[k] > (0.9*height):
            thr_vert_proj[k] = vertical_proj[k]

    # -------- Calculates the differencial of the threshold vertical projection

    diff_thr_vert_proj = np.diff(thr_vert_proj, n=3)

    # -------- Calculates the threshold for the differencial

    thr_diff = np.zeros(width)

    diff_positive = []
    for ll in range(0, (width-3)):
        if diff_thr_vert_proj[ll] > (1.5*height):
            thr_diff[ll] = diff_thr_vert_proj[ll]
            diff_positive.append(ll)

    diff_negative = []
    for m in range(0, (width-3)):
        if diff_thr_vert_proj[m] < (-1.5*height):
            thr_diff[m] = diff_thr_vert_proj[m]
            diff_negative.append(m)

    # --------- Gets the position of the borders

    index_pos = np.array(diff_positive)
    index_neg = np.array(diff_negative)

    if ((index_neg.size == 0) or (index_pos.size == 0)):
        index_pos = np.array([])
        return index_pos
    else:
        if(index_neg.size >= 1):
            if (index_neg[0] > index_pos[0]):  # Make sure the first border is left crop
                # print(index_neg)
                # print(index_pos)
                index_pos = np.delete(index_pos, 0)
            if(index_neg.size != index_pos.size):  # Make sure that entire crop limit has been obtained
                index_neg = np.delete(index_neg, -1)   # delete the last element

    # --------- Gets and draws the center of the crops  #

    pixel_draw_pos = np.zeros(index_neg.size)

    for p in range(0, index_neg.size):
        pixel_draw_pos[p] = int(index_neg[p] + ((index_pos[p] - index_neg[p])/2))

    # -------- Don't delete this section: Its evaluates feature extraction  #
    # plt.imshow(img_copy,cmap='gray')                                      #
    # plt.plot(vertical_proj,label='vertical proj')                         #
    # plt.plot(thr_vert_proj,label='threshold')                             #
    # plt.plot(thr_diff,label='diff')                                       #
    # plt.legend()                                                          #
    # plt.show()                                                            #
    # --------------------------------------------------------------------- #

    img_copy[img_copy == 0] = 0  # Convert black spots to ones
    img_copy[img_copy == 1] = 255  # Convert back white to original scale
    return pixel_draw_pos

# *****************************************************************************************
# *****************************************************************************************


def pca_analysis(img):

    # Para todo pixel que for valor (int 255) (float 1) colocar na coluna o valor de x e y do pixel e o pixel na linha

    [row, col] = img.shape
    row_axes = []
    col_axes = []
    cnt = 0
    for i in range(row):
        for j in range(col):
            if img[i,j] == 0:
                row_axes.append(i)
                col_axes.append(j)
                cnt = cnt + 1



    img_array = [row_axes, col_axes]

    pca = PCA(n_components=2)
    principal_components = pca.fit_transform(img_array)

    print('Princpal componentes')
    print(principal_components)

    angle = np.arctan(principal_components[0,1]/principal_components[1,1])*(180/np.pi)
    print('angle')
    print(angle)

    print('PCA explained variance ratio:')
    pca_ratio = pca.explained_variance_ratio_
    print(pca_ratio)

    print('PCA explained variance Sum:')
    print(np.sum(pca_ratio))

    #  fig, ax = plt.subplots()
    #  ax.bar(pca_names, pca_ratio)
    #  # ax.set_xticks(np.arange(pca_names.shape[0]))
    #  ax.set_xticklabels(pca_names, rotation=60, ha='right')
    #  fig.tight_layout()
    #  plt.show()


def middle_edge_detection(img):
    height, width = img.shape
    img_blk = np.zeros((height, width, 1), np.uint8)  # create an empty image
    contours,hierarchy = cv2.findContours(img, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    #print(len(contours))
    idx = 0
    for idx in hierarchy[idx][0]:
        frame = cv2.drawContours(img_blk, contours, idx, (128,128,128), 2, cv2.FILLED, hierarchy);
    sptools.img_show(frame, "edges")
    thr1, frame = cv2.threshold(frame, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return frame
