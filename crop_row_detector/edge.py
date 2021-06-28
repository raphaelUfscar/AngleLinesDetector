# Criado por: Raphael P Ferreira
# Data: 21/06/2021

import cv2
import numpy as np
from demeter import sptools
import matplotlib.pyplot as plt


# *****************************************************************************************
# *****************************************************************************************


def middle_edge_detection(img):
    height, width = img.shape
    img_blk = np.zeros((height, width, 1), np.uint8)  # create an empty image
    contours, hierarchy = cv2.findContours(img, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    idx = 0
    for idx in hierarchy[idx][0]:
        frame = cv2.drawContours(img_blk, contours, idx, (128, 128, 128), 2, 8, hierarchy)
    thr1, frame = cv2.threshold(frame, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    sptools.img_show(frame, "edges")
    return frame


def main_edges(img_bw):
    how_many_zeros_vet = []
    angles = []
    max_zeros = []
    for angle in range(0, 180, 2):
        print(angle)
        img_rot = rotate_image(img_bw, angle)
        #sptools.img_show(img_rot,"rotate")
        accum = vertical_proj_accum(img_rot)
        how_many_zeros_vet.append(np.count_nonzero(accum == 0))
        angles.append(angle)
        print(how_many_zeros_vet)

    max_zeros.append(np.amax(how_many_zeros_vet))
    plt.plot(angles, how_many_zeros_vet)
    plt.show()




def vertical_proj_accum(img_bw):
    img_copy = img_bw
    print(img_copy.shape)
    (height, width) = img_copy.shape
    img_copy = np.where(img_copy > 0, 1, img_copy)

    #mg_copy[img_copy == 0] = 0     # Convert black spots to ones
    #img_copy[img_copy == 255] = 1   # Convert white spots to zeros

    #sptools.img_show(img_copy, "binary")
    # --------- Calculates the vertical projectior and apply the threshold

    vertical_proj = np.sum(img_copy, axis=0)  # detect the intesit of the white
    horinzontal_proj = np.sum(img_copy, axis=1)  # detect the intesit of the white

    thr_vert_proj = np.zeros(width)
    for k in range(0, width):
        if vertical_proj[k] > (0.2*height):
            thr_vert_proj[k] = vertical_proj[k]

    #plt.subplot(121)
    #plt.plot(thr_vert_proj, label='vertical proj')
    #plt.legend()
    #plt.subplot(122)
    #plt.plot(horinzontal_proj, label='horizontal proj')
    #plt.legend()
   # plt.show()

    return thr_vert_proj



def rotate_image(img_bw, angle_o):
    angle = float(angle_o*(np.pi/180))
    height = img_bw.shape[0]  # original image height
    width = img_bw.shape[1]  # original image width
    rotateMat = cv2.getRotationMatrix2D((width / 2, height / 2), angle_o, 1)  # Rotate the image by angle
    heightNew = int(width * np.fabs(np.sin(angle)) + height * np.fabs(np.cos(angle)))
    widthNew = int(height * np.fabs(np.sin(angle)) + width * np.fabs(np.cos(angle)))

    rotateMat[0, 2] += (widthNew - width) / 2
    rotateMat[1, 2] += (heightNew - height) / 2
    imgRotation = cv2.warpAffine(img_bw, rotateMat, (widthNew, heightNew), borderValue=(0, 0, 0))
    return imgRotation



