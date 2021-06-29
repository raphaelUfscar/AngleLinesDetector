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


# *****************************************************************************************
# *****************************************************************************************


def main_edges(img, img_bw):
    print("************ NEW IMAGE ****************************")
    how_many_zeros_vet = []
    angles = []
    for angle in range(0, 180, 1):
        img_rot = rotate_image(img_bw, angle)  # To do: why rotate returns gray scale?
        print("width da rotacao", img_rot.shape[1])
        vertical_proj_accum = vertical_proj(img_rot)

        half_len_vert_proj = int(len(vertical_proj_accum)/2)
        quarter_len_vert_proj = int(len(vertical_proj_accum)/4)
        vet_wrap = np.take(vertical_proj_accum, range(half_len_vert_proj-quarter_len_vert_proj, half_len_vert_proj+quarter_len_vert_proj))

        how_many_zeros_vet.append(np.count_nonzero(vet_wrap == 0))  # append zeros qtts @ angle
        angles.append(angle)

        #sptools.img_show(img_rot, "rotate")
        #print(vertical_proj_accum)
        print("angle evaluated", angle)
        print("Quantidade de zeros no angulo analisado", how_many_zeros_vet)
        print("------------------------------------")

    plt.plot(angles, how_many_zeros_vet)

    index_max_zeros = np.argmax(how_many_zeros_vet)
    detected_angle = angles[index_max_zeros]
    print("detected_angle", detected_angle)
    print("~~~~~~~~~~~~~~~~~~~~~~~~")
    plt.show()

    draw_orientation(img, detected_angle)

# *****************************************************************************************
# *****************************************************************************************


def vertical_proj(img_bw):
    img_copy = img_bw
    (height, width) = img_copy.shape
    img_copy = np.where(img_copy > 0, 1, img_copy) # convert any pixel > 0, = 1


    vertical_proj = np.sum(img_copy, axis=0)  # detect the intesit of the white
    # horinzontal_proj = np.sum(img_copy, axis=1)  # detect the intesit of the white

    thr_vert_proj = np.zeros(width)
    for k in range(0, width):
        if vertical_proj[k] > (0.005*height):
            thr_vert_proj[k] = vertical_proj[k]




    #sptools.img_show(img_copy, "binary")
    #plt.subplot(121)
    #plt.plot(vertical_proj, label='vertical proj')
    #plt.legend()
    #plt.subplot(122)
    #plt.plot(thr_vert_proj, label='vertical proj threshold')
    #plt.legend()
    #plt.show()

    return thr_vert_proj

# *****************************************************************************************
# *****************************************************************************************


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


# *****************************************************************************************
# *****************************************************************************************


def draw_orientation(img, angle):
    angle_radian = angle * (np.pi/180)
    (height, width, layers) = img.shape
    center = (int(width/2), int(height/2))
    cv2.circle(img, center, 10, (255, 0, 255), 10)  # Draw a circle at the center of image
    hyp = (height/2) / np.cos(angle_radian)
    p = hyp * np.sin(angle_radian)
    cv2.line(img, (int(width/2), int(height/2)), (int((width/2)+p),int(0)), (0, 0, 0), 10, cv2.LINE_AA)
    sptools.img_show(img, "circle")

