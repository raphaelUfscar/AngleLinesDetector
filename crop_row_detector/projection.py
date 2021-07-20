# Criado por: Raphael P Ferreira
# Data: 21/06/2021

import cv2
import numpy as np
from demeter import sptools
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter


# *****************************************************************************************
# *****************************************************************************************


def main_projection(img, img_bw, angle_resolution, debug="false"):
    how_many_zeros_vet = []
    how_many_values_golay = []
    angles = []
    for angle in range(0, 180, angle_resolution):
        img_rot = rotate_image(img_bw, angle)  # To do: why rotate returns gray scale?
        vertical_proj_accum, savitzk_vet_thr = vertical_proj(img_rot, debug)

        half_len_vert_proj = int(len(vertical_proj_accum)/2)
        quarter_len_vert_proj = int(len(vertical_proj_accum)/4)

        vet_wrap = np.take(vertical_proj_accum, range(half_len_vert_proj-quarter_len_vert_proj, half_len_vert_proj+quarter_len_vert_proj))
        savitzky_wrap = np.take(savitzk_vet_thr, range(half_len_vert_proj-quarter_len_vert_proj, half_len_vert_proj+quarter_len_vert_proj))

        how_many_zeros_vet.append(np.count_nonzero(vet_wrap == 0))  # append zeros qtts @ angle
        how_many_values_golay.append(np.count_nonzero(savitzky_wrap))
        angles.append(angle)

        if debug == "true1":
            print("width da img rotacionada", img_rot.shape[1])
            print("Quantidade de zeros @ %d°: %s" % (angle, how_many_zeros_vet))
            print("------------------------------------")

    if debug == "true":
        plt.xlabel('Angle [°]')
        plt.ylabel('Soil Predominance [pixel]')
        plt.plot(angles, how_many_zeros_vet, label='zeros')
        plt.plot(angles, how_many_values_golay, label='golays')
        plt.legend()
        plt.show()
    index_max_zeros = np.argmax(how_many_zeros_vet)
    index_max_gol = np.argmax(how_many_values_golay)
    detected_angle = angles[index_max_zeros]
    detected_angle_gol = angles[index_max_gol]
    print("detected_angle", detected_angle)
    print("detected_angle", detected_angle_gol)
    print("~~~~~~~~~~~~~~~~~~~~~~~~")

    img = draw_orientation(img, detected_angle_gol)
    if debug == "true":
        sptools.img_show(img, "circle")
    return [img, detected_angle_gol]


# *****************************************************************************************
# *****************************************************************************************


def vertical_proj(img_bw,  debug="false"):
    img_copy = img_bw
    (height, width) = img_copy.shape
    img_copy = np.where(img_copy > 0, 1, img_copy) # convert any pixel > 0, = 1

    vertical_proj = np.sum(img_copy, axis=0)  # detect the intesit of the white
    # horinzontal_proj = np.sum(img_copy, axis=1)  # detect the intesit of the white

    thr_vert_proj = np.zeros(width)
    for k in range(0, width):
        if vertical_proj[k] > (0.005*height):  # Few vegetation is considered soil
            thr_vert_proj[k] = vertical_proj[k]

    gol = savgol_filter(vertical_proj, 23, 1, 1)
    gol = gol*gol
    gol_thr = np.zeros(len(gol))
    for j in range(len(gol)):
        if gol[j] > 50:
            gol_thr[j] = gol[j]

    if debug == "true1":
        plt.figure(1)
        plt.subplot(121)
        plt.title("Image rotated")
        plt.imshow(img_copy, "gray")
        plt.subplot(122)
        plt.xlabel('Width [pixels]')
        plt.ylabel('Sum of vertical pixels')
        plt.plot(vertical_proj, label='vertical proj')
        plt.plot(thr_vert_proj, 'r', label='thresholded')
        plt.plot(gol_thr, label='deriv2')
        plt.legend()
        plt.show()

    return [thr_vert_proj, gol_thr]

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
    cv2.circle(img, center, 10, (255, 255, 0), 10)  # Draw a circle at the center of image
    hyp = (height/2) / np.cos(angle_radian)
    p = hyp * np.sin(angle_radian)
    cv2.line(img, (int(width/2), int(height/2)), (int((width/2)+p), int(0)), (0, 0, 0), 10, cv2.LINE_AA)

    cv2.putText(img, str(angle) + 'o', center, cv2.FONT_HERSHEY_SIMPLEX,
        5, (0,0,0), 20)

    return img

