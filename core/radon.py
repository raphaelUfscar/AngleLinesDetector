# Criado por: Raphael P Ferreira
# Data: 12/07/2022
# Função: Radon transform

import cv2
import numpy as np
from skimage.transform import radon
import matplotlib.pyplot as plt
import common
from demeter import colorindex
from demeter import sptools



# -----------------------------------------------------------------------
# -----------------------------------------------------------------------

def RadonPreProcessing(img):
    I = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    I = I - np.mean(I)  # Demean; make the brightness extend above and below zero

    return I


# -----------------------------------------------------------------------
# -----------------------------------------------------------------------

def radonProcess(I, scan_resolution, path, counter_img):
    theta = np.linspace(0., 180., scan_resolution * 180, endpoint=False)
    # Do the radon transform
    sinogram = radon(I, theta=theta)
    sptools.img_show(sinogram.transpose())

    rotation = sinogramLinesAbsoluteMean(sinogram, scan_resolution)

    rotation = rotation/(scan_resolution)
    if rotation < 90:
        rotation = (-rotation)
    elif rotation >= 90:
        rotation = (180-rotation)

    return rotation

# -----------------------------------------------------------------------
# -----------------------------------------------------------------------

def radonRotate(img, rotation):
    width = img.shape[0]
    height = img.shape[1]

    # Rotate and save with the original resolution
    M = cv2.getRotationMatrix2D((width/2, height/2), 90 - rotation, 1)
    final_image = cv2.warpAffine(img, M, (width, height))

    return final_image


# -----------------------------------------------------------------------
# -----------------------------------------------------------------------

def sinogramLinesAbsoluteMean(sinogram, scan_resolution):
    #this should be only a absolute average. @todo mean of abs(lines)
    r = np.array([np.mean(np.sqrt(np.abs(line) ** 2)) for line in sinogram.transpose()]) # MRS
    print("r len", r.shape)

    #r = np.array([np.sqrt(np.mean(np.abs(line) ** 2)) for line in sinogram.transpose()]) # RMS

    angle_array = scale2NEDdomain(scan_resolution)

    plt.xlabel('Angle [°]')
    plt.ylabel(' Pixels absolute average')
    plt.plot(angle_array, r, label='Mean')
    plt.show()

    rotation = np.argmax(r)
    return rotation

# -----------------------------------------------------------------------
# -----------------------------------------------------------------------

def sinogramDrawLine(sinogram, path, counter_img, rotation):
    sin_t = sinogram.transpose().astype(np.float).copy()
    #plt.imsave(path + 'sinogram_%02i.png' % counter_img, sin_t, cmap='hsv')
    sin_line = common.draw_horizontal_line_matplot(sin_t,rotation)
    plt.imsave(path + 'sinogram_%02i.png' % counter_img, sin_line, cmap='gray')
    read_img = plt.imread(path + 'sinogram_%02i.png' % counter_img)
    #plt.imshow(read_img)
    #plt.show()
    print("shape", read_img.shape)
    print("class", type(read_img))
    print("type",read_img.dtype)

    return

# -----------------------------------------------------------------------
# -----------------------------------------------------------------------
def scale2NEDdomain(scan_resolution):
    array_size = (180 * scan_resolution)
    NEDdomain_array = np.linspace(-90, 90, num=array_size, endpoint=False)

    return NEDdomain_array


