# Criado por: Raphael P Ferreira
# Data: 12/07/2022
# Função: Radon transform

import cv2
import numpy as np
from skimage.transform import radon

def radonProcess(img):
    I = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    theta = np.linspace(0., 180., 180, endpoint=False)
    #print(theta)
    I = I - np.mean(I)  # Demean; make the brightness extend above and below zero
    # Do the radon transform
    #sinogram = radon(I)
    sinogram = radon(I, theta=theta)
    r = np.array([np.mean(np.sqrt(np.abs(line) ** 2)) for line in sinogram.transpose()])
    rotation = np.argmax(r)
    rotation = rotation/1
    if rotation < 90:
        rotation = (-rotation)
    elif rotation >= 90:
        rotation = (180-rotation)

    return rotation

def radonRotate(img, rotation):
    # Rotate and save with the original resolution
    M = cv2.getRotationMatrix2D((width/2, height/2), 90 - rotation, 1)
    final_image = cv2.warpAffine(img, M, (width, height))

    return
