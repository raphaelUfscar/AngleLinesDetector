# Criado por: Raphael P Ferreira
# Data: 21/06/2021

from sklearn.decomposition import PCA
import numpy as np
import cv2
import matplotlib.pyplot as plt


# *****************************************************************************************
# *****************************************************************************************


def find_orientation(img):

    # Para todo pixel que for valor (int 255) (float 1) colocar na coluna o valor de x e y do pixel e o pixel na linha

    [row, col] = img.shape
    print(img.shape)
    row_axes = []
    col_axes = []

    for i in range(row):
        for j in range(col):
            if img[i, j] == 255:
                row_axes.append(i)
                col_axes.append(j)

    img_array = [row_axes, col_axes]

    pca = PCA(n_components=2)
    principal_components = pca.fit_transform(img_array)

    print('Princpal componentes')
    print(principal_components)

    angle = np.arctan(principal_components[0, 1]/principal_components[1, 1])*(180/np.pi)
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

    return img


def main_pca(src, bw, preprocess="true"):

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    if preprocess == "false":
        cv2.imshow('src', src)
        plt.figure(1)
        plt.imshow(src, cmap='gray')

        # Convert image to grayscale
        gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)

        # Convert image to binary
        th, bw = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        plt.figure(2)
        plt.imshow(bw, cmap='gray')
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    contours, hierarchy = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    areas = []
    areas_angle = []
    for i, c in enumerate(contours):
        area = cv2.contourArea(c)  # Calculate the area of each contour
        # Ignore contours that are too small or too large
        if area < 1e2 or 1e5 < area:
            continue
        areas.append(area)
        # Draw each contour only for visualisation purposes
        #cv2.drawContours(src, contours, i, (0, 0, 255), 2)
        angle = getOrientation(c, src)  # Find the orientation of each shape
        print(angle*(180/np.pi))
        areas_angle.append(angle)
    plt.figure(3)
    plt.imshow(src, cmap='gray')

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # Calculate the direction of the largest connected domain
    ind = np.argmax(areas)
    # imgRotation = rotate_img(src, areas_angle[ind])
    # plt.figure(4)
    # plt.imshow(imgRotation, cmap='gray')
    plt.show()
    print("done")
    return src

# *****************************************************************************************
# *****************************************************************************************


def getOrientation(pts, img):
    sz = len(pts)
    data_pts = np.empty((sz, 2), dtype=np.float64)
    for i in range(data_pts.shape[0]):
        data_pts[i, 0] = pts[i, 0, 0]
        data_pts[i, 1] = pts[i, 0, 1]
    # Perform PCA analysis
    mean = np.empty((0))
    mean, eigenvectors, eigenvalues = cv2.PCACompute2(data_pts, mean)
    # mean, eigenvectors, eigenvalues = cv.PCACompute(data_pts, mean, 2) #image, mean=None, maxComponents=10
    # Store the center of the object
    cntr = (int(mean[0, 0]), int(mean[0, 1]))

    cv2.circle(img, cntr, 3, (255, 0, 255), 2)  # Draw a circle at the center of PCA
    p1 = (cntr[0] + 0.02 * eigenvectors[0, 0] * eigenvalues[0, 0], cntr[1] + 0.02 * eigenvectors[0, 1] * eigenvalues[0, 0])
    p2 = (cntr[0] - 0.02 * eigenvectors[1, 0] * eigenvalues[1, 0], cntr[1] - 0.02 * eigenvectors[1, 1] * eigenvalues[1, 0])
    drawAxis(img, cntr, p1, (0, 0, 0), 4)
    drawAxis(img, cntr, p2, (255, 255, 0), 1)  # yellow
    angle = np.arctan((eigenvectors[0, 1])/(eigenvectors[0, 0]))  # orientation in radians #PCA first dimension angle
    return angle

# *****************************************************************************************
# *****************************************************************************************


def drawAxis(img, p_, q_, colour, scale):
    p = list(p_)
    q = list(q_)

    angle = np.arctan((p[1] - q[1])/(p[0] - q[0]))  # angle in radians
    hypotenuse = np.sqrt((p[1] - q[1]) * (p[1] - q[1]) + (p[0] - q[0]) * (p[0] - q[0]))
    # Here we lengthen the arrow by a factor of scale
    q[0] = p[0] - scale * hypotenuse * np.cos(angle)
    q[1] = p[1] - scale * hypotenuse * np.sin(angle)
    cv2.line(img, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), colour, 3, cv2.LINE_AA)
    # create the arrow hooks
    p[0] = q[0] + 9 * np.cos(angle + np.pi / 4)
    p[1] = q[1] + 9 * np.sin(angle + np.pi / 4)
    cv2.line(img, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), colour, 3, cv2.LINE_AA)
    p[0] = q[0] + 9 * np.cos(angle - np.pi / 4)
    p[1] = q[1] + 9 * np.sin(angle - np.pi / 4)
    cv2.line(img, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), colour, 3, cv2.LINE_AA)

# *****************************************************************************************
# *****************************************************************************************


def rotate_img(img, angle):
    """ center rotates the image, the input angle is radians """
    angle_o = (angle - np.pi/2)*180/np.pi
    height = img.shape[0]  # original image height
    width = img.shape[1]  # original image width
    rotateMat = cv2.getRotationMatrix2D((width / 2, height / 2), angle_o, 1)  # Rotate the image by angle
    heightNew = int(width * np.fabs(np.sin(angle)) + height * np.fabs(np.cos(angle)))
    widthNew = int(height * np.fabs(np.sin(angle)) + width * np.fabs(np.cos(angle)))

    rotateMat[0, 2] += (widthNew - width) / 2
    rotateMat[1, 2] += (heightNew - height) / 2
    imgRotation = cv2.warpAffine(img, rotateMat, (widthNew, heightNew), borderValue=(255, 255, 255))
    return imgRotation
