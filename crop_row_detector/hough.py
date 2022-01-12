import sys
import math
import cv2 as cv
import numpy as np
from demeter import sptools

# *****************************************************************************************
# *****************************************************************************************


def find_lines(img, vows):

    # # [edge_detection]
    dst = cv.Canny(img, 50, 200, None, 3)
    #sptools.img_show(dst, "hough cdst")

    # Copy edges to the images that will display the results in BGR
    cdst = cv.cvtColor(dst, cv.COLOR_GRAY2RGB)

    #  Standard Hough Line Transform
#    lines = cv.HoughLines(dst, 2, np.pi / 180, vows, None, 0, 0, -0.4*np.pi, 0.4*np.pi)
    lines = cv.HoughLines(dst, 2, np.pi / 180, vows, None, 0, 0)

    # Draw the lines
    if lines is not None:
        for i in range(0, len(lines)):
            rho = lines[i][0][0]
            theta = lines[i][0][1]
            a = math.cos(theta)
            b = math.sin(theta)
            x0 = a * rho
            y0 = b * rho
            pt1 = (int(x0 + 1000*(-b)), int(y0 + 1000*(a)))
            pt2 = (int(x0 - 1000*(-b)), int(y0 - 1000*(a)))

            cv.line(cdst, pt1, pt2, (0, 255, 255), 3, cv.LINE_AA)

    # Show results
    return cdst
