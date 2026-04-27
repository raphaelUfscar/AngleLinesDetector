import sys
import os
import math
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
from demeter import sptools
from skimage.transform import hough_line, hough_line_peaks, probabilistic_hough_line
from skimage.feature import canny
from skimage.draw import line
from skimage import data
from skimage import io
from skimage import util
from skimage.color import rgb2gray
from matplotlib import cm

# *****************************************************************************************
# *****************************************************************************************


def find_lines(img, vows, plot_enabled=False):
    """Detect lines with probabilistic Hough, draw them, and return dominant orientation."""

    # Edge detection (single-channel) and color copy for visualization
    dst = cv.Canny(img, 50, 200, None, 3)
    # sptools.img_show(dst, "hough cdst")

    cdst = cv.cvtColor(dst, cv.COLOR_GRAY2RGB)

    # Probabilistic Hough transform to obtain line segments
    lines = cv.HoughLinesP(dst, 1, np.pi / 180, 20, None, 5, 0)
    if lines is None:
        print("No lines found with HoughLinesP")
        dominant_angle = 0
    else:
        print(f"Found {len(lines)} lines")

        angles = []
        lengths = []
        # convert each line segment to angle relative to NORTH (0 degrees)
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            dx = x2 - x1
            dy = y2 - y1
            segment_length = np.hypot(dx, dy)
            if segment_length < 1e-3:
                continue

            # angle with respect to vertical (north) plane, in degrees
            # east = +90, west = -90, north = 0
            angle = np.degrees(np.arctan2(dx, -dy))
            # normalize to [-90, 90]
            if angle > 90:
                angle -= 180
            elif angle < -90:
                angle += 180

            angles.append(angle)
            lengths.append(segment_length)

            pt1 = (int(x1), int(y1))
            pt2 = (int(x2), int(y2))
            cv.line(cdst, pt1, pt2, (0, 255, 255), 3, cv.LINE_AA)

        if len(angles) == 0:
            dominant_angle = 0
        else:
            # histogram bins of 10 degrees from -90 to 90
            bin_edges = np.arange(-95, 96, 10)
            hist, _ = np.histogram(angles, bins=bin_edges)
            best_bin = np.argmax(hist)
            dominant_angle = (bin_edges[best_bin] + bin_edges[best_bin + 1]) / 2

            # Optionally use weighted line length for tie-break
            if np.count_nonzero(hist == hist[best_bin]) > 1:
                # fallback: length-weighted mean by nearest bins
                bin_indices = np.digitize(angles, bin_edges) - 1
                weights = np.array(lengths)
                centers = (bin_edges[:-1] + bin_edges[1:]) / 2
                weighted = np.bincount(bin_indices, weights=weights, minlength=len(centers))
                dominant_angle = centers[np.argmax(weighted)]

        print(f"Dominant line orientation: {dominant_angle:.1f} degrees (-90..90, north=0)")

    # Show results
    if plot_enabled:
        rgb_cdst = cv.cvtColor(cdst, cv.COLOR_BGR2RGB)
        plt.figure(figsize=(10, 6))
        plt.imshow(rgb_cdst)
        plt.title('Hough lines overlay')
        plt.axis('off')
        plt.show()

    return cdst, dominant_angle


# *****************************************************************************************
# *****************************************************************************************

'''
This is the standart hough transform. The only parameter is the angle resolution.
'''

def hough_std(img, plot_enabled=False):

    #img_gray_w = rgb2gray(img)
    img_gray = util.invert(img)
    print(img_gray.shape)

    # Classic straight-line Hough transform
    # Set a precision of 0.5 degree.
    tested_angles = np.linspace(-np.pi / 2, np.pi / 2, 180, endpoint=False)
    h, theta, d = hough_line(img_gray, theta=tested_angles)

    d_step = 0.5 * np.diff(d).mean()
    bounds = [np.rad2deg(theta[0] - 0.5 * np.diff(theta).mean()),
              np.rad2deg(theta[-1] + 0.5 * np.diff(theta).mean()),
              d[-1] + d_step, d[0] - d_step]

    if plot_enabled:
        fig, axes = plt.subplots(1, 3, figsize=(15, 6))
        ax = axes.ravel()

        ax[0].imshow(img_gray, cmap=cm.gray)
        ax[0].set_title('Input image')
        ax[0].set_axis_off()

        ax[1].imshow(np.log(1 + h), extent=bounds, cmap=cm.gray, aspect=1 / 1.5)
        ax[1].set_title('Hough transform')
        ax[1].set_xlabel('Angles (degrees)')
        ax[1].set_ylabel('Distance (pixels)')
        ax[1].axis('image')

        ax[2].imshow(img_gray, cmap=cm.gray)
        ax[2].set_ylim((img_gray.shape[0], 0))
        ax[2].set_axis_off()
        ax[2].set_title('Detected lines')

        for _, angle, dist in zip(*hough_line_peaks(h, theta, d, 10)):
            (x0, y0) = dist * np.array([np.cos(angle), np.sin(angle)])
            ax[2].axline((x0, y0), slope=np.tan(angle + np.pi/2))

        plt.tight_layout()
        plt.show()

    return 0

# *****************************************************************************************
# *****************************************************************************************
'''
This is the probabilist hough transform. You can select line spacing and line quantities
threshold
'''

def hough_probab(img, plot_enabled=False):

    image = util.invert(img)
    print(image.shape)

    edges = canny(image, 3)
    lines = probabilistic_hough_line(edges, threshold=4, line_length=80,
                                     line_gap=15)

    if plot_enabled:
        # Generating figure 2
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharex=True, sharey=True)
        ax = axes.ravel()

        ax[0].imshow(image, cmap=cm.gray)
        ax[0].set_title('Input image')

        ax[1].imshow(edges, cmap=cm.gray)
        ax[1].set_title('Canny edges')

        ax[2].imshow(edges * 0)
        ax[2].set_title('Probabilistic Hough')

        for line in lines:
            p0, p1 = line
            ax[2].plot((p0[0], p1[0]), (p0[1], p1[1]))
        ax[2].set_xlim((0, image.shape[1]))
        ax[2].set_ylim((image.shape[0], 0))

        for a in ax:
            a.set_axis_off()

        plt.tight_layout()
        plt.show()

    return 0
