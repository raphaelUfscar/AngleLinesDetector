# This Python file uses the following encoding: utf-8
import sys
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np



# **************** TIME CONSTRAINTS *******************************************************


forward_speed_Km_h = 6
forward_speed_m_s = forward_speed_Km_h/3.6

FOV_degree = 70
FOV_rad = (70 * np.pi)/180
overlap = 0.8
uav_height =  np.arange(0, 41, 5)

frame_processing = (2 * (1-overlap) * uav_height * np.tan(FOV_rad/2))/forward_speed_m_s

print(uav_height)
print(frame_processing)

plt.figure(1)
plt.title('UAV height vs. Frame processing')
plt.grid()
plt.xlabel('UAV height [m]')
plt.ylabel('Frame processing [s]')
plt.plot(uav_height, frame_processing)
plt.scatter(uav_height, frame_processing)
plt.annotate("(%i, %0.2f)" % (uav_height[4],frame_processing[4]),
            xy=(uav_height[4], frame_processing[4]),
            xycoords='data',
            xytext=(5, 5),
            textcoords='data',
            arrowprops=dict(arrowstyle="->",connectionstyle="arc3"))
plt.savefig('fps_req.png')


# ********************* WINDOW FILTER ************************************************************

image_original_lenght = 2716
image_original_height = 1524

image_quarter_lenght = image_original_lenght/4
image_quarter_height = image_original_height/4

resolution_horizontal_cm = 100*(uav_height * np.tan(FOV_rad/2))/(image_quarter_lenght/2)
resolution_vertical_cm = 100*(uav_height * np.tan(FOV_rad/2))/(image_quarter_height/2)

print(resolution_horizontal_cm)
print(resolution_vertical_cm)

plt.figure(2)
plt.title('UAV height vs. resolution_horizontal')
plt.grid()
plt.xlabel('UAV height [m]')
plt.ylabel('resolution_horizontal [cm]')
plt.plot(uav_height, resolution_horizontal_cm)
plt.scatter(uav_height, resolution_horizontal_cm)
plt.annotate("(%i, %0.2f)" % (uav_height[4],resolution_horizontal_cm[4]),
            xy=(uav_height[4], resolution_horizontal_cm[4]),
            xycoords='data',
            xytext=(5, 5),
            textcoords='data',
            arrowprops=dict(arrowstyle="->",connectionstyle="arc3"))
plt.savefig('win_size.png')


plt.show()
