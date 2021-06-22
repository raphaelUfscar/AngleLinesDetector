# Criado por: Raphael P Ferreira
# Data: 21/06/2021

from sklearn.decomposition import PCA
import numpy as np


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
