import numpy as np
import cv2 as cv
from collections import Counter
from scipy.stats import entropy
import LZW
image = np.array([
    [39, 39, 126, 126],
    [39, 39, 126, 126],
    [39, 39, 126, 126],
    [39, 39, 126, 126],

    
], dtype=np.uint8)

compressed = LZW.compress_image_LZW(image)
decompressed = LZW.decompress_image_LZW(compressed, image.shape)
print(compressed)
print(decompressed)
