import numpy as np
from PIL import Image

# ---------------------------
coding_img = np.zeros((256, 256), dtype=np.uint8)


coding_img[:128, :128] = 50
coding_img[:128, 128:] = 120
coding_img[128:, :] = 200

Image.fromarray(coding_img).save("coding_redundancy.png")

spatial_img = np.zeros((256, 256), dtype=np.uint8)

# Create many gray levels (smooth variation)
gray_levels = np.linspace(50, 200, 256).astype(np.uint8)

for i in range(256):
    spatial_img[i, :] = gray_levels[i]  # one gray value per line

Image.fromarray(spatial_img).save("spatial_redundancy.png")


base_value = 130  # center
psychovisual_img = np.full((256, 256), base_value, dtype=np.uint8)


noise = np.random.randint(-20, 11, (256, 256))
psychovisual_img = np.clip(psychovisual_img + noise, 120, 140)
psychovisual_img = psychovisual_img.astype(np.uint8)
Image.fromarray(psychovisual_img).save("psychovisual_redundancy.bmp")
