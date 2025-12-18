import numpy as np
import compression

image = np.array([
    [21, 21, 21, 95, 169, 243, 243, 243],
    [21, 21, 21, 95, 169, 243, 243, 243],
    [21, 21, 21, 95, 169, 243, 243, 243],
    [21, 21, 21, 95, 169, 243, 243, 243]
], dtype=np.uint8)


image_entropy = compression.calculate_entropy(image)
pair_entropy = compression.second_entropy(image)

print(f"Image Entropy: {image_entropy}")
print(f"Second-order Entropy: {pair_entropy}")
