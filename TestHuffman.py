import numpy as np
from collections import Counter
import huffman

def calculate_probabilities(image):
    flat = image.flatten()
    frequency = Counter(flat)
    total_pixels = len(flat)
    probabilities = {key: value / total_pixels for key, value in frequency.items()}
    
    return probabilities

def compress_image_huffmanEncode(image):
    flat = image.flatten()
    frequency = Counter(flat)
    codebook = huffman.codebook(frequency.items())
    encoded = ''.join(codebook[pixel] for pixel in flat) 
    return encoded

image = np.array([
    [0, 5, 1, 0, 2, 3, 6, 0, 0, 1],
    [3, 3, 1, 0, 4, 0, 1, 4, 6, 1],
    [2, 1, 1, 3, 0, 7, 5, 1, 2, 0],
    [2, 1, 1, 3, 5, 3, 0, 2, 2, 1],
    [0, 2, 4, 3, 1, 0, 2, 0, 2, 0],
    [2, 2, 3, 0, 0, 1, 0, 2, 0, 1],
    [2, 1, 2, 4, 3, 1, 2, 7, 3, 0],
    [1, 1, 1, 2, 4, 4, 3, 1, 1, 2],
    [5, 2, 2, 3, 1, 1, 5, 3, 3, 6],
    [1, 5, 4, 2, 2, 3, 0, 3, 4, 1]
], dtype=np.uint8)

probabilities = calculate_probabilities(image)
print("Pixel Value Probabilities:")
for value in range(8): 
    prob = probabilities.get(value, 0) 
    print(f"Value {value}: {prob:.4f}")

compressed = compress_image_huffmanEncode(image)

print(f"Original size (in bits): {image.size * 3}")
print(f"Compressed size (in bits): {len(compressed)}")
