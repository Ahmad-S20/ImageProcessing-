import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter
import huffman 
from scipy.stats import entropy
import LZW



"""   --------------------------------------------- Calculations ---------------------------------------------  """
def rescale_frame(frame,scale=1.0):
    width = int(frame.shape[1] * scale)
    height = int(frame.shape[0] * scale)
    dimensions = (width,height)
    return cv.resize(frame,dimensions,interpolation=cv.INTER_AREA)

def calculate_metrics(image, compressed_im,result):
    original_size = image.size
    compressed_size = len(compressed_im)
    if(result == "coding"):
        compressed_size /=8
    compression_ratio = original_size / compressed_size
    redundancy_ratio = (1 - (1 /  compression_ratio ) ) *100
    return compression_ratio, redundancy_ratio

def count_gray_levels(image):
    hist = cv.calcHist([image], [0], None, [256], [0, 256]).flatten()
    non_zero_levels = np.sum(hist > 0)
    return int(non_zero_levels)

def compute_histogram(img):
    hist = cv.calcHist([img],[0],None,[256],[0,256]).flatten()
    probs = hist / hist.sum()
    return probs

def calculate_entropy(image):
    probs = compute_histogram(image)
    return entropy(probs, base=2)

def second_entropy(image):
    pairs = []
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            if(j == image.shape[1]-1):
                pair = (image[i, j], image[i, 0])
            else:
                pair = (image[i, j], image[i, j + 1]) 
            pairs.append(pair)
    pair_counts = Counter(pairs)
    total = len(pairs)
    probs = [count / total for count in pair_counts.values()]
    return entropy(probs, base=2)/2


"""   --------------------------------------------- coding redundancy ---------------------------------------------  """

def detect_coding_redundancy(image, threshold=10):
    numberGrayLeves = count_gray_levels(image)
    print("Number of gray levels: ",numberGrayLeves)
    entropy = calculate_entropy(image)
    return numberGrayLeves < threshold or entropy < 1.5
        
    
def compress_image_huffmanEncode(image):
    flat = image.flatten()
    frequency = Counter(flat)
    codebook = huffman.codebook(frequency.items())
    encoded = ''.join(codebook[pixel] for pixel in flat) #eplacing each pixel value with its corresponding binary code from the
    return encoded


"""   --------------------------------------------- spatial redundancy ---------------------------------------------  """

def detect_spatial_redundancy(image , threshold=3):
    firstOrder = calculate_entropy(image)
    secondOrder = second_entropy(image)
    print("firstOrder" , firstOrder)
    print("secondOrder", secondOrder)
    return (firstOrder - secondOrder ) > threshold

def compress_image_LZW(image):
    return LZW.compress_image_LZW(image)

def decompress_image_LZW(compressed,orginal):
    return LZW.decompress_image_LZW(compressed,orginal)


"""   --------------------------------------------- Psychovisual redundancy ---------------------------------------------  """

def detect_Psychovisual_redundancy(image,threshold=3.5):
    entropy = calculate_entropy(image)
    return entropy>threshold

def compress_image_jpeg(image,quality=90):
    encode_param = [int(cv.IMWRITE_JPEG_QUALITY), quality]
    result, enc_img = cv.imencode(".jpg", image, encode_param)
    if result:
        return enc_img
    else:
        raise ValueError("Error in JPEG compression")

def decompress_image_jpeg(encoded_image):
    return cv.imdecode(encoded_image, cv.IMREAD_COLOR)

"""   --------------------------------------------- Detect redundancy ---------------------------------------------  """

def detect_redundancy(image):
    coding_redundancy = detect_coding_redundancy(image)
    spatial_redundancy = detect_spatial_redundancy(image)
    Psychovisual_redundancy = detect_Psychovisual_redundancy(image)
    if  coding_redundancy:
        return "coding"
    elif spatial_redundancy:
        return "spatial"
    elif Psychovisual_redundancy:
        return "Psychovisual"
    else:
        return "Psychovisual"

"""   --------------------------------------------- Main ---------------------------------------------  """
if __name__ == "__main__":
    img = cv.imread("Photos/coding_redundancy.png", cv.IMREAD_GRAYSCALE)
    #img = cv.imread("Photos/spatial_redundancy.png", cv.IMREAD_GRAYSCALE)
    #img = cv.imread("Photos/psychovisual_redundancy.bmp", cv.IMREAD_GRAYSCALE)

    result =  detect_redundancy(img)
    compressed = {}
    if result == "coding":
        compressed = compress_image_huffmanEncode(img)
    elif result == "spatial":
        compressed = compress_image_LZW(img)
    elif result == "Psychovisual":
        compressed = compress_image_jpeg(img)
    compressionRatio,redundancyRatio = calculate_metrics(img,compressed,result)

    print(f"Original Size: {img.size} bytes")
    print(f"Compressed Size: {len(compressed)} bytes")
    print(f"Redundancy Percentage: {redundancyRatio}%")
    print(f"Compression Ratio: {compressionRatio}")
    print(f"Compression Type: {result}")
    #decompressed = decompress_image_jpeg(compressed)
    cv.imshow("Original Gray Image", img)
    #cv.imshow("decompressed Gray Image", decompressed)
    cv.waitKey(0)


