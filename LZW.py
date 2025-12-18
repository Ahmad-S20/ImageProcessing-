import numpy as np

def lzw_compress(uncompressed):
    dict_size = 256
    dictionary = {chr(i): i for i in range(dict_size)}
    w = ""
    result = []
    
    for c in uncompressed:
        wc = w + c
        if wc in dictionary:
            w = wc
        else:
            result.append(dictionary[w])  
            dictionary[wc] = dict_size    
            dict_size += 1
            w = c
    
    if w:
        result.append(dictionary[w])
    
    return result

def lzw_decompress(compressed):
    dict_size = 256
    dictionary = {i: chr(i) for i in range(dict_size)}
    w = chr(compressed.pop(0)) 
    result = [w]
    for k in compressed:
        if k in dictionary:
            entry = dictionary[k]
        elif k == dict_size:
            entry = w + w[0]
        result.append(entry)
        
        dictionary[dict_size] = w + entry[0]
        dict_size += 1
        w = entry
    
    return ''.join(result)

def compress_image_LZW(image):
    flat = image.flatten().tolist() 
    string_data = ''.join(chr(pixel) for pixel in flat)  # Convert pixel values to a string
    compressed = lzw_compress(string_data)
    return compressed

def decompress_image_LZW(compressed, original_shape):
    decompressed_string = lzw_decompress(compressed)
    decompressed_flat = [ord(c) for c in decompressed_string] 
    decompressed_image = np.array(decompressed_flat, dtype=np.uint8).reshape(original_shape)
    return decompressed_image