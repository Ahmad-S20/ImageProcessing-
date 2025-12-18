import numpy as np
import cv2 as cv

def beauty_enhancement(frame):
    blur = cv.GaussianBlur(frame,(11,11),0)
    return blur

def edge_detection(frame):
    gray = cv.cvtColor(frame , cv.COLOR_BGR2GRAY)
    edges = cv.Canny(gray , 100 , 200)
    return cv.cvtColor(edges , cv.COLOR_GRAY2BGR)



def image_sharpening(frame):

    kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]] , dtype=np.float32)
    sharpened1 = cv.filter2D(frame , -1 , kernel)
    sharpened2 = cv.filter2D(sharpened1 , -1 , kernel)
    return sharpened2


def pencil_sketch(frame):

    stylized = cv.stylization(frame, sigma_s=150, sigma_r=0.15)

    hsv = cv.cvtColor(stylized, cv.COLOR_BGR2HSV)
    hsv[:,:,1] = np.clip(hsv[:,:,1] * 2, 0, 255)
    hsv[:,:,2] = np.clip(hsv[:,:,2] * 1.1, 0, 255)
    result = cv.cvtColor(hsv.astype(np.uint8), cv.COLOR_HSV2BGR)

    result = cv.detailEnhance(result, sigma_s=5, sigma_r=0.10)
    return result



cap = cv.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        print("Cant receive frame (stream end?). Exiting...")
        break

    frame_beauty = beauty_enhancement(frame)
    cv.imshow('Frame Beauty',frame_beauty)

    Image_Sharpening = image_sharpening(frame_beauty)
    cv.imshow('Image Sharpening' , Image_Sharpening)


    Edge_Detection = edge_detection(frame)
    cv.imshow('Edge Detection' , Edge_Detection)


    Pencil_Sketch = pencil_sketch(frame)
    cv.imshow('Pencil Sketch' , Pencil_Sketch)


    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()