import os
import cv2
import numpy as np



def augment(imgs, maxrot, downscale_max, dilation_kernel_max, erosion_kernel_max):
    h, w = np.shape(imgs[0])


    dilate_kernel = np.ones((int(np.random.uniform(1, dilation_kernel_max)),), np.uint8)
    erode_kernel = np.ones((int(np.random.uniform(1, erosion_kernel_max)),), np.uint8)
    downscale_x = np.random.uniform(downscale_max,9)/10
    downscale_y = np.random.uniform(downscale_max,9)/10
    angle = np.random.uniform(-maxrot, maxrot)
    center = (w // 2, h // 2)
    
    scl = 1.0

    new_w = int(w * downscale_x)
    new_h = int(h * downscale_y)
    x = (w - new_w) // 2
    y = (h - new_h) // 2
    if y < 0 or x < 0:
        raise ValueError("Small image is larger than the canvas!")
    

    mat = cv2.getRotationMatrix2D(center, angle, scl)

    for i in range(len(imgs)):
        imgs[i] =cv2.erode(imgs[i], erode_kernel, iterations=1)
        imgs[i] =cv2.dilate(imgs[i], dilate_kernel, iterations=1)
        imgs[i] = cv2.warpAffine(imgs[i], mat, (w, h))
        small = cv2.resize(imgs[i], (new_w, new_h), interpolation=cv2.INTER_AREA)
        imgs[i] =  np.zeros((h, w), dtype=np.uint8)
        imgs[i][y:y+new_h, x:x+new_w] = small
    return imgs





    


def preprocess(img, w =64, h = 64):
    height, width = img.shape[:2]
    print(f"Original image size: {height}x{width}")

    # Black and white conversion
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    #cv2.imshow("B/W Image", img)
    #cv2.waitKey(0)
    #cv2.destroyAllWindows()

    # Threshold
    _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((2,2), np.uint8)

    # Erosion -> Dilation
    img = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)

    #cv2.imshow("Threshold Image", img)
    #cv2.waitKey(0)
    #cv2.destroyAllWindows()

    # Invert
    img = cv2.bitwise_not(img)

    # Resize
    scale = h / height
    w = int(scale * width)
    print(f"Rescaled size: {w}x{h}")
    img = cv2.resize(img, dsize=(w,h))
    return img