import cv2
import numpy as np

def preprocess_image(image_path):

    # -------- Step 1: Read image --------
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # -------- Step 2: Threshold (binary image) --------
    _, thresh = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # -------- Step 3: Find contours --------
    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        blank = np.zeros((28,28), dtype=np.uint8)
        model_input = blank.reshape(1,28,28,1).astype(np.float32)
        return model_input, blank

    # -------- Step 4: Get largest contour --------
    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)

    # -------- Step 5: Crop --------
    cropped = thresh[y:y+h, x:x+w]

    # -------- Step 6: Resize (keep aspect ratio) --------
    if h > w:
        new_h = 20
        new_w = int(w * (20 / h))
    else:
        new_w = 20
        new_h = int(h * (20 / w))

    resized = cv2.resize(
        cropped,
        (new_w, new_h),
        interpolation=cv2.INTER_NEAREST
    )

    # -------- Step 7: Place in 28x28 canvas --------
    canvas = np.zeros((28,28), dtype=np.uint8)

    x_offset = (28 - new_w) // 2
    y_offset = (28 - new_h) // 2

    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

    # -------- Step 8: Center using center of mass (VERY IMPORTANT) --------
    coords = np.column_stack(np.where(canvas > 0))

    if coords.size != 0:
        y_center, x_center = coords.mean(axis=0)

        shiftx = int(np.round(canvas.shape[1]/2 - x_center))
        shifty = int(np.round(canvas.shape[0]/2 - y_center))

        M = np.float32([[1, 0, shiftx], [0, 1, shifty]])
        canvas = cv2.warpAffine(canvas, M, (28, 28))

    # -------- Step 9: Thicken strokes (match EMNIST style) --------
    kernel = np.ones((2,2), np.uint8)
    canvas = cv2.dilate(canvas, kernel, iterations=1)

    # -------- Step 10: Normalize --------
    normalized = canvas.astype(np.float32) / 255.0

    # -------- Step 11: Reshape --------
    model_input = normalized.reshape(1,28,28,1)

    return model_input, canvas