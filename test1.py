import cv2
import matplotlib.pyplot as plt

# Path to your image
image_path = "C:\Daten\Briefmarken\AMPost\AMPost1.png"

# Read the image
# cv2.IMREAD_UNCHANGED: Loads the image as is (including Alpha channel if present)
# cv2.IMREAD_COLOR: Loads the image in BGR format (default, ignores Alpha)
# cv2.IMREAD_GRAYSCALE: Loads the image in grayscale mode
img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)

# Always check if the image was loaded successfully
if img is None:
    print(f"Error: Could not read image from {image_path}. Check the file path.")
else:
    print(f"Image loaded successfully. Shape: {img.shape}")
    # Shape will be (Height, Width, Channels). 
    # Channels is 3 for BGR, 4 for BGRA (with transparency).

    # Detect stamps
    # Convert to grayscale for thresholding
    if img.ndim == 3:
        if img.shape[2] == 4:
            gray = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        else:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
        # Convert to BGR so we can draw colored rectangles
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    # Apply Gaussian Blur
    gray = cv2.GaussianBlur(gray, (5, 5), 0)




    # Threshold (assuming black background)
    _, thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY)

    # erode and dilate
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    thresh = cv2.erode(thresh, kernel, iterations=1)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cropped_images = []
    img_copy = img.copy()

    for cnt in contours:
        if cv2.contourArea(cnt) > 10_000:
            print(f"Contour area: {cv2.contourArea(cnt)}")
           
            x, y, w, h = cv2.boundingRect(cnt)
            cropped_images.append(img_copy[y:y+h, x:x+w])
            color = (0, 255, 0, 255) if (img.ndim == 3 and img.shape[2] == 4) else (0, 255, 0)
            cv2.rectangle(img, (x, y), (x + w, y + h), color, 10)

    print(f"Created {len(cropped_images)} cropped images.")

    
    for img_crop in cropped_images:

        if img_crop.ndim == 3:
            # Convert BGR/BGRA to RGB/RGBA for Matplotlib
            if img_crop.shape[2] == 4:
                img_crop = cv2.cvtColor(img_crop, cv2.COLOR_BGRA2RGBA)
            else:
                img_crop = cv2.cvtColor(img_crop, cv2.COLOR_BGR2RGB)
            plt.imshow(img_crop)
        else:
            plt.imshow(img_crop, cmap='gray')
        plt.show()
