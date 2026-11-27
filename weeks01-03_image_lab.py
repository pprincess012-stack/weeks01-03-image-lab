import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path

def _save_montage(images, titles, output_path, cols=3):
    rows = (len(images) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3.5))
    axes = np.array(axes).flatten()
    for ax in axes[len(images):]:
        ax.axis("off")
    for ax, img, title in zip(axes, images, titles):
        if len(img.shape) == 2:
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    return output_path

def inspect_image(image_path: str) -> dict:
    img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    if len(img.shape) == 2:
        height, width = img.shape
        channels = 1
    else:
        height, width, channels = img.shape
    shape = list(img.shape)
    pixel_count = int(width * height)
    estimated_bytes = int(pixel_count * channels)
    color_order = "BGR" if channels == 3 else "GRAY"
    result = {
        "width": int(width),
        "height": int(height),
        "channels": int(channels),
        "shape": shape,
        "pixel_count": pixel_count,
        "estimated_bytes": estimated_bytes,
        "color_order": color_order,
    }
    print(result)
    return result

def create_pixel_views(image_path: str, output_dir: str) -> dict:
    _ensure_dir(output_dir)
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    h, w = img.shape[:2]
    b, g, r = cv2.split(img)
    zeros = np.zeros_like(b)
    red_img = cv2.merge([zeros, zeros, r])
    green_img = cv2.merge([zeros, g, zeros])
    blue_img = cv2.merge([b, zeros, zeros])
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    downsampled = cv2.resize(img, (w // 2, h // 2))
    images = [red_img, green_img, blue_img, gray, downsampled, img]
    titles = ["Red Channel", "Green Channel", "Blue Channel",
              "Grayscale", f"Downsampled {w//2}x{h//2}", "Original"]
    output_path = os.path.join(output_dir, "pixel_views.png")
    _save_montage(images, titles, output_path, cols=3)
    return {
        "original_size": [int(w), int(h)],
        "downsampled_size": [int(w // 2), int(h // 2)],
        "output_path": output_path,
    }

def create_adjustments(
    image_path: str,
    output_dir: str,
    brightness_delta: int = 40,
    contrast_factor: float = 1.5,
    threshold: int = 127,
) -> dict:
    if not 0 <= threshold <= 255:
        raise ValueError("threshold must be in range 0-255")
    _ensure_dir(output_dir)
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    brighter = np.clip(gray.astype(np.int16) + brightness_delta, 0, 255).astype(np.uint8)
    contrasted = np.clip(gray.astype(np.float32) * contrast_factor, 0, 255).astype(np.uint8)
    _, thresh_img = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    images = [gray, brighter, contrasted, thresh_img]
    titles = ["Grayscale Original",
              f"Brighter +{brightness_delta}",
              f"Contrast x{contrast_factor}",
              f"Threshold {threshold}"]
    output_path = os.path.join(output_dir, "adjustments.png")
    _save_montage(images, titles, output_path, cols=2)
    return {
        "brightness_delta": brightness_delta,
        "contrast_factor": contrast_factor,
        "threshold": threshold,
        "output_path": output_path,
    }

def create_blur_and_edges(
    image_path: str,
    output_dir: str,
    kernel_size: int = 5,
) -> dict:
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer")
    _ensure_dir(output_dir)
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.blur(gray, (kernel_size, kernel_size))
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_orig = np.clip(np.sqrt(sobelx**2 + sobely**2), 0, 255).astype(np.uint8)
    sobelx_b = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    sobely_b = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    sobel_blur = np.clip(np.sqrt(sobelx_b**2 + sobely_b**2), 0, 255).astype(np.uint8)
    images = [gray, blurred, sobel_orig, sobel_blur]
    titles = ["Grayscale", f"Mean Blur {kernel_size}x{kernel_size}",
              "Sobel - Original", "Sobel - Blurred"]
    output_path = os.path.join(output_dir, "blur_and_edges.png")
    _save_montage(images, titles, output_path, cols=2)
    return {
        "kernel_size": kernel_size,
        "output_path": output_path,
    }

def run_lab(image_path: str, output_dir: str) -> dict:
    return {
        "task1": inspect_image(image_path),
        "task2": create_pixel_views(image_path, output_dir),
        "task3": create_adjustments(image_path, output_dir),
        "task4": create_blur_and_edges(image_path, output_dir),
    }

def main() -> None: 
    image_path = "IMG_20261127_194527.jpg"
    output_dir = "outputs/"
    _ensure_dir(output_dir)
    results = run_lab(image_path, output_dir)
    print("Lab completed:", results)

if __name__ == "__main__":
    main()
