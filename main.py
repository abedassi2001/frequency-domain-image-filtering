import cv2
import numpy as np
import matplotlib.pyplot as plt
from fourier import fft2, pad_image
from fourier import (
    fft2,
    pad_image,
    center_spectrum,
    log_spectrum
)
def load_image(path):
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError(path)

    return image.astype(np.float64)


def display_image(image, title):
    plt.imshow(image, cmap="gray", vmin=0, vmax=255)
    plt.title(title)
    plt.axis("off")
    plt.show()








def main():
    image = load_image("img.jpg")

    padded_image = pad_image(image)

    F = fft2(padded_image)

    F_centered = center_spectrum(F)

    spectrum = log_spectrum(F_centered)

    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.imshow(image, cmap="gray", vmin=0, vmax=255)
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(spectrum, cmap="gray")
    plt.title("Power Spectrum (Log Scale)")
    plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()        