import cv2
import numpy as np
import matplotlib.pyplot as plt
from freq_filters import ideal_filter, butterworth_filter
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

    # Create the Ideal Low-Pass filter
    H = butterworth_filter(F_centered.shape, 100, "L", order=2)
    # Apply the filter
    G = F_centered * H

    # Calculate spectra for visualization
    original_spectrum = log_spectrum(F_centered)
    filtered_spectrum = log_spectrum(G)

    vmax = original_spectrum.max()

    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(original_spectrum, cmap="gray",
               vmin=0, vmax=vmax)
    plt.title("Original Spectrum")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(H, cmap="gray", vmin=0, vmax=1)
    plt.title("Ideal Low-Pass Filter")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(filtered_spectrum, cmap="gray",
               vmin=0, vmax=vmax)
    plt.title("Butterworth Low-Pass Filter")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()        