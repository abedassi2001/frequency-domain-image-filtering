import cv2
import numpy as np
import matplotlib.pyplot as plt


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

    print("Shape:", image.shape)
    print("Data type:", image.dtype)

    display_image(image, "Original Image")


if __name__ == "__main__":
    main()        