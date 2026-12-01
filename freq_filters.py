import numpy as np


def distance_matrix(shape):
    M, N = shape

    u, v = np.indices((M, N))

    distance = np.sqrt(
        (u - M // 2) ** 2 +
        (v - N // 2) ** 2
    )

    return distance



def ideal_filter(shape, diameter, filter_type="L"):

    if diameter <= 0:
        raise ValueError("Diameter must be positive")

    if filter_type not in ("L", "H"):
        raise ValueError("Invalid filter type")

    distance = distance_matrix(shape)

    radius = diameter / 2

    H = (distance <= radius).astype(np.float64)

    if filter_type == "H":
        H = 1 - H

    return H


def butterworth_filter(shape, diameter, filter_type="L", order=2):

    if diameter <= 0:
        raise ValueError("Diameter must be positive")

    if order < 1:
        raise ValueError("Order must be positive")

    if filter_type not in ("L", "H"):
        raise ValueError("Invalid filter type")

    distance = distance_matrix(shape)

    radius = diameter / 2

    H = 1 / (1 + (distance / radius) ** (2 * order))

    if filter_type == "H":
        H = 1 - H

    return H

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    H_low = ideal_filter((512, 512), 100, "L")
    H_high = ideal_filter((512, 512), 100, "H")

    plt.subplot(1, 2, 1)
    plt.imshow(H_low, cmap="gray", vmin=0, vmax=1)
    plt.title("Ideal Low-Pass")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(H_high, cmap="gray", vmin=0, vmax=1)
    plt.title("Ideal High-Pass")
    plt.axis("off")

    plt.tight_layout()
    plt.show()