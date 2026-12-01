import numpy as np


def fft(signal):
    signal = np.asarray(signal, dtype=np.complex128)
    N = len(signal)

    if N == 0 or N & (N - 1):
        raise ValueError("Signal length must be a power of 2")

    if N == 1:
        return signal

    even = fft(signal[::2])
    odd = fft(signal[1::2])

    W = np.exp(-2j * np.pi * np.arange(N // 2) / N)

    first_half = even + W * odd
    second_half = even - W * odd

    return np.concatenate((first_half, second_half))

def fft2(image):
    M, N = image.shape

    result = np.zeros((M, N), dtype=np.complex128)

    # Apply FFT to each row
    for x in range(M):
        result[x, :] = fft(image[x, :])

    # Apply FFT to each column
    for y in range(N):
        result[:, y] = fft(result[:, y])

    return result

def power_spectrum(F):
    return np.abs(F) ** 2

def center_spectrum(F):
    M, N = F.shape

    return np.roll(
        F,
        shift=(M // 2, N // 2),
        axis=(0, 1)
    )

def log_spectrum(F):
    power = power_spectrum(F)

    return np.log1p(power)
def next_power_of_two(n):
    power = 1

    while power < n:
        power *= 2

    return power


def pad_image(image):
    M, N = image.shape

    P = next_power_of_two(M)
    Q = next_power_of_two(N)

    padded = np.zeros((P, Q), dtype=image.dtype)

    padded[:M, :N] = image

    return padded

if __name__ == "__main__":
    image = np.array([
        [1, 2],
        [3, 4]
    ])

    print(fft2(image))




