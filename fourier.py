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



if __name__ == "__main__":
    signal = [1, 2, 3, 4]

    result = fft(signal)

    print(result)