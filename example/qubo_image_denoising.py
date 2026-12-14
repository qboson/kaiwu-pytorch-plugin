"""Restore a small binary image with KPP's local QUBO solver."""

import numpy as np

from kaiwu.torch_plugin.optimization.qubo import solve_qubo


def denoising_qubo(observed, smoothness):
    """Return Q, b and the constant in 0.5 * x @ Q @ x + b @ x + constant."""
    observed = np.asarray(observed)
    if observed.ndim != 2 or observed.size == 0:
        raise ValueError("observed must be a nonempty two-dimensional image")
    if not np.all((observed == 0) | (observed == 1)):
        raise ValueError("observed must contain only 0 and 1")
    if not np.isfinite(smoothness) or smoothness < 0:
        raise ValueError("smoothness must be finite and nonnegative")

    # |x - y| = y + (1 - 2*y)*x for a binary observation y.
    linear = 1.0 - 2.0 * observed.ravel()
    constant = int(np.count_nonzero(observed))
    pixels = np.arange(observed.size).reshape(observed.shape)
    quadratic = np.zeros((observed.size, observed.size))
    # Visit each horizontal and vertical edge once, stopping at the image border.
    for first, second in (
        (pixels[:, :-1], pixels[:, 1:]),
        (pixels[:-1, :], pixels[1:, :]),
    ):
        # |x_i - x_j| = x_i + x_j - 2*x_i*x_j. KPP halves x @ Q @ x.
        linear[first] += smoothness
        linear[second] += smoothness
        quadratic[first, second] = -2.0 * smoothness
        quadratic[second, first] = -2.0 * smoothness
    return quadratic, linear, constant


def denoise(observed, smoothness):
    """Start local search from the noisy image and return the restored pixels."""
    observed = np.asarray(observed)
    quadratic, linear, _ = denoising_qubo(observed, smoothness)
    solution = solve_qubo(quadratic, linear, observed.ravel(), solver="local_search")
    return solution.reshape(observed.shape)


def pixel_cost(image, observed, smoothness):
    """Count changed pixels and disagreeing four-neighbor pairs directly."""
    changed = np.count_nonzero(image != observed)
    horizontal = np.count_nonzero(image[:, 1:] != image[:, :-1])
    vertical = np.count_nonzero(image[1:, :] != image[:-1, :])
    return changed + smoothness * (horizontal + vertical)


def main():
    """Flip two pixels in a synthetic image with a straight edge and restore it."""
    reference = np.zeros((5, 8), dtype=np.uint8)
    reference[:, 4:] = 1
    observed = reference.copy()
    observed[2, 1] = 1
    observed[2, 6] = 0

    smoothness = 0.75
    restored = denoise(observed, smoothness)
    for label, image in (("Observed", observed), ("Restored", restored)):
        print(label)
        for row in image:
            print("".join("#" if pixel else "." for pixel in row))
        print(f"Pixel cost: {pixel_cost(image, observed, smoothness):.2f}")
        print(f"Errors against the clean reference: {np.count_nonzero(image != reference)}")


if __name__ == "__main__":
    main()
