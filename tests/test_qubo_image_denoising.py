"""Check the pixel objective independently of the QUBO solver."""

from itertools import product

import numpy as np
import pytest

from example.qubo_image_denoising import denoise, denoising_qubo, pixel_cost


@pytest.mark.parametrize("shape", [(1, 1), (1, 3), (3, 1), (2, 3)])
def test_qubo_matches_pixel_objective_for_every_image(shape):
    size = shape[0] * shape[1]
    states = [np.array(bits, dtype=np.uint8) for bits in product((0, 1), repeat=size)]
    for noisy_bits in states:
        observed = noisy_bits.reshape(shape)
        quadratic, linear, constant = denoising_qubo(observed, 0.75)
        for state in states:
            energy = 0.5 * state @ quadratic @ state + linear @ state + constant
            assert energy == pixel_cost(state.reshape(shape), observed, 0.75)


def test_solver_removes_isolated_noise_and_keeps_the_edge():
    clean = np.tile([0, 0, 0, 0, 1, 1, 1, 1], (5, 1))
    observed = clean.copy()
    observed[2, 1] = 1
    observed[2, 6] = 0
    restored = denoise(observed, 0.75)
    np.testing.assert_array_equal(restored, clean)
    assert pixel_cost(observed, observed, 0.75) == 9.75
    assert pixel_cost(restored, observed, 0.75) == 5.75


def test_zero_smoothness_reproduces_input():
    observed = np.array([[1, 0, 1], [0, 1, 0]], dtype=np.uint8)
    np.testing.assert_array_equal(denoise(observed, 0), observed)


@pytest.mark.parametrize("image", [[], np.empty((2, 0)), [[0, 2]], [[0.5]]])
def test_rejects_invalid_image(image):
    with pytest.raises(ValueError, match="observed"):
        denoising_qubo(image, 1.0)


@pytest.mark.parametrize("smoothness", [-1, np.inf, np.nan])
def test_rejects_invalid_smoothness(smoothness):
    with pytest.raises(ValueError, match="smoothness"):
        denoising_qubo([[0]], smoothness)
