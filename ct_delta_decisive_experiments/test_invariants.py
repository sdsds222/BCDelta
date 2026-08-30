import numpy as np

from ct_operators import FastWeightOperator, local_geometry


def update(mode, key, previous_key, value, previous_value):
    operator = FastWeightOperator(mode, 2, 1, 1.0)
    operator.observe(local_geometry(key, previous_key), value, previous_value)
    return operator.state


def main():
    value = np.asarray([0.7])
    previous_value = np.asarray([0.2])
    orthogonal = update(
        "ct_delta", np.asarray([1.0, 0.0]), np.asarray([0.0, 1.0]),
        value, previous_value,
    )
    delta = update(
        "delta_matched", np.asarray([1.0, 0.0]), np.asarray([0.0, 1.0]),
        value, previous_value,
    )
    np.testing.assert_allclose(orthogonal, delta, atol=1e-12)

    duplicate = update(
        "ct_delta", np.asarray([1.0, 0.0]), np.asarray([1.0, 0.0]),
        value, previous_value,
    )
    np.testing.assert_allclose(duplicate, delta, atol=1e-12)
    print("invariants passed")


if __name__ == "__main__":
    main()
