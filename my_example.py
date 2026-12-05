import numpy as np
from compiled_surrogates import surrogate, ReviewPolicy

@surrogate(version="v1", review=ReviewPolicy(
    every=100,
    # learning_curve="True",
))
def expensive(theta):
    return np.sin(theta)

for i in range(500):
    theta = np.pi * 2 * np.random.random()
    expensive(theta)