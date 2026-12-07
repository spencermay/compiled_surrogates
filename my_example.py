import numpy as np
from compiled_surrogates import surrogate, ReviewPolicy
import time

@surrogate(version="v1", review=ReviewPolicy(
    every=100,
    # learning_curve="True",
))
def expensive(theta):
    time.sleep(0.003)
    return np.sin(theta)+theta+np.sin(50*theta)

for i in range(500):
    theta = np.pi * 2 * np.random.random()
    expensive(theta)