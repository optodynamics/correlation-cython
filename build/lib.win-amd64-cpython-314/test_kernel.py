import numpy as np
from correlation_kernels import matched_weight_sum

t0 = np.array([0, 1, 2], dtype=np.int64)
t1 = np.array([0, 1, 2], dtype=np.int64)

w0 = np.array([0.5, 1.0, 2.0], dtype=np.float64)
w1 = np.array([0.5, 1.0, 2.0], dtype=np.float64)

result = matched_weight_sum(t0, t1, w0, w1, 1)

# Matches: t0=1 with t1=0, and t0=2 with t1=1.
expected = 1.0 * 0.5 + 2.0 * 1.0

np.testing.assert_allclose(result, expected)
print("Result:", result)