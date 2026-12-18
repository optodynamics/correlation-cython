from libc.stdint cimport int64_t


def matched_weight_sum(
    const int64_t[::1] t0,
    const int64_t[::1] t1,
    const double[::1] w0,
    const double[::1] w1,
    int64_t tau,
):
    """
    Return sum(w0[i] * w1[j]) over pairs satisfying:

        t0[i] == t1[j] + tau

    Requirements:
    - Times are sorted, unique, and nonnegative.
    - tau is nonnegative.
    - Each weight array has the same length as its time array.
    - Arrays are contiguous; times are int64 and weights are float64.
    """
    cdef Py_ssize_t i = 0
    cdef Py_ssize_t j = 0
    cdef double total = 0.0
    cdef int64_t difference

    if t0.shape[0] != w0.shape[0]:
        raise ValueError("t0 and w0 must have the same length")
    if t1.shape[0] != w1.shape[0]:
        raise ValueError("t1 and w1 must have the same length")
    if tau < 0:
        raise ValueError("tau must be nonnegative")

    while i < t0.shape[0] and j < t1.shape[0]:
        # With nonnegative int64 times, this subtraction cannot overflow.
        difference = t0[i] - t1[j]

        if difference < tau:
            i += 1
        elif difference > tau:
            j += 1
        else:
            total += w0[i] * w1[j]
            i += 1
            j += 1

    return total