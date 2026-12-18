# cython: language_level=3
"""Correlation kernels for CPython and Pyodide.

Times are nonnegative integer bin indices sharing the same origin. Inputs to
low-level kernels must be sorted, unique, and contiguous. High-level functions
validate inputs and combine repeated bins. Weights are float64.
"""
import numpy as np
cimport cython
from libc.stdint cimport int64_t


@cython.boundscheck(False)
@cython.wraparound(False)
def time_coarsening(const int64_t[::1] t, const double[::1] w):
    cdef Py_ssize_t n = t.shape[0], i, k = 0
    cdef int64_t bin_id
    if n != w.shape[0]:
        raise ValueError('times and weights must have equal length')
    times = np.empty(n, dtype=np.int64)
    weights = np.zeros(n, dtype=np.float64)
    cdef int64_t[::1] ot = times
    cdef double[::1] ow = weights
    if n == 0:
        return times, weights
    ot[0] = t[0] // 2
    for i in range(n):
        bin_id = t[i] // 2
        if bin_id != ot[k]:
            k += 1
            ot[k] = bin_id
        ow[k] += w[i]
    return times[:k + 1].copy(), weights[:k + 1].copy()


@cython.boundscheck(False)
@cython.wraparound(False)
def time_coarsening_all_ch(const double[:, ::1] data):
    cdef Py_ssize_t n = data.shape[0], cols = data.shape[1], i, j, k = 0
    cdef double bin_id
    result = np.zeros((n, cols), dtype=np.float64)
    cdef double[:, ::1] out = result
    if n == 0:
        return result
    if cols < 2:
        raise ValueError('data must contain time and at least one channel')
    out[0, 0] = data[0, 0] // 2
    for i in range(n):
        bin_id = data[i, 0] // 2
        if bin_id != out[k, 0]:
            k += 1
            out[k, 0] = bin_id
        for j in range(1, cols):
            out[k, j] += data[i, j]
    return result[:k + 1].copy()


def generate_list_of_tau_values(taumax, accuracy, min_step, logtau):
    """Integer bin lags, including zero; linear spacing uses the initial bin width."""
    if not np.isfinite(taumax) or taumax < 0:
        raise ValueError('taumax must be finite and nonnegative')
    if not isinstance(accuracy, (int, np.integer)) or accuracy <= 0:
        raise ValueError('accuracy must be a positive integer')
    if not isinstance(min_step, (int, np.integer)) or not 0 <= min_step <= 52:
        raise ValueError('min_step must be an integer between 0 and 52')
    if taumax >= 2**53:
        raise ValueError('taumax must be less than 2**53')
    step = 1 << min_step
    if not logtau:
        return np.arange(0, int(taumax) + 1, step, dtype=np.int64)
    tau = [0]
    t = 0
    while True:
        for _ in range(accuracy):
            next_t = ((t + step) // step) * step
            if next_t > taumax:
                return np.asarray(tau, dtype=np.int64)
            t = next_t
            tau.append(t)
        step *= 2


@cython.boundscheck(False)
@cython.wraparound(False)
def atimes_2_corr_single(const int64_t[::1] t0, const int64_t[::1] t1,
                         const double[::1] w0, const double[::1] w1,
                         int64_t tau, int64_t c):
    cdef Py_ssize_t i = 0, j = 0, n0 = t0.shape[0], n1 = t1.shape[0]
    cdef int64_t difference
    cdef double T, product = 0, s0 = 0, s1 = 0, g
    if n0 != w0.shape[0] or n1 != w1.shape[0]:
        raise ValueError('times and weights must have equal length')
    if tau < 0 or c <= 0:
        raise ValueError('tau must be nonnegative and c positive')
    if n0 == 0 or n1 == 0:
        return 0.0
    T = (<double>t0[n0-1] - <double>t0[0] - <double>tau + 1.0) * c
    if T <= 0:
        return 0.0
    while i < n0 and j < n1:
        difference = t0[i] - t1[j]
        if difference < tau:
            i += 1
        elif difference > tau:
            j += 1
        else:
            product += w0[i] * w1[j]
            i += 1
            j += 1
    for i in range(n0):
        if t0[i] >= tau:
            s0 += w0[i]
    for j in range(n1):
        if t0[n0-1] - t1[j] >= tau:
            s1 += w1[j]
    if s0 == 0 or s1 == 0:
        return 0.0
    g = (product / T / c) / (s0 / T) / (s1 / T) - 1.0
    return g


@cython.boundscheck(False)
@cython.wraparound(False)
def all_crosscorr_at_tau(const double[:, ::1] data, int64_t tau):
    cdef Py_ssize_t n = data.shape[0], channels = data.shape[1] - 1
    cdef Py_ssize_t late = 0, early = 0, row, i, j
    cdef double T, delta, norm
    if channels < 1:
        raise ValueError('data must contain time and at least one channel')
    if tau < 0:
        raise ValueError('tau must be nonnegative')
    result = np.zeros((channels, channels), dtype=np.float64)
    sums0 = np.zeros(channels, dtype=np.float64)
    sums1 = np.zeros(channels, dtype=np.float64)
    cdef double[:, ::1] g = result
    cdef double[::1] s0 = sums0
    cdef double[::1] s1 = sums1
    if n == 0:
        return result
    T = data[n-1, 0] - data[0, 0] - tau + 1
    if T <= 0:
        return result
    while late < n and early < n:
        delta = data[late, 0] - data[early, 0]
        if delta < tau:
            late += 1
        elif delta > tau:
            early += 1
        else:
            for i in range(channels):
                for j in range(channels):
                    g[i, j] += data[late, i+1] * data[early, j+1]
            late += 1
            early += 1
    for row in range(n):
        for i in range(channels):
            if data[row, 0] >= tau:
                s0[i] += data[row, i+1]
            if data[row, 0] <= data[n-1, 0] - tau:
                s1[i] += data[row, i+1]
    for i in range(channels):
        for j in range(channels):
            norm = (s0[i] / T) * (s1[j] / T)
            if norm != 0:
                g[i, j] = g[i, j] / T / norm - 1
            else:
                g[i, j] = -1
    return result


def _prepare_stream(t, w):
    t = np.floor(np.asarray(t))
    w = np.asarray(w, dtype=np.float64)
    if t.ndim != 1 or t.size == 0 or not np.issubdtype(t.dtype, np.number):
        raise ValueError('times must be a nonempty numeric 1D array')
    if not np.all(np.isfinite(t)) or np.any(t < 0) or np.any(t >= 2**53):
        raise ValueError('times must be finite, nonnegative, and below 2**53')
    if np.any(t != np.floor(t)) or np.any(t[1:] < t[:-1]):
        raise ValueError('times must be sorted integer bin indices')
    if w.ndim != 1 or not np.all(np.isfinite(w)):
        raise ValueError('weights must be a finite 1D array')
    if w.size == 1:
        w = np.ones(t.size, dtype=np.float64)
    elif w.size != t.size:
        raise ValueError('weights must have one entry per time')
    t = np.asarray(t, dtype=np.int64)
    starts = np.r_[0, np.flatnonzero(t[1:] != t[:-1]) + 1]
    return np.ascontiguousarray(t[starts]), np.ascontiguousarray(np.add.reduceat(w, starts))


def _max_tau(taumax, duration, macroTime):
    if not np.isfinite(macroTime) or macroTime <= 0:
        raise ValueError('macroTime must be finite and positive')
    if isinstance(taumax, str):
        if taumax != 'auto':
            raise ValueError('taumax must be numeric or auto')
        return duration / 10.0
    return float(taumax) / macroTime


def atimes_2_corr(t0, t1, w0, w1, macroTime, accuracy=50, taumax='auto',
                  perform_coarsening=True, logtau=True, min_step=10):
    t0, w0 = _prepare_stream(t0, w0)
    t1, w1 = _prepare_stream(t1, w1)
    tau = generate_list_of_tau_values(_max_tau(taumax, t0[-1], macroTime), accuracy, min_step, logtau)
    c = 1
    for _ in range(min_step):
        t0, w0 = time_coarsening(t0, w0)
        t1, w1 = time_coarsening(t1, w1)
        c *= 2
    g = np.empty(len(tau), dtype=np.float64)
    for i, t in enumerate(tau):
        if int(t) % c:
            raise ValueError('lag is not aligned with the current bin width')
        g[i] = atimes_2_corr_single(t0, t1, w0, w1, int(t) // c, c)
        if perform_coarsening and logtau and i and i % accuracy == 0:
            t0, w0 = time_coarsening(t0, w0)
            t1, w1 = time_coarsening(t1, w1)
            c *= 2
    return np.column_stack((tau * macroTime, g))


def atimes_2_all_crosscorr(data, macroTime, accuracy=50, taumax='auto',
                           perform_coarsening=True, logtau=True, min_step=0):
    data = np.asarray(data, dtype=np.float64)
    if data.ndim != 2 or not data.shape[0] or data.shape[1] < 2:
        raise ValueError('data must be nonempty with time and channel columns')
    if not np.all(np.isfinite(data)):
        raise ValueError('data must be finite')
    times = np.floor(data[:, 0])
    if np.any(times < 0) or np.any(times >= 2**53):
        raise ValueError('times must be integer bins between 0 and 2**53')
    if np.any(times[1:] < times[:-1]):
        raise ValueError('times must be sorted')
    starts = np.r_[0, np.flatnonzero(times[1:] != times[:-1]) + 1]
    merged = np.empty((len(starts), data.shape[1]), dtype=np.float64)
    merged[:, 0] = times[starts] - times[0]
    merged[:, 1:] = np.add.reduceat(data[:, 1:], starts, axis=0)
    data = np.ascontiguousarray(merged)
    tau = generate_list_of_tau_values(_max_tau(taumax, data[-1, 0], macroTime), accuracy, min_step, logtau)
    c = 1
    for _ in range(min_step):
        data = time_coarsening_all_ch(data)
        c *= 2
    g = np.empty((data.shape[1]-1, data.shape[1]-1, len(tau)), dtype=np.float64)
    for i, t in enumerate(tau):
        if int(t) % c:
            raise ValueError('lag is not aligned with the current bin width')
        g[:, :, i] = all_crosscorr_at_tau(data, int(t) // c)
        if perform_coarsening and logtau and i and i % accuracy == 0:
            data = time_coarsening_all_ch(data)
            c *= 2
    return tau * macroTime, g


@cython.boundscheck(False)
@cython.wraparound(False)
def matched_weight_sum(const int64_t[::1] t0, const int64_t[::1] t1,
                       const double[::1] w0, const double[::1] w1,
                       int64_t tau):
    """Sum products at matching bins; inputs must be sorted, unique and nonnegative."""
    cdef Py_ssize_t i = 0, j = 0
    cdef int64_t difference
    cdef double total = 0.0
    if t0.shape[0] != w0.shape[0] or t1.shape[0] != w1.shape[0]:
        raise ValueError('times and weights must have equal length')
    if tau < 0:
        raise ValueError('tau must be nonnegative')
    while i < t0.shape[0] and j < t1.shape[0]:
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
