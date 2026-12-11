"""
seismic-noise-attenuation
=========================
A comprehensive Python library for seismic noise attenuation.

Implements classical and modern noise suppression algorithms:
  - F-K (frequency-wavenumber) filtering
  - SVD (singular value decomposition) filtering
  - FX deconvolution
  - Median filtering
  - Bandpass filtering
  - Radon transform demultiple
  - Notch filtering
  - Adaptive subtraction

Author: Senior Geophysicist
License: Proprietary. See LICENSE.
"""

import numpy as np
from scipy import signal
from scipy.fft import fft2, ifft2, fftshift, ifftshift, rfft, irfft
from typing import Optional, Tuple, Union


# ======================================================================
# F-K (Frequency-Wavenumber) Filtering
# ======================================================================

def fk_filter(data: np.ndarray, dt: float, dx: float,
              v_min: Optional[float] = None,
              v_max: Optional[float] = None,
              reject: bool = False,
              taper_width: float = 0.1) -> np.ndarray:
    """
    Apply F-K (frequency-wavenumber) velocity filter to a seismic gather.

    Passes energy with apparent velocities in [v_min, v_max] (m/s or ft/s).
    Used to separate signal from coherent linear noise (ground roll, etc.).

    Parameters
    ----------
    data : np.ndarray, shape (n_traces, ns)
        Input seismic gather (common-shot, common-offset, or stack section).
    dt : float
        Sample interval in seconds.
    dx : float
        Trace spacing in meters.
    v_min : float, optional
        Minimum apparent velocity to pass (set None for no lower limit).
    v_max : float, optional
        Maximum apparent velocity to pass (set None for no upper limit).
    reject : bool
        If True, reject the velocity band instead of passing it.
    taper_width : float
        Fractional width of the cosine taper on velocity band edges [0–1].

    Returns
    -------
    np.ndarray, same shape as data
        Filtered seismic gather.

    Examples
    --------
    >>> # Remove ground roll (low velocity, < 700 m/s)
    >>> clean = fk_filter(shot, dt=0.002, dx=25.0, v_max=700.0, reject=True)
    >>> # Pass reflection energy (1500–5000 m/s)
    >>> pass_band = fk_filter(gather, dt=0.002, dx=25.0, v_min=1500, v_max=5000)
    """
    nt, nx = data.shape
    # Zero-pad to next power of two for efficiency
    nfft_t = next_pow2(nt)
    nfft_x = next_pow2(nx)

    # Forward F-K transform
    FK = fft2(data, s=(nfft_t, nfft_x))
    FK = fftshift(FK)

    # Build frequency and wavenumber axes
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft_t, d=dt))   # Hz
    kx    = np.fft.fftshift(np.fft.fftfreq(nfft_x, d=dx))   # 1/m

    F, K = np.meshgrid(freqs, kx, indexing="ij")

    # Apparent velocity: v = f / k (avoid division by zero)
    with np.errstate(divide="ignore", invalid="ignore"):
        v_app = np.abs(np.where(K != 0, F / K, np.inf))

    # Build mask
    mask = np.ones((nfft_t, nfft_x), dtype=np.float32)

    if v_min is not None and v_max is not None:
        band = (v_app >= v_min) & (v_app <= v_max)
    elif v_min is not None:
        band = v_app >= v_min
    elif v_max is not None:
        band = v_app <= v_max
    else:
        band = np.ones_like(mask, dtype=bool)

    if reject:
        band = ~band

    # Apply cosine taper at band edges
    if taper_width > 0 and v_min is not None and v_max is not None:
        dv = (v_max - v_min) * taper_width
        # Lower taper
        lower_edge = (v_app >= v_min) & (v_app <= v_min + dv)
        taper_low  = 0.5 * (1 - np.cos(np.pi * (v_app - v_min) / dv))
        # Upper taper
        upper_edge = (v_app >= v_max - dv) & (v_app <= v_max)
        taper_high = 0.5 * (1 + np.cos(np.pi * (v_app - (v_max - dv)) / dv))
        mask = np.where(lower_edge, taper_low, mask).astype(np.float32)
        mask = np.where(upper_edge, taper_high, mask).astype(np.float32)

    mask = np.where(band, mask, 0.0 if not reject else 1.0)
    if reject:
        mask = np.where(band, 0.0, mask)

    # Apply mask in F-K domain and inverse transform
    FK_filtered = FK * mask
    FK_filtered = ifftshift(FK_filtered)
    filtered = np.real(ifft2(FK_filtered))[:nt, :nx]

    return filtered.astype(np.float32)


# ======================================================================
# SVD (Singular Value Decomposition) Filtering
# ======================================================================

def svd_filter(data: np.ndarray, n_singular: int = 1,
               mode: str = "pass") -> np.ndarray:
    """
    SVD-based coherent noise attenuation or signal enhancement.

    Decomposes the gather into singular vectors and reconstructs
    using only the specified number of dominant components.
    High-rank SVs correspond to coherent signal; low-rank to noise.

    Parameters
    ----------
    data : np.ndarray, shape (n_traces, ns)
        Input seismic gather.
    n_singular : int
        Number of singular values/vectors to use.
    mode : str
        'pass'   — keep the n_singular most dominant components (signal)
        'reject' — remove the n_singular most dominant components (noise removal)

    Returns
    -------
    np.ndarray, same shape as data
        Reconstructed gather.

    Examples
    --------
    >>> # Remove the dominant coherent noise component
    >>> clean = svd_filter(gather, n_singular=2, mode='reject')
    >>> # Keep only primary signal
    >>> signal = svd_filter(gather, n_singular=3, mode='pass')
    """
    U, s, Vt = np.linalg.svd(data, full_matrices=False)

    if mode == "pass":
        s_filtered = np.zeros_like(s)
        k = min(n_singular, len(s))
        s_filtered[:k] = s[:k]
    elif mode == "reject":
        s_filtered = s.copy()
        k = min(n_singular, len(s))
        s_filtered[:k] = 0.0
    else:
        raise ValueError(f"mode must be 'pass' or 'reject', got '{mode}'")

    S_mat = np.diag(s_filtered)
    reconstructed = U @ S_mat @ Vt
    return reconstructed.astype(np.float32)


def adaptive_svd_filter(data: np.ndarray,
                         energy_fraction: float = 0.95) -> np.ndarray:
    """
    Adaptive SVD filter that automatically determines the number of
    components to keep based on cumulative energy fraction.

    Parameters
    ----------
    data : np.ndarray, shape (n_traces, ns)
        Input seismic gather.
    energy_fraction : float
        Fraction of total energy to retain (0–1). Default 0.95 = 95%.

    Returns
    -------
    np.ndarray
        Filtered gather.
    """
    U, s, Vt = np.linalg.svd(data, full_matrices=False)
    cumulative_energy = np.cumsum(s ** 2) / np.sum(s ** 2)
    n_keep = int(np.searchsorted(cumulative_energy, energy_fraction) + 1)
    s_filtered = np.zeros_like(s)
    s_filtered[:n_keep] = s[:n_keep]
    return (U @ np.diag(s_filtered) @ Vt).astype(np.float32)


# ======================================================================
# FX Deconvolution
# ======================================================================

def fx_decon(data: np.ndarray, dt: float,
             f_low: float = 5.0, f_high: float = 120.0,
             window_length: int = 10,
             overlap: float = 0.5) -> np.ndarray:
    """
    FX (frequency-space) deconvolution for random noise attenuation.

    For each frequency slice, fits a multi-channel Wiener (autoregressive)
    prediction filter along the spatial axis to predict coherent signal.
    Incoherent random noise that cannot be predicted is attenuated.

    Parameters
    ----------
    data : np.ndarray, shape (n_traces, ns)
        Input seismic section or gather.
    dt : float
        Sample interval in seconds.
    f_low : float
        Lower frequency limit for processing (Hz).
    f_high : float
        Upper frequency limit for processing (Hz).
    window_length : int
        Number of traces in the prediction filter (spatial).
    overlap : float
        Fractional overlap between prediction windows [0–1).

    Returns
    -------
    np.ndarray, same shape as data
        Noise-attenuated output.

    Notes
    -----
    Based on the Canales (1984) FX deconvolution algorithm.
    Works best on flat or gently dipping reflections. May cause
    artefacts on steeply dipping events.
    """
    nt, nx = data.shape

    # Forward FFT along time axis
    DATA_F = rfft(data, n=nt, axis=1)  # shape: (nx, nf_pos)
    DATA_F = DATA_F.T  # shape: (nf_pos, nx)

    freqs = np.fft.rfftfreq(nt, d=dt)
    nf = len(freqs)

    output_F = np.zeros_like(DATA_F)

    # Indices of frequencies to process
    f_indices = np.where((freqs >= f_low) & (freqs <= f_high))[0]

    step = max(1, int(window_length * (1 - overlap)))

    for fi in f_indices:
        freq_slice = DATA_F[fi, :]  # complex vector, length nx
        output_F[fi, :] = _fx_predict(freq_slice, window_length, step)

    # Keep other frequencies unchanged
    outside = np.where((freqs < f_low) | (freqs > f_high))[0]
    output_F[outside, :] = DATA_F[outside, :]

    # Inverse FFT
    result = irfft(output_F.T, n=nt, axis=1)
    return result.astype(np.float32)


def _fx_predict(freq_slice: np.ndarray, nw: int, step: int) -> np.ndarray:
    """
    Fit and apply a linear prediction filter to a single frequency slice.
    Internal helper for fx_decon.
    """
    nx = len(freq_slice)
    output = np.zeros(nx, dtype=complex)
    counts = np.zeros(nx, dtype=float)

    for start in range(0, nx - nw + 1, step):
        end = start + nw
        win = freq_slice[start:end]

        # Build autocorrelation matrix
        R = np.zeros((nw - 1, nw - 1), dtype=complex)
        r = np.zeros(nw - 1, dtype=complex)

        for i in range(nw - 1):
            for j in range(nw - 1):
                lag = abs(i - j)
                if lag < nw:
                    R[i, j] = np.dot(win[:-1], np.conj(np.roll(win[:-1], lag)))
            r[i] = np.dot(win[1:], np.conj(win[:-lag - 1]))

        try:
            filt = np.linalg.solve(R + 1e-10 * np.eye(nw - 1), r)
            predicted = np.convolve(win[:-1], filt[::-1], mode="valid")
            n_pred = len(predicted)
            output[start + nw - n_pred:end] += predicted
            counts[start + nw - n_pred:end] += 1
        except np.linalg.LinAlgError:
            output[start:end] += win
            counts[start:end] += 1

    counts = np.where(counts == 0, 1, counts)
    return output / counts


# ======================================================================
# Median Filtering
# ======================================================================

def median_filter_traces(data: np.ndarray,
                          window_traces: int = 5) -> np.ndarray:
    """
    Apply a median filter along the spatial (trace) axis at each time sample.

    Effective for attenuating random spike noise while preserving
    coherent reflections.

    Parameters
    ----------
    data : np.ndarray, shape (n_traces, ns)
        Input gather or section.
    window_traces : int
        Number of neighbouring traces in the median window (must be odd).

    Returns
    -------
    np.ndarray, same shape as data
        Filtered data.
    """
    if window_traces % 2 == 0:
        window_traces += 1  # Ensure odd

    from scipy.ndimage import median_filter as scipy_median
    # Apply along trace axis (axis 0) for each time sample
    filtered = scipy_median(data, size=(window_traces, 1))
    return filtered.astype(np.float32)


def median_filter_2d(data: np.ndarray,
                      window: Tuple[int, int] = (5, 3)) -> np.ndarray:
    """
    Apply 2D median filter over both trace and time dimensions.

    Parameters
    ----------
    data : np.ndarray, shape (n_traces, ns)
        Input gather.
    window : (n_traces, n_samples)
        Median window size in each dimension.

    Returns
    -------
    np.ndarray
        Filtered gather.
    """
    from scipy.ndimage import median_filter as scipy_median
    return scipy_median(data, size=window).astype(np.float32)


# ======================================================================
# Bandpass Filtering
# ======================================================================

def bandpass_filter(data: np.ndarray, dt: float,
                     f1: float, f2: float, f3: float, f4: float,
                     filter_type: str = "butterworth",
                     order: int = 4) -> np.ndarray:
    """
    Apply a bandpass (Ormsby or Butterworth) filter to each trace.

    Parameters
    ----------
    data : np.ndarray, shape (n_traces, ns) or (ns,) for a single trace
        Input data.
    dt : float
        Sample interval in seconds.
    f1, f2, f3, f4 : float
        Corner frequencies in Hz: [f1 – f2 – f3 – f4]
        f1: low-cut (zero point), f2: low-pass corner
        f3: high-pass corner, f4: high-cut (zero point)
    filter_type : str
        'butterworth' or 'ormsby'
    order : int
        Filter order (Butterworth only).

    Returns
    -------
    np.ndarray, same shape as data
        Bandpass-filtered data.

    Examples
    --------
    >>> # 10-15-80-90 Hz bandpass
    >>> filtered = bandpass_filter(data, dt=0.002, f1=10, f2=15, f3=80, f4=90)
    """
    single = data.ndim == 1
    if single:
        data = data[np.newaxis, :]

    nyq = 0.5 / dt

    if filter_type == "butterworth":
        # Use butterworth bandpass (f2–f3 pass band)
        low  = f2 / nyq
        high = f3 / nyq
        low  = np.clip(low, 1e-4, 0.9999)
        high = np.clip(high, 1e-4, 0.9999)
        b, a = signal.butter(order, [low, high], btype="bandpass")
        filtered = signal.filtfilt(b, a, data, axis=1)

    elif filter_type == "ormsby":
        # Ormsby trapezoidal filter via FFT
        filtered = _ormsby_filter(data, dt, f1, f2, f3, f4)

    else:
        raise ValueError(f"filter_type must be 'butterworth' or 'ormsby', got '{filter_type}'")

    if single:
        return filtered[0].astype(np.float32)
    return filtered.astype(np.float32)


def _ormsby_filter(data: np.ndarray, dt: float,
                    f1: float, f2: float, f3: float, f4: float) -> np.ndarray:
    """Ormsby bandpass filter implementation via FFT."""
    nt = data.shape[1]
    freqs = np.fft.rfftfreq(nt, d=dt)
    spec = rfft(data, axis=1)

    mask = np.zeros(len(freqs))
    for i, f in enumerate(freqs):
        if f < f1 or f > f4:
            mask[i] = 0.0
        elif f1 <= f < f2:
            mask[i] = (f - f1) / (f2 - f1)
        elif f2 <= f <= f3:
            mask[i] = 1.0
        elif f3 < f <= f4:
            mask[i] = (f4 - f) / (f4 - f3)

    filtered_spec = spec * mask[np.newaxis, :]
    filtered = irfft(filtered_spec, n=nt, axis=1)
    return filtered


# ======================================================================
# Notch Filter
# ======================================================================

def notch_filter(data: np.ndarray, dt: float,
                  notch_freq: float, bandwidth: float = 2.0) -> np.ndarray:
    """
    Apply a notch (band-reject) filter to suppress a narrow frequency band.
    Useful for removing powerline (50/60 Hz) or other monochromatic noise.

    Parameters
    ----------
    data : np.ndarray, shape (n_traces, ns)
        Input data.
    dt : float
        Sample interval in seconds.
    notch_freq : float
        Centre frequency to remove (Hz).
    bandwidth : float
        Width of the rejection band (Hz).

    Returns
    -------
    np.ndarray
        Filtered data.
    """
    nyq = 0.5 / dt
    low  = (notch_freq - bandwidth / 2) / nyq
    high = (notch_freq + bandwidth / 2) / nyq
    low  = np.clip(low, 1e-4, 0.9999)
    high = np.clip(high, 1e-4, 0.9999)
    b, a = signal.butter(4, [low, high], btype="bandstop")
    filtered = signal.filtfilt(b, a, data, axis=1)
    return filtered.astype(np.float32)


# ======================================================================
# Radon Transform (Parabolic) for Multiple Attenuation
# ======================================================================

def parabolic_radon_transform(data: np.ndarray,
                               dt: float,
                               offsets: np.ndarray,
                               q_values: np.ndarray,
                               freq_range: Tuple[float, float] = (5.0, 120.0)
                               ) -> np.ndarray:
    """
    Parabolic Radon transform for multiple attenuation.

    Transforms a CMP gather from (t, x) to (tau, q) domain where tau is
    the intercept time and q is the curvature (moveout) parameter.
    Used to separate primaries from multiples in the Radon domain.

    Parameters
    ----------
    data : np.ndarray, shape (n_offsets, nt)
        CMP gather ordered by offset.
    dt : float
        Sample interval in seconds.
    offsets : np.ndarray, shape (n_offsets,)
        Offset values in meters.
    q_values : np.ndarray, shape (n_q,)
        Curvature values (s²/m²) for the Radon domain.
    freq_range : (f_low, f_high) in Hz
        Frequency band to transform.

    Returns
    -------
    radon : np.ndarray, shape (n_q, nt)
        Parabolic Radon domain panel.
    """
    n_offsets, nt = data.shape
    n_q = len(q_values)
    nf = nt // 2 + 1
    freqs = np.fft.rfftfreq(nt, d=dt)

    DATA_F = np.fft.rfft(data, axis=1)  # shape: (n_offsets, nf)
    RADON_F = np.zeros((n_q, nf), dtype=complex)

    f_low, f_high = freq_range
    f_mask = (freqs >= f_low) & (freqs <= f_high)

    omega = 2 * np.pi * freqs

    for fi in np.where(f_mask)[0]:
        w = omega[fi]
        # Phase shift: exp(-i * w * q * x²)
        phase = np.exp(-1j * w * np.outer(q_values, offsets ** 2))
        # Forward: sum over offsets
        RADON_F[:, fi] = phase @ DATA_F[:, fi]

    radon = np.fft.irfft(RADON_F, n=nt, axis=1)
    return radon.astype(np.float32)


def inverse_parabolic_radon(radon: np.ndarray,
                              dt: float,
                              offsets: np.ndarray,
                              q_values: np.ndarray) -> np.ndarray:
    """
    Inverse parabolic Radon transform (tau, q) → (t, x).

    Parameters
    ----------
    radon : np.ndarray, shape (n_q, nt)
        Radon domain panel.
    dt : float
        Sample interval in seconds.
    offsets : np.ndarray, shape (n_offsets,)
        Output offset values in meters.
    q_values : np.ndarray, shape (n_q,)
        Curvature values matching the forward transform.

    Returns
    -------
    np.ndarray, shape (n_offsets, nt)
        Reconstructed (t, x) gather.
    """
    n_q, nt = radon.shape
    n_offsets = len(offsets)
    nf = nt // 2 + 1
    freqs = np.fft.rfftfreq(nt, d=dt)

    RADON_F = np.fft.rfft(radon, axis=1)  # (n_q, nf)
    DATA_F = np.zeros((n_offsets, nf), dtype=complex)

    omega = 2 * np.pi * freqs

    for fi in range(nf):
        w = omega[fi]
        phase = np.exp(1j * w * np.outer(offsets ** 2, q_values))
        DATA_F[:, fi] = phase @ RADON_F[:, fi]

    data = np.fft.irfft(DATA_F, n=nt, axis=1)
    return data.astype(np.float32)


# ======================================================================
# Utility
# ======================================================================

def next_pow2(n: int) -> int:
    """Return the smallest power of 2 greater than or equal to n."""
    p = 1
    while p < n:
        p <<= 1
    return p


def apply_taper(data: np.ndarray,
                taper_samples: int = 20,
                axis: int = 1) -> np.ndarray:
    """
    Apply a cosine taper to the start and end of each trace (or trace gather).

    Parameters
    ----------
    data : np.ndarray
        Input data.
    taper_samples : int
        Number of samples to taper at each end.
    axis : int
        Axis along which to taper (1 for time, 0 for traces).

    Returns
    -------
    np.ndarray
        Tapered data.
    """
    result = data.copy().astype(np.float32)
    n = data.shape[axis]
    taper = np.ones(n)
    t = np.minimum(taper_samples, n // 2)
    taper[:t] = 0.5 * (1 - np.cos(np.pi * np.arange(t) / t))
    taper[-t:] = 0.5 * (1 - np.cos(np.pi * np.arange(t, 0, -1) / t))

    if axis == 1:
        result *= taper[np.newaxis, :]
    else:
        result *= taper[:, np.newaxis]
    return result
