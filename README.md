# seismic-noise-attenuation

A Python library implementing classical and advanced **seismic noise attenuation** algorithms used in production seismic data processing.

## Algorithms Implemented

| Algorithm | Best For |
|-----------|----------|
| **F-K Filter** | Ground roll, linear noise |
| **SVD Filter** | Coherent horizontal noise |
| **FX Deconvolution** | Random noise on reflectors |
| **Median Filter** | Spike noise, random noise |
| **Bandpass (Ormsby / Butterworth)** | Frequency-band noise |
| **Notch Filter** | Powerline (50/60 Hz) noise |
| **Parabolic Radon Transform** | Multiple attenuation |

## Installation

```bash
git clone https://github.com/your-username/seismic-noise-attenuation.git
cd seismic-noise-attenuation
pip install -r requirements.txt
```

## Usage Examples

### F-K Ground Roll Suppression

```python
import numpy as np
from noise_attenuation.filters import fk_filter

# Load common-shot gather: shape (n_traces, ns)
shot = np.load("shot_gather.npy")

# Remove ground roll (apparent velocity < 700 m/s)
clean = fk_filter(shot, dt=0.002, dx=25.0, v_max=700.0, reject=True)

# Pass only reflection cone (1500–5000 m/s)
reflections = fk_filter(shot, dt=0.002, dx=25.0, v_min=1500, v_max=5000)
```

### SVD Coherent Noise Removal

```python
from noise_attenuation.filters import svd_filter, adaptive_svd_filter

# Remove dominant noise mode (rank-1 approximation)
denoised = svd_filter(gather, n_singular=1, mode="reject")

# Adaptive: keep 95% of energy
signal = adaptive_svd_filter(gather, energy_fraction=0.95)
```

### FX Deconvolution (Random Noise)

```python
from noise_attenuation.filters import fx_decon

# Attenuate random noise in 10–80 Hz band
fx_out = fx_decon(section, dt=0.002, f_low=10.0, f_high=80.0, window_length=12)
```

### Bandpass Filtering

```python
from noise_attenuation.filters import bandpass_filter

# Ormsby 10-15-80-90 Hz bandpass
filtered = bandpass_filter(data, dt=0.002, f1=10, f2=15, f3=80, f4=90, filter_type="ormsby")

# Butterworth 15-80 Hz bandpass
filtered = bandpass_filter(data, dt=0.002, f1=5, f2=15, f3=80, f4=90, filter_type="butterworth", order=4)
```

### Parabolic Radon Multiple Attenuation

```python
import numpy as np
from noise_attenuation.filters import parabolic_radon_transform, inverse_parabolic_radon

offsets = np.arange(200, 3200, 25, dtype=float)   # meters
q_values = np.linspace(0, 2e-6, 200)              # s²/m²

# Forward Radon
radon = parabolic_radon_transform(cmp_gather, dt=0.002, offsets=offsets, q_values=q_values)

# Mute multiples in Radon domain (high curvature = multiples)
radon_muted = radon.copy()
radon_muted[150:, :] = 0  # Zero high-q (multiple) region

# Inverse Radon → primaries only
primaries = inverse_parabolic_radon(radon_muted, dt=0.002, offsets=offsets, q_values=q_values)
```

## Workflow Recommendation

For a typical land seismic noise attenuation sequence:

```
1. Bandpass filter (remove very low / very high freq noise)
2. FK filter (ground roll suppression)
3. FX deconvolution (random noise attenuation)
4. Parabolic Radon (multiple attenuation on CMP gathers)
5. SVD filter (if residual coherent noise remains)
```

## Requirements

- Python ≥ 3.8
- NumPy ≥ 1.20
- SciPy ≥ 1.7

## References

- Canales, L.L. (1984). *Random noise reduction*. SEG Technical Program Expanded Abstracts.
- Yilmaz, Ö. (2001). *Seismic Data Analysis*, Chapters 2 & 6. SEG.
- Sacchi, M.D. & Ulrych, T.J. (1995). *High-resolution velocity gathers and offset space reconstruction*. Geophysics.

## License

The current version is proprietary. See [LICENSE](LICENSE) for usage terms. Earlier versions retain their original license terms.
