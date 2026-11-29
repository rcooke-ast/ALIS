# Shifts

The functions that shift a spectrum's wavelengths: their parameters, defaults, limits
and keywords.

% Sources: alis/functions/shift.py (Ashift, vshift, vshiftscale and polyshift: their
% attributes, read by the alis-function directive; call_CPU); alis/load.py
% (load_data's shift=).

A shift moves the model against a data line's data, for a velocity offset between
spectra or an error of the wavelengths. It is given on the data line as `shift=`, its
parameters in brackets, each a value with its label. Without `shift=`, there is none.
Give one spectrum's shift as fixed at 0, and the others' free, so that the model's
redshifts stay those of the first.

## vshift

A shift in velocity, in km/s.

```{alis-function} vshift
```

```alis
OI_SiII.dat specid=0 fitrange=[1301.0,1305.0] resolution=vfwhm(7.0VA) shift=vshift(0.0vs) columns=[wave,flux,error]
```

## Ashift

A shift in wavelength, in Å.

```{alis-function} Ashift
```

```alis
OI_SiII.dat specid=0 fitrange=[1301.0,1305.0] resolution=vfwhm(7.0VA) shift=Ashift(0.0as) columns=[wave,flux,error]
```

## vshiftscale and polyshift

A shift in velocity (km/s) and a scale of the wavelengths: `vshiftscale` takes the
two; `polyshift` the shift, then the coefficients of a polynomial scale, as many as a
line gives.

```{alis-function} vshiftscale
```

```{alis-function} polyshift
```

```alis
OI_SiII.dat specid=0 fitrange=[1301.0,1305.0] resolution=vfwhm(7.0VA) shift=vshiftscale(0.0vs,0.0SC) columns=[wave,flux,error]
OI_SiII.dat specid=1 fitrange=[1301.0,1305.0] resolution=vfwhm(7.0VA) shift=polyshift(0.0vt,0.0SD) columns=[wave,flux,error]
```
