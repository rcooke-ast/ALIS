# Instrumental resolution

The functions that model the instrument's resolution: their parameters, defaults, limits
and keywords.

% Sources: alis/functions/vfwhm.py, afwhm.py, vsigma.py, voigtconv.py,
% multivfwhm.py, lsf.py, lsffile.py, lsfspline.py and apod.py (their attributes,
% read by the alis-function directive; parin and call_CPU); alis/load.py (load_data's
% resolution=); examples/vsigma, voigtconv, lsf_multigauss, lsf_hst, lsf_file and
% lsf_spline; claude_prompts/dashboard_stage15.md, items 12 and 13.

The model is convolved with one of these, given on each data line as `resolution=`.
The parameters go in brackets, each a value with its label, as a model's do
(`vfwhm(7.0VA)` is fixed, `vfwhm(7.0va)` free); a function's keywords follow, as
`keyword:value`. Without `resolution=`, the model is not convolved.

## vfwhm, Afwhm and vsigma

A Gaussian, given by its FWHM in km/s (`vfwhm`) or in Å (`Afwhm`), or by its σ in km/s
(`vsigma`). `Afwhm` needs pixels spaced in wavelength, `bintype=A`.

```{alis-function} vfwhm
```

```{alis-function} Afwhm
```

```{alis-function} vsigma
```

```alis
OI_SiII.dat specid=0 fitrange=[1301.0,1305.0] resolution=vfwhm(7.0VA) columns=[wave,flux,error]
OI_SiII.dat specid=1 fitrange=[1301.0,1305.0] bintype=A resolution=Afwhm(0.03VB) columns=[wave,flux,error]
OI_SiII.dat specid=2 fitrange=[1301.0,1305.0] resolution=vsigma(3.0VC) columns=[wave,flux,error]
```

## voigtconv

A Voigt profile: its Gaussian σ (km/s) and its damping constant, as its log₁₀ (s⁻¹).

```{alis-function} voigtconv
```

```alis
OI_SiII.dat specid=0 fitrange=[1301.0,1305.0] resolution=voigtconv(7.0VA,4.0) columns=[wave,flux,error]
```

## multivfwhm

A sum of Gaussians: the FWHM of the main one (km/s), then three parameters for each
other one: its amplitude relative to the main one, its offset from it (km/s), and its
FWHM (km/s). A line takes 1 + 3n parameters for n further Gaussians.

```{alis-function} multivfwhm
```

```alis
OI_SiII.dat specid=0 fitrange=[1301.0,1305.0] resolution=multivfwhm(7.0VA,0.5,7.0,3.0) columns=[wave,flux,error]
```

## lsf

The line spread function of a spectrograph on the Hubble Space Telescope, from the
`linetools` package, which is installed on its own (`pip install linetools`). The
keywords name it: `name` (`COS` or `STIS`), `grating`, `cen_wave`, `life_position`
and `slit`. The parameter `scale` is fixed.

The buffer of pixels that ALIS reads beside the fit range is worked out for COS G130M
at 1309 Å, whatever the line names: give `bufferpix=` on the data line if the LSF is
wider.

```{alis-function} lsf
```

```text
OI_SiII.dat specid=0 fitrange=[1301.0,1305.0] resolution=lsf(name:STIS,grating:E140H,slit:0.2x0.09) columns=[wave,flux,error]
```

## lsffile

A line spread function read from a text file: its first column the offsets from the
centre, in Å (or km/s, with `unit:kms`), then one kernel per column, chosen by
`index`. `name` is the file, from the folder `run_alis` runs in. A project keeps the
file.

```{alis-function} lsffile
```

```alis
OI_SiII.dat specid=0 fitrange=[1300.0,1306.0] resolution=lsffile(name:test_lsf.dat) columns=[wave,flux,error]
```

## lsfspline

A line spread function drawn through knots: the FWHM (km/s) of a Gaussian that smooths
the straight lines between the knots, then the kernel's height at each knot, whose
velocities are the keyword `locations` (km/s), written after a `;`. Fix the heights at
the ends to 0 and one in the middle to 1, as here.

```{alis-function} lsfspline
```

```alis
OI_SiII.dat specid=0 fitrange=[1301.0,1305.0] loadrange=all resolution=lsfspline(4.0va,0.0LFIX,0.0vva,0.0vvb,0.5vvc,1.0CFIX,0.5vvd,0.0vve,0.0vvf,0.0RFIX;locations:-10.0,-5.0,-3.0,-1.0,0.0,1.0,3.0,5.0,10.0) columns=[wave,flux,error]
```

## apod

The line shape of a Fourier-transform spectrometer, for data in frequency: `kind`
names its apodisation (`uniform`, `hanning`, `hamming`, …), and `scale` its width.

`apod` cannot be used yet: ALIS cannot evaluate a model that has it.

```{alis-function} apod
```
