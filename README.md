# Ion-Chamber Collection Efficiency for Pulsed Proton Beams

Python analysis pipeline that estimates the **ion-recombination (collection) efficiency** of a
parallel-plate ionization chamber in a pulsed proton beam, and compares it with measured data.
The beam's 2-D charge distribution comes from a **Gafchromic film** exposure, which matters
because recombination depends on the local charge density.

## Method

1. **Film → beam profile** (`film.py`): red channel → net optical density
   `log10(I_bkg / I)` → dose `a·OD + b·OD^n` → boxcar smoothing → weights `w_i` with Σ w_i = 1.
2. **Gain and gap** (`gain.py`): fit signal/beam-stop vs. charge on low-charge pulses. The
   intercept (no recombination) is the chamber gain; effective gap `d = gain·W / (S·ρ)`.
3. **Boag model** (`boag.py`): each pulse's beam-stop charge is distributed over the film pixels,
   converted to ion charge density `q`, then `u = μ·q·d²/V` and
   `f = p + ln(1 + u(1−p))/u`. The pulse efficiency is the charge-weighted mean Σ w_i f_i.
4. **Comparison** (`cli.py`): measured efficiency `signal / (gain · beam_stop)` vs. model.
5. **Uncertainties and goodness of fit** (`errors.py`, `uncertainty.py`, `chi2.py`):
   - *Statistical*: no-beam noise on the chamber and beam-stop signals is propagated to the
     efficiency, `σ_f = sqrt((σ_SG/BS)² + (SG·σ_BS/BS²)²) / gain`.
   - *Systematic*: each model input (pixel/beam size, air density, stopping power, gap, free-electron
     fraction) is shifted down and up, the model is re-run, and the per-pulse deviations are added in
     quadrature (asymmetric up/down band).
   - *Chi-square*: reduced χ² in charge windows for a constant free-electron fraction `p` and for a
     dose-dependent `p`.

## Quick start

```bash
pip install -r requirements.txt
python -m ic_efficiency --setting q110_q70_sl40            
python -m ic_efficiency --gap LG --alt-gap-cm 0.235       
python -m pytest
```

Outputs go to `results/<chamber>_<setting>/`:

```
film_profile, film_dose_3d, comparison   (PNG + PDF)
SG/  and  LG/  ->  efficiency.csv, summary.json, gain_fit, efficiency
```

Uncertainty analysis (one gap at a time):

```bash
python -m ic_efficiency --gap SG --uncertainty \
    --noise-sig-csv data/no_beam_data.csv --noise-bs-csv data/NoiseTestVdee0IS0.csv \
    --variations examples/variations.json --p-model dose-dependent
```

Useful flags: `--setting` (quadrupole preset), `--gap SG|LG|both`, `--exclude`, `--background-stat max|mean|median`, `--fit-max-charge`,
`--weighting charge|unweighted`, `--gap-cm` (override). See `python -m ic_efficiency --help`.

## Input data

`factory_data.csv` columns used: `IC_CYCLO_HV`, `IC_POSITION`, `Q1C`, `Q2C`, `SL1E`,
`FILE_NUMBER`, `BEAM_STOP`, `IC_CYCLO_{SG,LG}`, `IC_CYCLO_{SG,LG}_TO_BS`.

## Results

To do
## Structure

```
ic_efficiency/   constants, film, data, gain, boag, plotting, cli
tests/           unit tests (model limits, normalisation, fit recovery)
```

## References

Boag JW, Hochhäuser E, Balk OA. The effect of free-electron collection on the recombination correction to ionization measurements of pulsed radiation. Phys Med Biol. 1996 May;41(5):885-97. doi: 10.1088/0031-9155/41/5/005.

J. Sorriaux, A. Kacperek, S. Rossomme, J.A. Lee, D. Bertrand, S. Vynckier, E. Sterpin,
Evaluation of Gafchromic® EBT3 films characteristics in therapy photon, electron and proton beams,
Physica Medica,Volume 29, Issue 6,2013,Pages 599-606,ISSN 1120-1797,https://doi.org/10.1016/j.ejmp.2012.10.001.
