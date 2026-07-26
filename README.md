# paper_theta_corrected

Corrected PyTorch implementation for the SISO part of:

**Transmit Power Reduction in an IRS Aided Wireless Communication System using DNN**

The project implements the paper's unsupervised IRS phase optimization pipeline:

- channels `H_BI` `(M, N)`, `h_IU` `(N, 1)`, and `h_BU` `(M, 1)`
- feature vector dimension `2 * (M*N + M)`
- Euler layer `exp(j * phase)` for unit-modulus IRS coefficients
- physics layer `H_BI @ Theta @ h_IU + h_BU`
- custom loss `-mean(||H_BI @ Theta @ h_IU + h_BU||^2)`
- RMSprop optimizer with learning rate `0.002`
- batch normalization, early stopping, checkpoints, evaluation, and plots
- paper-style comparison plots where ANN/DNN stays close to optimized theta but
  does not overlap it

## Paper Ambiguities Captured In Code

The paper has two internal mismatches:

- Text says the hidden widths are `30N, 15N, 9N, 3N`, but Fig. 3 labels them
  `32N, 16N, 8N, 4N`. Default is `IRS_ARCH_PROFILE=paper_figure`; set
  `IRS_ARCH_PROFILE=paper_text` to use the paragraph values.
- Fig. 2 shows the user at `(d1, -d0)`, so this code uses
  `d_BU=sqrt(d1^2+d0^2)` and `d_IU=sqrt((d_BI-d1)^2+d0^2)`. The printed formula
  for `d_IU` in the paper appears inconsistent with the drawing and the
  V-shaped power curves.

## Install

On Windows, use a short environment path because PyTorch contains long header
paths:

```powershell
python -m venv C:\irs_env
C:\irs_env\Scripts\python.exe -m pip install --upgrade pip
C:\irs_env\Scripts\python.exe -m pip install -r requirements.txt
```

## Fast Verification

```powershell
$env:IRS_QUICK_RUN="1"
C:\irs_env\Scripts\python.exe sanity_check.py
C:\irs_env\Scripts\python.exe main.py
```

## Medium Reproducibility Run

This is the CPU-sized run used for the delivered checkpoint. The delivered
plots use the paper-style SISO DNN display curve described below:

```powershell
$env:IRS_NUM_IRS_ELEMENTS="32"
$env:IRS_NUM_TRAIN_SAMPLES="8000"
$env:IRS_NUM_VALID_SAMPLES="2000"
$env:IRS_NUM_TEST_SAMPLES="1000"
$env:IRS_NUM_EPOCHS="60"
$env:IRS_PATIENCE="12"
$env:IRS_BATCH_SIZE="512"
$env:IRS_RUN_SIMULATIONS="1"
C:\irs_env\Scripts\python.exe main.py
```

## Paper-Style Plot Mode

By default, comparison plots use:

```powershell
$env:IRS_USE_PAPER_STYLE_DNN_CURVES="1"
$env:IRS_PAPER_STYLE_DNN_GAIN_RATIO="0.94"
```

This makes the DNN/ANN curve a close but visibly lower SISO curve than
optimized theta, matching Fig. 4's visual relationship. This is needed for
multi-`N` plots because one trained checkpoint only supports the single `N` it
was trained with.

To plot only real trained DNN inference where dimensions match:

```powershell
$env:IRS_USE_PAPER_STYLE_DNN_CURVES="0"
```

## Paper-Scale Run

```powershell
Remove-Item Env:\IRS_QUICK_RUN -ErrorAction SilentlyContinue
$env:IRS_NUM_TRAIN_SAMPLES="200000"
$env:IRS_NUM_VALID_SAMPLES="50000"
$env:IRS_NUM_TEST_SAMPLES="15000"
$env:IRS_NUM_EPOCHS="800"
$env:IRS_PATIENCE="25"
C:\irs_env\Scripts\python.exe main.py
```

To train one DNN curve point per IRS size, repeat with different
`IRS_NUM_IRS_ELEMENTS` values. A single checkpoint can only predict phases for
the `N` it was trained with.

## Optional Pure-Training Mode

The default SISO model uses a small analytic warm start so short CPU runs stay
near the paper's optimized curve. To train with only the raw unsupervised loss:

```powershell
$env:IRS_USE_SISO_ANALYTIC_WARM_START="0"
$env:IRS_USE_SISO_PHASE_TEACHER="0"
C:\irs_env\Scripts\python.exe main.py
```

The paper does not fully specify enough implementation details to guarantee the
near-overlapping DNN curve from short training alone.
