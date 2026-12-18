# LabGuard
<<<<<<< HEAD

LabGuard is a deterministic Streamlit application for auditing engineering laboratory observations. It accepts CSV/XLS/XLSX data or manual observations, reports validation problems, fits an ordinary least-squares line, calculates regression-derived uncertainty, and exports HTML and A4 PDF reports.

## Run locally

```powershell
cd labguard
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Run tests with:

```powershell
python -m pytest
```

## Analysis features

LabGuard provides Generic Regression, Hooke's Law, Ohm's Law, Simple Pendulum, configuration-based workflows, a visual custom experiment builder, and a local experiment library.

The numerical engine calculates slope, intercept, R², RMSE, residuals, SSE, residual standard deviation, coefficient standard errors, and Student-t confidence intervals. Optional instrument resolutions use the analytical Type B model `u = resolution / sqrt(12)` for nearest-increment rounding. These values remain separate from regression-derived uncertainty.

Hooke's Law supports extension in m, cm, and mm. Ohm's Law supports current in A/mA and voltage in V/mV. Simple Pendulum derives `T = t/N` and `T²`, then estimates `g = 4*pi²/slope` from the `T²` versus length graph. Uncertainty for derived period quantities is not invented.

Calculated columns use a restricted expression language, for example `col("Voltage") / col("Current")`. Expressions cannot execute Python code. Versioned JSON configurations support Ohm's Law, Simple Pendulum, and RC discharge workflows, and uploaded configurations are validated before execution.

Manual Entry starts with four blank rows and experiment-specific column headers. It never fabricates measurements. Predefined observations are available separately through the Experiment Sample source, while CSV/Excel upload uses only the uploaded data.

The My Experiments mode stores validated configurations and optional original observations as atomic local JSON files. Storage is intended for a single-user/local deployment and provides no authentication, encryption, multi-user locking, or cloud synchronization. Saved calculations are recomputed when an experiment is executed.

## Structure

```text
labguard/
├── app.py                    # Streamlit UI
├── data/                     # Example observations
├── configurations/           # JSON workflow examples
├── labguard/
│   ├── validation.py         # Input checks and blank-row handling
│   ├── regression.py         # Pure OLS calculation
│   ├── metadata.py           # Structured experiment metadata
│   ├── templates.py          # Predefined experiment templates
│   ├── instrument.py         # Resolution metadata and Type B uncertainty
│   ├── formula_engine.py     # Restricted AST formula calculations
│   ├── plotting.py           # Plotly figures
│   ├── report.py             # HTML reports
│   ├── pdf_report.py         # A4 PDF reports
│   ├── configuration.py      # Versioned workflow schema
│   ├── executor.py           # Universal workflow executor
│   ├── builder.py            # Builder state and configuration generation
│   ├── builder_ui.py         # Six-step visual builder
│   ├── library_ui.py         # Saved experiment controls
│   └── storage.py             # Atomic local JSON persistence
└── tests/                    # Automated tests
```

Nonlinear regression, automatic uncertainty propagation through derived quantities, and additional experiment templates are outside the current scope.
=======
A Python-based engineering laboratory data auditor that automates experimental calculations, regression analysis, data visualization, and report generation with transparent mathematical explanations.
>>>>>>> c2b3421a8051e2555a3f5250532254902a37f537
