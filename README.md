# Electricity_Forecast_Databricks_MLOps

## Forecasting walkthrough

### Exploratory data analysis

- [01. Temporal demand patterns](notebooks/exploratory_data_analysis/01_demand_time_patterns.ipynb) examines recurring demand structure through decomposition and Fourier analysis.
- [02. Driver-related demand patterns](notebooks/exploratory_data_analysis/02_demand_driver_patterns.ipynb) compares demand with a weather component built using PCA.
- [03. Dynamical state transition patterns](notebooks/exploratory_data_analysis/03_demand_state_patterns.ipynb) develops the demand state and its changing reference.

### Modeling

- [04. Baseline linear forecasting](notebooks/modeling/04_baseline_linear_forecasting.ipynb) is the starting notebook for combining the patterns into a linear baseline.

### Experimentation

- [05. Feature engineering](notebooks/experimentation/05_feature_engineering.ipynb) is reserved for testing changes to the inputs while keeping the regression model fixed.
- [06. Nonlinear forecasting](notebooks/experimentation/06_nonlinear_forecasting.ipynb) is reserved for comparing a nonlinear model with the linear baseline on the same inputs.

## Supporting notebooks

- [`notebooks/spatial_demand_map/spatial_demand_map.ipynb`](notebooks/spatial_demand_map/spatial_demand_map.ipynb) contains the reader-facing spatial-demand walkthrough. Its local [`build_map.py`](notebooks/spatial_demand_map/build_map.py) renderer and [`config.json`](notebooks/spatial_demand_map/config.json) make the notebook rerunnable, and the saved interactive output is [`victoria_terminal_demand_weather_map.html`](notebooks/spatial_demand_map/victoria_terminal_demand_weather_map.html).
- [`notebooks/data_ingestion/ingest_transform_weather.ipynb`](notebooks/data_ingestion/ingest_transform_weather.ipynb) requests and reshapes point-in-time weather forecasts in NEM market time, then writes the Silver Delta table `workspace.default.weather_forecast_vic_hourly`.

## Run from VS Code

Use the official Databricks, Python and Jupyter extensions. The project uses Python 3.12 and Databricks Connect 17.3 with serverless compute.

```bash
databricks auth login --profile AEMO_VIC1
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
```

In the Databricks sidebar select target `dev`, profile `AEMO_VIC1` and Serverless. Open [the temporal notebook](notebooks/exploratory_data_analysis/01_demand_time_patterns.ipynb) first, then [the driver notebook](notebooks/exploratory_data_analysis/02_demand_driver_patterns.ipynb). Both include saved figures. To rerun either notebook independently, select the project's Python 3.12 `.venv` kernel with `requirements-dev.txt` installed and click **Run All**. The extension configures the connection; Spark reads run remotely while pandas and Plotly run locally. Login credentials and generated connection files are not committed. MLflow remote tracking is not configured yet.
