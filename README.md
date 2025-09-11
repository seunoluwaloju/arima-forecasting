# ARIMA Forecasting Project

A modular Python application for time series forecasting using ARIMA models.

## Project Structure

```
arima-forecasting/
├── src/                          # Source code modules
│   ├── data/                     # Data handling modules
│   │   ├── data_loader.py        # Data fetching and preprocessing
│   │   └── data_validator.py     # Data quality validation
│   ├── models/                   # Model modules
│   │   ├── arima_model.py        # ARIMA model implementation
│   │   └── model_evaluator.py    # Model evaluation metrics
│   ├── analysis/                 # Analysis modules
│   │   ├── stationarity.py       # Stationarity testing
│   │   └── diagnostics.py        # Model diagnostics
│   ├── visualization/            # Visualization modules
│   │   └── plots.py             # Plotting functions
│   └── utils/                   # Utility modules
│       ├── config.py            # Configuration management
│       └── logger.py            # Logging setup
├── config/                      # Configuration files
│   └── settings.yaml           # Main configuration
├── main.py                     # Main execution script
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Features

- **Modular Architecture**: Clean separation of concerns with dedicated modules
- **Configuration Management**: YAML-based configuration system
- **Comprehensive Logging**: Structured logging with file and console output
- **Data Validation**: Built-in data quality checks and validation
- **Stationarity Testing**: Automated stationarity testing and differencing
- **Model Diagnostics**: Comprehensive model evaluation and diagnostics
- **Visualization**: Rich plotting capabilities for analysis and results
- **Error Handling**: Robust error handling throughout the pipeline

## Installation

1. Clone the repository
2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Configure settings in `config/settings.yaml`
2. Run the forecasting pipeline:
   ```bash
   python main.py
   ```

## Configuration

Edit `config/settings.yaml` to customize:

- **Data settings**: Ticker symbol, date range, train/test split
- **Model parameters**: ARIMA parameter ranges and optimization settings
- **Visualization**: Plot settings and output format
- **Logging**: Log level and output file

## Key Improvements

### Before (Issues):
- Circular dependencies between modules
- Mixed responsibilities in single files
- Hardcoded parameters
- No error handling
- Commented-out code
- No configuration management

### After (Solutions):
- Clean modular architecture
- Separation of concerns
- Configuration-driven parameters
- Comprehensive error handling
- Clean, documented code
- YAML-based configuration

## Dependencies

- pandas
- numpy
- matplotlib
- statsmodels
- pmdarima
- yfinance
- scikit-learn
- PyYAML

## License

This project is for educational and research purposes.
