"""
Main execution script for ARIMA forecasting.

This script orchestrates the entire forecasting pipeline using the modular architecture.
"""

import sys
import os
import pandas as pd
import numpy as np
from pathlib import Path

# Add src directory to Python path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

# Import modules
from src.utils.config import load_config, validate_config, get_default_config
from src.utils.logger import setup_logging, get_logger
from src.data.data_loader import DataLoader
from src.data.data_validator import DataValidator
from src.models.arima_model import ARIMAModel
from src.models.model_evaluator import ModelEvaluator
from src.analysis.stationarity import StationarityTester
from src.analysis.diagnostics import ModelDiagnostics
from src.visualization.plots import Plotter


def main():
    """Main execution function for ARIMA forecasting pipeline."""
    
    # Setup logging first
    setup_logging()
    logger = get_logger(__name__)
    
    try:
        logger.info("Starting ARIMA forecasting pipeline...")
        
        # Load configuration
        config_path = "config/settings.yaml"
        if not os.path.exists(config_path):
            logger.warning(f"Config file not found at {config_path}, using defaults")
            config = get_default_config()
        else:
            config = load_config(config_path)
        
        # Validate configuration
        validate_config(config)
        
        # Setup logging with config
        setup_logging(config)
        
        # Initialize components
        logger.info("Initializing components...")
        data_loader = DataLoader(config['data'])
        data_validator = DataValidator()
        arima_model = ARIMAModel(config['model'])
        model_evaluator = ModelEvaluator()
        stationarity_tester = StationarityTester()
        model_diagnostics = ModelDiagnostics()
        plotter = Plotter(config['visualization'])
        
        # Load and validate data
        logger.info("Loading stock data...")
        stock_data = data_loader.load_stock_data(
            config['data']['ticker'],
            config['data']['start_date'],
            config['data']['end_date']
        )
        
        # Validate data quality
        data_validator.validate_data(stock_data)
        logger.info(f"Data loaded successfully: {len(stock_data)} records")
        
        # Preprocess data
        logger.info("Preprocessing data...")
        close_prices, log_prices = data_loader.preprocess_data(stock_data)
        
        # Validate time series
        data_validator.validate_time_series(log_prices)
        
        # Test stationarity
        logger.info("Testing stationarity...")
        stationarity_results = stationarity_tester.test_stationarity(log_prices)
        stationarity_tester.print_stationarity_results(stationarity_results)
        
        # Plot stationarity analysis
        plotter.plot_rolling_statistics(
            log_prices, 
            title="Rolling Statistics - Log Transformed Prices"
        )
        
        # Apply differencing if needed
        if not stationarity_results['is_stationary']:
            logger.info("Data is not stationary, applying differencing...")
            diff_prices, diff_count = stationarity_tester.make_stationary(log_prices)
            
            # Test stationarity of differenced data
            diff_stationarity = stationarity_tester.test_stationarity(diff_prices)
            stationarity_tester.print_stationarity_results(diff_stationarity)
            
            # Plot ACF and PACF of differenced data
            model_diagnostics.plot_acf_pacf(
                diff_prices, 
                title_prefix="Differenced Data"
            )
        else:
            diff_prices = log_prices
            diff_count = 0
            logger.info("Data is already stationary")
            
            # Plot ACF and PACF
            model_diagnostics.plot_acf_pacf(
                diff_prices, 
                title_prefix="Log Transformed Data"
            )
        
        # Split data for training and testing
        logger.info("Splitting data for training and testing...")
        train_data, test_data = data_loader.create_train_test_split(
            log_prices, 
            config['data']['train_split']
        )
        
        # Plot train/test split
        plotter.plot_train_test_split(train_data, test_data)
        
        # Find optimal ARIMA parameters
        logger.info("Finding optimal ARIMA parameters...")
        optimal_order = arima_model.find_optimal_parameters(train_data)
        
        # Fit the model
        logger.info("Fitting ARIMA model...")
        arima_model.fit_model(train_data, optimal_order)
        
        # Print model summary
        print("\n" + "="*60)
        print("ARIMA MODEL SUMMARY")
        print("="*60)
        print(arima_model.get_model_summary())
        
        # Model diagnostics
        logger.info("Performing model diagnostics...")
        residuals = arima_model.get_residuals()
        
        # Plot residuals
        model_diagnostics.plot_residuals(residuals)
        model_diagnostics.plot_residual_density(residuals)
        model_diagnostics.plot_qq_plot(residuals)
        
        # Analyze residuals
        residual_analysis = model_diagnostics.analyze_residuals(residuals)
        model_diagnostics.print_residual_analysis(residual_analysis)
        
        # Generate forecasts
        logger.info("Generating forecasts...")
        forecast_steps = len(test_data)
        forecast, confidence_intervals = arima_model.forecast(forecast_steps)
        
        # Convert forecasts back to original scale
        forecast_original = forecast.apply(lambda x: np.exp(x))
        test_data_original = test_data.apply(lambda x: np.exp(x))
        lower_bound = confidence_intervals.iloc[:, 0].apply(lambda x: np.exp(x))
        upper_bound = confidence_intervals.iloc[:, 1].apply(lambda x: np.exp(x))
        
        # Plot forecast vs actual
        plotter.plot_forecast_vs_actual(
            close_prices,
            forecast_original,
            pd.DataFrame({
                'lower': lower_bound,
                'upper': upper_bound
            }),
            title="ARIMA Forecast vs Actual Stock Prices"
        )
        
        # Evaluate model performance
        logger.info("Evaluating model performance...")
        evaluation_results = model_evaluator.evaluate_forecast(
            test_data_original, 
            forecast_original,
            confidence_intervals
        )
        
        # Print evaluation metrics
        model_evaluator.print_metrics(evaluation_results['metrics'])
        
        logger.info("ARIMA forecasting pipeline completed successfully!")
        
    except Exception as e:
        logger.error(f"Forecasting pipeline failed: {e}")
        raise


if __name__ == "__main__":
    main()
