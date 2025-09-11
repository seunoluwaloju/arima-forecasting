"""
Model evaluation module for ARIMA forecasting.

This module provides evaluation metrics and performance analysis.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple, Optional
import logging
from sklearn.metrics import mean_squared_error, mean_absolute_error

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Handles model evaluation and performance metrics."""
    
    def __init__(self):
        """Initialize ModelEvaluator."""
        self.logger = logging.getLogger(__name__)
    
    def calculate_metrics(self, actual: pd.Series, predicted: pd.Series) -> Dict[str, float]:
        """
        Calculate evaluation metrics for model performance.
        
        Args:
            actual: Actual values
            predicted: Predicted values
            
        Returns:
            Dictionary containing evaluation metrics
        """
        try:
            # Ensure both series have the same length
            min_length = min(len(actual), len(predicted))
            actual = actual.iloc[:min_length]
            predicted = predicted.iloc[:min_length]
            
            # Calculate metrics
            mse = mean_squared_error(actual, predicted)
            mae = mean_absolute_error(actual, predicted)
            rmse = np.sqrt(mse)
            
            # Calculate MAPE (Mean Absolute Percentage Error)
            mape = np.mean(np.abs((actual - predicted) / actual)) * 100
            
            # Calculate MAE percentage
            mae_pct = (mae / np.mean(actual)) * 100
            
            metrics = {
                'MSE': mse,
                'MAE': mae,
                'RMSE': rmse,
                'MAPE': mape,
                'MAE_Percentage': mae_pct
            }
            
            self.logger.info("Evaluation metrics calculated successfully")
            return metrics
            
        except Exception as e:
            self.logger.error(f"Metric calculation failed: {e}")
            raise
    
    def print_metrics(self, metrics: Dict[str, float]) -> None:
        """
        Print evaluation metrics in a formatted way.
        
        Args:
            metrics: Dictionary containing evaluation metrics
        """
        try:
            print("\n" + "="*50)
            print("MODEL EVALUATION METRICS")
            print("="*50)
            print(f"Mean Absolute Error (MAE): {metrics['MAE']:.2f}")
            print(f"Mean Squared Error (MSE): {metrics['MSE']:.2f}")
            print(f"Root Mean Squared Error (RMSE): {metrics['RMSE']:.2f}")
            print(f"Mean Absolute Percentage Error (MAPE): {metrics['MAPE']:.2f}%")
            print(f"MAE as Percentage of Mean: {metrics['MAE_Percentage']:.2f}%")
            print("="*50)
            
        except Exception as e:
            self.logger.error(f"Failed to print metrics: {e}")
            raise
    
    def evaluate_forecast(self, actual: pd.Series, forecast: pd.Series, 
                         confidence_intervals: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """
        Comprehensive forecast evaluation.
        
        Args:
            actual: Actual test data
            forecast: Forecasted values
            confidence_intervals: Confidence intervals for the forecast
            
        Returns:
            Dictionary containing evaluation results
        """
        try:
            # Calculate basic metrics
            metrics = self.calculate_metrics(actual, forecast)
            
            # Calculate additional forecast-specific metrics
            forecast_length = len(forecast)
            actual_length = len(actual)
            
            # Direction accuracy (for stock prices)
            if len(actual) > 1 and len(forecast) > 1:
                actual_direction = np.diff(actual) > 0
                forecast_direction = np.diff(forecast) > 0
                direction_accuracy = np.mean(actual_direction == forecast_direction) * 100
                metrics['Direction_Accuracy'] = direction_accuracy
            
            evaluation_results = {
                'metrics': metrics,
                'forecast_length': forecast_length,
                'actual_length': actual_length,
                'confidence_intervals': confidence_intervals
            }
            
            self.logger.info("Forecast evaluation completed successfully")
            return evaluation_results
            
        except Exception as e:
            self.logger.error(f"Forecast evaluation failed: {e}")
            raise
