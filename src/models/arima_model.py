"""
ARIMA model implementation for time series forecasting.

This module handles ARIMA model fitting, parameter optimization, and forecasting.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any, Optional
import logging
from statsmodels.tsa.arima.model import ARIMA
import pmdarima as pm

logger = logging.getLogger(__name__)


class ARIMAModel:
    """Handles ARIMA model operations for time series forecasting."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize ARIMAModel with configuration.
        
        Args:
            config: Configuration dictionary containing model parameters
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.model = None
        self.fitted_model = None
        self.optimal_order = None
    
    def find_optimal_parameters(self, data: pd.Series) -> Tuple[int, int, int]:
        """
        Find optimal ARIMA parameters using auto_arima.
        
        Args:
            data: Time series data for parameter optimization
            
        Returns:
            Tuple of (p, d, q) parameters
        """
        try:
            self.logger.info("Finding optimal ARIMA parameters...")
            
            model_autoARIMA = pm.auto_arima(
                data,
                start_p=self.config.get('start_p', 1),
                start_q=self.config.get('start_q', 1),
                test=self.config.get('test', 'adf'),
                max_p=self.config.get('max_p', 5),
                max_q=self.config.get('max_q', 5),
                m=self.config.get('m', 1),
                d=self.config.get('d', None),
                seasonal=self.config.get('seasonal', False),
                start_P=self.config.get('start_P', 0),
                D=self.config.get('D', 0),
                trace=self.config.get('trace', True),
                error_action='ignore',
                suppress_warnings=True,
                stepwise=True
            )
            
            self.optimal_order = model_autoARIMA.order
            self.logger.info(f"Optimal ARIMA order: {self.optimal_order}")
            
            return self.optimal_order
            
        except Exception as e:
            self.logger.error(f"Parameter optimization failed: {e}")
            raise
    
    def fit_model(self, train_data: pd.Series, order: Optional[Tuple[int, int, int]] = None) -> None:
        """
        Fit ARIMA model to training data.
        
        Args:
            train_data: Training time series data
            order: ARIMA order (p, d, q). If None, uses optimal order from auto_arima
        """
        try:
            if order is None:
                if self.optimal_order is None:
                    raise ValueError("No order specified and optimal order not found")
                order = self.optimal_order
            
            self.logger.info(f"Fitting ARIMA model with order {order}")
            
            # Build and fit the model
            self.model = ARIMA(train_data, order=order)
            self.fitted_model = self.model.fit()
            
            self.logger.info("ARIMA model fitted successfully")
            
        except Exception as e:
            self.logger.error(f"Model fitting failed: {e}")
            raise
    
    def get_model_summary(self) -> str:
        """
        Get model summary statistics.
        
        Returns:
            Model summary as string
        """
        if self.fitted_model is None:
            raise ValueError("Model not fitted yet")
        
        return str(self.fitted_model.summary())
    
    def get_residuals(self) -> pd.Series:
        """
        Get model residuals.
        
        Returns:
            Series containing model residuals
        """
        if self.fitted_model is None:
            raise ValueError("Model not fitted yet")
        
        return self.fitted_model.resid
    
    def forecast(self, steps: int) -> Tuple[pd.Series, pd.DataFrame]:
        """
        Generate forecasts using the fitted model.
        
        Args:
            steps: Number of steps to forecast
            
        Returns:
            Tuple of (forecast_values, confidence_intervals)
        """
        try:
            if self.fitted_model is None:
                raise ValueError("Model not fitted yet")
            
            self.logger.info(f"Generating {steps} step forecast")
            
            # Get forecast
            forecast_result = self.fitted_model.get_forecast(steps=steps)
            forecast = forecast_result.predicted_mean
            conf_int = forecast_result.conf_int()
            
            return forecast, conf_int
            
        except Exception as e:
            self.logger.error(f"Forecasting failed: {e}")
            raise
    
    def plot_diagnostics(self) -> None:
        """
        Plot model diagnostics.
        """
        try:
            if self.fitted_model is None:
                raise ValueError("Model not fitted yet")
            
            self.fitted_model.plot_diagnostics(figsize=(15, 8))
            
        except Exception as e:
            self.logger.error(f"Diagnostic plotting failed: {e}")
            raise
