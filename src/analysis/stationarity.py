"""
Stationarity testing module for ARIMA forecasting.

This module handles stationarity tests and time series analysis.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Any, Tuple
import logging
from statsmodels.tsa.stattools import adfuller

logger = logging.getLogger(__name__)


class StationarityTester:
    """Handles stationarity testing and time series analysis."""
    
    def __init__(self):
        """Initialize StationarityTester."""
        self.logger = logging.getLogger(__name__)
    
    def test_stationarity(self, timeseries: pd.Series, window: int = 12) -> Dict[str, Any]:
        """
        Test stationarity of a time series using Augmented Dickey-Fuller test.
        
        Args:
            timeseries: Time series data to test
            window: Window size for rolling statistics
            
        Returns:
            Dictionary containing test results and statistics
        """
        try:
            self.logger.info("Performing stationarity test...")
            
            # Calculate rolling statistics
            rolmean = timeseries.rolling(window=window).mean()
            rolstd = timeseries.rolling(window=window).std()
            
            # Perform ADF test
            adf_test = adfuller(timeseries, autolag='AIC')
            adf_output = pd.Series(
                adf_test[0:4],
                index=['Test Statistic', 'p-value', '#Lags Used', 'Number of Observations Used']
            )
            
            # Add critical values
            for key, value in adf_test[4].items():
                adf_output[f'Critical Value ({key})'] = value
            
            # Determine stationarity
            is_stationary = adf_test[1] < 0.05
            
            results = {
                'adf_results': adf_output,
                'is_stationary': is_stationary,
                'rolling_mean': rolmean,
                'rolling_std': rolstd,
                'interpretation': self._interpret_adf_results(adf_test[1])
            }
            
            self.logger.info(f"Stationarity test completed. Is stationary: {is_stationary}")
            return results
            
        except Exception as e:
            self.logger.error(f"Stationarity test failed: {e}")
            raise
    
    def _interpret_adf_results(self, p_value: float) -> str:
        """
        Interpret ADF test p-value.
        
        Args:
            p_value: P-value from ADF test
            
        Returns:
            Interpretation string
        """
        if p_value < 0.01:
            return "Strong evidence against null hypothesis (stationary)"
        elif p_value < 0.05:
            return "Moderate evidence against null hypothesis (stationary)"
        elif p_value < 0.10:
            return "Weak evidence against null hypothesis (stationary)"
        else:
            return "No evidence against null hypothesis (non-stationary)"
    
    def plot_stationarity_analysis(self, timeseries: pd.Series, 
                                 rolling_mean: pd.Series, 
                                 rolling_std: pd.Series,
                                 title: str = "Rolling Mean & Standard Deviation") -> None:
        """
        Plot stationarity analysis with rolling statistics.
        
        Args:
            timeseries: Original time series
            rolling_mean: Rolling mean
            rolling_std: Rolling standard deviation
            title: Plot title
        """
        try:
            plt.figure(figsize=(12, 6))
            plt.plot(timeseries, label='Original', alpha=0.7)
            plt.plot(rolling_mean, color='red', label='Rolling Mean')
            plt.plot(rolling_std, color='black', label='Rolling Std')
            plt.legend()
            plt.title(title)
            plt.xlabel('Date')
            plt.ylabel('Value')
            plt.grid(True, alpha=0.3)
            plt.show()
            
        except Exception as e:
            self.logger.error(f"Stationarity plotting failed: {e}")
            raise
    
    def print_stationarity_results(self, results: Dict[str, Any]) -> None:
        """
        Print stationarity test results in a formatted way.
        
        Args:
            results: Results from test_stationarity method
        """
        try:
            print("\n" + "="*60)
            print("AUGMENTED DICKEY-FULLER TEST RESULTS")
            print("="*60)
            print(results['adf_results'])
            print(f"\nInterpretation: {results['interpretation']}")
            print(f"Is Stationary: {results['is_stationary']}")
            print("="*60)
            
        except Exception as e:
            self.logger.error(f"Failed to print stationarity results: {e}")
            raise
    
    def make_stationary(self, timeseries: pd.Series, max_diff: int = 3) -> Tuple[pd.Series, int]:
        """
        Make time series stationary through differencing.
        
        Args:
            timeseries: Time series to make stationary
            max_diff: Maximum number of differences to apply
            
        Returns:
            Tuple of (stationary_series, number_of_differences_applied)
        """
        try:
            current_series = timeseries.copy()
            diff_count = 0
            
            for i in range(max_diff):
                # Test current series for stationarity
                test_results = self.test_stationarity(current_series)
                
                if test_results['is_stationary']:
                    self.logger.info(f"Series made stationary after {diff_count} differences")
                    return current_series, diff_count
                
                # Apply differencing
                current_series = current_series.diff().dropna()
                diff_count += 1
            
            self.logger.warning(f"Series still not stationary after {max_diff} differences")
            return current_series, diff_count
            
        except Exception as e:
            self.logger.error(f"Making series stationary failed: {e}")
            raise
