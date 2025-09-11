"""
Model diagnostics module for ARIMA forecasting.

This module provides diagnostic plots and analysis for ARIMA models.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
import pylab
from typing import Optional
import logging
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

logger = logging.getLogger(__name__)


class ModelDiagnostics:
    """Handles model diagnostics and residual analysis."""
    
    def __init__(self):
        """Initialize ModelDiagnostics."""
        self.logger = logging.getLogger(__name__)
    
    def plot_acf_pacf(self, data: pd.Series, lags: int = 50, 
                     title_prefix: str = "") -> None:
        """
        Plot ACF and PACF for time series data.
        
        Args:
            data: Time series data
            lags: Number of lags to plot
            title_prefix: Prefix for plot titles
        """
        try:
            fig, axes = plt.subplots(1, 2, figsize=(16, 4))
            
            plot_acf(data, lags=lags, ax=axes[0])
            plot_pacf(data, lags=lags, ax=axes[1])
            
            if title_prefix:
                axes[0].set_title(f'{title_prefix} - ACF')
                axes[1].set_title(f'{title_prefix} - PACF')
            
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            self.logger.error(f"ACF/PACF plotting failed: {e}")
            raise
    
    def plot_residuals(self, residuals: pd.Series, title: str = "Residuals") -> None:
        """
        Plot model residuals.
        
        Args:
            residuals: Model residuals
            title: Plot title
        """
        try:
            plt.figure(figsize=(12, 6))
            plt.plot(residuals)
            plt.title(title)
            plt.xlabel('Date')
            plt.ylabel('Residual')
            plt.grid(True, alpha=0.3)
            plt.show()
            
        except Exception as e:
            self.logger.error(f"Residual plotting failed: {e}")
            raise
    
    def plot_residual_density(self, residuals: pd.Series, 
                            title: str = "Density Plot of Residuals") -> None:
        """
        Plot density plot of residuals.
        
        Args:
            residuals: Model residuals
            title: Plot title
        """
        try:
            plt.figure(figsize=(12, 6))
            residuals.plot(kind='kde')
            plt.title(title)
            plt.xlabel('Residual Value')
            plt.ylabel('Density')
            plt.grid(True, alpha=0.3)
            plt.show()
            
        except Exception as e:
            self.logger.error(f"Residual density plotting failed: {e}")
            raise
    
    def plot_qq_plot(self, residuals: pd.Series) -> None:
        """
        Plot Q-Q plot for residual normality testing.
        
        Args:
            residuals: Model residuals
        """
        try:
            plt.figure(figsize=(8, 6))
            stats.probplot(residuals, dist="norm", plot=pylab)
            plt.title("Q-Q Plot of Residuals")
            plt.grid(True, alpha=0.3)
            pylab.show()
            
        except Exception as e:
            self.logger.error(f"Q-Q plot failed: {e}")
            raise
    
    def analyze_residuals(self, residuals: pd.Series) -> dict:
        """
        Perform comprehensive residual analysis.
        
        Args:
            residuals: Model residuals
            
        Returns:
            Dictionary containing residual analysis results
        """
        try:
            # Basic statistics
            residual_stats = {
                'mean': residuals.mean(),
                'std': residuals.std(),
                'skewness': residuals.skew(),
                'kurtosis': residuals.kurtosis(),
                'jarque_bera_stat': None,
                'jarque_bera_pvalue': None
            }
            
            # Jarque-Bera test for normality
            try:
                jb_stat, jb_pvalue = stats.jarque_bera(residuals)
                residual_stats['jarque_bera_stat'] = jb_stat
                residual_stats['jarque_bera_pvalue'] = jb_pvalue
            except:
                pass
            
            # Ljung-Box test for autocorrelation
            try:
                from statsmodels.stats.diagnostic import acorr_ljungbox
                lb_result = acorr_ljungbox(residuals, lags=10, return_df=True)
                residual_stats['ljung_box_pvalue'] = lb_result['lb_pvalue'].iloc[-1]
            except:
                pass
            
            self.logger.info("Residual analysis completed successfully")
            return residual_stats
            
        except Exception as e:
            self.logger.error(f"Residual analysis failed: {e}")
            raise
    
    def print_residual_analysis(self, analysis: dict) -> None:
        """
        Print residual analysis results.
        
        Args:
            analysis: Results from analyze_residuals method
        """
        try:
            print("\n" + "="*50)
            print("RESIDUAL ANALYSIS")
            print("="*50)
            print(f"Mean: {analysis['mean']:.6f}")
            print(f"Standard Deviation: {analysis['std']:.6f}")
            print(f"Skewness: {analysis['skewness']:.6f}")
            print(f"Kurtosis: {analysis['kurtosis']:.6f}")
            
            if analysis['jarque_bera_pvalue'] is not None:
                print(f"Jarque-Bera p-value: {analysis['jarque_bera_pvalue']:.6f}")
                normality = "Normal" if analysis['jarque_bera_pvalue'] > 0.05 else "Not Normal"
                print(f"Normality: {normality}")
            
            if 'ljung_box_pvalue' in analysis and analysis['ljung_box_pvalue'] is not None:
                print(f"Ljung-Box p-value: {analysis['ljung_box_pvalue']:.6f}")
                autocorr = "No autocorrelation" if analysis['ljung_box_pvalue'] > 0.05 else "Autocorrelation present"
                print(f"Autocorrelation: {autocorr}")
            
            print("="*50)
            
        except Exception as e:
            self.logger.error(f"Failed to print residual analysis: {e}")
            raise
