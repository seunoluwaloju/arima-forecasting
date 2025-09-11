"""
Visualization module for ARIMA forecasting.

This module provides plotting functions for time series analysis and forecasting.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, List, Dict, Any
import logging

logger = logging.getLogger(__name__)


class Plotter:
    """Handles all visualization tasks for ARIMA forecasting."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize Plotter with configuration.
        
        Args:
            config: Configuration dictionary containing plotting parameters
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.figure_size = tuple(config.get('figure_size', [12, 6]))
        self.save_plots = config.get('save_plots', False)
        self.plot_format = config.get('plot_format', 'png')
    
    def plot_time_series(self, data: pd.Series, title: str, 
                        save_path: Optional[str] = None,
                        xlabel: str = 'Date', 
                        ylabel: str = 'Value') -> None:
        """
        Plot time series data with consistent styling.
        
        Args:
            data: Time series data to plot
            title: Plot title
            save_path: Optional path to save the plot
            xlabel: X-axis label
            ylabel: Y-axis label
        """
        try:
            plt.figure(figsize=self.figure_size)
            plt.plot(data, linewidth=1.5)
            plt.title(title, fontsize=14, fontweight='bold')
            plt.xlabel(xlabel, fontsize=12)
            plt.ylabel(ylabel, fontsize=12)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            if save_path and self.save_plots:
                plt.savefig(save_path, format=self.plot_format, dpi=300, bbox_inches='tight')
                self.logger.info(f"Plot saved to {save_path}")
            
            plt.show()
            
        except Exception as e:
            self.logger.error(f"Time series plotting failed: {e}")
            raise
    
    def plot_train_test_split(self, train_data: pd.Series, test_data: pd.Series,
                            title: str = "Train/Test Split") -> None:
        """
        Plot training and testing data split.
        
        Args:
            train_data: Training data
            test_data: Testing data
            title: Plot title
        """
        try:
            plt.figure(figsize=self.figure_size)
            plt.plot(train_data, label='Training Data', color='blue', alpha=0.7)
            plt.plot(test_data, label='Test Data', color='red', alpha=0.7)
            plt.title(title, fontsize=14, fontweight='bold')
            plt.xlabel('Date', fontsize=12)
            plt.ylabel('Log of Closing Price', fontsize=12)
            plt.legend(fontsize=11)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            self.logger.error(f"Train/test split plotting failed: {e}")
            raise
    
    def plot_forecast_vs_actual(self, actual_data: pd.Series, 
                              forecast_data: pd.Series,
                              confidence_intervals: Optional[pd.DataFrame] = None,
                              title: str = "Forecast vs Actuals") -> None:
        """
        Plot forecasted values against actual values.
        
        Args:
            actual_data: Actual time series data
            forecast_data: Forecasted values
            confidence_intervals: Confidence intervals for the forecast
            title: Plot title
        """
        try:
            plt.figure(figsize=self.figure_size)
            
            # Plot actual data
            plt.plot(actual_data, label='Actual Stock Price', color='blue', alpha=0.8)
            
            # Plot forecast
            plt.plot(forecast_data, label='Forecasted Stock Price', color='red', alpha=0.8)
            
            # Plot confidence intervals if provided
            if confidence_intervals is not None:
                lower_series = confidence_intervals.iloc[:, 0]
                upper_series = confidence_intervals.iloc[:, 1]
                plt.fill_between(
                    lower_series.index, 
                    lower_series, 
                    upper_series, 
                    color='pink', 
                    alpha=0.3,
                    label='Confidence Interval'
                )
            
            plt.title(title, fontsize=14, fontweight='bold')
            plt.xlabel('Date', fontsize=12)
            plt.ylabel('Stock Price ($)', fontsize=12)
            plt.legend(fontsize=11)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            self.logger.error(f"Forecast vs actual plotting failed: {e}")
            raise
    
    def plot_multiple_series(self, data_dict: Dict[str, pd.Series], 
                           title: str = "Multiple Time Series",
                           colors: Optional[List[str]] = None) -> None:
        """
        Plot multiple time series on the same plot.
        
        Args:
            data_dict: Dictionary with series names as keys and data as values
            title: Plot title
            colors: Optional list of colors for each series
        """
        try:
            plt.figure(figsize=self.figure_size)
            
            if colors is None:
                colors = plt.cm.tab10(np.linspace(0, 1, len(data_dict)))
            
            for i, (name, data) in enumerate(data_dict.items()):
                plt.plot(data, label=name, color=colors[i], alpha=0.8)
            
            plt.title(title, fontsize=14, fontweight='bold')
            plt.xlabel('Date', fontsize=12)
            plt.ylabel('Value', fontsize=12)
            plt.legend(fontsize=11)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            self.logger.error(f"Multiple series plotting failed: {e}")
            raise
    
    def plot_density(self, data: pd.Series, title: str = "Density Plot") -> None:
        """
        Plot density plot of data.
        
        Args:
            data: Data to plot
            title: Plot title
        """
        try:
            plt.figure(figsize=self.figure_size)
            data.plot(kind='kde', linewidth=2)
            plt.title(title, fontsize=14, fontweight='bold')
            plt.xlabel('Value', fontsize=12)
            plt.ylabel('Density', fontsize=12)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            self.logger.error(f"Density plotting failed: {e}")
            raise
    
    def plot_rolling_statistics(self, data: pd.Series, window: int = 12,
                              title: str = "Rolling Statistics") -> None:
        """
        Plot rolling mean and standard deviation.
        
        Args:
            data: Time series data
            window: Rolling window size
            title: Plot title
        """
        try:
            rolling_mean = data.rolling(window=window).mean()
            rolling_std = data.rolling(window=window).std()
            
            plt.figure(figsize=self.figure_size)
            plt.plot(data, label='Original', alpha=0.7, color='blue')
            plt.plot(rolling_mean, label=f'Rolling Mean ({window})', color='red')
            plt.plot(rolling_std, label=f'Rolling Std ({window})', color='black')
            plt.title(title, fontsize=14, fontweight='bold')
            plt.xlabel('Date', fontsize=12)
            plt.ylabel('Value', fontsize=12)
            plt.legend(fontsize=11)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            self.logger.error(f"Rolling statistics plotting failed: {e}")
            raise
    
    def create_subplots(self, plots_config: List[Dict[str, Any]], 
                       main_title: str = "Analysis Dashboard") -> None:
        """
        Create subplots with multiple visualizations.
        
        Args:
            plots_config: List of dictionaries containing plot configurations
            main_title: Main title for the entire figure
        """
        try:
            n_plots = len(plots_config)
            n_cols = min(2, n_plots)
            n_rows = (n_plots + 1) // 2
            
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
            if n_plots == 1:
                axes = [axes]
            elif n_rows == 1:
                axes = axes.reshape(1, -1)
            
            for i, plot_config in enumerate(plots_config):
                row = i // n_cols
                col = i % n_cols
                ax = axes[row, col] if n_rows > 1 else axes[col]
                
                # Plot data
                data = plot_config['data']
                ax.plot(data, linewidth=1.5)
                ax.set_title(plot_config.get('title', f'Plot {i+1}'), fontweight='bold')
                ax.set_xlabel(plot_config.get('xlabel', 'Date'))
                ax.set_ylabel(plot_config.get('ylabel', 'Value'))
                ax.grid(True, alpha=0.3)
            
            # Hide empty subplots
            for i in range(n_plots, n_rows * n_cols):
                row = i // n_cols
                col = i % n_cols
                if n_rows > 1:
                    axes[row, col].set_visible(False)
                else:
                    axes[col].set_visible(False)
            
            plt.suptitle(main_title, fontsize=16, fontweight='bold')
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            self.logger.error(f"Subplot creation failed: {e}")
            raise
