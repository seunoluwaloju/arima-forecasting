"""
Data validation module for ARIMA forecasting.

This module provides data quality checks and validation functions.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List
import logging

logger = logging.getLogger(__name__)


class DataValidator:
    """Handles data validation and quality checks."""
    
    def __init__(self):
        """Initialize DataValidator."""
        self.logger = logging.getLogger(__name__)
    
    def validate_data(self, data: pd.DataFrame, max_missing_ratio: float = 0.1) -> bool:
        """
        Validate data quality before processing.
        
        Args:
            data: DataFrame to validate
            max_missing_ratio: Maximum allowed ratio of missing values (default: 0.1)
            
        Returns:
            True if data passes validation
            
        Raises:
            ValueError: If data fails validation
        """
        try:
            if data.empty:
                raise ValueError("Data is empty")
            
            # Check for missing values
            missing_ratio = data.isnull().sum().sum() / (len(data) * len(data.columns))
            if missing_ratio > max_missing_ratio:
                raise ValueError(f"Too many missing values: {missing_ratio:.2%} > {max_missing_ratio:.2%}")
            
            # Check for sufficient data points
            if len(data) < 30:
                raise ValueError(f"Insufficient data points: {len(data)} < 30")
            
            # Check for constant values (no variance)
            numeric_cols = data.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                if data[col].nunique() <= 1:
                    raise ValueError(f"Column {col} has no variance (constant values)")
            
            self.logger.info("Data validation passed successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Data validation failed: {e}")
            raise
    
    def validate_time_series(self, data: pd.Series) -> bool:
        """
        Validate time series data specifically.
        
        Args:
            data: Time series data to validate
            
        Returns:
            True if time series passes validation
            
        Raises:
            ValueError: If time series fails validation
        """
        try:
            if data.empty:
                raise ValueError("Time series is empty")
            
            # Check for sufficient length
            if len(data) < 20:
                raise ValueError(f"Time series too short: {len(data)} < 20")
            
            # Check for all NaN values
            if data.isna().all():
                raise ValueError("Time series contains only NaN values")
            
            # Check for infinite values
            if np.isinf(data).any():
                raise ValueError("Time series contains infinite values")
            
            self.logger.info("Time series validation passed successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Time series validation failed: {e}")
            raise
    
    def get_data_summary(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Get summary statistics of the data.
        
        Args:
            data: DataFrame to summarize
            
        Returns:
            Dictionary containing data summary
        """
        try:
            summary = {
                'shape': data.shape,
                'columns': list(data.columns),
                'dtypes': data.dtypes.to_dict(),
                'missing_values': data.isnull().sum().to_dict(),
                'memory_usage': data.memory_usage(deep=True).sum(),
                'date_range': {
                    'start': data.index.min() if hasattr(data.index, 'min') else None,
                    'end': data.index.max() if hasattr(data.index, 'max') else None
                }
            }
            
            # Add numeric statistics
            numeric_cols = data.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                summary['numeric_summary'] = data[numeric_cols].describe().to_dict()
            
            return summary
            
        except Exception as e:
            self.logger.error(f"Failed to generate data summary: {e}")
            raise
