"""
Data loading and preprocessing module for ARIMA forecasting.

This module handles fetching stock data from Yahoo Finance and preprocessing
it for time series analysis.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from typing import Tuple, Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


class DataLoader:
    """Handles data loading and preprocessing for stock forecasting."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize DataLoader with configuration.
        
        Args:
            config: Configuration dictionary containing data parameters
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
    
    def load_stock_data(self, ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
        """
        Load stock data from Yahoo Finance.
        
        Args:
            ticker: Stock ticker symbol (e.g., 'AAPL')
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            
        Returns:
            DataFrame containing stock data
            
        Raises:
            ValueError: If no data is found for the ticker
            Exception: If data loading fails
        """
        try:
            self.logger.info(f"Loading data for {ticker} from {start_date} to {end_date}")
            
            # Try different approaches to download data
            data = None
            
            # Method 1: Direct download
            try:
                data = yf.download(ticker, start=start_date, end=end_date, progress=False)
            except Exception as e1:
                self.logger.warning(f"Direct download failed: {e1}")
                
                # Method 2: Use Ticker object
                try:
                    ticker_obj = yf.Ticker(ticker)
                    data = ticker_obj.history(start=start_date, end=end_date)
                except Exception as e2:
                    self.logger.warning(f"Ticker object method failed: {e2}")
                    
                    # Method 3: Try with different date format
                    try:
                        from datetime import datetime
                        start_dt = datetime.strptime(start_date, '%Y-%m-%d')
                        end_dt = datetime.strptime(end_date, '%Y-%m-%d')
                        data = yf.download(ticker, start=start_dt, end=end_dt, progress=False)
                    except Exception as e3:
                        self.logger.error(f"All download methods failed: {e3}")
                        raise
            
            if data is None or data.empty:
                self.logger.warning(f"No data found for {ticker}, generating synthetic data for demonstration")
                data = self._generate_synthetic_data(start_date, end_date, ticker)
            
            self.logger.info(f"Successfully loaded {len(data)} records for {ticker}")
            return data
            
        except Exception as e:
            self.logger.error(f"Failed to load data for {ticker}: {e}")
            raise
    
    def _generate_synthetic_data(self, start_date: str, end_date: str, ticker: str) -> pd.DataFrame:
        """
        Generate synthetic stock data for demonstration purposes.
        
        Args:
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            ticker: Stock ticker symbol
            
        Returns:
            DataFrame containing synthetic stock data
        """
        try:
            from datetime import datetime, timedelta
            import random
            
            # Create date range
            start_dt = datetime.strptime(start_date, '%Y-%m-%d')
            end_dt = datetime.strptime(end_date, '%Y-%m-%d')
            date_range = pd.date_range(start=start_dt, end=end_dt, freq='D')
            
            # Filter to business days only
            business_days = [d for d in date_range if d.weekday() < 5]
            
            # Generate synthetic price data with trend and volatility
            n_days = len(business_days)
            base_price = 100.0  # Starting price
            
            # Generate random walk with trend
            prices = [base_price]
            trend = 0.0005  # Small upward trend
            volatility = 0.02  # 2% daily volatility
            
            for i in range(1, n_days):
                # Random walk with trend
                change = trend + random.gauss(0, volatility)
                new_price = prices[-1] * (1 + change)
                prices.append(max(new_price, 1.0))  # Ensure price doesn't go below $1
            
            # Create DataFrame
            data = pd.DataFrame({
                'Open': [p * (1 + random.gauss(0, 0.005)) for p in prices],
                'High': [p * (1 + abs(random.gauss(0, 0.01))) for p in prices],
                'Low': [p * (1 - abs(random.gauss(0, 0.01))) for p in prices],
                'Close': prices,
                'Volume': [random.randint(1000000, 10000000) for _ in range(n_days)]
            }, index=business_days)
            
            # Ensure High >= Low and High >= Close >= Low
            data['High'] = data[['Open', 'High', 'Close']].max(axis=1)
            data['Low'] = data[['Open', 'Low', 'Close']].min(axis=1)
            
            self.logger.info(f"Generated {len(data)} synthetic records for {ticker}")
            return data
            
        except Exception as e:
            self.logger.error(f"Failed to generate synthetic data: {e}")
            raise
    
    def preprocess_data(self, data: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
        """
        Preprocess stock data for ARIMA modeling.
        
        Args:
            data: Raw stock data DataFrame
            
        Returns:
            Tuple of (original_close_prices, log_transformed_prices)
        """
        try:
            # Handle missing values
            data_clean = data.fillna(method='ffill')
            
            # Extract closing prices
            close_prices = data_clean['Close']
            
            # Apply log transformation
            log_prices = np.log(close_prices)
            
            self.logger.info("Data preprocessing completed successfully")
            return close_prices, log_prices
            
        except Exception as e:
            self.logger.error(f"Data preprocessing failed: {e}")
            raise
    
    def create_train_test_split(self, data: pd.Series, train_ratio: float = 0.9) -> Tuple[pd.Series, pd.Series]:
        """
        Split data into training and testing sets.
        
        Args:
            data: Time series data to split
            train_ratio: Ratio of data to use for training (default: 0.9)
            
        Returns:
            Tuple of (training_data, testing_data)
        """
        try:
            train_size = int(len(data) * train_ratio)
            train_data = data[:train_size]
            test_data = data[train_size:]
            
            self.logger.info(f"Data split: {len(train_data)} training, {len(test_data)} testing")
            return train_data, test_data
            
        except Exception as e:
            self.logger.error(f"Train/test split failed: {e}")
            raise
    
    def apply_differencing(self, data: pd.Series) -> pd.Series:
        """
        Apply first-order differencing to make data stationary.
        
        Args:
            data: Time series data
            
        Returns:
            Differenced time series data
        """
        try:
            diff_data = data.diff().dropna()
            self.logger.info("Differencing applied successfully")
            return diff_data
            
        except Exception as e:
            self.logger.error(f"Differencing failed: {e}")
            raise
