"""
Configuration management module for ARIMA forecasting.

This module handles loading and managing configuration settings.
"""

import os
from typing import Dict, Any, Optional
import logging

try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False
    yaml = None

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to the configuration file
        
    Returns:
        Dictionary containing configuration settings
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        yaml.YAMLError: If config file is invalid YAML
    """
    try:
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        with open(config_path, 'r') as file:
            config = yaml.safe_load(file)
        
        logger.info(f"Configuration loaded from {config_path}")
        return config
        
    except yaml.YAMLError as e:
        logger.error(f"Invalid YAML in config file: {e}")
        raise
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        raise


def get_default_config() -> Dict[str, Any]:
    """
    Get default configuration settings.
    
    Returns:
        Dictionary containing default configuration
    """
    return {
        'data': {
            'ticker': 'AAPL',
            'start_date': '2015-01-01',
            'end_date': '2023-12-31',
            'train_split': 0.9
        },
        'model': {
            'start_p': 1,
            'start_q': 1,
            'max_p': 5,
            'max_q': 5,
            'm': 1,
            'd': None,
            'seasonal': False,
            'start_P': 0,
            'D': 0,
            'test': 'adf',
            'trace': True
        },
        'visualization': {
            'figure_size': [12, 6],
            'save_plots': False,
            'plot_format': 'png'
        },
        'logging': {
            'level': 'INFO',
            'file': 'forecasting.log'
        }
    }


def merge_configs(user_config: Dict[str, Any], 
                 default_config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Merge user configuration with default configuration.
    
    Args:
        user_config: User-provided configuration
        default_config: Default configuration (uses get_default_config() if None)
        
    Returns:
        Merged configuration dictionary
    """
    if default_config is None:
        default_config = get_default_config()
    
    def deep_merge(base_dict: Dict[str, Any], update_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Recursively merge dictionaries."""
        result = base_dict.copy()
        
        for key, value in update_dict.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = deep_merge(result[key], value)
            else:
                result[key] = value
        
        return result
    
    return deep_merge(default_config, user_config)


def validate_config(config: Dict[str, Any]) -> bool:
    """
    Validate configuration settings.
    
    Args:
        config: Configuration dictionary to validate
        
    Returns:
        True if configuration is valid
        
    Raises:
        ValueError: If configuration is invalid
    """
    try:
        # Validate data section
        if 'data' not in config:
            raise ValueError("Missing 'data' section in configuration")
        
        data_config = config['data']
        required_data_keys = ['ticker', 'start_date', 'end_date']
        for key in required_data_keys:
            if key not in data_config:
                raise ValueError(f"Missing required data configuration: {key}")
        
        # Validate model section
        if 'model' not in config:
            raise ValueError("Missing 'model' section in configuration")
        
        model_config = config['model']
        if 'max_p' in model_config and model_config['max_p'] < 1:
            raise ValueError("max_p must be >= 1")
        if 'max_q' in model_config and model_config['max_q'] < 1:
            raise ValueError("max_q must be >= 1")
        
        # Validate visualization section
        if 'visualization' in config:
            viz_config = config['visualization']
            if 'figure_size' in viz_config:
                if not isinstance(viz_config['figure_size'], list) or len(viz_config['figure_size']) != 2:
                    raise ValueError("figure_size must be a list of two numbers")
        
        logger.info("Configuration validation passed")
        return True
        
    except Exception as e:
        logger.error(f"Configuration validation failed: {e}")
        raise


def save_config(config: Dict[str, Any], config_path: str) -> None:
    """
    Save configuration to YAML file.
    
    Args:
        config: Configuration dictionary to save
        config_path: Path where to save the configuration
    """
    try:
        with open(config_path, 'w') as file:
            yaml.dump(config, file, default_flow_style=False, indent=2)
        
        logger.info(f"Configuration saved to {config_path}")
        
    except Exception as e:
        logger.error(f"Failed to save configuration: {e}")
        raise
