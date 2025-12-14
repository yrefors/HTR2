"""
Debug logging utility for training diagnostics.
Logs debug output to a file instead of stdout.
"""

import logging
import os
from datetime import datetime


def setup_debug_logger(log_dir="logs", debug_enabled=True):
    """
    Set up a debug logger that writes to a file.
    
    Args:
        log_dir: directory to store log files (default: "logs")
        debug_enabled: whether to enable debug logging (default: True)
    
    Returns:
        logger: configured logger instance
    """
    if not debug_enabled:
        # Return a no-op logger
        logger = logging.getLogger('debug_logger_noop')
        logger.addHandler(logging.NullHandler())
        return logger
    
    # Create logs directory if it doesn't exist
    os.makedirs(log_dir, exist_ok=True)
    
    # Generate log filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"debug_{timestamp}.log")
    
    # Configure logger
    logger = logging.getLogger('debug_logger')
    logger.setLevel(logging.DEBUG)
    
    # Remove any existing handlers to avoid duplicates
    logger.handlers.clear()
    
    # File handler
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    
    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.info(f"Debug logging started. Log file: {log_file}")
    
    return logger


def get_debug_logger():
    """Get the debug logger instance."""
    return logging.getLogger('debug_logger')
