import logging
import sys
from datetime import datetime

def setup_logger(name: str = "agentic_profile_matching"):
    """Set up a production-grade logger."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Console Handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    
    # File Handler
    log_filename = f"logs_{datetime.now().strftime('%Y%m%d')}.log"
    fh = logging.FileHandler(log_filename)
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    
    return logger

logger = setup_logger()

def format_json_response(success: bool, data: dict = None, message: str = ""):
    """Standardized JSON response format."""
    return {
        "success": success,
        "timestamp": datetime.now().isoformat(),
        "data": data or {},
        "message": message
    }
