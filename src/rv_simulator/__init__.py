"""
RV-Simulator: A package for simulating VIPER-compatible radial velocity observations.
"""

__version__ = "0.2.0"
__author__ = "Arkaprova Dutta"

from .core.doppler import apply_rv_shift, simulate_stellar_rv
from .core.keplerian import calculate_keplerian_rv, simulate_planetary_system, solve_kepler
from .core.convolution import (
    convolve_IP_on_uniform_grid,
    create_instrument_grids,
    create_curved_order_grid,
    build_ip_kernel,
)
from .io.spectrum_reader import read_spectrum_csv, read_orders_from_file, auto_detect_orders_from_fits
from .io.fits_handler import (
    infer_fts_format,
    read_FTS_fits,
    read_FTS_fits_auto,
    write_default_fits,
)
from .io.config_parser import load_config, config_to_cli_args
from .utils.constants import (
    SPEED_OF_LIGHT,
    DEFAULT_ORDER_RANGES,
    POINTS_PER_ORDER,
    VIPER_IP_HALF_SIZE,
    OUTPUT_TEMPLATE,
    OUTPUT_TEMPLATE_FILE,
)

__all__ = [
    "__version__",
    "apply_rv_shift",
    "simulate_stellar_rv",
    "calculate_keplerian_rv",
    "simulate_planetary_system",
    "solve_kepler",
    "convolve_IP_on_uniform_grid",
    "create_instrument_grids",
    "create_curved_order_grid",
    "build_ip_kernel",
    "read_spectrum_csv",
    "read_orders_from_file",
    "auto_detect_orders_from_fits",
    "infer_fts_format",
    "read_FTS_fits",
    "read_FTS_fits_auto",
    "write_default_fits",
    "load_config",
    "config_to_cli_args",
    "SPEED_OF_LIGHT",
    "DEFAULT_ORDER_RANGES",
    "POINTS_PER_ORDER",
    "VIPER_IP_HALF_SIZE",
    "OUTPUT_TEMPLATE",
    "OUTPUT_TEMPLATE_FILE",
]
