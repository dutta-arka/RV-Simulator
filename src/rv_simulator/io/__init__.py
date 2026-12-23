"""Input/Output functionality for RV simulator."""

from .spectrum_reader import read_spectrum_csv, read_orders_from_file
from .fits_handler import (
    infer_fts_format,
    read_FTS_fits,
    read_FTS_fits_auto,
    write_default_fits,
    slice_orders,
    load_original_orders,
    auto_detect_orders_from_fits,
)
from .config_parser import load_config, config_to_cli_args

__all__ = [
    "read_spectrum_csv",
    "read_orders_from_file",
    "infer_fts_format",
    "read_FTS_fits",
    "read_FTS_fits_auto",
    "write_default_fits",
    "slice_orders",
    "load_original_orders",
    "auto_detect_orders_from_fits",
    "load_config",
    "config_to_cli_args",
]
