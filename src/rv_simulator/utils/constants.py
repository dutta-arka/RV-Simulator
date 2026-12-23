"""
Physical and astronomical constants used in RV simulations.
"""

# Physical constants
SPEED_OF_LIGHT = 299792458.0      # m/s
SPEED_OF_LIGHT_KMS = 299792.458   # km/s
G = 6.67430e-11                   # m^3 kg^-1 s^-2

# VIPER TCES/TLS standard (VIPER Manual Section 7.4.2, p. 29)
VIPER_IP_HALF_SIZE = 70
POINTS_PER_ORDER = 2048

# Astronomical constants
M_SUN = 1.98847e30    # kg
M_EARTH = 5.9722e24   # kg

# Default observation / telescope settings (matching inst_DEFAULT.py)
DEFAULT_EXPTIME = 30.0
DEFAULT_RA_HOURS = 86.819720 / 15.0
DEFAULT_DEC_DEG = -51.06714
DEFAULT_TEL_LAT = -24.6268
DEFAULT_TEL_LON = -70.4045
DEFAULT_TEL_ELEV = 2648.0

# Default file templates
DEFAULT_OUTPUT_TEMPLATE = 'simulated_viper_data_{}.fits'
DEFAULT_TEMPLATE_FILE = 'template_viper_data_tpl.fits'
DEFAULT_FTS_FILE = 'FTS_default_TLS.fits'

# Compatibility aliases used by cli.py
OUTPUT_TEMPLATE = DEFAULT_OUTPUT_TEMPLATE
OUTPUT_TEMPLATE_FILE = DEFAULT_TEMPLATE_FILE

# TLS Echelle order wavelength ranges (Angstrom)
TLS_ORDER_WAVELENGTHS = [
    (4513.00, 4593.39), (4549.25, 4630.49), (4586.10, 4668.20),
    (4623.56, 4706.52), (4661.65, 4745.47), (4700.39, 4785.07),
    (4739.79, 4825.34), (4779.87, 4866.28), (4820.64, 4907.92),
    (4862.13, 4950.28), (4904.35, 4993.37), (4947.32, 5037.21),
    (4991.06, 5081.83), (5035.58, 5127.24), (5080.92, 5173.47),
    (5127.09, 5220.54), (5174.12, 5268.47), (5222.02, 5317.29),
    (5270.82, 5367.01), (5320.55, 5417.68), (5371.23, 5469.30),
    (5422.89, 5521.92), (5475.55, 5575.55), (5529.25, 5630.24),
    (5584.02, 5686.01), (5639.89, 5742.89), (5696.88, 5800.91),
    (5755.04, 5860.12), (5814.40, 5920.55), (5875.00, 5982.24),
    (5936.88, 6045.21), (6000.07, 6109.53), (6064.62, 6175.23),
    (6130.57, 6242.35), (6197.97, 6310.94), (6266.87, 6381.06),
    (6337.32, 6452.74), (6409.38, 6526.05), (6483.09, 6601.04),
    (6558.51, 6677.77), (6635.72, 6756.30), (6714.76, 6836.69),
    (6795.72, 6919.01), (6878.65, 7003.33), (6963.64, 7089.73),
    (7050.77, 7178.27), (7140.11, 7269.05), (7231.75, 7362.14),
    (7325.79, 7457.65), (7422.32, 7555.65), (7521.45, 7656.25),
]

DEFAULT_ORDER_RANGES = TLS_ORDER_WAVELENGTHS
