import sys
import os
sys.path.append(os.path.abspath(os.path.join('..')))
from src.subvolume_utils import WpCalculations

from dotenv import load_dotenv
load_dotenv()

galaxy_lumo = os.getenv('galaxy_luminosity')
data_dir = os.getenv('data_dir')
bins = [0, 257, 627, 1730, 4126]

import numpy as np
if __name__ == "__main__":
    i = int(sys.argv[1])
    galaxies = galaxy_lumo
    clusters = f'{data_dir}ranked_richness_catalog.fit'
    current = WpCalculations(sub_ = 1, cbins = bins)
    rp_sim, wp_sim = current.wp_cross_calc(galaxies, clusters, h_var = 'lambda', counts = False, cbin_idx = i)
    top = bins[i+1] - bins[i]
    np.savez(f"{data_dir}wp_richness_{i+1:01d}_{top:04d}.npz", rp=rp_sim, wp=wp_sim)