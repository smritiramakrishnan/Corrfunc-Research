import sys
import os
import numpy as np
import fitsio

from sklearn.neighbors import BallTree

sys.path.append(os.path.abspath(os.path.join('..')))

gal_file = os.getenv('galaxy_luminosity')

galaxies, header = fitsio.read(gal_file, header=True)
gal_x = galaxies['px']
gal_y = galaxies['py']
gal_z = galaxies['pz']
gal_lumo = galaxies['M_z']

gal_position = np.dstack(np.array([gal_x, gal_y, gal_z]))

gal_ball_tree = BallTree(gal_position[0])
gal_proxy_skl = []

for i in range(0, len(gal_z)):
    proxy = gal_ball_tree.query_radius(gal_position[0][i:i+1], r=8, count_only=True)
    gal_proxy_skl.append(proxy)

np.savez('balltree_proxy_03_01.npz', proxy = np.array(gal_proxy_skl), luminosity = gal_lumo)