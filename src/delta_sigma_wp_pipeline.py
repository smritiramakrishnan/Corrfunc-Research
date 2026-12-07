import os
from dotenv import load_dotenv
import sys
import subprocess

print ('starting imports...')

from scipy import spatial
from sklearn.neighbors import BallTree
import fitsio
import yaml
import numpy as np
import matplotlib.pyplot as plt
import Corrfunc
import math
from astropy.table import Table
from subvolume_utils import WpCalculations
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import traceback

plt.style.use('MNRAS')

sys.path.append(os.path.abspath(os.path.join('..')))
load_dotenv()

data_dir = os.getenv('data_dir')
yml_file = os.getenv('galaxy_yml')

def data_to_proxy_2d(gal_file, ranked_proxy, radius, weighting, lumo_scheme, luminosity): 
    print ('running 2d proxy calculator\nweighting = ', weighting)
    galaxies = fitsio.read(gal_file)
    gal_x = galaxies['px']
    gal_y = galaxies['py']
    gal_z = galaxies['pz']
    v_x = galaxies['vx']
    v_y = galaxies['vy']
    v_z = galaxies['vz']
    gal_lumo = galaxies['M_z']

    boxsize = np.ceil(max(gal_x))
    test = []

    # using cKD Tree
    gal_position_2d = np.dstack(np.array([gal_x, gal_y]))
    gal_tree_2d = spatial.cKDTree(gal_position_2d[0], boxsize = boxsize)
    gal_proxy_count = []

    if (luminosity < 0):
        if(lumo_scheme >= 3):
            print("proxy counts center luminosity filtering")
            for i in range(len(gal_x)):
                position = gal_position_2d[0][i]
                proxy = np.asarray(gal_tree_2d.query_ball_point(position, radius))
                deltaz = np.asarray(gal_z[proxy] - gal_z[i])
                deltaz = deltaz - (boxsize * np.round(deltaz/boxsize))
                proxy = proxy[np.abs(deltaz) < 30]
                proxy = proxy[proxy != i]
                gal_proxy_count.append(len(proxy))
        elif (lumo_scheme > 0):
            print("proxy count either proxy filtering or\n proxy + center filtering")
            for i in range(len(gal_x)):
                position = gal_position_2d[0][i]
                proxy = np.asarray(gal_tree_2d.query_ball_point(position, radius))
                deltaz = np.asarray(gal_z[proxy] - gal_z[i])
                deltaz = deltaz - (boxsize * np.round(deltaz/boxsize))
                proxy = proxy[np.abs(deltaz) < 30]
                proxy = proxy[proxy != i]
                bright = np.asarray(gal_lumo[proxy]) < luminosity
                proxy_count = len(proxy[bright])
                gal_proxy_count.append(proxy_count) 
        else: 
            print ('Luminosity ranked')
            gal_proxy_count = -gal_lumo  
    else:
        print("no luminosity: only proxy counts")
        for i in range(len(gal_x)):
            position = gal_position_2d[0][i]
            proxy = np.asarray(gal_tree_2d.query_ball_point(position, radius))
            deltaz = np.asarray(gal_z[proxy] - gal_z[i])
            deltaz = deltaz - (boxsize * np.round(deltaz/boxsize))
            proxy = proxy[np.abs(deltaz) < 30]
            proxy = proxy[proxy != i]

            if weighting: 
                deltay = np.asarray(gal_y[proxy] - gal_y[i]) 
                deltay = deltay - (boxsize * np.round(deltay/boxsize))
                deltax = np.asarray(gal_x[proxy] - gal_x[i]) 
                deltax = deltax - (boxsize * np.round(deltax/boxsize))
                dist = np.sqrt(deltax**2 + deltay**2)
                dist = dist[dist > 0]
                if(len(dist) > 0):
                    test.append(max(dist))
                weights = 1/dist
                gal_proxy_count.append(np.sum(weights))
            else:
                gal_proxy_count.append(len(proxy))

    table = Table()

    if (luminosity < 0 and lumo_scheme >= 2):
        print(len(gal_proxy_count))
        idx_bool = gal_lumo < luminosity
        gal_proxy_count = np.asarray(gal_proxy_count)[idx_bool]
        ranked_indices = np.argsort(gal_proxy_count)[::-1]
        table['idx'] = ranked_indices
        table['px'] = (np.array(gal_x)[idx_bool])[ranked_indices]
        table['py'] = (np.array(gal_y)[idx_bool])[ranked_indices]
        table['pz'] = (np.array(gal_z)[idx_bool])[ranked_indices]
        table['vx'] = (np.array(v_x)[idx_bool])[ranked_indices]
        table['vy'] = (np.array(v_y)[idx_bool])[ranked_indices]
        table['vz'] = (np.array(v_z)[idx_bool])[ranked_indices]
        table['proxy'] = np.array(gal_proxy_count)[ranked_indices]

        print(len(gal_proxy_count))
        print(gal_proxy_count[0])   
    else:
        ranked_indices = np.argsort(gal_proxy_count)[::-1]
        table['idx'] = ranked_indices
        table['px'] = np.array(gal_x)[ranked_indices]
        table['py'] = np.array(gal_y)[ranked_indices]
        table['pz'] = np.array(gal_z)[ranked_indices]
        table['vx'] = np.array(v_x)[ranked_indices]
        table['vy'] = np.array(v_y)[ranked_indices]
        table['vz'] = np.array(v_z)[ranked_indices]
        table['proxy'] = np.array(gal_proxy_count)[ranked_indices]
            
    table.write(f'{data_dir}{ranked_proxy}')

def data_to_proxy_catalog(gal_file, ranked_proxy, radius, weighting, lumo_scheme, luminosity, cKD):
    galaxies = fitsio.read(gal_file)
    gal_x = galaxies['px']
    gal_y = galaxies['py']
    gal_z = galaxies['pz']
    v_x = galaxies['vx']
    v_y = galaxies['vy']
    v_z = galaxies['vz']

    boxsize = np.ceil(max(gal_x))
    gal_lumo = galaxies['M_z']
    gal_proxy_count = []

    if (cKD):
        if (luminosity < 0):
            if (lumo_scheme > 0):
                print("proxy count either proxy filtering or\n proxy + center filtering")
                gal_position = np.dstack(np.array([gal_x, gal_y, gal_z]))
                gal_tree = spatial.cKDTree(gal_position[0], boxsize=boxsize)
                for i in range(0, len(gal_position[0])):
                    position = gal_position[0][i]
                    proxy = np.asarray(gal_tree.query_ball_point(position, radius))
                    proxy = proxy[proxy != i]
                    bright = np.asarray(gal_lumo[proxy]) < luminosity
                    proxy_count = len(proxy[bright])
                    gal_proxy_count.append(proxy_count)     
            else: 
                print("Luminosity ranked")
                gal_proxy_count = -gal_lumo 
        else:
            print("no luminosity: only proxy counts")
            gal_position = np.dstack(np.array([gal_x, gal_y, gal_z]))
            gal_tree = spatial.cKDTree(gal_position[0], boxsize=round(max(gal_x)))
            if (weighting):
                for i in range(0, len(gal_x)):
                    position = gal_position[0][i]
                    proxy = gal_tree.query_ball_point(position, radius)
                    delta = np.asarray(gal_position[0][proxy]) - position
                    delta -= boxsize * np.round(delta / boxsize)
                    dists = np.linalg.norm(delta, axis=1)
                    nonzero = dists != 0
                    proxy_count = np.sum(1.0/dists[nonzero])
                    gal_proxy_count.append(proxy_count)
            else:
                for i in range(0, len(gal_x)):
                    position = gal_position[0][i]
                    proxy = np.asarray(gal_tree.query_ball_point(position, radius))
                    proxy = proxy[proxy != i]
                    proxy_count = len(proxy)
                    gal_proxy_count.append(proxy_count)     
    # For future development; not used in 3D scheme   
    else:
        gal_position = np.dstack(np.array([gal_x, gal_y, gal_z]))
        gal_ball_tree = BallTree(gal_position[0])
        for i in range(0, len(gal_z)):
            proxy = gal_ball_tree.query_radius(gal_position[0][i:i+1], r=radius, count_only=True)
            gal_proxy_count.append(proxy)

    table = Table()

    if (luminosity < 0 and lumo_scheme == 2):
        print(len(gal_proxy_count))
        idx_bool = gal_lumo < luminosity
        gal_proxy_count = np.asarray(gal_proxy_count)[idx_bool]
        ranked_indices = np.argsort(gal_proxy_count)[::-1]
        table['idx'] = ranked_indices
        table['px'] = (np.array(gal_x)[idx_bool])[ranked_indices]
        table['py'] = (np.array(gal_y)[idx_bool])[ranked_indices]
        table['pz'] = (np.array(gal_z)[idx_bool])[ranked_indices]
        table['vx'] = (np.array(v_x)[idx_bool])[ranked_indices]
        table['vy'] = (np.array(v_y)[idx_bool])[ranked_indices]
        table['vz'] = (np.array(v_z)[idx_bool])[ranked_indices]
        table['proxy'] = np.array(gal_proxy_count)[ranked_indices]
        print(len(gal_proxy_count))
        print(gal_proxy_count[0])
    else:
        ranked_indices = np.argsort(gal_proxy_count)[::-1]
        table['idx'] = ranked_indices
        table['px'] = np.array(gal_x)[ranked_indices]
        table['py'] = np.array(gal_y)[ranked_indices]
        table['pz'] = np.array(gal_z)[ranked_indices]
        table['vx'] = np.array(v_x)[ranked_indices]
        table['vy'] = np.array(v_y)[ranked_indices]
        table['vz'] = np.array(v_z)[ranked_indices]
        table['proxy'] = np.array(gal_proxy_count)[ranked_indices]
        
    table.write(f'{data_dir}{ranked_proxy}')

def proxy_catalog_to_richness_catalog(ranked_proxy, ranked_richness, gal_file,
                                      yml = yml_file):
    result = subprocess.run([sys.executable, "-m", "hod.model.calc_richness_halo", yml, ranked_proxy, gal_file],
                    capture_output=True, text=True, check=True)
                    #check=True)
    out_fname = next(
        line.split("=", 1)[1]
        for line in result.stdout.splitlines()
        if line.startswith("OUTFNAME=")
    )

    data = fitsio.read(out_fname)
    richness = data['lambda']
    sorted = np.argsort(-richness)

    table = Table()

    table['px'] = np.array(data['px'])[sorted]
    table['py'] = np.array(data['py'])[sorted]
    table['pz'] = np.array(data['pz'])[sorted]
    table['lambda'] = richness[sorted]
    table['haloid'] = data['haloid'][sorted]
    table['proxy'] = data['mass_host'][sorted]

    table.write(f'{data_dir}{ranked_richness}')

def richness_catalog_wp(args):
    try:
        ranked_richness, gal_lumo, wp_richness, i = args
        data_dir = os.getenv('data_dir')
        bins = [0, 257, 627, 1730, 4126]

        clusters = f'{data_dir}{ranked_richness}'
        current = WpCalculations(sub_ = 1, cbins = bins)
        rp_sim, wp_sim = current.wp_cross_calc(gal_lumo, clusters, h_var = 'lambda', counts = False, cbin_idx = i)
        top = bins[i+1] - bins[i]
        np.savez(f"{data_dir}{wp_richness}_{i+1:01d}_{top:04d}.npz", rp=rp_sim, wp=wp_sim)
    except Exception as e: 
        traceback.print_exc()
        raise

def richness_catalog_to_dS(ranked_richness, dark_matter, deltaSigma_file):
    result = subprocess.run([sys.executable, "-m", "hod.utils.measure_lensing", 
                             dark_matter, ranked_richness, deltaSigma_file, "1"])

def mass_wp(args):
    try:
        halo, gal_lumo, wp_mass, i = args
        data_dir = os.getenv('data_dir')
        bins = [0, 257, 627, 1730, 4126]

        current = WpCalculations(sub_ = 1, cbins = bins)
        rp_sim, wp_sim = current.wp_cross_calc(gal_lumo, halo, h_var = 'M200m', counts = False, cbin_idx = i)
        top = bins[i+1] - bins[i]
        np.savez(f"{data_dir}{wp_mass}_{i+1:01d}_{top:04d}.npz", rp=rp_sim, wp=wp_sim)
    except Exception as e: 
        traceback.print_exc()
        raise

def mass_to_dS(halos, dark_matter, deltaSigma_file):
    result = subprocess.run([sys.executable, "-m", "hod.utils.measure_lensing", 
                             dark_matter, halos, deltaSigma_file, "0"])

if __name__ == "__main__":

    # imports and variable setups
    input_yaml = "pipeline_input.yml"
    with open(input_yaml, "r") as f:
        try: 
            cfg = yaml.safe_load(f)
        except yaml.YAMLError as exc:
            print(exc)

    gal_file = os.getenv("galaxy_luminosity")
    dark_matter = os.getenv("dark_matter")
    halo = os.getenv("halo_flamingo")
    data_dir = os.getenv("data_dir")

    prefix = cfg["prefix"]
    env = cfg["env"]
    radius = cfg["radius"]
    weighting = cfg["weighting"]
    luminosity = cfg["luminosity"]
    lumo_scheme = cfg["lumo_scheme"]
    cKD = cfg.get("cKD", True)

    if (env == 3 and lumo_scheme > 2):
        print("3D scheme does not work with luminosity-filtered centers")

    # Double checking inputs
    print(prefix)
    print('radius: ', radius, '\nweighting: ', weighting, '\nenv: ', env, 
          'D\nluminosity: ', luminosity, '\ncKD: ', cKD, '\nlumo_scheme: ', lumo_scheme)

    # Pipeline: data to proxy catalog
    print('Starting data to proxy catalog step...')
    if (env == 2):
        data_to_proxy_2d(gal_file, f'{prefix}_ranked_proxy.fit', radius = radius, weighting = weighting, 
                         lumo_scheme=lumo_scheme, luminosity=luminosity)
    else:
        data_to_proxy_catalog(gal_file, f'{prefix}_ranked_proxy.fit', radius = radius, weighting= weighting, 
                            luminosity = luminosity, lumo_scheme = lumo_scheme, cKD = cKD)

    # Proxy catalog to richness catalog
    print('Finished data to proxy catalog step --> starting proxy to richness catalog step')
    proxy_catalog_to_richness_catalog(f'{prefix}_ranked_proxy.fit', f'{prefix}_ranked_richness.fit', gal_file)

    # Richness catalog to wp
    print('Finished proxy to richness catalog step --> starting richness catalog wp step')
    with ProcessPoolExecutor(max_workers=4) as pool:
        args = [(f'{prefix}_ranked_richness.fit', gal_file, f'{prefix}_wp_richness', i) for i in range(4)]
        for result in pool.map(richness_catalog_wp, args):
            if result: print(result)

    # richness catalog to ∆∑
    print('Finished richness catalog wp step --> starting richness_catalog dS step')
    richness_catalog_to_dS(f'{prefix}_ranked_richness.fit', dark_matter, f'{prefix}_deltaSigma_richness')

    ################
    # The following 2 steps can be omitted for runs if ideal has already been computer
    ################
    
    # halo wp
    print('mass wp')
    with ProcessPoolExecutor(max_workers=4) as pool:
        args = [(halo, gal_file, f'{prefix}_mass_wp', i) for i in range(4)]
        for result in pool.map(mass_wp, args):
            print(result)

    # halo ∆∑
    print('mass dS')
    mass_to_dS(halo, dark_matter, f'{prefix}_mass_dS')
