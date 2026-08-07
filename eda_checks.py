from pathlib import Path
import laspy
import time
import numpy as np
from tqdm import tqdm
import torch

# root = Path("Rail_data/rail_data/raw")
# filepaths = list(root.iterdir())

def read_las_or_laz(path: Path):
    las = laspy.read(path)
    return las

def check_histogram(las, filepath, threshold=50, num_bins=200):
    zmin = las.z.min()
    z = las.xyz[:, 2] - zmin

    print(f"min_z, max_z, {z.min()}, {z.max()}")

    fps = np.percentile(z, [0,25,50,75,100])
    print(f"five_points_summary: {fps}")

    min_z = fps[0]
    hist_upper_limit = min_z + threshold

    hist, bin_edges = np.histogram(z, bins=num_bins, range=(min_z, hist_upper_limit))
    max_density_idx = np.argmax(hist)
    ground_peak_z = (bin_edges[max_density_idx] + bin_edges[max_density_idx + 1]) / 2.0

    print(f"\n Histogram analysis (Z range: {min_z:.2f}, {hist_upper_limit:.2f}) ")
    print(f"\nPeak density bin centre (potential ground level): {ground_peak_z:.4f} ")
    print(f'\nBin width: {bin_edges[1]} - {bin_edges[0]} ')
    print(f"\nTotal points in analysed range: {hist.sum()}")

    cumulative = np.cumsum(hist) / hist.sum()
    threshold_suggestion_idx = np.searchsorted(cumulative, 0.05)
    suggested_lower_threshold = bin_edges[threshold_suggestion_idx]

    # print(f"\nSuggested starting point")
    # print(f"\nHeight covering lowest ~5% of points in range: {suggested_lower_threshold} ")
    print(f"\n {filepath} Recommended ground_threshold: {suggested_lower_threshold - min_z + 2.0} ")

    # np.savez(f"z_histogram_{filepath.name}.npz", hist=hist, bin_edges=bin_edges)
    # print(f"\nHistogram saved to z_histogram.npz with hist and bin_edges")
    print("==================================================")


def check_density(las, filepath):
    print(f"Checking density for {filepath.name}")
    x, y, z = las.x, las.y, las.z
    
    length = x.max() - x.min()
    width = y.max() - y.min()
    height = z.max() - z.min()

    volume = length * width * height
    density = len(x)/volume

    print(f"{filepath.name}: num_points: {len(x)}, length: {length:.4f}, width: {width:.4f}, height: {height:.4f}, volume: {volume:.4f}, density: {density:.4f}")


def main(input_dir):
    filepaths = list(input_dir.iterdir())
    for file in filepaths:
        las = read_las_or_laz(file)
        # check_histogram(las, file)
        check_density(las, file)
    # break

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input_dir")
    args = parser.parse_args()
    input_dir = Path(args.input_dir)

    main(input_dir)
