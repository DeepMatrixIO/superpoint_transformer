import laspy
import numpy as np
import os
from pathlib import Path
from tqdm import tqdm

def create_tiled_pcs(filepath, num_tiles):
    print(f"Processing {filepath}")
    filepath = Path(filepath)

    las_data = laspy.read(filepath)
    points = np.vstack((las_data.x, las_data.y)).T
    
    mean = points.mean(axis=0)
    points_centered = points - mean

    cov_mat = np.cov(points_centered, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov_mat)

    direction = eigvecs[:, np.argmax(eigvals)]
    proj = points_centered @ direction

    edge_values = np.linspace(proj.min(), proj.max(), num_tiles+1)
    overlap = (edge_values[1] - edge_values[0]) * 0.1

    output_dir = f'{filepath.stem}_tiled'
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    for i in tqdm(range(num_tiles)):
        lo = edge_values[i] - (overlap if i > 0 else 0)
        hi = edge_values[i+1] + (overlap if i < num_tiles -1 else 0)
        mask = (proj >= lo) & (proj < hi)

        sub = laspy.LasData(las_data.header)
        sub.points = las_data.points[mask]
        sub_filepath = os.path.join(output_dir, f"chunk_{i}.laz")
        sub.write(sub_filepath)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input_dir")
    parser.add_argument("-nt", "--num_tiles", default=10)
    args = parser.parse_args()

    from pathlib import Path
    # input_dir = Path("/nfsshare-1/sid/pointcloud/RailCorridor/datasets")
    input_dir = Path(args.input_dir)
    num_tiles = args.num_tiles

    laz_filepaths = [fp for fp in input_dir.iterdir() if fp.is_file and fp.suffix == ".laz"]
    for fp in laz_filepaths:
        create_tiled_pcs(fp, 10)


