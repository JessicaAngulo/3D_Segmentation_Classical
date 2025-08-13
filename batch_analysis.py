#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jun  6 09:48:42 2025

@author: Jessica Angulo Capel
"""
from pathlib import Path
import tifffile
from Segmentation_3D_batch import CellSegmenter3D
from cell_param_batch import cell_param
from Volume_3D import SampleSegmentator3D
import matplotlib.pyplot as plt
import napari


# Define folder path relative to the script's location
project_root = Path.cwd()
image_folder = project_root / "Example images"

# Output directory for masks
mask_dir = project_root / "output_masks"
mask_dir.mkdir(exist_ok=True)

#Load segmentation class
segmentator = CellSegmenter3D(
    skip_half=False,
    max_centroid_dist=3,
    min_overlap=0.2,
    intensity_channel=1
)

# Loop to segment each image
for file_path in image_folder.glob("*.tif"):
    image, masks_3d = segmentator.segment_image(file_path)
    output_path = mask_dir / (file_path.stem + "_masks.tif")
    tifffile.imwrite(output_path, masks_3d.astype("uint16"))


# Visualize result of last image
#z = 3
#fig, ax = plt.subplots(1, 2, figsize=(12, 6))
#ax[0].imshow(image[z, :, :], cmap='gray')
#ax[0].set_title(f"Image - Slice {z}")
#ax[1].imshow(masks_3d[z], cmap='nipy_spectral')
#ax[1].set_title(f"Mask - Slice {z}")
#for a in ax:
#    a.axis('off')
#plt.tight_layout()
#plt.show()


viewer = napari.Viewer()
#viewer.add_image(image, name='raw', channel_axis=-1)
viewer.add_labels(masks_3d, name='cell mask 3d')
napari.run()


# Upload another mask and image from a previous analysis
#masks_3d = tifffile.imread("/home/jessica/Documents/3D_cell_Segmentation/3D_cell_segmentation_Cellpose/output_masks/10-13-03_1211 sat1 r 08142024_2_small_img_masks.tif")
#image = tifffile.imread("/home/jessica/Documents/3D_cell_Segmentation/3D_cell_segmentation_Cellpose/Example images/10-13-03_1211 sat1 r 08142024_2_small_img.tif")
#file_path = "/home/jessica/Documents/3D_cell_Segmentation/3D_segmentation_morfo/Example images/10-13-03_1211sat1r08142024_2.tif"
#mask_dir = Path("output_masks")
#mask_dir.mkdir(exist_ok=True)

## Cell parameter quantification
# Load cell_param_batch class
cell_param = cell_param(
    z_spacing = 5,
    xy_spacing = 10, 
    min_volume_um3 = 50000,
    max_volume_um3 = 600000)

# Loop to calculate for each image
project_root = Path.cwd()
mask_dir = project_root / "output_masks"
mask_dir.mkdir(exist_ok=True)
all_stats = []  # list of statistics per image

for file_path in mask_dir.glob("*.tif"):
    masks_3d = cell_param.load_mask(file_path)
    df, stats_vector, filtered_mask = cell_param.quantification(masks_3d)
    output_path = mask_dir / (file_path.stem + "_filt.tif")
    tifffile.imwrite(output_path, filtered_mask.astype("uint16"))
    all_stats.append([file_path.stem] + stats_vector.tolist())
    results_dir = Path("cell_parameters")
    results_dir.mkdir(exist_ok=True)
    results_path = results_dir / (file_path.stem + "_results.csv")
    df.to_csv(results_path, index=False)
    print(f"Saved results to: {results_path}")


## Calculation of the whole sample volume
# Define folder path relative to the script's location
project_root = Path.cwd()
image_folder = project_root / "Example images"

#Load segmentation class
segmentator = SampleSegmentator3D(intensity_channel=0,
                                  z_spacing=10,
                                  xy_spacing=10)

# Loop to segment each image
for file_path, row in zip(image_folder.glob("*.tif"), all_stats):
    total_volume_um3, _ = segmentator.segment_image(file_path)
    stem = file_path.stem
    #Update the corresponding row in all_stats
    row.append(total_volume_um3)
    



