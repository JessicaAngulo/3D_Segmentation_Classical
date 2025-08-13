#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul  9 13:53:11 2025

@author: Jessica Angulo Capel
"""

import pandas as pd
import tifffile
import numpy as np
from numba import njit

@njit
def count_labels_numba(flat, max_label): #we separate the function because we use numba
    counts = np.zeros(max_label + 1, dtype=np.int64)
    for i in range(flat.size):
        label = flat[i]
        if label > 0:
            counts[label] += 1
    return counts

class cell_param():
    def __init__(
            self,
            z_spacing: int = 1.0,
            xy_spacing: int = 0.5,
            skip: bool= False, 
            min_volume_um3 = 800,
            max_volume_um3 = 8000):

        self.z_spacing = z_spacing
        self.xy_spacing = xy_spacing
        self.skip_half = skip
        self.min_volume_um3 = min_volume_um3
        self.max_volume_um3 = max_volume_um3

        
    def load_mask(self, file_path):
        # Load the TIFF stack
        masks_3d = tifffile.imread(file_path)  # Shape: [Z, X, Y]
        
        if self.skip_half:
            masks_3d = masks_3d[::2]  # keep every other Z-slice
            
        return masks_3d

    def quantification(self, masks_3d):
        # Sum voxels per label
        max_label = int(masks_3d.max())
        flat = masks_3d.ravel()
        
        voxel_counts = count_labels_numba(flat, max_label)
        
        labels = np.arange(1, len(voxel_counts))
        voxel_counts = voxel_counts[1:]  # skip label 0
                
        # Compute volumes
        voxel_volume_um3 = self.z_spacing * self.xy_spacing * self.xy_spacing
        volumes = voxel_counts * voxel_volume_um3
        
        # Filter labels based on volume range
        valid_mask = (volumes >= self.min_volume_um3) & (volumes <= self.max_volume_um3)
        valid_labels = labels[valid_mask]
        filtered_voxel_counts = voxel_counts[valid_mask]
        filtered_volumes = volumes[valid_mask]
        valid_labels_set = set(valid_labels.tolist()) #remove labels not in valid_labels from masks_3d
        filtered_mask = np.where(np.isin(masks_3d, list(valid_labels_set)), masks_3d, 0).astype(np.uint16)
        
        # Create dataframe with all data
        df = pd.DataFrame({
            'label': valid_labels.tolist(),
            'voxel_count': filtered_voxel_counts.tolist(),
            'volume_um3': filtered_volumes.tolist()
        })
        
        # Compute summary statistics
        mean_volume = df['volume_um3'].mean()
        median_volume = df['volume_um3'].median()
        std_volume = df['volume_um3'].std()
        cell_count = len(df)
        total_volume = df['volume_um3'].sum()

        # Create a vector of statistics
        stats_vector = np.array([cell_count, mean_volume, median_volume, std_volume, total_volume])
    
        return df, stats_vector, filtered_mask
    
def main():
    param_object = cell_param()
    image_to_segment = param_object.load_mask()
    df = param_object.quantification(image_to_segment)
    return df

if __name__ == '__main__':
    main()