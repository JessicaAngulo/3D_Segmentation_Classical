#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon May  5 18:15:19 2025

@author: Jessica Angulo Capel
"""
from pathlib import Path
import numpy as np
import tifffile
from skimage.measure import regionprops, label
from skimage.segmentation import relabel_sequential
from skimage import exposure
from scipy.ndimage import binary_fill_holes
    
class SampleSegmentator3D():
    def __init__(
            self,
            intensity_channel=None, 
            z_spacing: int = 1.0,
            xy_spacing: int = 0.5):
        """
        Parameters:
            intensity_channel (int or None): Channel index to use for segmentation if image has channels.
            
        """
        self.intensity_channel = intensity_channel
        self.z_spacing = z_spacing
        self.xy_spacing = xy_spacing
        
    def load_images(self, file_path):
        # Load the TIFF stack
        img = tifffile.imread(file_path)
        return img

    def segment_2d_slices(self, img):
        # Segment each slice independently
        masks_stacked = np.zeros_like(img, dtype=np.int32)
        
        for z in range(img.shape[0]):
            # Normalization
            img2 = exposure.rescale_intensity(img[z], in_range='image', out_range=(0, 1))
            # Threshold to detect high-intensity regions
            threshold = img2.mean() #very broad threshold
            binary = img2 > threshold
            binary = binary_fill_holes(binary)
            label_image = label(binary)
            regions, counts = np.unique(label_image, return_counts=True)
            if len(counts) > 1:
                largest_label = regions[1:][np.argmax(counts[1:])]
                final_mask = (label_image == largest_label).astype(np.uint8)
            else:
                final_mask = np.zeros_like(binary, dtype=np.uint8)  # fallback if no object
            masks_stacked[z] = final_mask
        
        return masks_stacked
        
    def connect_labels_3d(self, masks_stacked):
        masks_3d = np.zeros_like(masks_stacked, dtype=np.int32)
        next_label = 1
        previous_regions = {}

        for z in range(masks_stacked.shape[0]):
            labeled = label(masks_stacked[z])
            props = regionprops(labeled)
            current_regions = {}

            for region in props:
                centroid = region.centroid
                coords = region.coords
                label_id = None

                for prev_id, prev in previous_regions.items():
                    dist = np.linalg.norm(np.array(prev['centroid']) - np.array(centroid))
                    if dist > 100:
                        continue

                    overlap = np.intersect1d(
                        np.ravel_multi_index(coords.T, labeled.shape),
                        np.ravel_multi_index(prev['coords'].T, labeled.shape)
                    )
                    if len(overlap) / len(coords) > 0.3:
                        label_id = prev_id
                        break

                if label_id is None:
                    label_id = next_label
                    next_label += 1

                masks_3d[z][coords[:, 0], coords[:, 1]] = label_id
                current_regions[label_id] = {'centroid': centroid, 'coords': coords}

            previous_regions = current_regions

        masks_3d, _, _ = relabel_sequential(masks_3d)
        
        # Calculation of the whole volume
        voxel_volume_um3 = self.z_spacing * self.xy_spacing * self.xy_spacing
        voxel_count = np.count_nonzero(masks_3d)
        total_volume_um3 = voxel_count * voxel_volume_um3
        
        return masks_3d, total_volume_um3
    

    def segment_image(self, file_path):
        img = self.load_images(file_path)
        masks_2d = self.segment_2d_slices(img)
        masks_3d, total_volume_um3 = self.connect_labels_3d(masks_2d)
        
        return total_volume_um3, masks_3d
    

if __name__ == '__main__':
    segmenter = SampleSegmentator3D(intensity_channel=0)
    image_path = Path("Example images") / "your_image.tif"
    image, mask = segmenter.segment_image(image_path)
    
    # Save
    output_path = Path("output_masks") / (image_path.stem + "_masks.tif")
    tifffile.imwrite(output_path, mask.astype("uint16"))