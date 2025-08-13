#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon May  5 18:15:19 2025

@author: Jessica Angulo Capel
"""
from pathlib import Path
import numpy as np
import tifffile
from skimage import filters, morphology, exposure
from skimage.segmentation import relabel_sequential
from skimage.morphology import h_maxima, white_tophat, disk
from skimage.measure import regionprops, label
from scipy import ndimage as ndi
    
class CellSegmenter3D():
    def __init__(
            self,
            intensity_channel=None,
            min_overlap=0.2,
            max_centroid_dist = 3,
            skip_half: bool= False):
        """
        Parameters:
            intensity_channel (int or None): Channel index to use for segmentation if image has channels.
            min_overlap (float): Minimum overlap ratio between regions to consider as same object.
            max_centroid_dist (int): Max pixel distance between region centroids in adjacent slices.
            skip_half (bool): Skip every other Z-slice.
            
        """
        self.skip_half = skip_half
        self.max_centroid_dist = max_centroid_dist
        self.min_overlap = min_overlap
        self.intensity_channel = intensity_channel
        
    def load_images(self, file_path):
        
        # Load the TIFF stack
        image = tifffile.imread(file_path)
        # Move C to the last dimension
        if image.ndim == 4:
            image = np.transpose(image, (0, 2, 3, 1)) # Shape: [Z, X, Y, C]
        
        if self.skip_half:
            image = image[::2]  # keep every other Z-slice
        
        # Use selected channel if available
        if image.ndim == 4:  # [Z, Y, X, C]
            if self.intensity_channel is not None:
                if self.intensity_channel >= image.shape[-1]:
                    raise ValueError(f"Selected channel {self.intensity_channel} out of bounds for image with {image.shape[-1]} channels.")
                img = image[..., self.intensity_channel]  # → [Z, Y, X]
            else:
                raise ValueError("Image has multiple channels but no `intensity_channel` was specified.")
        
        if img.ndim != 3:
            raise ValueError(f"Expected 3D [Z, Y, X] after selecting channel, got {img.shape}")   

        return img           

    def segment_2d_slices(self, img):
        # Segment each slice independently
        masks_stacked = np.zeros_like(img, dtype=np.int32)
        
        for z in range(img.shape[0]):
            #Normalization and smoothing
            img2 = exposure.rescale_intensity(img[z], in_range='image', out_range=(0, 1))
            background = filters.gaussian(img2, sigma=10)
            background_removed = img2 - background
            background_removed = np.clip(background_removed, 0, 1)  # Keep valid range
            smoothed = filters.gaussian(background_removed, sigma=0.5)
            #Threshold to detect high-intensity regions
            threshold = smoothed.mean() + 3 * smoothed.std()
            binary = smoothed > threshold
            #Clean small objects
            cleaned = morphology.remove_small_objects(binary, min_size=10) #in pixels
            # Fill holes after object size filtering
            cleaned = ndi.binary_fill_holes(cleaned)
            #Remove large objects
            max_size = 200 #in pixels
            labeled_temp = label(cleaned)
            cleaned_final = np.zeros_like(cleaned, dtype=bool)
            for region in regionprops(labeled_temp):
                if region.area <= max_size:
                    cleaned_final[labeled_temp == region.label] = True
            # Watershed
            #distance = ndi.distance_transform_edt(cleaned_final)
            #coordinates = peak_local_max(
            #    distance,
            #    labels=cleaned_final,
            #    min_distance=5,
            #    exclude_border=False,
            #    footprint=np.ones((3, 3)),
            #)

            # Create binary marker mask
            #local_max = np.zeros_like(distance, dtype=bool)
            #local_max[tuple(coordinates.T)] = True  # convert coords to mask

            # Label markers and apply watershed
            #markers = ndi.label(local_max)[0]
            #separated = watershed(-distance, markers, mask=cleaned_final)
            
            #masks_stacked[z] = separated
            masks_stacked[z] = cleaned_final
        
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
                    if dist > self.max_centroid_dist:
                        continue

                    overlap = np.intersect1d(
                        np.ravel_multi_index(coords.T, labeled.shape),
                        np.ravel_multi_index(prev['coords'].T, labeled.shape)
                    )
                    if len(overlap) / len(coords) > self.min_overlap:
                        label_id = prev_id
                        break

                if label_id is None:
                    label_id = next_label
                    next_label += 1

                masks_3d[z][coords[:, 0], coords[:, 1]] = label_id
                current_regions[label_id] = {'centroid': centroid, 'coords': coords}

            previous_regions = current_regions

        masks_3d, _, _ = relabel_sequential(masks_3d)
        
        return masks_3d
    

    def segment_image(self, file_path):
        img = self.load_images(file_path)
        masks_2d = self.segment_2d_slices(img)
        masks_3d = self.connect_labels_3d(masks_2d)
        return img, masks_3d
    

if __name__ == '__main__':
    segmenter = CellSegmenter3D(intensity_channel=0)
    image_path = Path("Example images") / "your_image.tif"
    image, mask = segmenter.segment_image(image_path)
    
    # Save
    output_path = Path("output_masks") / (image_path.stem + "_masks.tif")
    tifffile.imwrite(output_path, mask.astype("uint16"))