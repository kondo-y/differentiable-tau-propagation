# Preparing Input Data for Forward Simulation

This guide describes how to prepare the neuroimaging input files used by
[`examples/forward_simulation.ipynb`](../examples/forward_simulation.ipynb).

## Requirements

- [FSL](https://fsl.fmrib.ox.ac.uk/fsl/docs/) 6.0.7.7
- [FreeSurfer](https://surfer.nmr.mgh.harvard.edu/) 7.4.0
- Python with NumPy and NiBabel

## Source templates

The following templates are distributed with FSL 6.0.7.7:

| Input file | Description |
|---|---|
| `MNI152_T1_1mm.nii.gz` | MNI152 1 mm T1-weighted structural template |
| `FSL_HCP1065_tensor_1mm.nii.gz` | HCP1065 diffusion tensor template |

The FSL MNI templates are in MNI152NLin6Asym space. [The HCP1065 tensor template](https://brain.labsolver.org/hcp_template.html)
was produced by S. Wattington and colleagues using data from the Human
Connectome Project and is distributed under the FSL main license.

## 1. Generate the DK+aseg segmentation

Run FreeSurfer's `recon-all` on the FSL T1-weighted template:

```bash
recon-all \
  -s <subject_id> \
  -i <path_to>/MNI152_T1_1mm.nii.gz \
  -all \
  -qcache
```

This generates the `aparc+aseg.mgz` segmentation.

## 2. Register the segmentation to the template

Resample the segmentation to the original T1-weighted template:

```bash
mri_vol2vol \
  --mov <path_to>/aparc+aseg.mgz \
  --targ <path_to>/MNI152_T1_1mm.nii.gz \
  --regheader \
  --o <path_to>/aparc+aseg_in_MNI152.nii.gz \
  --nearest
```

## 3. Generate brain masks

The following example uses the FreeSurfer DK+aseg labels to generate white
matter, brain, and entorhinal cortex masks.

```python
import nibabel as nib
import numpy as np

# Load the registered DK+aseg label image.
dk_aseg_img = nib.load("<path_to>/aparc+aseg_in_MNI152.nii.gz")
dk_aseg = np.asanyarray(dk_aseg_img.dataobj)

# FreeSurfer white matter labels.
wm_labels = [2, 41, 77, 251, 252, 253, 254, 255, 7, 46]

# White matter and other non-gray-matter labels (ventricles, etc.).
non_gm_labels = wm_labels + [4, 5, 14, 43, 44, 15, 72, 31, 63, 0, 24]

white_mask = np.isin(dk_aseg, wm_labels)
gray_mask = ~np.isin(dk_aseg, non_gm_labels)
brain_mask = (wm_mask | gray_mask).astype(int)

# Bilateral entorhinal cortex.
ec_mask = np.isin(dk_aseg, [1006, 2006])

np.save("dk_atlas_label.npy", dk_aseg.astype(int))
np.save("dk_white_mask.npy", white_mask.astype(int))
np.save("dk_gray_mask.npy", gray_mask.astype(int))
np.save("dk_brain_mask.npy", brain_mask)
np.save("dk_ec_mask.npy", ec_mask.astype(int))
```

The label values follow FreeSurfer's `mri_binarize` white-matter and gray-matter
label definitions.

## 4. Convert the diffusion tensor template

Convert the FSL HCP1065 tensor template to NumPy format using NiBabel:

```python
import nibabel as nib
import numpy as np

dti = nib.load("<path_to>/FSL_HCP1065_tensor_1mm.nii.gz").get_fdata()
np.save("dti.npy", dti)
```

This conversion preserves the voxel array order returned by NiBabel. Do not
reorient the array unless the simulation code is also configured to use the
reoriented data.

## Output files

The preparation steps above generate the following NumPy files:

- `dk_gray_mask.npy`
- `dk_brain_mask.npy`
- `dk_ec_mask.npy`
- `dti.npy`

Place the files in the locations expected by
[`examples/forward_simulation.ipynb`](../examples/forward_simulation.ipynb).
