# Does a three-pixel crop shift change where OpenCV finds a defect?

Sundas Malik · Independent Researcher

This research report compares OpenCV texture inspection methods on 319 MVTec AD images. The report includes methods, results and references.

## Reproduce the analysis

Install Python 3.12 and run `python -m pip install -r requirements.txt`. Run `python fetch.py` to download the images and masks from the pinned Voxel51 mirror. Run `python verify.py` to check their hashes. Run `python independent.py` and `python audit.py` to verify the two main methods. The saved results are included.

The source images are subject to MVTec AD's CC BY-NC-SA 4.0 license. Check the dataset terms at https://www.mvtec.com/research-teaching/datasets/mvtec-ad before downloading. Images are not bundled here.

## AI assistance

Sundas Malik developed the concept, ran the notebook and manually verified the computations. AI assisted with code development, initial analysis, formatting and error checking. External replication remains open.

## Citation

Sundas Malik. Does a three-pixel crop shift change where OpenCV finds a defect? 2026. See OpenCV-Texture-Study.pdf.
