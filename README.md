# Building candidate detection from imagery

This Python exercise segments bright regions in a bundled image and outlines candidate buildings. Run from the repository root with Python 3.11 in a virtual environment:

```sh
python -m pip install -r requirements.txt
python main.py
```

The script loads `3.png`, smooths its grayscale image with a 7 × 7 Gaussian kernel, combines an Otsu mask with Canny edges, then applies morphological closing and opening. It keeps external contours larger than 300 pixels². The montage and overlay are written under `outputs/`. Set `MPLBACKEND=Agg` for headless execution.

The thresholds and structuring elements use image pixels. Bright objects can produce false positives, and touching regions can merge. Ground-truth labels and detection metrics are unavailable. This is a classical image-processing experiment.
