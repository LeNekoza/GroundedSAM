# GroundedSAM

A personal repository combining Grounding DINO and Segment Anything (SAM) to provide text-prompted image segmentation. This project experiments with using natural-language grounding (from Grounding DINO) together with the high-quality masks from SAM to produce guided segmentations based on text prompts.

## Highlights

- Text-prompted segmentation: give a short text prompt (e.g., "a red car", "person with a hat") and obtain a segmentation mask for the grounded object.
- Combines object grounding (Grounding DINO) with mask generation (SAM).
- Simple entry point: `app.py` for running inference; `test_cuda.py` to verify CUDA/PyTorch setup on Windows.

## Repository contents

- `app.py` — example runner / entry point for inference (text-prompt -> segmentation).
- `install_pytorch_cuda.bat` — helper script for installing a CUDA-enabled PyTorch build on Windows (use with care).
- `requirements.txt` — Python dependencies for the repository.
- `test_cuda.py` — small script to validate CUDA is available to PyTorch on your machine.
- `README.md` — this file.

## Requirements

- Python 3.8+ (3.9/3.10 recommended).
- A CUDA-enabled GPU if you want to run models locally with acceptable speed. The code can run on CPU but will be much slower.
- The Python dependencies in `requirements.txt`.

If you need GPU drivers and a CUDA-enabled PyTorch build on Windows, see `install_pytorch_cuda.bat` and the project README notes below.

## Installation (Windows / cmd.exe)

1. Create and activate a virtual environment (recommended):

```cmd
python -m venv .venv
.venv\Scripts\activate
```

2. Install dependencies:

```cmd
pip install -r requirements.txt
```

3. (Optional) If you need a CUDA-enabled PyTorch build and don't already have it, you can inspect and run the provided helper:

```cmd
install_pytorch_cuda.bat
```

4. Verify CUDA (optional):

```cmd
python test_cuda.py
```

Notes:
- The `install_pytorch_cuda.bat` script is a convenience helper and may need adjustment for your GPU, CUDA version, and Python version. Inspect it before running.
- If you encounter dependency conflicts, consider creating a fresh virtual environment and re-installing.

## Quick usage

After installing dependencies and (optionally) model checkpoints, run the example app:

```cmd
python app.py
```

`app.py` is intended as a starting point and may require you to supply paths to model checkpoints, an input image, and a text prompt. Check the top of `app.py` for configuration variables and adjust them to point to your downloaded model files.

## Model weights & checkpoints

This repo does not include model weights. You will need to obtain the Grounding DINO and SAM checkpoints separately (see the original projects and their licenses). Typical workflow:

1. Download Grounding DINO weights and place them in a `weights/` folder or point `app.py` to the file.
2. Download the SAM checkpoint (for the chosen SAM variant) and point `app.py` to it.

Document the exact checkpoint names and download links in this README if you plan to share the repo publicly.

## Tests

Run the small CUDA check to ensure PyTorch sees your GPU:

```cmd
python test_cuda.py
```

Add more unit tests as you expand the project — consider a minimal test that runs a tiny inference pass with mocked inputs to validate the integration.

## Contributing

This is a personal project — contributions and suggestions are welcome. If you plan to open-source any derivative work, ensure you follow the licenses for Grounding DINO, SAM, and any other components you use.

When contributing:
- Open an issue describing the change or feature.
- Send a pull request with clear tests or a runnable example.

## License

This repository includes code under the license in the project root (`LICENSE`). Note that pretrained model weights and downstream code from Grounding DINO and SAM are subject to their own licenses and terms.

## Acknowledgements

- Grounding DINO — for natural language grounding of image regions.
- Segment Anything (SAM) — for high-quality segmentation masks and the strong foundation for mask modeling.

## Contact

If you need help or want to collaborate, open an issue or contact the repository owner.

---

If you'd like, I can also:
- add example command-line flags to `app.py` and a small sample image to test with, or
- add a short CI/test job that runs `test_cuda.py` on CPU to validate the environment.


