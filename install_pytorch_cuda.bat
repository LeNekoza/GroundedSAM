@echo off
call "venv\Scripts\activate.bat"

python -m pip uninstall torch torchvision -y

python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126