@echo off
setlocal enabledelayedexpansion

:: Windows batch setup per copilot-instructions.venv.md
:: Step 0: Determine Python interpreter based on requirements
set LLM_CHECK="transformers torch tensorflow langchain openai llama-cpp-python sentence-transformers diffusers accelerate bitsandbytes"
set USE_PYTHON=C:\Python311\python.exe
set CHOSEN_PYTHON=python

if exist requirements.txt (
    type requirements.txt | findstr /i %LLM_CHECK% >nul
    if !errorlevel! EQU 0 set CHOSEN_PYTHON=%USE_PYTHON%
)

echo.
echo ================================================
echo [1/4] Creating or Activating virtual environment...
echo ================================================
echo.

if not exist venv (
    echo [INFO] Creating virtual environment using %CHOSEN_PYTHON%...
    %CHOSEN_PYTHON% -m venv venv
    if errorlevel 1 (
        echo ERROR: Failed to create venv with %CHOSEN_PYTHON%.
        pause
        exit /b 1
    )
    echo [INFO] Virtual environment created.
) else (
    echo [INFO] venv already exists. Activating.
)

call venv\Scripts\activate.bat
python -c "import sys, importlib; missing=[]; \
try: importlib.import_module('numpy')\
except Exception as e: missing.append(('numpy',str(e))); \
try: importlib.import_module('cv2')\
except Exception as e: missing.append(('cv2',str(e))); \
try: importlib.import_module('torch')\
except Exception as e: missing.append(('torch',str(e))); \
try: importlib.import_module('segment_anything')\
except Exception as e: missing.append(('segment_anything',str(e))); \
print('All core imports OK') if not missing else [print('ERROR:',m,err) for m,err in missing]; sys.exit(1 if missing else 0)"

python -m pip install --upgrade pip >nul 2>nul
if exist requirements.txt (
    echo [INFO] Installing packages - this may take a while...
    :: If any package uses a +cuNN suffix (CUDA), use PyTorch wheels index
    set PYTORCH_F=
    type requirements.txt | findstr /i "+cu" >nul
    if !errorlevel! EQU 0 set PYTORCH_F=-f https://download.pytorch.org/whl/torch_stable.html

    :: If CUDA-specific wheels are specified, first try explicit torch/vision/torchaudio install
    if defined PYTORCH_F (
        echo [INFO] Detected CUDA pinned versions; installing torch wheels from PyTorch index...
        pip install --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple torch==2.7.1+cu128 torchvision==0.22.1+cu128 torchaudio==2.7.1+cu128
        if errorlevel 1 (
            echo [INFO] PyTorch wheel index install failed; falling back to -f %PYTORCH_F% for pip -r
            pip install %PYTORCH_F% -r requirements.txt
        ) else (
            :: Install remaining packages from requirements.txt but exclude torch variants
            type requirements.txt | findstr /i /v "torch== torchaudio== torchvision==" > requirements_no_torch.txt
            pip install -r requirements_no_torch.txt
            del requirements_no_torch.txt >nul 2>nul
        )
    ) else (
        pip install -r requirements.txt
    )
    if errorlevel 1 (
        echo ERROR: pip install failed
        pause
        exit /b 1
    )
) else (
    echo [INFO] No requirements.txt found. Skipping pip install.
)

:: Verify imports: attempt to import each package in requirements.txt
echo.
echo ================================================
echo [3/4] Verifying installed packages...
echo ================================================
echo.

python -c "import sys; missing=[]; reqs=['numpy','cv2','torch','segment_anything'];
import importlib
for r in reqs:
    try:
        importlib.import_module(r)
    except Exception as e:
        missing.append((r, str(e)))
if missing:
    [print('ERROR: missing', m, '(', e, ')') for m,e in missing]
    sys.exit(1)
print('All core imports OK')"

if errorlevel 1 (
    echo ERROR: Missing packages. Try re-running `pip install -r requirements.txt`.
    pause
    exit /b 1
)

echo.
echo ================================================
echo [4/4] Running sam_video_segmenter.py...
echo ================================================
echo.

echo [INFO] Press any key to run the application...
pause >nul

python sam_video_segmenter.py

echo.
echo ================================================
echo [4/4] Application closed!
echo ================================================

pause
exit /b 0