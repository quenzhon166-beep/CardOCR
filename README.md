# CardOCR

OpenCV utilities for rectifying payment card photos and recognizing card
numbers with template matching.

## Scripts

- `src/fixcard.py` detects a card outline and saves a perspective-rectified
  image.
- `src/ccc.py` locates the card-number region, segments digit candidates, and
  recognizes digits using `images/digits.png` as the template sheet.

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Usage

Rectify source card photos:

```powershell
python src\fixcard.py --input-dir D:\wcv\inputs --output-dir D:\wcv\fix
```

Recognize card numbers:

```powershell
python src\ccc.py --images-dir D:\wcv\images --digits-path D:\wcv\images\digits.png --output-dir D:\wcv\outputs
```

Both scripts save debug images next to their outputs so detection and OCR
failures can be inspected visually.
