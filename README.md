# Lakeside

![Lakeside four-season animation](preview.gif)

A procedural dot-matrix pixel-art animation: a willow and swing beside a lake, looping through four seasons in 24 seconds. The scene is drawn in code with Python, NumPy and Pygame.

## Features
- Procedural willow with Bezier branches and swaying strands
- Summer, autumn, late autumn and winter with crossfades
- Falling leaves and drifting snow
- Bayer dithering, limited palette, dot mask, sun rays, haze and bloom
- HUD toggle with the `H` key
- 1080x1920 H.264 video export for vertical video

## Run
Windows (PowerShell):

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe lakeside.py

## Export video
Requires [FFmpeg](https://ffmpeg.org/) on your PATH.

    .\.venv\Scripts\python.exe export.py --no-hud --handle -o lakeside_reels.mp4

## Project structure
| File | Purpose |
|---|---|
| `lakeside.py` | Scene composition and live preview |
| `willow.py` | Tree, branches and foliage |
| `seasons.py` | Season palettes and blending |
| `effects.py` | Palette, light, haze, bloom and HUD |
| `export.py` | Offline MP4 export |

## Credits
Visual style inspired by [this Instagram reel](https://www.instagram.com/reel/DgZTYmzB4i-/).