# Sign letter data collection

The first version uses Python and OpenCV (`cv2`) for webcam capture, preview, and image saving. It does not need a separate hand-tracking library: you position the hand inside the guide box, and the collector saves that square crop.

## Setup

```powershell
py -m pip install -r requirements.txt
```

## Capture examples

```powershell
py datacollection/collect.py --label A
```

Press **Space** to save the current crop and **Q** to quit. Images are saved as `dataset/A/00001.jpg`, `dataset/A/00002.jpg`, and so on. Run the command again with a different `--label` for each letter. Use varied hand positions, lighting, and backgrounds; keep the hand fully inside the green square.

The preview is mirrored for easier positioning. Captures are mirrored too, so use the same convention when training and running inference. Letters that require motion, such as J and Z in ASL, need a video-based collection and recognition path; this collector is for static handshapes.

Add to dataset
py datacollection/collect.py --label "capital letter"


