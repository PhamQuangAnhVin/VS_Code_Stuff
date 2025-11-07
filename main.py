import argparse
import os
import time
from pathlib import Path
from typing import List, Optional, Union
from ultralytics import YOLO
import cv2
import numpy as np
try:
    import easyocr
    import torch
    EASYOCR_AVAILABLE = True
except Exception:
    EASYOCR_AVAILABLE = False

# Try to import the ImprovedPlateOCR class from test.py (optional integration)
try:
    from test import ImprovedPlateOCR
    TEST_PLATE_SCANNER_AVAILABLE = True
except Exception:
    ImprovedPlateOCR = None
    TEST_PLATE_SCANNER_AVAILABLE = False

# Hardcoded config (edit as needed)
MODEL_PATH = "yolov8n.pt"   # or your custom .pt
SOURCE = r"tests/test.mp4"   # video/image/folder/webcam index like 0
CONF = 0.25
SHOW = True
SAVE = True
DETECT_ALL_VEHICLES = True  # True => all classes below; False => only car

# Output scaling and text rendering (increase to improve readability)
# Set OUTPUT_SCALE to >1.0 to upscale saved/display frames. Larger values increase file size.
OUTPUT_SCALE = 1.5

# For traffic light, no yellow
stop_light = 0

# Base text scale and thickness (will be multiplied by OUTPUT_SCALE when rendering)
TEXT_SCALE = 0.7
TEXT_THICKNESS = 2

# COCO ids: 2=car, 3=motorcycle, 5=bus, 7=truck
CLASSES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] if DETECT_ALL_VEHICLES else [2]
OUT_DIR = Path("runs/detect/colors")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# --- Plate detection / OCR (optional)
ENABLE_PLATE_RECOGNITION = True
PLATE_MODEL_PATH = "best.pt"  # model used in test.py
PLATE_CONF = 0.35
USE_OCR = True  # requires easyocr available
PLATE_FRAME_SKIP = 5  # run plate detection/OCR every N frames (>=1)

# Horizontal scan line configuration (scan only detections 'above' or 'below' this line)
# HLINE_REL is relative vertical position (0.0 = top, 1.0 = bottom)
# Define two relative points (x_rel, y_rel) that form the scan line. Coordinates are 0..1
# Example: a near-horizontal line at 25% from top
HLINE_PTS_REL = [(0.0, 0.25), (1, 0.25)]
# HLINE_MODE: 'under' => keep detections whose bottom is under or on the line; 'over' => keep above or on
HLINE_MODE = "under"


def get_dominant_color(bgr_img, k=3):
    """Return dominant color as RGB tuple using k-means on the image crop.

    Input: BGR image (numpy array)
    Output: (R, G, B) ints
    """
    if bgr_img is None or bgr_img.size == 0:
        return (0, 0, 0)

    # resize to speed up kmeans
    img = cv2.resize(bgr_img, (50, 50), interpolation=cv2.INTER_AREA)
    data = img.reshape((-1, 3)).astype(np.float32)

    # criteria, attempts, flags
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    attempts = 10
    flags = cv2.KMEANS_RANDOM_CENTERS

    try:
        _, labels, centers = cv2.kmeans(data, k, None, criteria, attempts, flags)
    except Exception:
        # fallback: use mean color
        mean_bgr = img.mean(axis=(0, 1)).astype(int)
        return (int(mean_bgr[2]), int(mean_bgr[1]), int(mean_bgr[0]))

    labels = labels.flatten()
    counts = np.bincount(labels)
    dominant = centers[np.argmax(counts)].astype(int)  # BGR
    r, g, b = int(dominant[2]), int(dominant[1]), int(dominant[0])
    return (r, g, b)


def rgb_to_name(rgb):
    """Map an RGB tuple to a nearest color name from a small palette."""
    palette = {
        "Metallic Black": (13, 17, 22),
        "Metallic Graphite Black": (28, 29, 33),
        "Metallic Black Steal": (50, 56, 61),
        "Metallic Dark Silver": (69, 75, 79),
        "Metallic Silver": (153, 157, 160),
        "Metallic Blue Silver": (194, 196, 198),
        "Metallic Steel Gray": (151, 154, 151),
        "Metallic Shadow Silver": (99, 115, 128),
        "Metallic Stone Silver": (99, 98, 92),
        "Metallic Midnight Silver": (60, 63, 71),
        "Metallic Gun Metal": (68, 78, 84),
        "Metallic Anthracite Grey": (29, 33, 41),
        "Matte Black": (19, 24, 31),
        "Matte Gray": (38, 40, 42),
        "Matte Light Grey": (81, 85, 84),
        "Util Black": (21, 25, 33),
        "Util Black Poly": (30, 36, 41),
        "Util Dark silver": (51, 58, 60),
        "Util Silver": (140, 144, 149),
        "Util Gun Metal": (57, 67, 77),
        "Util Shadow Silver": (80, 98, 114),
        "Worn Black": (30, 35, 47),
        "Worn Graphite": (54, 58, 63),
        "Worn Silver Grey": (160, 161, 153),
        "Worn Silver": (211, 211, 211),
        "Worn Blue Silver": (183, 191, 202),
        "Worn Shadow Silver": (119, 135, 148),
        "Metallic Red": (192, 14, 26),
        "Metallic Torino Red": (218, 25, 24),
        "Metallic Formula Red": (182, 17, 27),
        "Metallic Blaze Red": (165, 30, 35),
        "Metallic Graceful Red": (123, 26, 34),
        "Metallic Garnet Red": (142, 27, 31),
        "Metallic Desert Red": (111, 24, 24),
        "Metallic Cabernet Red": (73, 17, 29),
        "Metallic Candy Red": (182, 15, 37),
        "Metallic Sunrise Orange": (212, 74, 23),
        "Metallic Classic Gold": (194, 148, 79),
        "Metallic Orange": (247, 134, 22),
        "Matte Red": (207, 31, 33),
        "Matte Dark Red": (115, 32, 33),
        "Matte Orange": (242, 125, 32),
        "Matte Yellow": (255, 201, 31),
        "Util Red": (156, 16, 22),
        "Util Bright Red": (222, 15, 24),
        "Util Garnet Red": (143, 30, 23),
        "Worn Red": (169, 71, 68),
        "Worn Golden Red": (177, 108, 81),
        "Worn Dark Red": (55, 28, 37),
        "Metallic Dark Green": (19, 36, 40),
        "Metallic Racing Green": (18, 46, 43),
        "Metallic Sea Green": (18, 56, 60),
        "Metallic Olive Green": (49, 66, 63),
        "Metallic Green": (21, 92, 45),
        "Metallic Gasoline Blue Green": (27, 103, 112),
        "Matte Lime Green": (102, 184, 31),
        "Util Dark Green": (34, 56, 62),
        "Util Green": (29, 90, 63),
        "Worn Dark Green": (45, 66, 63),
        "Worn Green": (69, 89, 75),
        "Worn Sea Wash": (101, 134, 127),
        "Metallic Midnight Blue": (34, 46, 70),
        "Metallic Dark Blue": (35, 49, 85),
        "Metallic Saxony Blue": (48, 76, 126),
        "Metallic Blue": (71, 87, 143),
        "Metallic Mariner Blue": (99, 123, 167),
        "Metallic Harbor Blue": (57, 71, 98),
        "Metallic Diamond Blue": (214, 231, 241),
        "Metallic Surf Blue": (118, 175, 190),
        "Metallic Nautical Blue": (52, 94, 114),
        "Metallic Bright Blue": (11, 156, 241),
        "Metallic Purple Blue": (47, 45, 82),
        "Metallic Spinnaker Blue": (40, 44, 77),
        "Metallic Ultra Blue": (35, 84, 161),
        "Metallic Bright Blue": (110, 163, 198),
        "Util Dark Blue": (17, 37, 82),
        "Util Midnight Blue": (27, 32, 62),
        "Util Blue": (39, 81, 144),
        "Util Sea Foam Blue": (96, 133, 146),
        "Util Lightning blue": (36, 70, 168),
        "Util Maui Blue Poly": (66, 113, 225),
        "Util Bright Blue": (59, 57, 224),
        "Matte Dark Blue": (31, 40, 82),
        "Matte Blue": (37, 58, 167),
        "Matte Midnight Blue": (28, 53, 81),
        "Worn Dark blue": (76, 95, 129),
        "Worn Blue": (88, 104, 142),
        "Worn Light blue": (116, 181, 216),
        "Metallic Taxi Yellow": (255, 207, 32),
        "Metallic Race Yellow": (251, 226, 18),
        "Metallic Bronze": (145, 101, 50),
        "Metallic Yellow Bird": (224, 225, 61),
        "Metallic Lime": (152, 210, 35),
        "Metallic Champagne": (155, 140, 120),
        "Metallic Pueblo Beige": (80, 50, 24),
        "Metallic Dark Ivory": (71, 63, 43),
        "Metallic Choco Brown": (34, 27, 25),
        "Metallic Golden Brown": (101, 63, 35),
        "Metallic Light Brown": (119, 92, 62),
        "Metallic Straw Beige": (172, 153, 117),
        "Metallic Moss Brown": (108, 107, 75),
        "Metallic Biston Brown": (64, 46, 43),
        "Metallic Beechwood": (164, 150, 95),
        "Metallic Dark Beechwood": (70, 35, 26),
        "Metallic Choco Orange": (117, 43, 25),
        "Metallic Beach Sand": (191, 174, 123),
        "Metallic Sun Bleeched Sand": (223, 213, 178),
        "Metallic Cream": (247, 237, 213),
        "Util Brown": (58, 42, 27),
        "Util Medium Brown": (120, 95, 51),
        "Util Light Brown": (181, 160, 121),
        "Metallic White": (255, 255, 246),
        "Metallic Frost White": (234, 234, 234),
        "Worn Honey Beige": (176, 171, 148),
        "Worn Brown": (69, 56, 49),
        "Worn Dark Brown": (42, 40, 43),
        "Worn straw beige": (114, 108, 87),
        "Brushed Steel": (106, 116, 124),
        "Brushed Black steel": (53, 65, 88),
        "Brushed Aluminium": (155, 160, 168),
        "Chrome": (88, 112, 161),
        "Worn Off White": (234, 230, 222),
        "Util Off White": (223, 221, 208),
        "Worn Orange": (242, 173, 46),
        "Worn Light Orange": (249, 164, 88),
        "Metallic Securicor Green": (131, 197, 102),
        "Worn Taxi Yellow": (241, 204, 64),
        "police car blue": (76, 195, 218),
        "Matte Green": (78, 100, 67),
        "Matte Brown": (188, 172, 143),
        "Worn Orange": (248, 182, 88),
        "Matte White": (252, 249, 241),
        "Worn White": (255, 255, 251),
        "Worn Olive Army Green": (129, 132, 76),
        "Pure White": (255, 255, 255),
        "Hot Pink": (242, 31, 153),
        "Salmon pink": (253, 214, 205),
        "Metallic Vermillion Pink": (223, 88, 145),
        "Orange": (246, 174, 32),
        "Green": (176, 238, 110),
        "Blue": (8, 233, 250),
        "Mettalic Black Blue": (10, 12, 23),
        "Metallic Black Purple": (12, 13, 24),
        "Metallic Black Red": (14, 13, 20),
        "hunter green": (159, 158, 138),
        "Metallic Purple": (98, 18, 118),
        "Metaillic V Dark Blue": (11, 20, 33),
        "MODSHOP BLACK1": (17, 20, 26),
        "Matte Purple": (107, 31, 123),
        "Matte Dark Purple": (30, 29, 34),
        "Metallic Lava Red": (188, 25, 23),
        "Matte Forest Green": (45, 54, 42),
        "Matte Olive Drab": (105, 103, 72),
        "Matte Desert Brown": (122, 108, 85),
        "Matte Desert Tan": (195, 180, 146),
        "Matte Foilage Green": (90, 99, 82),
        "DEFAULT ALLOY COLOR": (129, 130, 127),
        "Epsilon Blue": (175, 214, 228),
        "Pure Gold": (122, 100, 64),
        "Brushed Gold": (127, 106, 72),
    }

    r, g, b = rgb
    best_name = "unknown"
    best_dist = float("inf")
    for name, (pr, pg, pb) in palette.items():
        d = (r - pr) ** 2 + (g - pg) ** 2 + (b - pb) ** 2
        if d < best_dist:
            best_dist = d
            best_name = name
    return best_name


def process_source():
    model = YOLO(MODEL_PATH)

    # Determine source type
    is_video = True
    cap = None
    out_writer = None

    # treat numeric string as webcam
    if str(SOURCE).isdigit():
        cap = cv2.VideoCapture(int(SOURCE))
    else:
        # check extension
        ext = Path(SOURCE).suffix.lower()
        if ext in [".jpg", ".jpeg", ".png", ".bmp"]:
            is_video = False
        else:
            cap = cv2.VideoCapture(SOURCE)

    # If a VideoCapture was created but failed to open, treat as image (or error)
    if cap is not None and not cap.isOpened():
        try:
            cap.release()
        except Exception:
            pass
        cap = None
        print(f"Warning: failed to open video source '{SOURCE}'. Trying to treat it as an image (if applicable).")

    frame_idx = 0
    saved = 0

    if cap is not None:
        fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # compute output (scaled) size
        out_w = int(round(w * OUTPUT_SCALE))
        out_h = int(round(h * OUTPUT_SCALE))

        if SAVE:
            out_path = OUT_DIR / "out_video.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out_writer = cv2.VideoWriter(str(out_path), fourcc, fps, (out_w, out_h))

        # compute scan-line endpoints (pixel coords) from relative points
        try:
            (rx1, ry1), (rx2, ry2) = HLINE_PTS_REL
        except Exception:
            # fallback: horizontal line at 50%
            rx1, ry1, rx2, ry2 = 0.1, 0.5, 0.9, 0.5
        x1_line = int(round(w * rx1))
        y1_line = int(round(h * ry1))
        x2_line = int(round(w * rx2))
        y2_line = int(round(h * ry2))

        # Try to load plate detection model and OCR support (optional)
        plate_model = None
        plate_scanner = None
        ocr_reader = None
        if ENABLE_PLATE_RECOGNITION:
            # Prefer the ImprovedPlateOCR class from test.py if available
            if TEST_PLATE_SCANNER_AVAILABLE and Path(PLATE_MODEL_PATH).exists():
                try:
                    plate_scanner = ImprovedPlateOCR(yolo_model_path=PLATE_MODEL_PATH)
                    plate_model = plate_scanner.yolo_model if hasattr(plate_scanner, 'yolo_model') else None
                except Exception as e:
                    print("Warning: failed to initialize ImprovedPlateOCR:", e)
                    plate_scanner = None
                    plate_model = None

            # Fallback: direct YOLO plate model
            if plate_scanner is None and ENABLE_PLATE_RECOGNITION:
                try:
                    if Path(PLATE_MODEL_PATH).exists():
                        plate_model = YOLO(PLATE_MODEL_PATH)
                    else:
                        print(f"Warning: Plate model path '{PLATE_MODEL_PATH}' not found. Disabling plate detection.")
                        plate_model = None
                except Exception as e:
                    print("Warning: failed to load plate model:", e)
                    plate_model = None

            # Optional EasyOCR reader (fallback if ImprovedPlateOCR not used)
            if plate_scanner is None and USE_OCR and EASYOCR_AVAILABLE:
                try:
                    ocr_reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())
                except Exception as e:
                    print("Warning: failed to initialize EasyOCR reader:", e)
                    ocr_reader = None

        # create a resizable window if showing
        if SHOW:
            cv2.namedWindow("detections", cv2.WINDOW_NORMAL)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # run detection on original frame (for accuracy)
            results = model(frame, conf=CONF, classes=CLASSES)
            res = results[0]

            # prepare a scaled frame for drawing (so text is crisp and readable)
            if OUTPUT_SCALE != 1.0:
                disp = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            else:
                disp = frame.copy()

            # draw scan line (connect the two points) on display (for user reference)
            try:
                sx1 = int(round(x1_line * OUTPUT_SCALE))
                sy1 = int(round(y1_line * OUTPUT_SCALE))
                sx2 = int(round(x2_line * OUTPUT_SCALE))
                sy2 = int(round(y2_line * OUTPUT_SCALE))
                cv2.line(disp, (sx1, sy1), (sx2, sy2), (0, 0, 255), max(1, int(round(2 * OUTPUT_SCALE))))
                # draw small circles at endpoints
                cv2.circle(disp, (sx1, sy1), max(3, int(round(4 * OUTPUT_SCALE))), (0, 0, 255), -1)
                cv2.circle(disp, (sx2, sy2), max(3, int(round(4 * OUTPUT_SCALE))), (0, 0, 255), -1)
            except Exception:
                pass

            if hasattr(res, "boxes") and len(res.boxes) > 0:
                # get arrays (handle both tensor and list cases)
                try:
                    xyxy = res.boxes.xyxy.cpu().numpy()
                    cls_ids = res.boxes.cls.cpu().numpy()
                    confs = res.boxes.conf.cpu().numpy()
                except Exception:
                    xyxy = np.array(res.boxes.xyxy)
                    cls_ids = np.array(res.boxes.cls)
                    confs = np.array(res.boxes.conf)

                for (x1, y1, x2, y2), cls_id, conf in zip(xyxy, cls_ids, confs):
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    # clamp
                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    x2 = min(frame.shape[1] - 1, x2)
                    y2 = min(frame.shape[0] - 1, y2)

                    if x2 <= x1 or y2 <= y1:
                        continue

                    # scan-line filter: compute y of line at detection's center x and decide
                    x_center = (x1 + x2) / 2.0
                    if x2_line != x1_line:
                        y_line_at_x = y1_line + (x_center - x1_line) * (y2_line - y1_line) / float(x2_line - x1_line)
                    else:
                        y_line_at_x = y1_line
                    # use detection bottom (y2) as reference: 'under' means bottom >= line
                    if HLINE_MODE == "under" and (y2 < y_line_at_x):
                        continue
                    if HLINE_MODE == "over" and (y2 > y_line_at_x):
                        continue

                    # extract crop from original frame for color detection
                    crop = frame[y1:y2, x1:x2]
                    dom_rgb = get_dominant_color(crop, k=3)
                    color_name = rgb_to_name(dom_rgb)

                    # class name
                    class_name = model.names[int(cls_id)] if hasattr(model, "names") else str(int(cls_id))

                    label = f"{class_name} {color_name} {conf:.2f}"

                    # scale coordinates for drawing on the upscaled display frame
                    sx1 = int(round(x1 * OUTPUT_SCALE))
                    sy1 = int(round(y1 * OUTPUT_SCALE))
                    sx2 = int(round(x2 * OUTPUT_SCALE))
                    sy2 = int(round(y2 * OUTPUT_SCALE))

                    # draw bounding box on display frame
                    cv2.rectangle(disp, (sx1, sy1), (sx2, sy2), (0, 255, 0), max(1, int(round(2 * OUTPUT_SCALE))))

                    # draw label with background for readability
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    scaled_text_scale = TEXT_SCALE * OUTPUT_SCALE
                    scaled_thickness = max(1, int(round(TEXT_THICKNESS * OUTPUT_SCALE)))
                    (tw, th), baseline = cv2.getTextSize(label, font, scaled_text_scale, scaled_thickness)
                    pad = max(4, int(round(6 * OUTPUT_SCALE)))
                    # box coords
                    bx1 = sx1
                    by1 = max(0, sy1 - th - baseline - pad)
                    bx2 = sx1 + tw + pad
                    by2 = sy1
                    cv2.rectangle(disp, (bx1, by1), (bx2, by2), (0, 0, 0), -1)
                    cv2.putText(disp, label, (sx1 + pad // 2, sy1 - baseline - (pad // 4)), font, scaled_text_scale, (255, 255, 255), scaled_thickness, lineType=cv2.LINE_AA)

                    # Optional: plate detection + OCR inside this vehicle crop (run only every PLATE_FRAME_SKIP frames)
                    if plate_model is not None and (PLATE_FRAME_SKIP <= 1 or (frame_idx % PLATE_FRAME_SKIP) == 0):
                        try:
                            p_results = plate_model(crop, conf=PLATE_CONF)
                            p_res = p_results[0]
                            if hasattr(p_res, "boxes") and len(p_res.boxes) > 0:
                                try:
                                    p_xyxy = p_res.boxes.xyxy.cpu().numpy()
                                except Exception:
                                    p_xyxy = np.array(p_res.boxes.xyxy)

                                for (px1, py1, px2, py2) in p_xyxy:
                                    # map plate box coords (crop-relative) to original frame coords
                                    px1o = x1 + int(round(px1))
                                    py1o = y1 + int(round(py1))
                                    px2o = x1 + int(round(px2))
                                    py2o = y1 + int(round(py2))

                                    # clamp
                                    px1o = max(0, px1o)
                                    py1o = max(0, py1o)
                                    px2o = min(frame.shape[1] - 1, px2o)
                                    py2o = min(frame.shape[0] - 1, py2o)

                                    # draw plate bbox on display
                                    psx1 = int(round(px1o * OUTPUT_SCALE))
                                    psy1 = int(round(py1o * OUTPUT_SCALE))
                                    psx2 = int(round(px2o * OUTPUT_SCALE))
                                    psy2 = int(round(py2o * OUTPUT_SCALE))
                                    cv2.rectangle(disp, (psx1, psy1), (psx2, psy2), (0, 128, 255), max(1, int(round(2 * OUTPUT_SCALE))))

                                    # OCR: prefer ImprovedPlateOCR scanner if available, otherwise fallback to ocr_reader
                                    plate_text = ""
                                    try:
                                        plate_roi = frame[py1o:py2o, px1o:px2o]
                                        if plate_roi.size > 0:
                                            if plate_scanner is not None and hasattr(plate_scanner, 'get_best_ocr_result'):
                                                plate_text = plate_scanner.get_best_ocr_result(plate_roi)
                                            elif ocr_reader is not None and USE_OCR:
                                                ocr_res = ocr_reader.readtext(plate_roi, detail=0)
                                                if ocr_res:
                                                    plate_text = " ".join(ocr_res)
                                    except Exception:
                                        plate_text = ""

                                    # draw plate label
                                    p_label = plate_text if plate_text else "plate"
                                    (ptw, pth), pbase = cv2.getTextSize(p_label, font, scaled_text_scale, scaled_thickness)
                                    ppad = max(4, int(round(6 * OUTPUT_SCALE)))
                                    pbx1 = psx1
                                    pby1 = max(0, psy1 - pth - pbase - ppad)
                                    pbx2 = psx1 + ptw + ppad
                                    pby2 = psy1
                                    cv2.rectangle(disp, (pbx1, pby1), (pbx2, pby2), (0, 0, 0), -1)
                                    cv2.putText(disp, p_label, (psx1 + ppad // 2, psy1 - pbase - (ppad // 4)), font, scaled_text_scale, (255, 255, 255), scaled_thickness, lineType=cv2.LINE_AA)
                        except Exception:
                            pass

            # optionally show the upscaled display frame
            if SHOW:
                cv2.imshow("detections", disp)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            # save frame (save the upscaled display frame for higher-quality output)
            if SAVE:
                if out_writer is not None:
                    out_writer.write(disp)
                else:
                    # save per-frame image
                    p = OUT_DIR / f"frame_{frame_idx:06d}.jpg"
                    cv2.imwrite(str(p), disp)
                    saved += 1

            frame_idx += 1

        if cap is not None:
            cap.release()
        if out_writer is not None:
            out_writer.release()
        if SHOW:
            cv2.destroyAllWindows()

    else:
        # single image
        img = cv2.imread(SOURCE)
        if img is None:
            print(f"Failed to read source image: {SOURCE}")
            return

        # compute scan-line endpoints for the image
        ih, iw = img.shape[0], img.shape[1]
        try:
            (rx1, ry1), (rx2, ry2) = HLINE_PTS_REL
        except Exception:
            rx1, ry1, rx2, ry2 = 0.1, 0.5, 0.9, 0.5
        x1_line_i = int(round(iw * rx1))
        y1_line_i = int(round(ih * ry1))
        x2_line_i = int(round(iw * rx2))
        y2_line_i = int(round(ih * ry2))

        # optionally prepare plate scanner for single image
        single_plate_scanner = None
        single_plate_model = None
        if ENABLE_PLATE_RECOGNITION:
            if TEST_PLATE_SCANNER_AVAILABLE and Path(PLATE_MODEL_PATH).exists():
                try:
                    single_plate_scanner = ImprovedPlateOCR(yolo_model_path=PLATE_MODEL_PATH)
                    single_plate_model = single_plate_scanner.yolo_model if hasattr(single_plate_scanner, 'yolo_model') else None
                except Exception:
                    single_plate_scanner = None
                    single_plate_model = None
            if single_plate_scanner is None and Path(PLATE_MODEL_PATH).exists():
                try:
                    single_plate_model = YOLO(PLATE_MODEL_PATH)
                except Exception:
                    single_plate_model = None

        results = model(img, conf=CONF, classes=CLASSES)
        res = results[0]
        if hasattr(res, "boxes") and len(res.boxes) > 0:
            try:
                xyxy = res.boxes.xyxy.cpu().numpy()
                cls_ids = res.boxes.cls.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
            except Exception:
                xyxy = np.array(res.boxes.xyxy)
                cls_ids = np.array(res.boxes.cls)
                confs = np.array(res.boxes.conf)

            for (x1, y1, x2, y2), cls_id, conf in zip(xyxy, cls_ids, confs):
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(img.shape[1] - 1, x2)
                y2 = min(img.shape[0] - 1, y2)
                if x2 <= x1 or y2 <= y1:
                    continue
                # scan-line filter for single image
                x_center = (x1 + x2) / 2.0
                if x2_line_i != x1_line_i:
                    y_line_at_x = y1_line_i + (x_center - x1_line_i) * (y2_line_i - y1_line_i) / float(x2_line_i - x1_line_i)
                else:
                    y_line_at_x = y1_line_i
                if HLINE_MODE == "under" and (y2 < y_line_at_x):
                    continue
                if HLINE_MODE == "over" and (y2 > y_line_at_x):
                    continue

                crop = img[y1:y2, x1:x2]
                dom_rgb = get_dominant_color(crop, k=3)
                color_name = rgb_to_name(dom_rgb)
                class_name = model.names[int(cls_id)] if hasattr(model, "names") else str(int(cls_id))
                label = f"{class_name} {color_name} {conf:.2f}"
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img, label, (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                # Optional: plate detection + OCR for single image
                if ENABLE_PLATE_RECOGNITION and (single_plate_model is not None):
                    try:
                        p_results = single_plate_model(crop, conf=PLATE_CONF)
                        p_res = p_results[0]
                        if hasattr(p_res, "boxes") and len(p_res.boxes) > 0:
                            try:
                                p_xyxy = p_res.boxes.xyxy.cpu().numpy()
                            except Exception:
                                p_xyxy = np.array(p_res.boxes.xyxy)

                            for (px1, py1, px2, py2) in p_xyxy:
                                px1o = x1 + int(round(px1))
                                py1o = y1 + int(round(py1))
                                px2o = x1 + int(round(px2))
                                py2o = y1 + int(round(py2))
                                px1o = max(0, px1o)
                                py1o = max(0, py1o)
                                px2o = min(img.shape[1] - 1, px2o)
                                py2o = min(img.shape[0] - 1, py2o)
                                cv2.rectangle(img, (px1o, py1o), (px2o, py2o), (0, 128, 255), 2)
                                # OCR: prefer single_plate_scanner if available
                                p_label = ""
                                try:
                                    plate_roi = img[py1o:py2o, px1o:px2o]
                                    if plate_roi.size > 0:
                                        if single_plate_scanner is not None and hasattr(single_plate_scanner, 'get_best_ocr_result'):
                                            p_label = single_plate_scanner.get_best_ocr_result(plate_roi)
                                        elif EASYOCR_AVAILABLE:
                                            reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())
                                            ocr_res = reader.readtext(plate_roi, detail=0)
                                            if ocr_res:
                                                p_label = " ".join(ocr_res)
                                except Exception:
                                    p_label = ""
                                if p_label:
                                    cv2.putText(img, p_label, (px1o, py1o - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 128, 255), 2)
                    except Exception:
                        pass

        out_path = OUT_DIR / (Path(SOURCE).stem + "_colors.jpg")
        cv2.imwrite(str(out_path), img)
        if SHOW:
            cv2.imshow("detections", img)
            cv2.waitKey(0)


def main():
    # while True:
    #     time.wait(1)
    #     if stop_light % 60 >= 0 and stop_light <= 30:
    #         print('Green light')
    #     else:
    #         print("Red light")
    #         process_source()
    #     stop_light += 1
    process_source() # Only turn back on for the real traffic lights


if __name__ == "__main__":
    main()