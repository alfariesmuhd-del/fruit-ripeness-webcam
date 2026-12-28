"""Shared by capture.py, train.py and monitor.py: find fruit in a photo and describe it."""
import cv2
import numpy as np

FRUITS = ["banana", "mango"]
STAGES = ["unripe", "starting", "ripe", "overripe"]
NAMES = {"unripe": "Unripe", "starting": "Starting to ripen", "ripe": "Ripe", "overripe": "Overripe"}
WIDTH = 640


def shrink(img):
    h, w = img.shape[:2]
    return cv2.resize(img, (WIDTH, max(1, round(h * WIDTH / w))), interpolation=cv2.INTER_AREA)


def find_fruit(img, min_area=0.006):
    """Return [(mask, (x, y, w, h))], left to right. Fruit = whatever differs from the plain background."""
    lab = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2LAB), (7, 7), 0).astype(np.float32)
    b = max(4, img.shape[0] // 40)
    edge = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                           lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    # brightness counts less than colour, so soft shadows are not taken for fruit
    diff = np.sqrt((((lab - np.median(edge, axis=0)) * (0.5, 1, 1)) ** 2).sum(axis=2))
    diff = np.clip(diff * 2, 0, 255).astype(np.uint8)
    level, _ = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (diff > max(24, level * 0.7)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel)
    found = []
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        share = cv2.contourArea(c) / mask.size
        if min_area < share < 0.9:
            one = np.zeros_like(mask)
            cv2.drawContours(one, [c], -1, 255, -1)
            found.append((one, cv2.boundingRect(c)))
    return sorted(found, key=lambda f: f[1][0])


def whole_photo(img):
    """Fallback for dataset photos with a busy background: use the middle of the picture."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, (w // 2, h // 2), (int(w * 0.4), int(h * 0.4)), 0, 0, 360, 255, -1)
    return mask


def describe(img, mask):
    """Turn one fruit into numbers: colour, dark spots, texture and shape."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    total = max(1, cv2.countNonZero(mask))
    colour = cv2.calcHist([hsv], [0, 1], mask, [18, 4], [0, 180, 0, 256]).ravel() / total
    light = cv2.calcHist([hsv], [2], mask, [8], [0, 256]).ravel() / total
    mean, std = cv2.meanStdDev(lab, mask=mask)
    inside = cv2.erode(mask, np.ones((9, 9), np.uint8))
    edges = np.abs(cv2.Laplacian(cv2.GaussianBlur(gray, (3, 3), 0), cv2.CV_32F))
    e = edges[inside > 0] if inside.any() else edges[mask > 0]
    texture = np.histogram(e, bins=[0, 2, 4, 8, 16, 32, 1e9])[0] / max(1, e.size)
    values = gray[mask > 0]
    dark = [(values < np.median(values) * f).mean() for f in (0.5, 0.7)]
    c = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    (_, _), (a, b), _ = cv2.minAreaRect(c)
    hull = max(1.0, cv2.contourArea(cv2.convexHull(c)))
    shape = [min(a, b) / max(a, b, 1), cv2.contourArea(c) / hull]
    return np.concatenate([colour, light, mean.ravel() / 255, std.ravel() / 255, texture, dark, shape]).astype(np.float32)


def open_camera(index=0, exposure=None, white_balance=None):
    """Open the webcam. Locked exposure and white balance keep colours the same between photos."""
    cam = cv2.VideoCapture(index, cv2.CAP_V4L2)
    if not cam.isOpened():
        raise SystemExit(f"No webcam at /dev/video{index}. Check the USB plug, or try --camera 1")
    cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if exposure is not None:
        cam.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
        cam.set(cv2.CAP_PROP_EXPOSURE, exposure)
    if white_balance is not None:
        cam.set(cv2.CAP_PROP_AUTO_WB, 0)
        cam.set(cv2.CAP_PROP_WB_TEMPERATURE, white_balance)
    return cam


def snap(cam):
    """Take a fresh photo, throwing away old buffered frames."""
    for _ in range(5):
        cam.grab()
    ok, img = cam.read()
    if not ok:
        raise RuntimeError("the webcam did not return a picture")
    return img


def brightness(img):
    """Average brightness, 0 black to 255 white."""
    return float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())


def use_white_card(img):
    """Correct the colours with a white card in the top left corner (8% of the width, 12% of the height).

    Daylight and lamps have different colours. The card shows what white looks like right now.
    """
    h, w = img.shape[:2]
    ch, cw = round(h * 0.12), round(w * 0.08)
    card = img[ch // 4:ch * 3 // 4, cw // 4:cw * 3 // 4].reshape(-1, 3)
    white = np.median(card, axis=0).astype(np.float32)
    if white.min() < 25 or white.max() / white.min() > 2.5:
        raise RuntimeError("no white card seen in the top left corner, or it is too dark")
    if white.max() > 252:
        print("Warning: the white card is overexposed, so the colours may be wrong. Avoid direct sun.")
    img = np.clip(img * (210 / white), 0, 255).astype(np.uint8)
    # paint over the card, so it is not taken for a fruit
    pad = (round(ch * 1.25), round(cw * 1.25))
    img[:pad[0], :pad[1]] = np.median(img[:, pad[1]:pad[1] + 8].reshape(-1, 3), axis=0)
    return img


def camera_options(parser):
    parser.add_argument("--camera", type=int, default=0, help="webcam number (default 0)")
    parser.add_argument("--white-card", action="store_true", help="correct colours with a white card in the top left corner")
    parser.add_argument("--exposure", type=float, help="fixed exposure, for example 200")
    parser.add_argument("--white-balance", type=float, help="fixed white balance, for example 4600")
