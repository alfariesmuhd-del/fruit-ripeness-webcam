"""Run the monitor:  python3 monitor.py      then open http://<Pi address>:5000"""
import argparse
import csv
import glob
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import joblib
import numpy as np
from flask import Flask, Response, jsonify

from ripeness import (NAMES, STAGES, brightness, camera_options, describe, find_fruit, open_camera, shrink, snap,
                      use_white_card)

COLOURS = {"unripe": (47, 154, 79), "starting": (40, 180, 170), "ripe": (0, 170, 235), "overripe": (34, 69, 107)}  # BGR
PAGE = """<!doctype html><meta name=viewport content="width=device-width"><title>Fruit ripeness</title>
<style>body{font:18px system-ui;margin:16px;max-width:900px}img{width:100%}li{margin:6px 0}</style>
<h1>Fruit ripeness</h1><img id=p src=/photo.jpg alt="Latest photo"><ul id=f></ul><p id=a></p><script>
async function go(){try{const s=await(await fetch('/state')).json();p.src='/photo.jpg?'+Date.now();
f.replaceChildren(...s.fruits.map(x=>{const e=document.createElement('li');e.textContent=x.text;return e}));
a.textContent=s.air+' '+s.time}catch(e){a.textContent='No connection to the Pi'}}go();setInterval(go,3000)</script>"""


class Uno:
    """The Arduino slave. Keeps working without it, and reconnects if the cable is pulled out."""

    def __init__(self, port):
        self.port, self.link = port, None

    def ask(self, text):
        import serial
        try:
            if self.link is None:
                port = self.port or next(iter(sorted(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))), None)
                if not port:
                    return None
                self.link = serial.Serial(port, 115200, timeout=2)
                time.sleep(2.5)     # opening the port restarts an Uno
                self.link.reset_input_buffer()
            self.link.reset_input_buffer()
            self.link.write((text + "\n").encode())
            return self.link.readline().decode(errors="replace").strip()
        except (serial.SerialException, OSError) as e:
            print("Arduino:", e)
            if self.link:
                self.link.close()
            self.link = None
            return None

    def read(self):
        parts = (self.ask("READ") or "").split(",")
        try:
            return dict(zip(("gas", "temp", "hum"), map(float, parts[1:4]))) if parts[0] == "DATA" and len(parts) == 4 else None
        except ValueError:
            return None


def judge(model, photos, sure):
    """Average the result over several photos. All photos must show the same number of fruits."""
    sets = [(img, find_fruit(img)) for img in photos]
    count = int(np.median([len(f) for _, f in sets]))
    sets = [s for s in sets if len(s[1]) == count]
    if not count or not sets:
        return []
    out = []
    for i in range(count):
        p = np.mean([model.predict_proba([describe(img, f[i][0])])[0] for img, f in sets], axis=0)
        k = int(p.argmax())
        fruit, stage = model.classes_[k].split("_")
        out.append(dict(fruit=fruit, stage=stage if p[k] >= sure else None, confidence=float(p[k]), box=sets[-1][1][i][1]))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="model.joblib")
    p.add_argument("--every", type=float, default=10, help="seconds between checks")
    p.add_argument("--sure", type=float, default=0.45, help="below this confidence, say 'not sure'")
    p.add_argument("--gas-alarm", type=float, default=300, help="MQ-3 level that means overripe; set from your own tests")
    p.add_argument("--dark", type=float, default=45, help="picture brightness, 0 to 255, that counts as dark")
    p.add_argument("--port", help="Arduino port, for example /dev/ttyACM0")
    p.add_argument("--image", help="use this photo instead of the webcam, for testing")
    p.add_argument("--once", action="store_true", help="check once and stop")
    p.add_argument("--log", default="log.csv")
    camera_options(p)
    a = p.parse_args()
    if not Path(a.model).exists():
        raise SystemExit(f"{a.model} not found. Run train.py first.")
    model, uno = joblib.load(a.model), Uno(a.port)
    model.n_jobs = 1
    cam = None if a.image else open_camera(a.camera, a.exposure, a.white_balance)
    look = (lambda: shrink(cv2.imread(a.image))) if a.image else (lambda: shrink(snap(cam)))
    state, photo, lock = dict(fruits=[], air="Starting", time=""), [b""], threading.Lock()

    def check():
        photos = [look() for _ in range(1 if a.image else 3)]
        enough = brightness(photos[-1]) >= a.dark
        if a.white_card and enough:
            photos = [use_white_card(x) for x in photos]
        fruits, air = judge(model, photos, a.sure) if enough else [], uno.read()
        img = photos[-1].copy()
        for i, f in enumerate(fruits, 1):
            name = NAMES[f["stage"]] if f["stage"] else "Not sure"
            f["text"] = f"{i}. {f['fruit'].capitalize()}: {name} ({f['confidence']:.0%})"
            x, y, w, h = f["box"]
            c = COLOURS.get(f["stage"], (90, 90, 90))
            cv2.rectangle(img, (x, y), (x + w, y + h), c, 3)
            cv2.putText(img, f"{i} {name}", (x, max(18, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
        stages = [STAGES.index(f["stage"]) + 1 for f in fruits if f["stage"]]
        uno.ask(f"STAGE,{max(stages, default=0)}")      # LED and buzzer show the ripest fruit
        gas = bool(air and air["gas"] > a.gas_alarm)
        text = "Arduino not connected." if not air else \
            f"Gas {air['gas']:.0f}{' (HIGH)' if gas else ''}, " + \
            (f"{air['temp']:.1f} °C, {air['hum']:.0f}% humidity." if air["temp"] == air["temp"] else "DHT22 not answering.")
        now = datetime.now().isoformat(" ", "seconds")
        nothing = "No fruit found" if enough else "Too dark to judge"
        jpg = cv2.imencode(".jpg", img)[1].tobytes()
        with lock:
            state.update(fruits=[{"text": f["text"]} for f in fruits] or [{"text": nothing}], air=text, time=now)
            photo[0] = jpg
        new = not Path(a.log).exists()
        with open(a.log, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["time", "number", "fruit", "stage", "confidence", "gas", "temp_c", "humidity"])
            for i, f in enumerate(fruits, 1):
                w.writerow([now, i, f["fruit"], f["stage"] or "not sure", f"{f['confidence']:.2f}",
                            *([air["gas"], air["temp"], air["hum"]] if air else ["", "", ""])])
        print(now, "|", "; ".join(f["text"] for f in fruits) or nothing, "|", text, flush=True)

    if a.once:
        return check()

    def loop():
        while True:
            try:
                check()
            except Exception as e:
                print("Check failed:", e, flush=True)
            time.sleep(a.every)

    threading.Thread(target=loop, daemon=True).start()
    app = Flask(__name__)

    @app.get("/")
    def home():
        return PAGE

    @app.get("/state")
    def get_state():
        with lock:
            return jsonify(state)

    @app.get("/photo.jpg")
    def get_photo():
        with lock:
            return Response(photo[0], mimetype="image/jpeg", headers={"Cache-Control": "no-store"})

    app.run(host="0.0.0.0", port=5000)


if __name__ == "__main__":
    main()
