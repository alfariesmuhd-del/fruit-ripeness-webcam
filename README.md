# Webcam ripeness monitor

A Raspberry Pi 4B (master) photographs bananas and mangoes with a USB webcam and sorts each one into Unripe, Starting to ripen, Ripe or Overripe. An Arduino Uno (slave) reads the gas and climate sensors and drives four LEDs and a buzzer. The box is clear acrylic and uses room light.

`index.html` is the 3D model and simulation. `pi/` and `arduino/` hold the code for the real device.

## Wiring

| Part | Connects to |
|---|---|
| USB webcam | Pi USB |
| Arduino Uno | Pi USB (power and serial) |
| MQ-3 | 5V, GND, AO to Uno A0 |
| DHT22 | 5V, GND, DATA to Uno pin 2 |
| LEDs 1 to 4 | Uno pins 4 to 7, each through a 220 ohm resistor to GND |
| Active buzzer | Uno pin 8 and GND |

## 1. Arduino

Open `arduino/ripeness_uno/ripeness_uno.ino` in the Arduino IDE, install the **DHT sensor library** by Adafruit, choose **Arduino Uno**, and upload.

## 2. Raspberry Pi

```
sudo apt update
sudo apt install python3-opencv python3-sklearn python3-flask python3-serial v4l-utils
sudo usermod -aG dialout,video $USER     # then restart the Pi
cd pi
```

## 3. Photos

The folder names are the labels:

```
dataset/banana/unripe/      dataset/mango/unripe/
dataset/banana/starting/    dataset/mango/starting/
dataset/banana/ripe/        dataset/mango/ripe/
dataset/banana/overripe/    dataset/mango/overripe/
```

`train.py` also understands names such as `Unripe_Banana`, `early ripe`, `half ripe` and `rotten`. It prints how it read each folder, so check that list. To add names, edit `WORDS` in `train.py`.

Add photos from your own box too. They matter more than downloaded ones, because they have your light and your camera:

```
python3 capture.py banana ripe --count 20 --white-card
```

## 4. Train and run

```
python3 train.py dataset
python3 monitor.py --white-card
```

Open `http://<Pi address>:5000` on a phone on the same Wi-Fi. Every check is also saved in `log.csv`. To test one photo without the webcam: `python3 monitor.py --image photo.jpg --once`

## Light and colour

Daylight is bluish and many lamps are yellow, so the same banana can look different through the day.

- Fix a small matte white card to the deck so that it fills the **top left corner** of the photo: 8% of the width and 12% of the height. Then use `--white-card` with both `capture.py` and `monitor.py`. Keep fruit away from it.
- Take training photos at different times of day, under the lamps you normally use.
- Keep the box out of direct sun.

If the room is too dark, the monitor says "Too dark to judge" and does not guess. Turn on the room light. The limit is `--dark` (45 out of 255).

## Limits

- Tested with generated pictures and a simulated Arduino, not yet with real fruit or hardware.
- Fruits must not touch, and the background must be plain. Matte blue works best.
- It only knows bananas and mangoes. Any other object is still given one of those labels.
- Some mangoes stay green when ripe. Train with the variety you will use.
- The MQ-3 alarm level of 300 is a placeholder. Measure clean air first, then set `--gas-alarm`.
