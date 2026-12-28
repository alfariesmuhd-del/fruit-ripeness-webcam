// Fruit ripeness monitor, Arduino Uno (slave).
// Pi sends "READ"     -> Uno answers "DATA,<gas>,<temp C>,<humidity %>"
// Pi sends "STAGE,n"  -> Uno lights one LED (1 unripe .. 4 overripe, 0 off), answers "OK"
// Needs the "DHT sensor library" by Adafruit (Arduino IDE > Library Manager).
#include <DHT.h>

const byte GAS_PIN = A0;
const byte DHT_PIN = 2;
const byte LED_PINS[4] = {4, 5, 6, 7};   // each LED through its own 220 ohm resistor
const byte BUZZER_PIN = 8;               // active buzzer
const unsigned long PI_TIMEOUT = 60000;  // LEDs off if the Pi goes quiet

DHT dht(DHT_PIN, DHT22);
char line[16];
byte len = 0;
int stage = 0;
unsigned long lastCommand = 0;
unsigned long beepUntil = 0;

void showStage(int s) {
  for (byte i = 0; i < 4; i++) digitalWrite(LED_PINS[i], (i + 1 == s) ? HIGH : LOW);
  if (s == 4 && stage != 4) {            // beep once, when fruit first becomes overripe
    digitalWrite(BUZZER_PIN, HIGH);
    beepUntil = millis() + 800;
  }
  stage = s;
}

void handleLine() {
  lastCommand = millis();
  if (strcmp(line, "READ") == 0) {
    long sum = 0;
    for (byte i = 0; i < 16; i++) { sum += analogRead(GAS_PIN); delay(2); }
    float t = dht.readTemperature();     // prints "nan" if the DHT22 does not answer
    float h = dht.readHumidity();
    Serial.print("DATA,");
    Serial.print(sum / 16);
    Serial.print(',');
    Serial.print(t, 1);
    Serial.print(',');
    Serial.println(h, 0);
  } else if (strncmp(line, "STAGE,", 6) == 0) {
    int s = atoi(line + 6);
    if (s >= 0 && s <= 4) { showStage(s); Serial.println("OK"); }
    else Serial.println("ERR");
  } else {
    Serial.println("ERR");
  }
}

void setup() {
  for (byte i = 0; i < 4; i++) pinMode(LED_PINS[i], OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  Serial.begin(115200);
  dht.begin();
  Serial.println("READY");
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\r') continue;
    if (c == '\n') { line[len] = 0; if (len) handleLine(); len = 0; }
    else if (len < sizeof(line) - 1) line[len++] = c;
  }
  if (beepUntil && (long)(millis() - beepUntil) >= 0) { digitalWrite(BUZZER_PIN, LOW); beepUntil = 0; }
  if (stage && millis() - lastCommand > PI_TIMEOUT) showStage(0);
}
