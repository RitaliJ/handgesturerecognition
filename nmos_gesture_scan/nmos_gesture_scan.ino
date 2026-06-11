/*
 * gesture_scan.ino  —  6x7 photodiode array, ONE NMOS per pixel
 * Driven directly by Arduino Mega digital I/O pins.
 *
 * Each pixel has its own NMOS select transistor whose gate is wired to one
 * Mega digital pin. We drive exactly one gate HIGH at a time (NMOS conducts),
 * all others LOW. Settle the TIA, sample, average, move on. No sneak paths.
 *
 * -- Pixel addressing ----------------------------------------------------------
 *   pixel_pins[idx] holds the Mega pin driving pixel idx.
 *   idx = row*COLS + col   (row-major, 0..41)
 *   EDIT pixel_pins[] below to match your actual wiring.
 *
 * -- Serial protocol (to Python host) ------------------------------------------
 *   "FRAME\n"
 *   42 lines of "<float>\n"   (row-major, raw ADC 0..1023)
 *   "END\n"
 *
 * Baud: 115200
 */

// -- Config --------------------------------------------------------------------
static const int      ROWS           = 6;
static const int      COLS           = 7;
static const int      NUM_PIXELS     = ROWS * COLS;    // 42
static const uint8_t  TIA_PIN        = A0;
static const int      SETTLE_MS      = 10;              // TIA settle after switching
static const int      NUM_READINGS   = 4;             // samples averaged per pixel
static const bool     STREAM_PROTOCOL = true;          // true = FRAME/END to host
                                                       // false = human grid print

// -- Pin assignments -----------------------------------------------------------
//  42 Mega digital pins, one per NMOS gate, idx = row*COLS + col.
//  EDIT THESE to match your wiring. Avoid pins 0/1 (Serial) and A0 (TIA input).
static const uint8_t pixel_pins[NUM_PIXELS] = {
  // row 0
  2,   3,  4,  5,  6,  7,  8,
  9,  10, 11, 12, 13, 14, 15,
  16, 17, 18, 19, 20, 21, 22,
  23, 24, 25, 26, 27, 28, 29,
  30, 31, 32, 33, 34, 35, 36,
  37, 38, 39, 40, 41, 42, 43
};

// NMOS conducts when gate is HIGH.
static const uint8_t GATE_ON  = HIGH;
static const uint8_t GATE_OFF = LOW;

// -- select_pixel --------------------------------------------------------------
// Drives exactly one NMOS gate ON, all others OFF.
void select_pixel(int idx) {
  for (int i = 0; i < NUM_PIXELS; i++) {
    digitalWrite(pixel_pins[i], (i == idx) ? GATE_ON : GATE_OFF);
  }
}

void deselect_all() {
  for (int i = 0; i < NUM_PIXELS; i++) digitalWrite(pixel_pins[i], GATE_OFF);
}

// -- read_pixel ----------------------------------------------------------------
// Selects pixel idx, settles, averages NUM_READINGS samples.
float read_pixel(int idx) {
  select_pixel(idx);
  delay(SETTLE_MS);
  analogRead(TIA_PIN);            // throwaway: flush S/H cap after switching

  float acc = 0.0f;
  for (int k = 0; k < NUM_READINGS; k++) acc += analogRead(TIA_PIN);
  return acc / NUM_READINGS;
}

// -- scan_frame ----------------------------------------------------------------
void scan_frame(float frame[NUM_PIXELS]) {
  for (int idx = 0; idx < NUM_PIXELS; idx++) frame[idx] = read_pixel(idx);
  deselect_all();
}

// -- send_frame (FRAME/END protocol) -------------------------------------------
void send_frame(const float frame[NUM_PIXELS]) {
  Serial.println("FRAME");
  for (int idx = 0; idx < NUM_PIXELS; idx++) Serial.println(frame[idx], 2);
  Serial.println("END");
}

// -- print_frame_grid (human-readable debug) -----------------------------------
void print_frame_grid(const float frame[NUM_PIXELS]) {
  Serial.println();
  Serial.print("      ");
  for (int c = 0; c < COLS; c++) { Serial.print("c"); Serial.print(c); Serial.print("   "); }
  Serial.println();
  for (int r = 0; r < ROWS; r++) {
    Serial.print("r"); Serial.print(r); Serial.print(" | ");
    for (int c = 0; c < COLS; c++) {
      int v = (int)(frame[r * COLS + c] + 0.5f);
      if (v < 10) Serial.print("   ");
      else if (v < 100) Serial.print("  ");
      else if (v < 1000) Serial.print(" ");
      Serial.print(v); Serial.print(" ");
    }
    Serial.println();
  }
  Serial.println();
}

// -- Arduino entry points ------------------------------------------------------
void setup() {
  Serial.begin(115200);
  for (int i = 0; i < NUM_PIXELS; i++) pinMode(pixel_pins[i], OUTPUT);
  deselect_all();
  // analogReference(DEFAULT); // set EXTERNAL here if you wire a clean AREF
}

void loop() {
  static float frame[NUM_PIXELS];   // static: keep off the stack
  scan_frame(frame);

  if (STREAM_PROTOCOL) send_frame(frame);
  else                 print_frame_grid(frame);

  // -- SINGLE-PIXEL TEST --------------------------------------------------------
  // Comment out scan_frame/send above and uncomment to probe one pixel:
  // select_pixel(36);            // pixel idx 0 = row0,col0
  // delay(10);
  // analogRead(TIA_PIN);        // throwaway
  // delayMicroseconds(200);
  // Serial.println(analogRead(TIA_PIN));
  // deselect_all();
  // delay(50);
}
