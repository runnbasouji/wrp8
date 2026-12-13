// =====================================================================
//  WRP8 ESP32 ファームウェア（骨組み）
//  ・Core1：IMU を 1000 回/秒、AI（バランス・走行）を 100 回/秒
//  ・Core0：Jetson との UART（16 バイトの決まった形、CRC つき）
//  ・安全装置：0.2 秒指令が来なければ v=ω=0、傾き 45° で停止、つり合い付近でだけ起動
//  設計案：Gemini（タスク分け・UART 形式・試験の順番）、観測の作り方はシミュ（wrp8_env.py）と完全に同じ
//  対象：Arduino-ESP32 コア 3.x（ledcAttach / PCNT の新 API）。※未試験。実機で 1 段ずつ確かめる
// =====================================================================
#include <Arduino.h>
#include <Wire.h>
#include <math.h>
#include "driver/pulse_cnt.h"
#include "policy.h"          // export_esp32.py で作る（16 → 64 → 64 → 4）

// ---------------- ピン（DEVKIT V1。0/2/12/15 は起動に関係、6〜11 はフラッシュなので使わない）
#define PIN_SDA        21
#define PIN_SCL        22
#define PIN_UART_RX    16   // Jetson の TX へ
#define PIN_UART_TX    17   // Jetson の RX へ（3.3V 同士。GND を必ずつなぐ）
#define PIN_ENA        25   // L298N 左モーター PWM（5V-EN ジャンパーは 14V なので外す）
#define PIN_IN1        26
#define PIN_IN2        27
#define PIN_ENB        13   // L298N 右モーター PWM
#define PIN_IN3        32
#define PIN_IN4        33
#define PIN_ENC_LA     34   // エンコーダー（34〜39 は入力専用で内部プルアップなし → 10kΩ で 3.3V へ）
#define PIN_ENC_LB     35
#define PIN_ENC_RA     36
#define PIN_ENC_RB     39
#define PIN_SERVO_L    18
#define PIN_SERVO_R    19

// ---------------- 定数（シミュと同じ）
static const float W_NL      = 130.0f * 2.0f * PI / 60.0f;   // 無負荷 13.6 rad/s
static const float TH0       = 50.0f * DEG_TO_RAD;           // ホーン中立（1500µs）
static const float TH_MAX    = 72.0f * DEG_TO_RAD;
static const float TH_NOM    = 57.0f * DEG_TO_RAD;           // 走るときの脚（固定）
static const float CMD_V_MAX = 0.25f, CMD_W_MAX = 1.0f;      // 学習した指令の範囲
static const float ACC_V = 0.5f, ACC_W = 3.0f;               // 指令の変化の上限（m/s², rad/s²）
static const float PITCH_EQ  = 8.2f * DEG_TO_RAD;            // つり合いの傾き（前に 8.2°、シミュの値。実機で測り直す）
static const float START_WINDOW = 3.0f * DEG_TO_RAD;         // つり合い±3° に入ったら起動
static const float FALL_LIMIT   = 45.0f * DEG_TO_RAD;
static const uint32_t CMD_TIMEOUT_US = 200000;               // 0.2 秒

// エンコーダー：タイヤ 1 回転のカウント（JGA25：モーター 11 パルス × 減速 34 × 4 逓倍 = 1496・カタログ値。実物で数える）
static const float COUNTS_PER_REV = 1496.0f;
// 左右のモーター・サーボは鏡写しに付いている → 符号を反転（実機で確かめる）
static const int MOTOR_SIGN_L = -1, MOTOR_SIGN_R = +1;
static const int ENC_SIGN_L   = -1, ENC_SIGN_R   = +1;
static const int SERVO_SIGN_L = -1, SERVO_SIGN_R = +1;
static const float SERVO_US_PER_DEG = 1000.0f / 90.0f;       // DS3240：500〜2500µs ≒ 180°（実物で確かめる）

// ---------------- 共有データ
volatile float g_vcmd = 0, g_wcmd = 0;
volatile uint32_t g_last_rx_us = 0;
volatile uint8_t g_mode = 0;                 // 0=停止 1=バランス 2=走行
portMUX_TYPE g_mux = portMUX_INITIALIZER_UNLOCKED;

// IMU
static float gyro[3], acc[3], grav[3] = {0, 0, -1};
static const float GYRO_SCALE = (1000.0f / 32768.0f) * DEG_TO_RAD;   // ±1000°/s
static const float ACC_SCALE  = 4.0f / 32768.0f;                      // ±4g

pcnt_unit_handle_t pcnt_l = NULL, pcnt_r = NULL;
static int last_cnt_l = 0, last_cnt_r = 0;
static float last_act[4] = {0, 0, 0, 0};
static float v_ref = 0, w_ref = 0;
static float v_int = 0;                    // 速さの遅れをためた値（入力 17 個の AI だけ使う）
// VI_TAU はその AI を学習したときと同じにする（full_drive5 は 2 秒、full_drive6 から 20 秒）
static const float WHEEL_R = 0.0325f, VI_TAU = 20.0f, VI_SCALE = 0.2f;
static bool  armed = false;

// ---------------- MPU6050
void mpu_write(uint8_t reg, uint8_t val) { Wire.beginTransmission(0x68); Wire.write(reg); Wire.write(val); Wire.endTransmission(); }
bool mpu_read() {
  Wire.beginTransmission(0x68); Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(0x68, 14) != 14) return false;
  int16_t r[7];
  for (int i = 0; i < 7; i++) r[i] = (Wire.read() << 8) | Wire.read();
  // MPU の向き → ロボットの向き（x 前・y 左・z 上）。取り付けに合わせてここを直す（試験 第1段階）
  acc[0] = r[0] * ACC_SCALE;  acc[1] = r[1] * ACC_SCALE;  acc[2] = r[2] * ACC_SCALE;
  gyro[0] = r[4] * GYRO_SCALE; gyro[1] = r[5] * GYRO_SCALE; gyro[2] = r[6] * GYRO_SCALE;
  return true;
}

// 相補フィルタ：重力の向き（体から見た「下」、単位ベクトル）。シミュの grav = Rᵀ·(0,0,−1) と同じ
void update_gravity(float dt) {
  // 1) ジャイロで回す：dg/dt = −ω × g
  float g0 = grav[0], g1 = grav[1], g2 = grav[2];
  grav[0] += -(gyro[1] * g2 - gyro[2] * g1) * dt;
  grav[1] += -(gyro[2] * g0 - gyro[0] * g2) * dt;
  grav[2] += -(gyro[0] * g1 - gyro[1] * g0) * dt;
  // 2) 加速度計で少しずつ引き戻す（静止時、加速度計は「上向き」を測る → 下向きは −acc）
  float an = sqrtf(acc[0]*acc[0] + acc[1]*acc[1] + acc[2]*acc[2]);
  if (an > 0.5f && an < 1.5f) {
    const float k = 0.005f;   // 1kHz で約 0.2 秒
    for (int i = 0; i < 3; i++) grav[i] += k * (-acc[i] / an - grav[i]);
  }
  float n = sqrtf(grav[0]*grav[0] + grav[1]*grav[1] + grav[2]*grav[2]);
  for (int i = 0; i < 3; i++) grav[i] /= n;
}

// ---------------- 出力
void motor_out(int pin_en, int pin_a, int pin_b, float u) {   // u = −1〜1（電圧の割合）
  u = constrain(u, -1.0f, 1.0f);
  digitalWrite(pin_a, u >= 0 ? HIGH : LOW);
  digitalWrite(pin_b, u >= 0 ? LOW : HIGH);
  ledcWrite(pin_en, (uint32_t)(fabsf(u) * 1023));
}
void servo_out(int pin, float theta_rad, int sign) {
  float us = 1500.0f + sign * (theta_rad - TH0) * RAD_TO_DEG * SERVO_US_PER_DEG;
  ledcWrite(pin, (uint32_t)(us / 20000.0f * 65535));          // 50Hz・16bit
}
void stop_all() { motor_out(PIN_ENA, PIN_IN1, PIN_IN2, 0); motor_out(PIN_ENB, PIN_IN3, PIN_IN4, 0); }

// ---------------- UART：Jetson → ESP32（16 バイト）
// [0xAA 0x55][番号][モード][v float][ω float][CRC16-CCITT（0〜11）][0x0D 0x0A]
uint16_t crc16(const uint8_t *d, int n) {
  uint16_t c = 0xFFFF;
  for (int i = 0; i < n; i++) { c ^= (uint16_t)d[i] << 8; for (int b = 0; b < 8; b++) c = (c & 0x8000) ? (c << 1) ^ 0x1021 : c << 1; }
  return c;
}
void uart_task(void *) {
  uint8_t buf[16]; int n = 0;
  for (;;) {
    while (Serial2.available()) {
      uint8_t b = Serial2.read();
      if (n == 0 && b != 0xAA) continue;
      if (n == 1 && b != 0x55) { n = 0; continue; }
      buf[n++] = b;
      if (n == 16) {
        n = 0;
        if (buf[14] != 0x0D || buf[15] != 0x0A) continue;
        if (crc16(buf, 12) != (uint16_t)(buf[12] | (buf[13] << 8))) continue;
        float v, w; memcpy(&v, buf + 4, 4); memcpy(&w, buf + 8, 4);
        portENTER_CRITICAL(&g_mux);
        g_mode = buf[3]; g_vcmd = v; g_wcmd = w; g_last_rx_us = micros();
        portEXIT_CRITICAL(&g_mux);
      }
    }
    vTaskDelay(1);
  }
}

// ---------------- 制御（1kHz で起こされ、10 回に 1 回 AI）
TaskHandle_t ctrl_handle;
void ARDUINO_ISR_ATTR on_timer() { BaseType_t w = pdFALSE; vTaskNotifyGiveFromISR(ctrl_handle, &w); portYIELD_FROM_ISR(w); }

void control_task(void *) {
  int tick = 0;
  for (;;) {
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    static int i2c_err = 0;
    if (!mpu_read()) {                                            // I2C が読めなければ止める
      stop_all(); armed = false;
      if (++i2c_err >= 5) {                                       // 続いたら I2C をつなぎ直す（Gemini 指摘）
        Wire.end(); Wire.begin(PIN_SDA, PIN_SCL, 400000); Wire.setTimeOut(2);
        mpu_write(0x6B, 0x00); mpu_write(0x1A, 0x03); mpu_write(0x1B, 0x10); mpu_write(0x1C, 0x08);
        i2c_err = 0;
      }
      continue;
    }
    i2c_err = 0;
    update_gravity(0.001f);
    if (++tick < 10) continue;
    tick = 0;

    // 指令（0.2 秒来なければ 0、範囲と変化の速さを制限）
    float vc, wc; uint8_t mode; uint32_t rx;
    portENTER_CRITICAL(&g_mux); vc = g_vcmd; wc = g_wcmd; mode = g_mode; rx = g_last_rx_us; portEXIT_CRITICAL(&g_mux);
    if (micros() - rx > CMD_TIMEOUT_US || mode != 2) { vc = 0; wc = 0; }
    vc = constrain(vc, -CMD_V_MAX, CMD_V_MAX); wc = constrain(wc, -CMD_W_MAX, CMD_W_MAX);
    {   // 外側の車輪 |v| + 0.143|ω| ≤ 0.28 m/s（シミュの limit_cmd と同じ。車輪が最高速に近いとバランスできない）
      float s = fabsf(vc) + 0.143f * fabsf(wc);
      if (s > 0.28f) { vc *= 0.28f / s; wc *= 0.28f / s; }
    }
    v_ref += constrain(vc - v_ref, -ACC_V * 0.01f, ACC_V * 0.01f);
    w_ref += constrain(wc - w_ref, -ACC_W * 0.01f, ACC_W * 0.01f);

    // 傾き（前に倒れると +）。シミュの pitch = asin(grav_x)
    float pitch = asinf(constrain(grav[0], -1.0f, 1.0f));
    if (!armed) {                                    // 手でつり合いの角度に支えて、入ったら起動
      if (mode >= 1 && fabsf(pitch - PITCH_EQ) < START_WINDOW) { armed = true; memset(last_act, 0, sizeof(last_act)); v_ref = w_ref = 0; v_int = 0; }
      else { stop_all(); servo_out(PIN_SERVO_L, TH_NOM, SERVO_SIGN_L); servo_out(PIN_SERVO_R, TH_NOM, SERVO_SIGN_R); continue; }
    }
    if (fabsf(pitch) > FALL_LIMIT || mode == 0) { armed = false; stop_all(); continue; }

    // 車輪の速さ（rad/s → 無負荷速度で割る）。前に転がると +
    int cl = 0, cr = 0;
    pcnt_unit_get_count(pcnt_l, &cl); pcnt_unit_get_count(pcnt_r, &cr);
    float wl = ENC_SIGN_L * (cl - last_cnt_l) * (2 * PI / COUNTS_PER_REV) / 0.01f;
    float wr = ENC_SIGN_R * (cr - last_cnt_r) * (2 * PI / COUNTS_PER_REV) / 0.01f;
    last_cnt_l = cl; last_cnt_r = cr;

    // 速さの遅れをためる（wrp8_env.py の _update_vint と同じ式）
    v_int += 0.01f * ((WHEEL_R * 0.5f * (wl + wr) - v_ref) - v_int / VI_TAU);
    v_int = constrain(v_int, -3.0f * VI_SCALE, 3.0f * VI_SCALE);   // ためすぎ防止（シミュと同じ）

    // 観測（順番と倍率は wrp8_env.py の _obs と同じ）。17 個目は POL_IN が 17 のときだけ使われる
    float obs[17] = {
      gyro[0], gyro[1], gyro[2],
      grav[0], grav[1], grav[2],
      wl / W_NL, wr / W_NL,
      (TH_NOM - TH0) / (TH_MAX - TH0), (TH_NOM - TH0) / (TH_MAX - TH0),   // 脚は固定
      v_ref / 0.35f, w_ref / 1.5f,
      last_act[0], last_act[1], last_act[2], last_act[3],
      constrain(v_int / VI_SCALE, -3.0f, 3.0f)
    };
    static_assert(POL_IN == 16 || POL_IN == 17, "policy.h の入力の数がちがう");
    float act[4];
    policy_run(obs, act);
    memcpy(last_act, act, sizeof(act));

    // 出力：車輪の電圧（14V 電源 − L298N の降下 ≒ 12V が 1.0）。脚は 57° 固定
    motor_out(PIN_ENA, PIN_IN1, PIN_IN2, MOTOR_SIGN_L * act[0]);
    motor_out(PIN_ENB, PIN_IN3, PIN_IN4, MOTOR_SIGN_R * act[1]);
    servo_out(PIN_SERVO_L, TH_NOM, SERVO_SIGN_L);
    servo_out(PIN_SERVO_R, TH_NOM, SERVO_SIGN_R);
  }
}

// ---------------- エンコーダー（PCNT、4 逓倍）
pcnt_unit_handle_t make_pcnt(int a, int b) {
  pcnt_unit_config_t uc = {}; uc.high_limit = 30000; uc.low_limit = -30000; uc.flags.accum_count = 1;
  pcnt_unit_handle_t u; pcnt_new_unit(&uc, &u);
  pcnt_chan_config_t ca = {}; ca.edge_gpio_num = a; ca.level_gpio_num = b;
  pcnt_chan_config_t cb = {}; cb.edge_gpio_num = b; cb.level_gpio_num = a;
  pcnt_channel_handle_t ch_a, ch_b; pcnt_new_channel(u, &ca, &ch_a); pcnt_new_channel(u, &cb, &ch_b);
  pcnt_channel_set_edge_action(ch_a, PCNT_CHANNEL_EDGE_ACTION_DECREASE, PCNT_CHANNEL_EDGE_ACTION_INCREASE);
  pcnt_channel_set_level_action(ch_a, PCNT_CHANNEL_LEVEL_ACTION_KEEP, PCNT_CHANNEL_LEVEL_ACTION_INVERSE);
  pcnt_channel_set_edge_action(ch_b, PCNT_CHANNEL_EDGE_ACTION_INCREASE, PCNT_CHANNEL_EDGE_ACTION_DECREASE);
  pcnt_channel_set_level_action(ch_b, PCNT_CHANNEL_LEVEL_ACTION_KEEP, PCNT_CHANNEL_LEVEL_ACTION_INVERSE);
  pcnt_unit_add_watch_point(u, 30000); pcnt_unit_add_watch_point(u, -30000);
  pcnt_unit_enable(u); pcnt_unit_clear_count(u); pcnt_unit_start(u);
  return u;
}

void setup() {
  Serial.begin(115200);
  Serial2.begin(921600, SERIAL_8N1, PIN_UART_RX, PIN_UART_TX);
  Wire.begin(PIN_SDA, PIN_SCL, 400000);
  Wire.setTimeOut(2);      // 固まっても 2ms で戻る
  mpu_write(0x6B, 0x00);   // 起こす
  mpu_write(0x1A, 0x03);   // ローパス 44Hz
  mpu_write(0x1B, 0x10);   // ジャイロ ±1000°/s
  mpu_write(0x1C, 0x08);   // 加速度 ±4g
  pinMode(PIN_IN1, OUTPUT); pinMode(PIN_IN2, OUTPUT); pinMode(PIN_IN3, OUTPUT); pinMode(PIN_IN4, OUTPUT);
  ledcAttach(PIN_ENA, 20000, 10); ledcAttach(PIN_ENB, 20000, 10);      // モーター 20kHz
  ledcAttach(PIN_SERVO_L, 50, 16); ledcAttach(PIN_SERVO_R, 50, 16);    // サーボ 50Hz
  pcnt_l = make_pcnt(PIN_ENC_LA, PIN_ENC_LB);
  pcnt_r = make_pcnt(PIN_ENC_RA, PIN_ENC_RB);
  stop_all();
  xTaskCreatePinnedToCore(control_task, "ctrl", 8192, NULL, configMAX_PRIORITIES - 2, &ctrl_handle, 1);
  xTaskCreatePinnedToCore(uart_task, "uart", 4096, NULL, 5, NULL, 0);
  hw_timer_t *t = timerBegin(1000000);          // 1MHz（コア 3.x の書き方）
  timerAttachInterrupt(t, &on_timer);
  timerAlarm(t, 1000, true, 0);                 // 1000µs ごと = 1kHz
  Serial.println("WRP8 ready: hold the robot ~8 deg forward, send mode>=1 to arm");
}

void loop() { vTaskDelay(1000); }
