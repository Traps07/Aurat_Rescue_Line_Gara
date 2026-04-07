#include <PID_v1.h>
#include <Wire.h>
#include <Adafruit_Sensor.h>
#include <Adafruit_BNO055.h>
#include <utility/imumaths.h>
#include <Servo.h>

double correzioneAngolo(double target, double attuale);

Adafruit_BNO055 bno = Adafruit_BNO055(55, 0x28, &Wire);


#define TRIG_LEFT 22
#define ECHO_LEFT 24
#define TRIG_RIGHT 25
#define ECHO_RIGHT 27
#define TRIG_DAVANTI  30
#define ECHO_DAVANTI  31

int AIN1 = 7;
int AIN2 = 5;
int PWMA = 12;

int BIN1 = 3;
int BIN2 = 2;
int PWMB = 13;

int Qangolo = 0;
bool inverti = 0;
int normale=200;
int velocita = normale;
int velsalita=255;
int vstart = 110;

const int Encoder1Signal1 = 18;
const int Encoder1Signal2 = 19;

// --- STAGNOLA SU A8 ---
const int pinStagnola = A8;
volatile bool stagnola = false;


volatile long encoderCount = 0;
long tickTarget = 0;

double angoloAssoluto = 0;
double angoloPrecedente = 0;

double Input, Output, Setpoint, Errore;
double InputV, OutputV, ErroreV, SetpointV;

double Kp = 30, Ki = 100, Kd = 1;
PID myPID(&Input, &Output, &Setpoint, Kp, Ki, Kd, DIRECT);

Servo servoRaccogliPalla;

float rollRiferimento = 0;
float pitchRiferimento = 0;


long distanzaUltrasuoni(int trigPin, int echoPin) {
  digitalWrite(trigPin, LOW);
  delayMicroseconds(2);
  digitalWrite(trigPin, HIGH);
  delayMicroseconds(10);
  digitalWrite(trigPin, LOW);

  long durata = pulseIn(echoPin, HIGH, 30000);
  if (durata == 0) return -1;

  long distanza = durata * 0.034 / 2;
  return distanza;
}

float leggiAngolo() {
  sensors_event_t event;
  bno.getEvent(&event);

  float a = event.orientation.x;

  if (a < 0) a += 360;
  if (a >= 360) a -= 360;

  return a;
}

bool inPiano(float tolleranza = 5.0) {
  sensors_event_t event;
  bno.getEvent(&event);

  float roll = event.orientation.z;
  float pitch = event.orientation.y;

  return abs(roll - rollRiferimento) <= tolleranza &&
         abs(pitch - pitchRiferimento) <= tolleranza;
}

void leggiEncoder() {
  encoderCount++;
}

void stopMotori() {
  analogWrite(PWMA, 0);
  analogWrite(PWMB, 0);
}

void avanti() {
  digitalWrite(AIN1, HIGH);
  digitalWrite(AIN2, LOW);
  analogWrite(PWMA, velocita);

  digitalWrite(BIN1, HIGH);
  digitalWrite(BIN2, LOW);
  analogWrite(PWMB, velocita);
}

void indietro() {
  digitalWrite(AIN1, LOW);
  digitalWrite(AIN2, HIGH);
  analogWrite(PWMA, velocita);

  digitalWrite(BIN1, LOW);
  digitalWrite(BIN2, HIGH);
  analogWrite(PWMB, velocita);
}

void destra() {
  digitalWrite(AIN1, HIGH);
  digitalWrite(AIN2, LOW);
  analogWrite(PWMA, velocita);

  digitalWrite(BIN1, LOW);
  digitalWrite(BIN2, HIGH);
  analogWrite(PWMB, velocita);
}

void sinistra() {
  digitalWrite(AIN1, LOW);
  digitalWrite(AIN2, HIGH);
  analogWrite(PWMA, velocita);

  digitalWrite(BIN1, HIGH);
  digitalWrite(BIN2, LOW);
  analogWrite(PWMB, velocita);
}


ISR(PCINT2_vect) {
  if (digitalRead(pinStagnola) == LOW) {
    stagnola=true;
    
  }
}
  
  
void vaiFincheTornaInPiano() {
  velocita = velsalita;
  avanti();

  while (!inPiano(5.0)) {
    delay(20);
  }

  stopMotori();
  velocita=normale;
}

void angolo(double SetpointA) {
  Setpoint = SetpointA;

  Qangolo = 0;

  angoloPrecedente = leggiAngolo();

  angoloAssoluto = 0;

  Input = 0;
  Output = 0;

  while (1) {
    

    double angoloCorrente = leggiAngolo();

    double delta = angoloCorrente - angoloPrecedente;

    if (delta > 180) delta -= 360;
    if (delta < -180) delta += 360;

    angoloAssoluto += delta;

    angoloPrecedente = angoloCorrente;

    Input = angoloAssoluto;

    myPID.Compute();

    Errore = Setpoint - Input;

    int velPID = map(abs(Output), 0, 255, 70, 180);

    if (abs(Errore) < 2.0) {
      stopMotori();
      Qangolo++;
    } else {
      Qangolo = 0;

      if (Errore > 0) {
        velocita = velPID;
        sinistra();
      } else {
        velocita = velPID;
        destra();
      }
    }

    if (Qangolo > 200) break;

    delay(10);
  }

  stopMotori();
}

void setup() {
  Serial.begin(115200);

  pinMode(AIN1, OUTPUT);
  pinMode(AIN2, OUTPUT);
  pinMode(PWMA, OUTPUT);

  pinMode(BIN1, OUTPUT);
  pinMode(BIN2, OUTPUT);
  pinMode(PWMB, OUTPUT);

  pinMode(TRIG_LEFT, OUTPUT);
  pinMode(ECHO_LEFT, INPUT);
  pinMode(TRIG_RIGHT, OUTPUT);
  pinMode(ECHO_RIGHT, INPUT);
  pinMode(TRIG_DAVANTI, OUTPUT);
  pinMode(ECHO_DAVANTI, INPUT);

  pinMode(Encoder1Signal1, INPUT);
  pinMode(Encoder1Signal2, INPUT);

  attachInterrupt(digitalPinToInterrupt(Encoder1Signal1), leggiEncoder, CHANGE);

  // --- setup stagnola su A8 ---
  pinMode(pinStagnola, INPUT_PULLUP);
  PCICR  |= (1 << PCIE2);    // abilita gruppo interrupt A8-A15
  PCMSK2 |= (1 << PCINT16);  // abilita A8

  servoRaccogliPalla.attach(9);

  while (!Serial) delay(10);

  if (!bno.begin()) {
    Serial.println("Errore: BNO055 non trovato!");
    while (1);
  }

  delay(1000);
  

  
  sensors_event_t event;
  bno.getEvent(&event);
  rollRiferimento = event.orientation.z;
  pitchRiferimento = event.orientation.y;

  myPID.SetOutputLimits(-255, 255);
  myPID.SetMode(AUTOMATIC);
  Serial.println("4");
}

void loop() {
 

  static char comando = 0;
  static char value[5];
  static byte val_idx = 0;
  static bool leggiValore = false;
   if (stagnola==true){
                Serial.println("3");
                delay(1000);
                stagnola=false;
      }
  while (Serial.available() > 0) {
       char chr = Serial.read();

    switch (chr) {
      case 'e':   // mezzo cm
  tickTarget = 33;
  encoderCount = 0;
  avanti();

  while (encoderCount < tickTarget) {
    if (stagnola) {
      stopMotori();
      Serial.println("3");
      break;
    }
  }

  stopMotori();
  Serial.println("1");
  break;
      case 'p':
        stopMotori();
        velocita = normale;
        Serial.println("1");
        break;
      case 'q':
        velocita=120;
        avanti();
        Serial.println("1");
      break;

      case 'b':
        vaiFincheTornaInPiano();
        return;

      case 'o':
      Serial.println("Ultrasuoni destra");
      Serial.println(distanzaUltrasuoni(TRIG_RIGHT,ECHO_RIGHT));
      return;

      case 'i':
      Serial.println("Ultrasuoni sinistra");
      Serial.println(distanzaUltrasuoni(TRIG_LEFT,ECHO_LEFT));
      return;

      case 'u':
      Serial.println("Ultrasuoni davanti" + distanzaUltrasuoni(TRIG_DAVANTI, ECHO_DAVANTI));
      return;
    }

    if (chr == 'a' || chr == 'd' || chr == 'w' || chr == 's' || chr == 'r' || chr == 'k' || chr == 'f' || chr == 't') {
      comando = chr;
      val_idx = 0;
      value[0] = '\0';
      leggiValore = true;
    }

    if (leggiValore && isDigit(chr)) {
      if (val_idx < sizeof(value) - 1) {
        value[val_idx++] = chr;
        value[val_idx] = '\0';
      }
    }

    if (leggiValore && chr == ',') {
      int valore = atoi(value);

      leggiValore = false;

      switch (comando) {
        case 'd':
          angolo(valore);
          stopMotori();
          Serial.println("1");
          break;

        case 'a':
          angolo(-valore);
          stopMotori();
          Serial.println("1");
          break;

        case 'w':
          tickTarget = valore * 1000 / 15;
          encoderCount = 0;
          avanti();

          while (encoderCount < tickTarget) {
           if (stagnola==true){
                stopMotori();
                Serial.println("3");
                delay(1000);
                break;
                }
            //caso ostacolo
            /*if (abs(misuraTOF()<80)){
                stopMotori();
                Serial.println("2");
                delay(1000);
              }*/
          }
          vaiFincheTornaInPiano();
          //stopMotori();
          if (stagnola){
            stagnola=false;
          }
          else Serial.println("1");
          break;

        case 's':
          tickTarget = valore * 1000 / 15;
          encoderCount = 0;
          indietro();

          while (encoderCount < tickTarget) {}

          stopMotori();
          Serial.println("1");
          break;

        case 'r':
          servoRaccogliPalla.write(valore);
          break;

      }

      comando = 0;
    }
  }
}