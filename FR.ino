const int ledPin = 8;
const int buzzerPin = 9;

void setup() {
  Serial.begin(9600);

  pinMode(ledPin, OUTPUT);
  pinMode(buzzerPin, OUTPUT);

  digitalWrite(ledPin, LOW);
  digitalWrite(buzzerPin, LOW);
}

void loop() {
  if (Serial.available() > 0) {
    char command = Serial.read();

    if (command == '1') {
      digitalWrite(ledPin, HIGH);   // Acende o LED
      digitalWrite(buzzerPin, HIGH); // Liga o buzzer
    }
    else if (command == '0') {
      digitalWrite(ledPin, LOW);    // Apaga o LED
      digitalWrite(buzzerPin, LOW); // Desliga o buzzer
    }
  }
}