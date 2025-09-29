/*
  Código de Teste para LED e Buzzer

  Objetivo: Verificar se o circuito do LED e do buzzer está montado corretamente.
  Funcionamento: Liga o LED e o buzzer por 1 segundo, depois desliga por 1 segundo, repetidamente.
*/

// Define as portas (pinos) que serão utilizadas.
// Use os mesmos pinos do projeto principal para garantir que o circuito está correto.
const int ledPin = 8;
const int buzzerPin = 9;

void setup() {
  // A função setup() é executada uma vez quando o Arduino é ligado ou resetado.

  // Configura os pinos do LED e do Buzzer como SAÍDA (OUTPUT),
  // pois o Arduino enviará um sinal para eles.
  pinMode(ledPin, OUTPUT);
  pinMode(buzzerPin, OUTPUT);
}

void loop() {
  // A função loop() é executada repetidamente, sem parar.

  // --- 1. Liga os componentes ---
  digitalWrite(ledPin, HIGH);   // Envia 5V para o pino do LED (acende)
  digitalWrite(buzzerPin, HIGH); // Envia 5V para o pino do buzzer (ativa)

  // --- 2. Espera 1 segundo (1000 milissegundos) ---
  delay(1000);

  // --- 3. Desliga os componentes ---
  digitalWrite(ledPin, LOW);    // Envia 0V para o pino do LED (apaga)
  digitalWrite(buzzerPin, LOW);  // Envia 0V para o pino do buzzer (desativa)

  // --- 4. Espera mais 1 segundo antes de repetir o loop ---
  delay(1000);
}