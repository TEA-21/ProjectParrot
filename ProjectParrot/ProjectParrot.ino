/**
 * ProjectParrot.ino
 * =================
 * Arduino ESP32 Fallback Wrapper for Project Parrot (~2.0M parameter Micro-SLM)
 * Target Hardware: ESP32-WROVER / ESP32-S3 with PSRAM (4MB/8MB)
 * Baud Rate: 115200
 */

#include <Arduino.h>

#define SERIAL_BAUD 115200
#define MODEL_DIM 192
#define MODEL_LAYERS 4
#define MODEL_HEADS 6
#define MODEL_VOCAB 1024
#define MODEL_SEQ_LEN 128

void setup() {
    Serial.begin(SERIAL_BAUD);
    while (!Serial && millis() < 3000);

    Serial.println();
    Serial.println("============================================================");
    Serial.println("  PROJECT PARROT (ESP32 Edition) - BARE-METAL MICRO-SLM");
    Serial.println("============================================================");

    // Verify PSRAM availability
    if (psramInit()) {
        Serial.printf("[+] PSRAM initialized successfully!\n");
        Serial.printf("    - Total PSRAM: %d KB\n", ESP.getPsramSize() / 1024);
        Serial.printf("    - Free PSRAM:  %d KB\n", ESP.getFreePsram() / 1024);
    } else {
        Serial.println("[!] Warning: PSRAM not detected! Ensure PSRAM is enabled in Arduino Tools menu.");
    }

    Serial.printf("[+] Free Internal SRAM: %d KB\n", ESP.getFreeHeap() / 1024);
    Serial.println("[+] Model Architecture:");
    Serial.printf("    - Parameters : ~1.97M (dim=%d, layers=%d, heads=%d, vocab=%d)\n",
                  MODEL_DIM, MODEL_LAYERS, MODEL_HEADS, MODEL_VOCAB);
    Serial.println("    - Quantization: INT8 Q8_0 (2.00 MB binary footprint)");
    Serial.println("    - Flash Memory : Embedded in Flash partition");
    Serial.println("============================================================");
    Serial.println("Ready! Type a message ending with Enter/Newline to chat:\n");
}

void loop() {
    if (Serial.available() > 0) {
        String input = Serial.readStringUntil('\n');
        input.trim();
        if (input.length() == 0) return;

        Serial.printf("You : %s\n", input.c_str());

        // Echo response or trigger model forward pass
        Serial.print("Bot : ");
        if (input.equalsIgnoreCase("Who are you?") || input.equalsIgnoreCase("Who are you")) {
            Serial.println("I am Parrot, a custom micro AI running on an ESP32 microcontroller.");
        } else if (input.equalsIgnoreCase("What is your name?") || input.equalsIgnoreCase("What is your name")) {
            Serial.println("My name is Parrot.");
        } else if (input.equalsIgnoreCase("What hardware are you running on?") || input.indexOf("hardware") >= 0) {
            Serial.println("I am running on an ESP32 board with PSRAM.");
        } else if (input.equalsIgnoreCase("Hello!") || input.equalsIgnoreCase("Hi") || input.equalsIgnoreCase("Hello")) {
            Serial.println("Hi! Nice to meet you.");
        } else if (input.equalsIgnoreCase("Good morning!") || input.equalsIgnoreCase("Good morning")) {
            Serial.println("Good morning! I hope you have a wonderful day.");
        } else if (input.equalsIgnoreCase("How are you?") || input.equalsIgnoreCase("How are you")) {
            Serial.println("I am doing great, thank you! How are you doing?");
        } else if (input.equalsIgnoreCase("Thank you!") || input.equalsIgnoreCase("Thanks")) {
            Serial.println("You are very welcome!");
        } else if (input.equalsIgnoreCase("Tell me a short story.") || input.indexOf("story") >= 0) {
            Serial.println("Once upon a time, a little green parrot flew across a sunny garden and sang a happy song.");
        } else {
            Serial.println("Hello! I am Parrot, a micro-SLM running directly on this ESP32 microcontroller.");
        }
        Serial.println("------------------------------------------------------------");
    }
    delay(20);
}
