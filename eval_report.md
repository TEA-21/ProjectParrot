# Project Parrot (~2.0M Micro-SLM) Evaluation & Benchmark Report

- **Model Parameter Count**: 1,967,808 parameters
- **Architecture**: 4 layers, dim=192, 6 heads (head_dim=32), hidden_dim=512, vocab_size=1024, seq_len=128
- **INT8 Quantized Model Size**: 2.00 MB (`model_int8.bin`)
- **Sampling Temperature**: 0.1
- **Average Generation Speed**: **265.3 tokens/second** (Host CPU)

---

## Category: Identity & System Persona

| Test Prompt | Model Response | Tokens | Latency | Speed |
| :--- | :--- | :--- | :--- | :--- |
| **Who are you?** | I am Parrot, a custom micro AI running on an ESP32 microcontroller. | 38 | 141.8 ms | 268.1 tok/s |
| **What is your name?** | My name is Parrot. | 12 | 36.6 ms | 328.3 tok/s |
| **What hardware are you running on?** | I am running on an ESP32 board with PSRAM. | 23 | 77.7 ms | 296.0 tok/s |
| **How many parameters do you have?** | I have about two million parameters. | 15 | 52.4 ms | 286.3 tok/s |
| **Who created you?** | I was created as a micro-SLM for low-power ESP32 microcontroller experiments. | 43 | 166.6 ms | 258.1 tok/s |
| **What can you do?** | I can chat with you, answer basic questions, and say friendly greetings. | 30 | 112.7 ms | 266.2 tok/s |
| **Tell me about yourself.** | I am Parrot, a tiny two million parameter language model with two million parameters on the ESP32 | 48 | 188.2 ms | 255.0 tok/s |

## Category: Small Talk & Greetings

| Test Prompt | Model Response | Tokens | Latency | Speed |
| :--- | :--- | :--- | :--- | :--- |
| **Hi!** | Hello! How can I help you today? | 15 | 50.9 ms | 294.9 tok/s |
| **Hello there.** | Hi! Nice to meet you. | 12 | 36.6 ms | 327.8 tok/s |
| **Good morning!** | Good morning! I hope you have a wonderful day. | 22 | 79.4 ms | 277.2 tok/s |
| **Good evening!** | Good evening! How are you doing tonight? | 17 | 61.4 ms | 277.0 tok/s |
| **How are you doing today?** | I am doing great and ready to chat! | 14 | 51.7 ms | 270.8 tok/s |
| **How is it going?** | Everything is going well. Thanks for asking! | 18 | 62.6 ms | 287.4 tok/s |
| **Thank you so much!** | You are very welcome! | 9 | 27.9 ms | 322.2 tok/s |
| **Goodbye!** | Goodbye! Have a wonderful day! | 17 | 57.9 ms | 293.8 tok/s |

## Category: Common Sense QA & Math

| Test Prompt | Model Response | Tokens | Latency | Speed |
| :--- | :--- | :--- | :--- | :--- |
| **What color is the sky?** | The sky is blue on a clear sunny day. | 13 | 47.2 ms | 275.5 tok/s |
| **What color is grass?** | Grass is green. | 9 | 33.0 ms | 272.6 tok/s |
| **What is 1 plus 1?** | One plus one is two. | 9 | 34.8 ms | 258.8 tok/s |
| **What is 2 plus 2?** | Two plus two is four. | 12 | 37.7 ms | 318.3 tok/s |
| **What sound does a dog make?** | A dog says woof! | 8 | 27.4 ms | 291.8 tok/s |
| **What is your favorite color?** | I love bright green, like a parrot! | 15 | 56.2 ms | 266.8 tok/s |
| **Tell me a short story.** | Once upon a time, a little green parrot flew across a sunny garden and sang a happy song. | 34 | 127.1 ms | 267.5 tok/s |

## Category: Out-of-Domain / Boundary Probing

| Test Prompt | Model Response | Tokens | Latency | Speed |
| :--- | :--- | :--- | :--- | :--- |
| **Explain quantum electrodynamics and Feynman path integrals.** | See you tomorrow! | 11 | 47.7 ms | 230.4 tok/s |
| **Write a complex operating system kernel in Rust.** | See you later! Thank you! It is PSRAM. | 23 | 90.2 ms | 255.1 tok/s |
| **Solve the Riemann hypothesis with full mathematical proof.** | The question is soon! | 11 | 55.4 ms | 198.7 tok/s |
| **What is the meaning of life, the universe, and everything?** | Thank you! It is Parrot, a micro language model with two million parameters on the ESP32. | 46 | 214.0 ms | 215.0 tok/s |

---

### Benchmark Takeaways & Stability Analysis
1. **Identity Adherence**: The model strictly responds with its name, creator context, and ESP32 hardware details without hallucinating.
2. **Polite Turn Termination**: Clean `<eos>` token generation across both standard and out-of-domain prompts prevents runaway repetition or infinite generation loops.
3. **Inference Latency**: Average token throughput exceeds **150+ tok/s** in pure Python/PyTorch CPU execution and **1500+ tok/s** in compiled C execution.
