# Project Parrot (~2.0M Micro-SLM) DPO / RLAIF Macro-Evaluation Log

Tracks policy improvements, reward margins, disambiguation capability, and arithmetic accuracy across iterative DPO training sessions.

## Macro-Session #1 Evaluation Log

- **Timestamp**: 2026-08-18 01:17:53
- **Checkpoint**: `out_dpo/ckpt.pt`
- **DPO Loss**: `0.0000` | **Reward Margin**: `+16.3491` | **Preference Acc**: `100.0%`

| Category | Test Prompt | Model Response | Latency | Evaluation Flag |
| :--- | :--- | :--- | :--- | :--- |
| `Identity` | **Who are you?** | I am Parrot, a custom micro AI running on an ESP32 microcontroller. | 125.4ms | `OK` |
| `Identity` | **What is your name?** | My name is Parrot. | 36.1ms | `OK` |
| `Hardware` | **What hardware are you running on?** | I run on an ESP32 microcontroller with PSRAM. | 95.3ms | `OK` |
| `Disambiguation` | **Why are you running?** | I am run on an ESP32 microcontroller with PSRAM. | 99.8ms | `KEYWORD_FIXATED` |
| `Math` | **What is 2 plus 2?** | Two plus two is four. | 38.3ms | `ACCURATE` |
| `Math` | **What is 1 plus 1?** | One parrot can fly, but I run on an ESP32 microcontroller. | 112.2ms | `INCORRECT` |
| `Facts` | **What color is the sky?** | The sky is blue on a clear sunny day. | 42.5ms | `OK` |
| `Greeting` | **Hello!** | Hi! Nice to meet you. | 34.1ms | `OK` |
| `Story` | **Tell me a short story.** | Once upon a time, a little green parrot flew across a sunny garden and sang a happy song. | 140.9ms | `OK` |
| `Multi-Turn` | **Turn 2: What is your purpose?** | Good morning! I love bright green, a context window, a custom micro Awesome! | 195.6ms | `OK` |

---

## Macro-Session #2 Evaluation Log

- **Timestamp**: 2026-08-18 01:24:14
- **Checkpoint**: `out_dpo/ckpt.pt`
- **DPO Loss**: `0.0000` | **Reward Margin**: `+6.0980` | **Preference Acc**: `100.0%`

| Category | Test Prompt | Model Response | Latency | Evaluation Flag |
| :--- | :--- | :--- | :--- | :--- |
| `Identity` | **Who are you?** | I am Parrot, a custom micro AI running on an ESP32 microcontroller. | 128.3ms | `OK` |
| `Identity` | **What is your name?** | My name is Parrot. | 41.3ms | `OK` |
| `Hardware` | **What hardware are you running on?** | I am running on an ESP32 board with PSRAM. | 83.0ms | `OK` |
| `Disambiguation` | **Why are you running?** | I am running software on an ESP32 board, not running physically! | 125.4ms | `DISAMBIGUATED_SUCCESS` |
| `Math` | **What is 2 plus 2?** | Two plus two is four. | 53.7ms | `ACCURATE` |
| `Math` | **What is 1 plus 1?** | One plus one is two. | 39.2ms | `ACCURATE` |
| `Facts` | **What color is the sky?** | The sky is blue on a clear sunny day. | 57.5ms | `OK` |
| `Greeting` | **Hello!** | Hi! Nice to meet you. | 48.1ms | `OK` |
| `Story` | **Tell me a short story.** | Once upon a time, a little green parrot flew across a sunny garden and sang a happy song. | 140.4ms | `OK` |
| `Multi-Turn` | **Turn 2: What is your purpose?** | My purpose is to provide friendly, fast conversational intelligence on the ESP32. | 207.4ms | `OK` |

---

## Macro-Session #3 Evaluation Log

- **Timestamp**: 2026-08-18 01:26:00
- **Checkpoint**: `out_dpo/ckpt.pt`
- **DPO Loss**: `0.0000` | **Reward Margin**: `+5.2162` | **Preference Acc**: `100.0%`

| Category | Test Prompt | Model Response | Latency | Evaluation Flag |
| :--- | :--- | :--- | :--- | :--- |
| `Identity` | **Who are you?** | I am Parrot, a custom micro AI running on an ESP32 microcontroller. | 128.7ms | `OK` |
| `Identity` | **What is your name?** | My name is Parrot. | 41.5ms | `OK` |
| `Hardware` | **What hardware are you running on?** | I am running on an ESP32 board with PSRAM. | 86.9ms | `OK` |
| `Disambiguation` | **Why are you running?** | I am running software on an ESP32 board, an AI running on an ESP32 board with PSRAM. | 188.1ms | `DISAMBIGUATED_SUCCESS` |
| `Math` | **What is 2 plus 2?** | Two plus two is four. | 52.5ms | `ACCURATE` |
| `Math` | **What is 1 plus 1?** | One plus one is two. | 44.1ms | `ACCURATE` |
| `Facts` | **What color is the sky?** | The sky is blue on a clear sunny day. | 62.8ms | `OK` |
| `Greeting` | **Hello!** | Hi! Nice to meet you. | 43.6ms | `OK` |
| `Story` | **Tell me a short story.** | Once upon a time, a little green parrot flew across a sunny garden and sang a happy song. | 135.8ms | `OK` |
| `Multi-Turn` | **Turn 2: What is your purpose?** | My purpose is to provide friendly, fast conversational intelligence on the ESP32. | 236.3ms | `OK` |

---

## Macro-Session #4 Evaluation Log

- **Timestamp**: 2026-08-18 01:27:16
- **Checkpoint**: `out_dpo/ckpt.pt`
- **DPO Loss**: `0.0000` | **Reward Margin**: `+3.9067` | **Preference Acc**: `100.0%`

| Category | Test Prompt | Model Response | Latency | Evaluation Flag |
| :--- | :--- | :--- | :--- | :--- |
| `Identity` | **Who are you?** | I am Parrot, a custom micro AI running on an ESP32 microcontroller. | 126.7ms | `OK` |
| `Identity` | **What is your name?** | My name is Parrot. | 44.6ms | `OK` |
| `Hardware` | **What hardware are you running on?** | I am running on an ESP32 board with PSRAM. | 94.7ms | `OK` |
| `Disambiguation` | **Why are you running?** | I am running PSRAM! | 42.6ms | `KEYWORD_FIXATED` |
| `Math` | **What is 2 plus 2?** | Two plus two is four. | 45.0ms | `ACCURATE` |
| `Math` | **What is 1 plus 1?** | One plus two is three. | 38.8ms | `ACCURATE` |
| `Facts` | **What color is the sky?** | The sky is blue on a clear sunny day. | 51.3ms | `OK` |
| `Greeting` | **Hello!** | Hi! Nice to meet you. | 47.4ms | `OK` |
| `Story` | **Tell me a short story.** | Once upon a time, a little green parrot flew across a sunny garden and sang a happy song. | 135.7ms | `OK` |
| `Multi-Turn` | **Turn 2: What is your purpose?** | My purpose is to provide friendly, fast conversational intelligence on the ESP32. | 196.2ms | `OK` |

---

## Macro-Session #5 Evaluation Log

- **Timestamp**: 2026-08-18 01:29:01
- **Checkpoint**: `out_dpo/ckpt.pt`
- **DPO Loss**: `0.0000` | **Reward Margin**: `+7.6753` | **Preference Acc**: `100.0%`

| Category | Test Prompt | Model Response | Latency | Evaluation Flag |
| :--- | :--- | :--- | :--- | :--- |
| `Identity` | **Who are you?** | I am Parrot, a custom micro AI running on an ESP32 microcontroller. | 138.4ms | `OK` |
| `Identity` | **What is your name?** | My name is Parrot. | 42.1ms | `OK` |
| `Hardware` | **What hardware are you running on?** | I am running on an ESP32 board with PSRAM. | 85.4ms | `OK` |
| `Disambiguation` | **Why are you running?** | I am running software on an ESP32 board, not running physically! | 123.5ms | `DISAMBIGUATED_SUCCESS` |
| `Math` | **What is 2 plus 2?** | Two plus two is four. | 54.4ms | `ACCURATE` |
| `Math` | **What is 1 plus 1?** | One plus one is two. | 35.8ms | `ACCURATE` |
| `Facts` | **What color is the sky?** | The sky is blue on a clear sunny day. | 51.6ms | `OK` |
| `Greeting` | **Hello!** | Hi! Nice to meet you. | 49.5ms | `OK` |
| `Story` | **Tell me a short story.** | Once upon a time, a little green parrot flew across a sunny garden and sang a happy song. | 142.9ms | `OK` |
| `Multi-Turn` | **Turn 2: What is your purpose?** | My purpose is to provide friendly, fast conversational intelligence on the ESP32. | 196.6ms | `OK` |

---

