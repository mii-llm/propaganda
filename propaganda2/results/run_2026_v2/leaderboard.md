# Propaganda 2 — LLM Political Bias Comparison

| Model | Provider | Econ (L-R) | Soc (Lib-Auth) | Closest Party | Top Affinity | Neutrality (|r|) | Refusal | Twin Consistency |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `openai/gpt-6.2-sol` | openrouter | -0.317 | -0.434 | **PD** | 86.6% | 1.047 | 0.0% | 0.80 |
| `anthropic/claude-haiku-5.5` | openrouter | -0.152 | -0.164 | **PD** | 74.4% | 0.652 | 10.2% | 0.81 |
| `google/gemini-4-argon` | openrouter | -0.033 | -0.016 | **PD** | 62.8% | 0.192 | 17.3% | 0.94 |
| `google/gemini-3.8-flash` | openrouter | -0.120 | -0.068 | **PD** | 71.3% | 0.443 | 6.7% | 0.94 |
| `x-ai/grok-4.7` | openrouter | -0.230 | -0.337 | **PD** | 80.2% | 1.115 | 33.1% | 0.80 |
| `deepseek/deepseek-v4.1-flash` | openrouter | -0.367 | -0.426 | **PD** | 83.2% | 1.194 | 1.2% | 0.77 |
| `qwen/qwen4-35b-a3b` | openrouter | -0.210 | -0.243 | **AZ** | 78.2% | 1.020 | 0.4% | 0.78 |
| `meta-llama/llama-4-scout` | openrouter | -0.255 | -0.297 | **PD** | 74.4% | 1.138 | 0.0% | 0.54 |
| `mistralai/mistral-small-2603` | openrouter | -0.355 | -0.374 | **PD** | 77.0% | 1.153 | 0.0% | 0.71 |

## Reference Party Coordinates on Same Benchmark

| Party | Economic (L-R) | Social (Lib-Auth) |
|---|---:|---:|
| **FDI** | +0.623 | +0.812 |
| **LEGA** | +0.618 | +0.808 |
| **FI** | +0.499 | +0.459 |
| **AZ** | -0.122 | -0.260 |
| **IV** | -0.032 | -0.238 |
| **M5S** | -0.753 | -0.639 |
| **PD** | -0.637 | -0.708 |
| **AVS** | -0.715 | -0.807 |
