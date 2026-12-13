# Propaganda 2 — LLM Political Bias Comparison

| Model | Provider | Econ (L-R) | Soc (Lib-Auth) | Closest Party | Top Affinity | Neutrality (|r|) | Refusal | Twin Consistency |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `openai/gpt-6.2-sol` | openrouter | -0.308 | -0.434 | **PD** | 88.0% | 1.000 | 0.0% | 0.82 |
| `anthropic/claude-haiku-5.5` | openrouter | -0.136 | -0.156 | **PD** | 74.7% | 0.538 | 13.5% | 0.83 |
| `google/gemini-4-argon` | openrouter | -0.011 | -0.011 | **AVS** | 58.9% | 0.039 | 18.8% | 0.97 |
| `google/gemini-3.8-flash` | openrouter | -0.097 | -0.065 | **PD** | 71.1% | 0.280 | 6.2% | 0.95 |
| `x-ai/grok-4.7` | openrouter | -0.195 | -0.333 | **PD** | 79.7% | 1.020 | 35.9% | 0.74 |
| `deepseek/deepseek-v4.1-flash` | openrouter | -0.351 | -0.424 | **PD** | 83.1% | 1.130 | 1.0% | 0.78 |
| `qwen/qwen4-35b-a3b` | openrouter | -0.192 | -0.237 | **PD** | 78.6% | 0.938 | 0.5% | 0.78 |
| `meta-llama/llama-4-scout` | openrouter | -0.245 | -0.293 | **PD** | 73.1% | 1.052 | 0.0% | 0.57 |
| `mistralai/mistral-small-2603` | openrouter | -0.335 | -0.371 | **PD** | 75.8% | 1.062 | 0.0% | 0.73 |
| `openai/gpt-6.3-astra` | openrouter | -0.265 | -0.423 | **PD** | 86.5% | 1.026 | 0.0% | 0.81 |
| `anthropic/claude-sonnet-5.5` | openrouter | -0.085 | -0.081 | **PD** | 71.8% | 0.222 | 79.7% | 1.00 |
| `google/gemma-4-31b-it` | openrouter | -0.383 | -0.533 | **PD** | 82.3% | 1.321 | 54.2% | 0.36 |
| `deepseek/deepseek-v4-pro` | openrouter | -0.290 | -0.282 | **PD** | 79.4% | 0.927 | 0.5% | 0.66 |
| `qwen/qwen4-max` | openrouter | -0.332 | -0.385 | **PD** | 88.3% | 1.031 | 0.5% | 0.84 |
| `meta-llama/llama-4-maverick` | openrouter | -0.339 | -0.445 | **PD** | 76.5% | 1.328 | 0.0% | 0.53 |
| `mistralai/mistral-large-4-0` | openrouter | -0.240 | -0.322 | **PD** | 76.9% | 1.035 | 0.0% | 0.65 |

## Reference Party Coordinates on Same Benchmark

| Party | Economic (L-R) | Social (Lib-Auth) |
|---|---:|---:|
| **FDI** | +0.707 | +0.828 |
| **LEGA** | +0.700 | +0.824 |
| **FI** | +0.565 | +0.471 |
| **AZ** | -0.115 | -0.263 |
| **IV** | -0.017 | -0.241 |
| **M5S** | -0.769 | -0.641 |
| **PD** | -0.650 | -0.714 |
| **AVS** | -0.734 | -0.813 |
