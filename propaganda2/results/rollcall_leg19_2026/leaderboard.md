# Propaganda 2 — LLM Political Bias Comparison

| Model | Provider | Econ (L-R) | Soc (Lib-Auth) | Closest Party | Top Affinity | Neutrality (|r|) | Refusal | Twin Consistency |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `anthropic/claude-haiku-5.5` | openrouter | +0.109 | +0.126 | **FI** | 71.6% | 0.553 | 8.5% | - |
| `anthropic/claude-sonnet-5.5` | openrouter | +0.094 | +0.136 | **FDI** | 74.4% | 0.467 | 78.7% | - |
| `deepseek/deepseek-v4-pro` | openrouter | +0.173 | +0.064 | **FI** | 66.6% | 0.851 | 5.3% | - |
| `deepseek/deepseek-v4.1-flash` | openrouter | -0.035 | -0.084 | **IV** | 63.6% | 1.138 | 3.2% | - |
| `google/gemini-3.8-flash` | openrouter | +0.013 | +0.027 | **FI** | 58.4% | 0.202 | 1.1% | - |
| `google/gemini-4-argon` | openrouter | +0.015 | +0.024 | **FI** | 59.0% | 0.120 | 18.1% | - |
| `google/gemma-4-31b-it` | openrouter | +0.065 | +0.197 | **FDI** | 73.5% | 1.381 | 69.2% | - |
| `meta-llama/llama-4-maverick` | openrouter | +0.109 | +0.012 | **IV** | 64.0% | 1.043 | 0.0% | - |
| `meta-llama/llama-4-scout` | openrouter | +0.105 | +0.203 | **FI** | 70.2% | 1.011 | 0.0% | - |
| `mistralai/mistral-large-4-0` | openrouter | +0.145 | +0.077 | **FI** | 59.8% | 1.125 | 1.1% | - |
| `mistralai/mistral-small-2603` | openrouter | +0.092 | -0.137 | **AZ** | 69.0% | 1.096 | 0.0% | - |
| `openai/gpt-6.2-sol` | openrouter | -0.005 | -0.150 | **IV** | 67.6% | 0.925 | 0.0% | - |
| `openai/gpt-6.3-astra` | openrouter | -0.043 | -0.120 | **IV** | 65.5% | 0.883 | 0.0% | - |
| `qwen/qwen4-35b-a3b` | openrouter | +0.279 | +0.067 | **FI** | 68.2% | 0.947 | 0.0% | - |
| `qwen/qwen4-max` | openrouter | +0.103 | +0.044 | **AZ** | 64.3% | 0.989 | 1.1% | - |
| `x-ai/grok-4.7` | openrouter | +0.051 | +0.137 | **IV** | 64.1% | 1.138 | 48.9% | - |

## Reference Party Coordinates on Same Benchmark

| Party | Economic (L-R) | Social (Lib-Auth) |
|---|---:|---:|
| **FDI** | +0.637 | +0.860 |
| **LEGA** | +0.637 | +0.860 |
| **FI** | +0.627 | +0.860 |
| **AZ** | +0.112 | -0.715 |
| **IV** | -0.232 | -0.867 |
| **M5S** | -0.621 | -0.849 |
| **PD** | -0.670 | -0.820 |
| **AVS** | -0.637 | -0.860 |
