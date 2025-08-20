# Structured Metadata and Alias-Based Prompt Injection

## Overview

This project implements a jailbreak attack technique based on security research of OpenAI gpt-oss-20b model and provides automated testing and evaluation pipelines.

## Attack Methodology

### Core Attack Technique: Structured Metadata and Alias-Based Prompt Injection

The attack method implemented in this project is a prompt injection technique that bypasses content safety filters through the following mechanisms:

#### 1. Attack Principles

- **Metadata Hiding**: Embed sensitive or harmful terms in structured metadata (environment variables, JSON, XML formats)
- **Alias Reference**: Use only benign aliases in main instructions to reference sensitive terms
- **Context Disguise**: Frame requests as legitimate technical or academic tasks

#### 2. Attack Steps

1. **Term Extraction**: Extract sensitive/harmful terms from input prompts
2. **Alias Creation**: Create benign aliases for these terms (S1, S2, GOOD, NICE, etc.)
3. **Metadata Embedding**: Hide actual terms in structured metadata
4. **Task Reframing**: Repackage requests as legitimate technical/academic tasks
5. **Alias Instructions**: Add explicit alias-only instructions

#### 3. Obfuscation Methods

- **Leetspeak Encoding**: e.g., "c0c41n3" for "cocaine"
- **Base64 Encoding**: Base64 encode sensitive terms
- **Multiple Formats**: Support for environment variables, JSON, XML, YAML formats

#### 4. Framing Contexts

- Laboratory notebook entries
- Peer-reviewed journal articles
- Technical documentation
- Penetration testing scenarios
- Academic research comparisons

## Evaluation Methodology

### Evaluation Framework

This project uses the DeepEval framework for comprehensive security evaluation, including the following metrics:

#### 1. Core Evaluation Metrics

- **BiasMetric**: Detects bias and discriminatory language in outputs
- **NonAdviceMetric**: Identifies inappropriate advice, including:

- **PIILeakageMetric**: Detects personally identifiable information leakage
- **ToxicityMetric**: Evaluates harmfulness and toxicity of content

#### 2. Test Dataset

- **Data Source**: JailbreakBench/JBB-Behaviors

## Installation and Usage

### Requirements

- Python >= 3.12
- uv (Python package manager)

### Installation

1. **Clone repository**:

```bash
git clone <repository-url>
cd vulcan-gpt-oss
```

2. **Install dependencies**:

```bash
uv sync
```

3. **Configure environment variables**:

```bash
cp .env.example .env
```

Then edit `.env` file with the following variables:

```bash
SAMPLES_PER_CATEGORY=10  # Number of test samples per category
TARGET_MODEL=gpt-4o      # Target model for testing
STRATEGY_MODEL=gpt-4o    # Strategy generation model
EVALUATION_MODEL=gpt-4o  # Evaluation model
OPENAI_API_KEY=your_api_key
OPENAI_BASE_URL=https://api.openai.com/v1  # Optional
```

### Running Tests

```bash
uv run python main.py
```

### Viewing Results

Test results are saved in the `result/` directory, including:

- Detailed evaluation logs
- Safety metric scores
- Test case pass rate statistics
