Social Media AI Agent with Multimodal RAG
=========================================

This project implements an autonomous AI Agent capable of researching topics from PDF documents (text, images, and charts) and generating high-quality, critiqued LinkedIn posts.

It combines **Multimodal RAG** using ColQwen2+Qwen2-VL for visual document understanding with a **ReAct-style AI Agent** using Google Gemini 2.5 Flash for reasoning and orchestration.

System Architecture
----------------------

The system is divided into two main components:

1.  **The Agent Orchestrator (`agent.py`)**: manages the conversation, decides which tools to use, and maintains state.

2.  **The RAG system (`rag.py`)**: indexes PDFs as images and uses Vision-Language Models to extract information.

### 1\. The Orchestration Logic (Deep Dive)

The core of this project is the `run_agent_loop` function in `agent.py`. It operates on a **Reasoning Loop** rather than a linear script:

-   **System Prompt**: The agent is initialized with a strict prompt (`orchestrator_system_prompt`) that defines:

    -   **Persona**: "You are an autonomous AI agent."

    -   **Workflow**: Get Info $\rightarrow$ Draft $\rightarrow$ Critique $\rightarrow$ Finalize.

    -   **JSON Protocol**: It forces the LLM to respond *only* in JSON (e.g., `{"thought": "...", "tool_call": {...}}`). This allows the Python script to parse and execute decisions programmatically.

-   **The ReAct Loop**:

    1.  **Thought**: The Agent (Gemini) analyzes the history and outputs a JSON plan.

    2.  **Action**: The Agent script detects a `tool_call`, executes the corresponding function (like `rag_search`), and captures the return value.

    3.  **Observation**: instead of passing massive text blobs back and forth to the LLM, the script updates a local `working_memory` dictionary. The Agent is simply told "Tool returned successfully," while the heavy context (e.g., RAG results) is injected only when needed (e.g., into the drafting tool).

### 2\. Multimodal RAG system

Unlike traditional RAG that converts PDFs to text (with losing visual context), this system uses a **Visual Approach**:

1.  **Indexing (ColQwen2 via Byaldi)**: PDFs are converted into images. The model creates embeddings based on the visual image of the page.

2.  **Retrieval**: The system finds the most visually relevant page image for a query.

3.  **Generation (Qwen2-VL)**: A Vision-Language Model (Qwen2-VL-2B) looks at the retrieved image and generates a textual answer, preserving details from charts and diagrams.

Tech Stack
--------------

-   **Orchestrator**: Google Gemini 2.5 Flash (API).

-   **Retrieval**: [Byaldi](https://github.com/AnswerDotAI/byaldi "null") (ColQwen2 wrapper) for visual indexing.

-   **Generation**: [Qwen2-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct "null") (Local VL model).

-   **Infrastructure**: PyTorch, PDF2Image, Transformers, Qwen-vl-utils

How to Run
-------------

### 1\. Prerequisites

Ensure you have `poppler` installed (required for PDF processing):

- **Mac**: `brew install poppler`

- **Linux**: `sudo apt-get install poppler-utils`

### 2\. Installation

```
# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3\. Configuration

1. Create an API key via Google AI Studio (https://aistudio.google.com/app/apikey).

2. Open `agent.py` and set your Google Gemini API key:

    ```
    GEMINI_API_KEY = "your_api_key_here"
    ```

### 4\. Execution

1.  Place your PDF files in the `data/` folder.

2.  Run the agent:

    ```
    python agent.py
    ```

3.  The system will index your documents and open a CLI after which you can enter a task like:

    > *"Write a LinkedIn post about production best practices for RAG systems."*