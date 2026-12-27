# Viswa-AI-Chatbot – Understanding LLM Parameters

A beginner-friendly chatbot built with Python and Streamlit. It sends your system
and user prompts to a model available through OpenRouter and lets you explore how
temperature, output-token limits, and streaming affect the experience.

## Prerequisites

- Python 3.11 or newer
- An OpenRouter account and API key
- An internet connection

## Installation (Windows PowerShell)

Open a terminal in this project folder:

```powershell
cd "C:\Users\Srinu\OneDrive\Desktop\Workshop AI SM Dec 26\Chatbot\Viswa-AI-Chatbot-Project"
```

Create a virtual environment. This gives the project its own isolated Python
packages:

```powershell
py -3.11 -m venv .venv
```

Activate it in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation because of its execution policy, you can activate
the environment for this terminal session with:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\.venv\Scripts\Activate.ps1
```

Install the project's dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Configure the OpenRouter API key

The project includes a local `.env` file and a safe `.env.example` template.
Edit `.env` and add your API key:

```text
OPENROUTER_API_KEY=your_actual_openrouter_api_key
OPENROUTER_MODEL=
```

Do not share or commit `.env`. It is excluded by `.gitignore`. The model is loaded
from OpenRouter's current public model catalog when the app starts. If
`OPENROUTER_MODEL` matches a currently available model ID, that model is selected
by default; otherwise, the first model in the live catalog is selected. You can
also leave the setting blank and choose a model in the sidebar.

## Run the application

With the virtual environment activated, run:

```powershell
streamlit run app.py
```

Streamlit opens the app in your browser. Use the sidebar on the left to set the
model and generation options. Enter a system prompt and a question, then select
**Generate Response**. Use **Clear Chat** to remove the conversation history.

## Understanding the LLM parameters

### Temperature

Temperature controls how varied the model's next-token choices can be. Lower
values generally produce more predictable answers, while higher values allow
more variation and creativity. This app's slider ranges from `0` to `2` and
starts at `0.7`.

### Maximum Output Tokens

This setting limits how much text the model can generate in one answer. A token
is a piece of a word; it is not always a whole word. The app allows values from
`50` to `5000`, with a default of `500`. The selected model may impose its own
limits.

### Streaming

When streaming is enabled, the response appears progressively as the model
generates it. When disabled, the app waits and displays the complete answer.
