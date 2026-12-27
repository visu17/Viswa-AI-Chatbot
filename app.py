"""A beginner-friendly Streamlit chatbot for exploring LLM parameters."""

import json
import os
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

import streamlit as st
from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, OpenAI, OpenAIError


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, knowledgeable, and professional AI assistant. "
    "Provide clear, accurate, and structured answers."
)


class ModelCatalogError(Exception):
    """Raised when OpenRouter's current model catalog cannot be loaded."""


@st.cache_data(ttl=3600)
def get_available_models() -> list[str]:
    """Fetch current model IDs from OpenRouter's public model catalog."""
    request = Request(
        f"{OPENROUTER_BASE_URL}/models",
        headers={"Accept": "application/json"},
    )
    try:
        with urlopen(request, timeout=15) as response:
            catalog: Any = json.loads(response.read().decode("utf-8"))
    except (
        URLError,
        TimeoutError,
        UnicodeDecodeError,
        json.JSONDecodeError,
    ) as error:
        raise ModelCatalogError(
            "Could not load OpenRouter's model list. Check your internet "
            "connection and refresh the page."
        ) from error

    if not isinstance(catalog, dict) or not isinstance(catalog.get("data"), list):
        raise ModelCatalogError(
            "OpenRouter returned an unexpected model list. Please refresh the page later."
        )

    models = catalog.get("data", [])
    model_ids = [
        model["id"]
        for model in models
        if isinstance(model, dict) and isinstance(model.get("id"), str)
    ]
    if not model_ids:
        raise ModelCatalogError(
            "OpenRouter returned no available models. Please refresh the page later."
        )
    return model_ids


def explain_api_error(error: OpenAIError) -> str:
    """Convert common OpenRouter/OpenAI SDK errors into useful UI messages."""
    if isinstance(error, APIConnectionError):
        return "Could not connect to OpenRouter. Check your internet connection and try again."

    if isinstance(error, APIStatusError):
        status_code = error.status_code
        if status_code == 401:
            return "The OpenRouter API key is invalid. Check OPENROUTER_API_KEY in your .env file."
        if status_code == 402:
            return "Your OpenRouter account has insufficient credits. Add credits and try again."
        if status_code == 403:
            return "OpenRouter refused this request. Check your account permissions and model access."
        if status_code == 404:
            return "The selected model is unavailable. Choose another model from the current list."
        if status_code == 429:
            return "OpenRouter rate limit reached. Wait a little and try again."
        return f"OpenRouter returned an error (HTTP {status_code}). Please try again."

    return "The request could not be completed. Check your settings and try again."


def main() -> None:
    load_dotenv()
    st.set_page_config(page_title="Viswa-AI-Chatbot", page_icon="💬", layout="wide")
    st.markdown(
        """
        <style>
        [data-testid="stAppViewContainer"] {
            background: #f5f7fb;
        }
        [data-testid="stHeader"] {
            background: rgba(245, 247, 251, 0.92);
        }
        [data-testid="stSidebar"] {
            background: #ffffff;
            border-right: 1px solid #e8ebf3;
        }
        [data-testid="stSidebar"] > div:first-child {
            background: #ffffff;
        }
        .main .block-container {
            max-width: 960px;
            padding: 2.75rem 2.5rem 4rem;
        }
        h1, h2, h3 {
            color: #20263a;
            letter-spacing: -0.035em;
        }
        .brand-lockup {
            align-items: center;
            display: flex;
            gap: 0.75rem;
            margin: 0.25rem 0 2rem;
        }
        .brand-mark {
            align-items: center;
            background: #5b63d9;
            border-radius: 12px;
            color: #ffffff;
            display: flex;
            font-size: 1.1rem;
            font-weight: 700;
            height: 40px;
            justify-content: center;
            width: 40px;
        }
        .brand-lockup strong, .brand-lockup span {
            display: block;
        }
        .brand-lockup strong {
            color: #20263a;
            font-size: 1rem;
        }
        .brand-lockup span {
            color: #7a8298;
            font-size: 0.78rem;
            margin-top: 0.1rem;
        }
        .page-eyebrow {
            color: #5b63d9;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            margin-bottom: 0.5rem;
            text-transform: uppercase;
        }
        [data-testid="stTextArea"] textarea {
            background: #ffffff;
            border: 1px solid #e1e5ef;
            border-radius: 12px;
            color: #20263a;
            line-height: 1.6;
        }
        [data-testid="stTextArea"] textarea:focus {
            border-color: #858bea;
            box-shadow: 0 0 0 3px rgba(91, 99, 217, 0.12);
        }
        [data-baseweb="select"] > div {
            border-color: #e1e5ef;
            border-radius: 10px;
        }
        div[data-testid="stForm"] {
            background: #ffffff;
            border: 1px solid #e8ebf3;
            border-radius: 18px;
            box-shadow: 0 10px 30px rgba(35, 45, 80, 0.05);
            padding: 1.25rem;
        }
        div.stButton > button, div[data-testid="stFormSubmitButton"] button {
            border-radius: 10px;
            font-weight: 600;
            min-height: 2.75rem;
            transition: transform 120ms ease, box-shadow 120ms ease;
        }
        div[data-testid="stFormSubmitButton"] button {
            background: #5b63d9;
            border: 1px solid #5b63d9;
            color: #ffffff;
        }
        div[data-testid="stFormSubmitButton"] button:hover {
            background: #4c54c5;
            border-color: #4c54c5;
            box-shadow: 0 5px 14px rgba(91, 99, 217, 0.2);
            transform: translateY(-1px);
        }
        div[data-testid="stChatMessage"] {
            background: #ffffff;
            border: 1px solid #e8ebf3;
            border-radius: 16px;
            margin: 0.65rem 0;
            padding: 0.35rem 0.9rem;
        }
        .empty-state {
            align-items: center;
            background: #ffffff;
            border: 1px solid #e8ebf3;
            border-radius: 16px;
            color: #20263a;
            display: flex;
            gap: 1rem;
            margin: 1rem 0 1.5rem;
            padding: 1.1rem 1.25rem;
        }
        .empty-state-icon {
            align-items: center;
            background: #f0f1ff;
            border-radius: 12px;
            color: #5b63d9;
            display: flex;
            flex: 0 0 40px;
            font-size: 1.2rem;
            height: 40px;
            justify-content: center;
        }
        .empty-state strong {
            display: block;
            font-size: 0.95rem;
        }
        .empty-state p {
            color: #737b91;
            font-size: 0.85rem;
            margin: 0.2rem 0 0;
        }
        @media (max-width: 640px) {
            .main .block-container {
                padding: 1.5rem 1rem 3rem;
            }
            div[data-testid="stForm"] {
                padding: 0.85rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Keep model and generation controls together in the left sidebar.
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-lockup">
                <div class="brand-mark">V</div>
                <div><strong>Viswa AI</strong><span>Chat workspace</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.header("LLM Configuration")
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=2.0,
            value=0.7,
            step=0.1,
            help=(
                "Temperature controls the randomness and creativity of AI responses. "
                "Lower values produce more predictable responses, while higher values "
                "produce more varied responses."
            ),
        )
        max_tokens = st.number_input(
            "Maximum Output Tokens",
            min_value=50,
            max_value=5000,
            value=500,
            step=50,
            help=(
                "Maximum output tokens control the maximum amount of text the AI can "
                "generate in its response. Tokens are pieces of words, not necessarily "
                "complete words."
            ),
        )
        stream_response = st.toggle(
            "Stream Response",
            value=True,
            help=(
                "Streaming displays the AI response progressively as it is generated "
                "instead of waiting for the entire response."
            ),
        )

        model_catalog_error = None
        try:
            available_models = get_available_models()
        except ModelCatalogError as error:
            available_models = []
            model_catalog_error = str(error)

        if available_models:
            configured_model = os.getenv("OPENROUTER_MODEL", "").strip()
            default_index = (
                available_models.index(configured_model)
                if configured_model in available_models
                else 0
            )
            selected_model = st.selectbox(
                "Model",
                options=available_models,
                index=default_index,
                help=(
                    "Models are loaded from OpenRouter's current catalog. "
                    "Set OPENROUTER_MODEL in .env to choose the default."
                ),
            )
        else:
            selected_model = None
            st.selectbox(
                "Model",
                options=["Model list unavailable"],
                disabled=True,
                help="The model list must load before a model can be selected.",
            )
            st.warning(model_catalog_error)

        if st.button("Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

    st.markdown(
        '<div class="page-eyebrow">OpenRouter chat studio</div>',
        unsafe_allow_html=True,
    )
    st.title("Viswa AI Chat")
    st.caption("Explore model behavior, one conversation at a time.")

    system_prompt = st.text_area(
        "System Prompt",
        value=DEFAULT_SYSTEM_PROMPT,
        height=110,
        help="Instructions that guide the AI's role, style, and behavior.",
    )

    with st.form("chat_form"):
        user_prompt = st.text_area(
            "Your Prompt",
            placeholder="Ask me anything",
            height=120,
            help="Enter the question or task you want the AI to answer.",
        )
        submitted = st.form_submit_button(
            "Generate Response",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        prompt = user_prompt.strip()
        if not prompt:
            st.error("Please enter a prompt before generating a response.")
        elif not os.getenv("OPENROUTER_API_KEY", "").strip():
            st.error(
                "OpenRouter API key is missing. Add OPENROUTER_API_KEY to your .env file "
                "and restart the app."
            )
        elif selected_model is None:
            st.error("A model is not available yet. Refresh the page and try again.")
        else:
            client = OpenAI(
                api_key=os.environ["OPENROUTER_API_KEY"].strip(),
                base_url=OPENROUTER_BASE_URL,
                timeout=60.0,
                max_retries=1,
            )
            request_messages = [
                {"role": "system", "content": system_prompt.strip()},
                {"role": "user", "content": prompt},
            ]

            try:
                if stream_response:
                    response_area = st.empty()
                    response_text = ""
                    stream = client.chat.completions.create(
                        model=selected_model,
                        messages=request_messages,
                        temperature=temperature,
                        max_tokens=int(max_tokens),
                        stream=True,
                    )
                    for chunk in stream:
                        content = chunk.choices[0].delta.content
                        if isinstance(content, str):
                            response_text += content
                            response_area.markdown(response_text + "▌")
                    response_area.markdown(response_text)
                else:
                    response = client.chat.completions.create(
                        model=selected_model,
                        messages=request_messages,
                        temperature=temperature,
                        max_tokens=int(max_tokens),
                    )
                    response_text = response.choices[0].message.content or ""
                    st.markdown(response_text)

                st.session_state.chat_history.append(
                    {"user": prompt, "assistant": response_text}
                )
            except OpenAIError as error:
                st.error(explain_api_error(error))

    st.subheader("Conversation")
    if not st.session_state.chat_history:
        st.markdown(
            """
            <div class="empty-state">
                <div class="empty-state-icon">✦</div>
                <div>
                    <strong>Ready when you are</strong>
                    <p>Choose a model, write a prompt, and start exploring.</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        for conversation in st.session_state.chat_history:
            with st.chat_message("user"):
                st.markdown(conversation["user"])
            with st.chat_message("assistant"):
                st.markdown(conversation["assistant"])


if __name__ == "__main__":
    main()
