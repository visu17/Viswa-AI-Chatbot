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

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Keep model and generation controls together in the left sidebar.
    with st.sidebar:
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

    st.title("Viswa-AI-Chatbot")
    st.caption("Developed by Viswanadh")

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

    st.subheader("Chat History")
    if not st.session_state.chat_history:
        st.info("Your questions and AI responses will appear here.")
    else:
        for conversation in st.session_state.chat_history:
            with st.chat_message("user"):
                st.markdown(conversation["user"])
            with st.chat_message("assistant"):
                st.markdown(conversation["assistant"])


if __name__ == "__main__":
    main()
