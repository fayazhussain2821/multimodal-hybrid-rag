"""Step 25: the website. Upload a PDF and chat about it, or look at saved examples.

    docker compose up --build          the backend, in one terminal
    uv run streamlit run app.py        the website, in another terminal

BACKEND_URL says where the backend is. Without it, we use the one on this computer.
"""

import streamlit as st

from website import chat, examples

st.set_page_config(page_title="Ask your PDFs", layout="wide")
st.navigation(
    [
        st.Page(chat.main, title="Chat with your PDF", url_path="chat", default=True),
        st.Page(examples.main, title="Examples", url_path="examples"),
    ],
    position="top",
).run()
