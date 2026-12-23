"""Show text from the model or a visitor."""

import html

import streamlit as st


def show_text(text, size="1rem"):
    """Exactly as it is: a "$" is money and not the start of a formula, and HTML has no effect."""
    st.html(f'<div style="font-size: {size}; white-space: pre-wrap">{html.escape(text)}</div>')


def show_answer(text):
    show_text(text, size="1.3rem")
