"""The page "Chat with your PDF". The work happens in the backend, this page only shows it.

The id of the PDF is in the address of the page (?document=...). So a visitor can reload the page
or come back later, and the chat is still there.
"""

import uuid
from threading import Thread

import streamlit as st

from answers import is_not_found
from website import api
from website.text import show_answer, show_text

EVERY = 3  # seconds between two checks if a PDF is ready


# --------------------------------------------------------------
# Part 1: Which PDF is open?
# --------------------------------------------------------------


def open_document():
    """The id from the address, or from this session if the visitor looked at the examples."""
    document_id = st.query_params.get("document") or st.session_state.get("document")
    try:
        return str(uuid.UUID(document_id)) if document_id else None
    except ValueError:  # somebody changed the address by hand
        close_document()
        return None


def remember(document_id):
    st.session_state["document"] = document_id
    st.query_params["document"] = document_id


def close_document():
    st.session_state.pop("document", None)
    st.query_params.clear()


# --------------------------------------------------------------
# Part 2: Upload a PDF and wait for it
# --------------------------------------------------------------


def show_upload():
    if "woken" not in st.session_state:
        st.session_state["woken"] = True
        Thread(target=api.wake_up, daemon=True).start()
    st.write("The answers can be in the text, in a table, in a chart or on a scanned page.")
    with st.form("upload"):
        file = st.file_uploader("Your PDF (at most 20 pages and 10 MB)", type="pdf")
        sent = st.form_submit_button("Read this PDF", type="primary")
    st.caption(
        "Please don't upload private documents. Your PDF is processed on free cloud servers. After "
        "one day it can't be opened anymore, and it is deleted when the server cleans up. "
        "You can also delete it yourself at any time."
    )
    if sent and file is None:
        st.warning("Choose a PDF first.")
    elif sent:
        try:
            with st.spinner("Uploading... The first time, the server may need a minute to start."):
                document = api.upload(file.name, file.getvalue())
        except api.ApiError as error:
            st.error(str(error))
            return
        remember(document["id"])
        st.rerun()


@st.fragment(run_every=EVERY)
def wait_until_ready(document_id):
    """Streamlit runs only this function again every few seconds, not the whole page."""
    try:
        document = api.document(document_id)
    except api.ApiError as error:
        st.warning(str(error))
        return
    if document["status"] == "processing":
        st.info(f"Reading {document['page_count']} pages. This takes up to a minute.", icon=":material/hourglass_top:")
    else:
        st.rerun()


# --------------------------------------------------------------
# Part 3: The chat
# --------------------------------------------------------------


@st.cache_data(ttl=600, max_entries=100, show_spinner=False)
def page_picture(document_id, number):
    return api.page_picture(document_id, number)


def show_pages(document_id, numbers):
    for column, number in zip(st.columns(5), numbers, strict=False):
        try:
            column.image(page_picture(document_id, number), caption=f"Page {number}")
        except api.ApiError:
            column.info(f"Page {number} can't be shown.")


def show_message(document_id, message, with_pages):
    with st.chat_message("user"):
        show_text(message["question"])
    with st.chat_message("assistant"):
        if message["search_question"] != message["question"]:
            st.caption("I understood your question like this:")
            show_text(message["search_question"], size="0.9rem")
        if is_not_found(message["answer"]):
            st.write("I could not find the answer in this PDF.")
        else:
            show_answer(message["answer"])
        numbers = ", ".join(map(str, message["pages"]))
        st.caption(f"Pages I looked at, best first: {numbers}. AI answers can be wrong, so check the page.")
        if with_pages:
            show_pages(document_id, message["pages"])


def show_buttons(document_id):
    new_chat, delete, _ = st.columns([1, 1, 4])
    if new_chat.button("New chat", help="Forget the questions, keep the PDF"):
        api.new_chat(document_id)
        st.rerun()
    if delete.button("Delete this PDF", help="Delete the PDF and the chat, and choose another one"):
        api.delete_document(document_id)
        page_picture.clear()
        close_document()
        st.rerun()


def show_chat(document_id, questions_left):
    show_buttons(document_id)
    messages = api.messages(document_id)
    if not messages:
        st.write("Ask something about this PDF. You can also ask follow-up questions, like *And in 2020?*")
    question = st.chat_input(
        f"Your question ({questions_left} left for this PDF)" if questions_left else "No questions left",
        max_chars=1000,
        disabled=not questions_left,
    )
    for message in messages:
        # Only the newest answer shows its pages, and not while we work on the next one
        show_message(document_id, message, message is messages[-1] and not question)
    if question and question.strip():
        with st.chat_message("user"):
            show_text(question)
        with st.chat_message("assistant"), st.spinner("Searching the pages and reading them..."):
            api.ask(document_id, question)
        st.rerun()  # the backend saved the answer, so now it is part of the chat


def main():
    st.title("Chat with your PDF")
    document_id = open_document()
    if document_id is None:
        show_upload()
        return
    remember(document_id)
    try:
        document = api.document(document_id)
        show_text(document["name"], size="1.4rem")
        if document["status"] == "processing":
            wait_until_ready(document_id)
        elif document["status"] == "ready":
            show_chat(document_id, document["max_questions"] - document["questions"])
        else:
            st.error(document["error"])
            if st.button("Choose another PDF"):
                close_document()
                st.rerun()
    except api.Gone:
        close_document()
        st.info("This PDF does not exist anymore. Please upload it again.")
        show_upload()
    except api.ApiError as error:
        st.error(str(error))
        st.button("Try again")  # every click runs the page again
