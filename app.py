
import json
import re
import uuid
from datetime import datetime
from pathlib import Path

import faiss
import streamlit as st

from rag_pipeline import (
    load_pdf,
    chunk_pages,
    build_vector_index,
    process_question,
)


# ============================================================
# 1. PAGE CONFIGURATION AND DESIGN
# ============================================================

st.set_page_config(
    page_title="CampusGPT",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background: #0e1117;
        color: #e6eaf2;
    }

    [data-testid="stSidebar"] {
        background: #151922;
        border-right: 1px solid #303642;
    }

    .main .block-container {
        max-width: 1100px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }

    [data-testid="stChatMessage"] {
        border: 1px solid #303642;
        border-radius: 16px;
        padding: 16px;
        margin-bottom: 14px;
        background: #151922;
    }

    [data-testid="stMetric"] {
        background: #171d28;
        border: 1px solid #303642;
        padding: 16px;
        border-radius: 14px;
    }

    [data-testid="stChatInput"] {
        border-radius: 14px;
    }

    .stButton > button,
    .stDownloadButton > button {
        border-radius: 10px;
        transition: all 0.2s ease;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        border-color: #7c9cff;
        color: #a8bcff;
    }

    .app-subtitle {
        color: #9ca8ba;
        font-size: 0.95rem;
        margin-top: -12px;
    }

    .source-card {
        background: #171d28;
        border: 1px solid #303642;
        border-radius: 10px;
        padding: 10px 14px;
        margin: 6px 0;
        font-size: 14px;
    }

    .section-label {
        color: #9ca8ba;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🎓 CampusGPT")
st.markdown(
    '<p class="app-subtitle">Your AI-powered academic PDF assistant</p>',
    unsafe_allow_html=True,
)


# ============================================================
# 2. STORAGE PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
STORAGE_DIR = BASE_DIR / "storage"

INDEX_PATH = STORAGE_DIR / "campusgpt.index"
CHUNKS_PATH = STORAGE_DIR / "chunks.json"
CONVERSATIONS_PATH = STORAGE_DIR / "conversations.json"
LEGACY_CHAT_PATH = STORAGE_DIR / "chat_history.json"

STORAGE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. GENERAL HELPERS
# ============================================================

def current_time():
    return datetime.now().isoformat(timespec="seconds")


def save_json(path, data):
    """Save JSON safely using a temporary file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with open(temporary_path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
        )

    temporary_path.replace(path)


def read_json(path, default):
    """Read JSON safely."""

    if not path.exists():
        return default

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except (json.JSONDecodeError, OSError):
        return default


# ============================================================
# 4. DOCUMENT STORAGE
# ============================================================

def save_document_storage():
    """Save FAISS index and document chunks."""

    if st.session_state.index is not None:
        faiss.write_index(
            st.session_state.index,
            str(INDEX_PATH),
        )

    save_json(
        CHUNKS_PATH,
        st.session_state.chunks,
    )


def load_document_storage():
    """Restore documents and FAISS index."""

    if INDEX_PATH.exists() and CHUNKS_PATH.exists():
        try:
            index = faiss.read_index(str(INDEX_PATH))
            chunks = read_json(CHUNKS_PATH, [])

            if index.ntotal == len(chunks):
                st.session_state.index = index
                st.session_state.chunks = chunks
                st.session_state.processed = True

                st.session_state.documents = sorted({
                    chunk.get("source", "Unknown")
                    for chunk in chunks
                })

                return

        except Exception as error:
            st.warning(
                f"Could not restore document storage: {error}"
            )

    st.session_state.index = None
    st.session_state.chunks = []
    st.session_state.documents = []
    st.session_state.processed = False


def rebuild_document_index():
    """Rebuild FAISS after removing a document."""

    chunks = st.session_state.chunks

    if not chunks:
        st.session_state.index = None
        st.session_state.processed = False
        st.session_state.documents = []
        save_document_storage()
        return

    new_index = build_vector_index(chunks)

    st.session_state.index = new_index
    st.session_state.processed = True

    st.session_state.documents = sorted({
        chunk.get("source", "Unknown")
        for chunk in chunks
    })

    save_document_storage()


def process_uploaded_pdfs(uploaded_files):
    """Process newly uploaded PDFs."""

    existing_documents = set(st.session_state.documents)

    new_files = [
        file for file in uploaded_files
        if file.name not in existing_documents
    ]

    if not new_files:
        st.info("These PDFs have already been processed.")
        return

    all_new_chunks = []

    progress = st.progress(0)
    status = st.empty()

    for number, uploaded_file in enumerate(new_files, start=1):
        status.write(f"Processing {uploaded_file.name}...")

        try:
            pages = load_pdf([uploaded_file])

            if not pages:
                st.warning(
                    f"No readable text found in {uploaded_file.name}."
                )
                continue

            new_chunks = chunk_pages(pages)

            if not new_chunks:
                st.warning(
                    f"No text chunks created for {uploaded_file.name}."
                )
                continue

            all_new_chunks.extend(new_chunks)

        except Exception as error:
            st.error(
                f"Error processing {uploaded_file.name}: {error}"
            )

        progress.progress(number / len(new_files))

    if not all_new_chunks:
        status.empty()
        progress.empty()
        return

    try:
        combined_chunks = (
            st.session_state.chunks + all_new_chunks
        )

        status.write("Building FAISS search index...")

        new_index = build_vector_index(combined_chunks)

        st.session_state.chunks = combined_chunks
        st.session_state.index = new_index
        st.session_state.processed = True

        st.session_state.documents = sorted({
            chunk.get("source", "Unknown")
            for chunk in combined_chunks
        })

        save_document_storage()

        status.success("PDF processing completed!")
        st.success(
            f"Added {len(all_new_chunks)} text chunks."
        )

    except Exception as error:
        st.error(f"Could not build the index: {error}")

    progress.empty()


def delete_document(document_name):
    """Remove a document and rebuild the index."""

    st.session_state.chunks = [
        chunk
        for chunk in st.session_state.chunks
        if chunk.get("source") != document_name
    ]

    rebuild_document_index()


# ============================================================
# 5. CONVERSATION MIGRATION
# ============================================================

def split_legacy_conversation(messages):
    """
    Split an old combined numbered question and answer
    into separate messages, preserving later messages.
    """

    if not isinstance(messages, list) or len(messages) < 2:
        return messages

    first_user = messages[0]
    first_assistant = messages[1]

    if (
        first_user.get("role") != "user"
        or first_assistant.get("role") != "assistant"
    ):
        return messages

    question_text = first_user.get("content", "")
    answer_text = first_assistant.get("content", "")

    question_matches = list(
        re.finditer(
            r"(?m)^\s*(\d+)\.\s+(.+?)\s*$",
            question_text,
        )
    )

    answer_matches = list(
        re.finditer(
            r"(?m)^\s*(?:\*\*)?(\d+)\.\s+(.+?)(?:\*\*)?\s*$",
            answer_text,
        )
    )

    if len(question_matches) < 2:
        return messages

    if len(question_matches) != len(answer_matches):
        return messages

    expected_numbers = list(
        range(1, len(question_matches) + 1)
    )

    question_numbers = [
        int(match.group(1))
        for match in question_matches
    ]

    answer_numbers = [
        int(match.group(1))
        for match in answer_matches
    ]

    if question_numbers != expected_numbers:
        return messages

    if answer_numbers != expected_numbers:
        return messages

    split_messages = []

    introduction = answer_text[
        :answer_matches[0].start()
    ].strip()

    for index, question_match in enumerate(question_matches):
        question = question_match.group(2).strip()

        answer_start = answer_matches[index].start()
        answer_end = (
            answer_matches[index + 1].start()
            if index + 1 < len(answer_matches)
            else len(answer_text)
        )

        answer = answer_text[
            answer_start:answer_end
        ].strip()

        if index == 0 and introduction:
            answer = introduction + "\n\n" + answer

        split_messages.append({
            "role": "user",
            "content": question,
            "sources": [],
        })

        split_messages.append({
            "role": "assistant",
            "content": answer,
            "sources": first_assistant.get("sources", []),
        })

    split_messages.extend(messages[2:])

    return split_messages


# ============================================================
# 6. CONVERSATION MANAGEMENT
# ============================================================

def create_conversation(title="New Chat"):
    now = current_time()

    return {
        "id": str(uuid.uuid4()),
        "title": title,
        "created_at": now,
        "updated_at": now,
        "messages": [],
    }


def save_conversations(conversations=None):
    if conversations is None:
        conversations = st.session_state.conversations

    save_json(CONVERSATIONS_PATH, conversations)


def load_conversations():
    """Load conversations and migrate old combined messages."""

    if CONVERSATIONS_PATH.exists():
        conversations = read_json(
            CONVERSATIONS_PATH,
            [],
        )

        if not isinstance(conversations, list):
            conversations = []

        changed = False

        for conversation in conversations:
            old_messages = conversation.get("messages", [])

            new_messages = split_legacy_conversation(
                old_messages
            )

            if new_messages != old_messages:
                conversation["messages"] = new_messages
                changed = True

        if changed:
            save_conversations(conversations)

        if conversations:
            return conversations

    legacy_messages = read_json(LEGACY_CHAT_PATH, [])

    if isinstance(legacy_messages, list) and legacy_messages:
        conversation = create_conversation("Previous Chat")

        conversation["messages"] = split_legacy_conversation(
            legacy_messages
        )

        save_conversations([conversation])
        return [conversation]

    conversation = create_conversation()
    save_conversations([conversation])

    return [conversation]


def get_active_conversation():
    active_id = st.session_state.active_conversation_id

    for conversation in st.session_state.conversations:
        if conversation["id"] == active_id:
            return conversation

    if st.session_state.conversations:
        conversation = st.session_state.conversations[0]

        st.session_state.active_conversation_id = (
            conversation["id"]
        )

        return conversation

    conversation = create_conversation()

    st.session_state.conversations = [conversation]
    st.session_state.active_conversation_id = conversation["id"]

    save_conversations()

    return conversation


def save_current_conversation():
    conversation = get_active_conversation()
    conversation["updated_at"] = current_time()

    if (
        conversation["title"] == "New Chat"
        and conversation["messages"]
    ):
        first_question = next(
            (
                message["content"]
                for message in conversation["messages"]
                if message.get("role") == "user"
            ),
            "New Chat",
        )

        conversation["title"] = first_question[:40]

        if len(first_question) > 40:
            conversation["title"] += "..."

    st.session_state.conversations.sort(
        key=lambda item: item.get("updated_at", ""),
        reverse=True,
    )

    save_conversations()


def create_new_chat():
    conversation = create_conversation()

    st.session_state.conversations.insert(0, conversation)

    st.session_state.active_conversation_id = conversation["id"]

    save_conversations()
    st.rerun()


def activate_conversation(conversation_id):
    st.session_state.active_conversation_id = conversation_id
    st.rerun()


def rename_conversation(conversation_id, new_title):
    new_title = new_title.strip()

    if not new_title:
        return False

    for conversation in st.session_state.conversations:
        if conversation["id"] == conversation_id:
            conversation["title"] = new_title
            conversation["updated_at"] = current_time()
            save_conversations()
            return True

    return False


def remove_conversation(conversation_id):
    st.session_state.conversations = [
        conversation
        for conversation in st.session_state.conversations
        if conversation["id"] != conversation_id
    ]

    if not st.session_state.conversations:
        new_conversation = create_conversation()
        st.session_state.conversations = [new_conversation]

    if st.session_state.active_conversation_id == conversation_id:
        st.session_state.active_conversation_id = (
            st.session_state.conversations[0]["id"]
        )

    save_conversations()
    st.rerun()


# ============================================================
# 7. ANSWER GENERATION AND REGENERATION
# ============================================================

def generate_answer_for_question(question):
    """Run the existing RAG pipeline."""

    answer, retrieved_chunks = process_question(
        question,
        st.session_state.index,
        st.session_state.chunks,
    )

    if not answer:
        answer = (
            "I could not generate an answer. "
            "Please try asking in a different way."
        )

    return str(answer), retrieved_chunks or []


def regenerate_answer(conversation, assistant_index, question):
    """Regenerate and replace one assistant answer."""

    try:
        answer, sources = generate_answer_for_question(question)

        conversation["messages"][assistant_index]["content"] = answer
        conversation["messages"][assistant_index]["sources"] = sources

        save_current_conversation()

        st.session_state.notice = "Answer regenerated successfully."

    except Exception as error:
        st.session_state.notice = (
            f"Could not regenerate the answer: {error}"
        )

    st.rerun()


# ============================================================
# 8. SOURCE DISPLAY
# ============================================================

def display_sources(sources):
    if not sources:
        return

    unique_sources = []

    for source in sources:
        if not isinstance(source, dict):
            continue

        filename = source.get("source", "Unknown")
        page = source.get("page", "Unknown")

        item = (filename, page)

        if item not in unique_sources:
            unique_sources.append(item)

    if unique_sources:
        with st.expander(
            f"📚 Sources ({len(unique_sources)})"
        ):
            for filename, page in unique_sources:
                st.markdown(
                    f"""
                    <div class="source-card">
                        📄 <b>{filename}</b>
                        &nbsp; | &nbsp; Page {page}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# ============================================================
# 9. INITIALIZE SESSION STATE
# ============================================================

if "storage_loaded" not in st.session_state:
    st.session_state.storage_loaded = True

    st.session_state.index = None
    st.session_state.chunks = []
    st.session_state.documents = []
    st.session_state.processed = False

    load_document_storage()


if "conversations" not in st.session_state:
    st.session_state.conversations = load_conversations()


if "active_conversation_id" not in st.session_state:
    st.session_state.active_conversation_id = (
        st.session_state.conversations[0]["id"]
    )


if "notice" not in st.session_state:
    st.session_state.notice = None


# ============================================================
# 10. SIDEBAR
# ============================================================

with st.sidebar:

    st.header("💬 Chat History")

    if st.button(
        "＋ New Chat",
        use_container_width=True,
        type="primary",
    ):
        create_new_chat()

    st.divider()
    st.subheader("Your Conversations")

    for conversation in st.session_state.conversations:
        is_active = (
            conversation["id"]
            == st.session_state.active_conversation_id
        )

        label = (
            f"● {conversation['title']}"
            if is_active
            else conversation["title"]
        )

        if st.button(
            label,
            key=f"chat_{conversation['id']}",
            use_container_width=True,
        ):
            activate_conversation(conversation["id"])

    st.caption(
        f"Saved conversations: {len(st.session_state.conversations)}"
    )

    st.divider()

    active_conversation = get_active_conversation()

    st.subheader("✏️ Rename Chat")

    new_title = st.text_input(
        "Conversation title",
        value=active_conversation["title"],
        key=f"rename_{active_conversation['id']}",
    )

    if st.button("Save Name", use_container_width=True):
        if rename_conversation(
            active_conversation["id"],
            new_title,
        ):
            st.success("Conversation renamed.")
            st.rerun()
        else:
            st.warning("Enter a valid title.")

    if st.button(
        "🗑️ Delete Conversation",
        use_container_width=True,
    ):
        remove_conversation(active_conversation["id"])

    if st.button(
        "Clear Current Chat",
        use_container_width=True,
    ):
        active_conversation["messages"] = []
        active_conversation["updated_at"] = current_time()
        save_conversations()
        st.rerun()

    st.divider()

    # DOCUMENT MANAGER

    st.header("📚 Document Manager")

    uploaded_files = st.file_uploader(
        "Upload academic PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button(
        "Process PDFs",
        use_container_width=True,
        disabled=not uploaded_files,
    ):
        process_uploaded_pdfs(uploaded_files)
        st.rerun()

    st.divider()
    st.subheader("Processed Documents")

    if st.session_state.documents:
        for document in st.session_state.documents:
            col1, col2 = st.columns([4, 1])

            with col1:
                st.write(f"📄 {document}")

            with col2:
                if st.button(
                    "❌",
                    key=f"delete_doc_{document}",
                    help=f"Remove {document}",
                ):
                    delete_document(document)
                    st.rerun()
    else:
        st.info("No PDFs processed yet.")

    st.write(
        f"**Total documents:** {len(st.session_state.documents)}"
    )
    st.write(
        f"**Total chunks:** {len(st.session_state.chunks)}"
    )

    st.divider()
    st.subheader("💾 Chat Export")

    export_conversation = get_active_conversation()

    st.download_button(
        "Download Current Chat",
        data=json.dumps(
            export_conversation["messages"],
            indent=4,
            ensure_ascii=False,
        ),
        file_name="campusgpt_chat.json",
        mime="application/json",
        use_container_width=True,
    )


# ============================================================
# 11. DASHBOARD
# ============================================================

active_conversation = get_active_conversation()
current_messages = active_conversation["messages"]

question_count = sum(
    1
    for message in current_messages
    if message.get("role") == "user"
)

st.subheader("📊 Dashboard")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Documents Uploaded",
        len(st.session_state.documents),
    )

with col2:
    st.metric(
        "Text Chunks",
        len(st.session_state.chunks),
    )

with col3:
    st.metric(
        "Questions in This Chat",
        question_count,
    )

st.divider()

if st.session_state.notice:
    st.success(st.session_state.notice)
    st.session_state.notice = None


# ============================================================
# 12. CHAT DISPLAY
# ============================================================

st.subheader(f"💬 {active_conversation['title']}")

if not st.session_state.documents:
    st.info(
        "Upload and process academic PDF files from the sidebar "
        "before asking questions."
    )

if not current_messages:
    st.markdown(
        """
        ### Welcome to CampusGPT! 👋

        Ask questions about your uploaded academic documents.

        **Example questions:**
        - What is Artificial Intelligence?
        - Explain supervised and unsupervised learning.
        - What is a data structure?
        - Explain binary search.
        """
    )


for message_index, message in enumerate(current_messages):

    role = message.get("role", "assistant")

    if role not in ("user", "assistant"):
        continue

    with st.chat_message(role):

        content = message.get("content", "")

        st.markdown(content)

        if role == "assistant":

            display_sources(message.get("sources", []))

            # Copy-friendly answer area.
            with st.expander("📋 Copy answer"):
                st.code(content, language=None)

            # Find the user question immediately before this answer.
            previous_question = None

            if message_index > 0:
                previous_message = current_messages[message_index - 1]

                if previous_message.get("role") == "user":
                    previous_question = previous_message.get("content")

            if previous_question and st.session_state.processed:

                if st.button(
                    "🔄 Regenerate Answer",
                    key=f"regenerate_{active_conversation['id']}_{message_index}",
                ):
                    regenerate_answer(
                        active_conversation,
                        message_index,
                        previous_question,
                    )


# ============================================================
# 13. CHAT INPUT
# ============================================================

question = st.chat_input(
    "Ask a question about your academic PDFs..."
)

if question:

    if (
        not st.session_state.processed
        or st.session_state.index is None
        or not st.session_state.chunks
    ):
        st.warning(
            "Please upload and process at least one PDF first."
        )

    else:
        active_conversation = get_active_conversation()

        user_message = {
            "role": "user",
            "content": question,
            "sources": [],
        }

        active_conversation["messages"].append(user_message)

        save_current_conversation()

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Searching your documents..."):

                try:
                    answer, retrieved_chunks = generate_answer_for_question(
                        question
                    )

                    st.markdown(answer)
                    display_sources(retrieved_chunks)

                    assistant_message = {
                        "role": "assistant",
                        "content": answer,
                        "sources": retrieved_chunks,
                    }

                except Exception as error:
                    error_message = (
                        "Sorry, an error occurred while processing "
                        f"your question: {error}"
                    )

                    st.error(error_message)

                    assistant_message = {
                        "role": "assistant",
                        "content": error_message,
                        "sources": [],
                    }

        active_conversation = get_active_conversation()

        active_conversation["messages"].append(
            assistant_message
        )

        save_current_conversation()

        st.rerun()
