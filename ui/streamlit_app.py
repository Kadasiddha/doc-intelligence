from datetime import datetime, timedelta

import streamlit as st

import api_client

st.set_page_config(page_title="Document Intelligence", layout="wide")

STAGE_LABELS = {
    "UPLOADED": "Uploaded",
    "PAGES_CREATED": "Pages created",
    "MARKDOWN_EXTRACTION_IN_PROGRESS": "Extracting markdown…",
    "MARKDOWN_EXTRACTED": "Markdown extracted",
    "MARKDOWN_EXTRACTION_FAILED": "Markdown extraction failed",
}

AUTO_ADVANCE_FROM = {
    "PAGES_CREATED": api_client.start_markdown_extraction,
}

RETRY_FROM = {
    "MARKDOWN_EXTRACTION_FAILED": api_client.start_markdown_extraction,
}

NEXT_IN_PROGRESS_STAGE = {
    "PAGES_CREATED": "MARKDOWN_EXTRACTION_IN_PROGRESS",
    "MARKDOWN_EXTRACTION_FAILED": "MARKDOWN_EXTRACTION_IN_PROGRESS",
}

SECONDS_PER_PAGE = 150
FLAT_BUFFER = 120


def budget_for(stage: str, total_pages: int) -> int:
    total_pages = max(total_pages, 1)
    if stage == "MARKDOWN_EXTRACTION_IN_PROGRESS":
        return FLAT_BUFFER + total_pages * SECONDS_PER_PAGE
    return FLAT_BUFFER


def init_session_state() -> None:
    defaults = {
        "pipeline_active": set(),
        "pipeline_deadline": {},
        "awaiting_password": set(),
        "password_error": {},
        "last_error": {},
        "uploader_version": 0,
        "chat_messages": [],
        "selected_source_ids": [],
        "viewing_document_id": None,
        "highlighted_page": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get_action_label(stage: str) -> str | None:
    if stage in ("UPLOADED", "PAGES_CREATED"):
        return "Extract"
    if stage == "MARKDOWN_EXTRACTION_FAILED":
        return "Retry"
    return None


def advance_pipeline(doc_id: str, password: str | None = None) -> None:
    try:
        doc = api_client.get_document(doc_id)
    except api_client.ApiError as ex:
        st.session_state.last_error[doc_id] = ex.detail
        return

    stage = doc["process_stage"]
    try:
        if stage == "UPLOADED":
            api_client.create_pages(doc_id, password=password)
            st.session_state.awaiting_password.discard(doc_id)
            st.session_state.password_error.pop(doc_id, None)
            advance_pipeline(doc_id)
            return

        action = AUTO_ADVANCE_FROM.get(stage) or RETRY_FROM.get(stage)
        if action:
            action(doc_id)
            st.session_state.last_error.pop(doc_id, None)
            st.session_state.pipeline_active.add(doc_id)
            st.session_state.pipeline_deadline[doc_id] = datetime.utcnow() + timedelta(
                seconds=budget_for(NEXT_IN_PROGRESS_STAGE.get(stage, ""), doc["total_page_number"])
            )
        elif stage.endswith("_IN_PROGRESS"):
            st.session_state.pipeline_active.add(doc_id)
    except api_client.ApiError as ex:
        if ex.status_code == 409:
            st.session_state.pipeline_active.add(doc_id)
        elif ex.status_code == 400 and stage == "UPLOADED":
            st.session_state.awaiting_password.add(doc_id)
            st.session_state.password_error[doc_id] = ex.detail
        else:
            st.session_state.last_error[doc_id] = ex.detail


def check_timeout(doc_id: str, doc: dict) -> None:
    deadline = st.session_state.pipeline_deadline.get(doc_id)
    if (
        deadline
        and datetime.utcnow() > deadline
        and doc["process_stage"].endswith("_IN_PROGRESS")
    ):
        st.session_state.pipeline_active.discard(doc_id)
        st.session_state.pipeline_deadline.pop(doc_id, None)
        st.session_state.last_error[doc_id] = (
            f"Still {doc['process_stage']} after the expected time — Ollama may be "
            "stuck or busy with something else. Click Extract to resume watching."
        )


def maybe_auto_advance(doc: dict) -> None:
    stage = doc["process_stage"]
    doc_id = doc["document_id"]
    if stage.endswith("_IN_PROGRESS"):
        return
    st.session_state.pipeline_active.discard(doc_id)
    st.session_state.pipeline_deadline.pop(doc_id, None)
    if stage in AUTO_ADVANCE_FROM:
        advance_pipeline(doc_id)


def render_markdown_progress(doc: dict) -> None:
    try:
        pages = api_client.get_pages(doc["document_id"])
    except api_client.ApiError:
        st.caption("Waiting for page data…")
        return
    total = len(pages) or doc["total_page_number"] or 1
    done = sum(1 for p in pages if p["process_stage"] == "MARKDOWN_EXTRACTED")
    st.progress(done / total, text=f"{done}/{total} pages")


def render_password_prompt(doc_id: str) -> None:
    if doc_id in st.session_state.password_error:
        st.error(st.session_state.password_error[doc_id])
    password = st.text_input(
        "This PDF is password-protected — enter the password to continue",
        type="password",
        key=f"pw_{doc_id}",
    )
    if st.button("Submit password", key=f"pw_submit_{doc_id}"):
        advance_pipeline(doc_id, password=password)
        st.rerun()


def render_document_row(doc: dict) -> None:
    doc_id, stage = doc["document_id"], doc["process_stage"]
    name_col, status_col, action_col, view_col = st.columns([4, 3, 2, 2])

    name_col.write(doc["document_name"])

    with status_col:
        st.write(STAGE_LABELS.get(stage, stage))
        if stage == "MARKDOWN_EXTRACTION_IN_PROGRESS":
            render_markdown_progress(doc)
        elif stage.endswith("_FAILED"):
            st.caption(f"⚠️ {doc.get('process_note') or 'Failed'}")

    with action_col:
        if doc_id in st.session_state.awaiting_password:
            with st.popover("Enter password"):
                render_password_prompt(doc_id)
        elif stage.endswith("_IN_PROGRESS"):
            st.caption("Processing…")
        else:
            action_label = get_action_label(stage)
            if action_label and st.button(action_label, key=f"extract_{doc_id}"):
                advance_pipeline(doc_id)
                st.rerun()

    with view_col:
        if stage == "MARKDOWN_EXTRACTED" and st.button("View", key=f"view_{doc_id}"):
            st.session_state.viewing_document_id = doc_id
            st.session_state.highlighted_page = None
            st.rerun()

    if doc_id in st.session_state.last_error:
        st.caption(f"⚠️ {st.session_state.last_error[doc_id]}")


def render_page_viewer(doc_id: str, pages: list[dict]) -> None:
    numbers = [p["page_number"] for p in pages]
    if st.session_state.highlighted_page not in numbers and numbers:
        st.session_state.highlighted_page = numbers[0]

    st.caption("Pages")
    cols = st.columns(len(numbers))
    for col, pn in zip(cols, numbers):
        is_current = pn == st.session_state.highlighted_page
        if col.button(
            str(pn), key=f"pagebtn_{doc_id}_{pn}",
            type="primary" if is_current else "secondary",
        ):
            st.session_state.highlighted_page = pn
            st.rerun()

    if st.session_state.highlighted_page is not None:
        try:
            image_bytes = api_client.get_page_image(doc_id, st.session_state.highlighted_page)
            st.image(image_bytes, use_container_width=True)
        except api_client.ApiError as ex:
            st.warning(ex.detail)


def render_markdown_panel(doc_id: str, pages: list[dict], standalone: bool = False) -> None:
    if not pages:
        st.info("No markdown extracted yet.")
        return

    if standalone:
        numbers = [p["page_number"] for p in pages]
        if st.session_state.highlighted_page not in numbers:
            st.session_state.highlighted_page = numbers[0]
        selected = st.selectbox(
            "Page", numbers,
            index=numbers.index(st.session_state.highlighted_page),
            key=f"mdpage_{doc_id}",
        )
        if selected != st.session_state.highlighted_page:
            st.session_state.highlighted_page = selected
            st.rerun()

    page = next(
        (p for p in pages if p["page_number"] == st.session_state.highlighted_page),
        pages[0],
    )
    if page["page_markdown"]:
        st.markdown(page["page_markdown"])
    else:
        st.info("No markdown extracted for this page.")


def render_document_detail(doc: dict) -> None:
    if st.button("← Back to documents", key="back_button"):
        st.session_state.viewing_document_id = None
        st.session_state.highlighted_page = None
        st.rerun()

    st.subheader(doc["document_name"])

    try:
        pages = api_client.get_pages(doc["document_id"])
    except api_client.ApiError as ex:
        st.error(ex.detail)
        pages = []

    has_images = any(p["has_image"] for p in pages)

    if not has_images:
        st.info(
            "No page images for this document (e.g. an Excel source) — "
            "showing the extracted markdown only."
        )
        render_markdown_panel(doc["document_id"], pages, standalone=True)
        return

    left, right = st.columns(2)
    with left:
        render_page_viewer(doc["document_id"], pages)
    with right:
        render_markdown_panel(doc["document_id"], pages)


def render_upload_section() -> None:
    st.subheader("Upload a document")
    uploaded_file = st.file_uploader(
        "PDF, JPEG, PNG, or Excel (.xlsx)",
        type=["pdf", "jpg", "jpeg", "png", "xlsx"],
        key=f"uploader_{st.session_state.uploader_version}",
    )
    if uploaded_file is not None and st.button("Upload", key="upload_button"):
        try:
            api_client.upload_document(
                uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type
            )
            st.session_state.uploader_version += 1
            st.success(f"Uploaded {uploaded_file.name}")
            st.rerun()
        except api_client.ApiError as ex:
            if ex.status_code == 409:
                st.warning(ex.detail)
            else:
                st.error(ex.detail)


def render_active_pipelines() -> None:
    if not st.session_state.pipeline_active:
        return
    for doc_id in list(st.session_state.pipeline_active):
        try:
            doc = api_client.get_document(doc_id)
        except api_client.ApiError as ex:
            st.error(f"Lost contact with the API while watching a document: {ex.detail}")
            continue
        check_timeout(doc_id, doc)
        if doc_id in st.session_state.pipeline_active:
            maybe_auto_advance(doc)
        render_document_row(doc)


def render_documents_tab() -> None:
    if st.session_state.viewing_document_id:
        try:
            doc = api_client.get_document(st.session_state.viewing_document_id)
        except api_client.ApiError as ex:
            st.error(ex.detail)
            st.session_state.viewing_document_id = None
            return
        render_document_detail(doc)
        return

    render_upload_section()

    st.subheader("Documents")
    try:
        documents = api_client.list_documents()
    except api_client.ApiError as ex:
        st.error(ex.detail)
        st.stop()

    if not documents:
        st.info("No documents uploaded yet.")
    else:
        header = st.columns([4, 3, 2, 2])
        header[0].markdown("**Name**")
        header[1].markdown("**Status**")
        header[2].markdown("**Action**")
        header[3].markdown("**View**")

        active_ids = st.session_state.pipeline_active
        for doc in documents:
            if doc["document_id"] not in active_ids:
                render_document_row(doc)

    poll_interval = "5s" if st.session_state.pipeline_active else None
    fragment_render_active_pipelines = st.fragment(run_every=poll_interval)(
        render_active_pipelines
    )
    fragment_render_active_pipelines()


def render_chat_tab() -> None:
    try:
        documents = api_client.list_documents()
    except api_client.ApiError as ex:
        st.error(ex.detail)
        return

    sources = [d for d in documents if d["process_stage"] == "MARKDOWN_EXTRACTED"]

    if not sources:
        st.info(
            "No documents have extracted markdown yet — process a document in the "
            "Documents tab first."
        )
        return

    name_by_id = {d["document_id"]: d["document_name"] for d in sources}
    selected_names = st.multiselect(
        "Sources for this conversation",
        options=[name_by_id[d["document_id"]] for d in sources],
        default=[name_by_id[i] for i in st.session_state.selected_source_ids if i in name_by_id],
    )
    id_by_name = {v: k for k, v in name_by_id.items()}
    st.session_state.selected_source_ids = [id_by_name[n] for n in selected_names]

    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if message.get("citations"):
                st.caption(
                    "  ·  ".join(
                        f"[{c['citation_number']}] {c['document_name']}, p.{c['page_number']}"
                        for c in message["citations"]
                    )
                )

    disabled = not st.session_state.selected_source_ids
    question = st.chat_input(
        "Ask a question about the selected sources"
        if not disabled
        else "Select at least one source above to start chatting",
        disabled=disabled,
    )
    if question:
        st.session_state.chat_messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.chat_messages[-6:-1]
        ]

        with st.chat_message("assistant"):
            with st.spinner("Thinking… this can take several minutes on local hardware."):
                try:
                    result = api_client.ask(
                        question, st.session_state.selected_source_ids, history
                    )
                    answer = result["answer"]
                    citations = result.get("citations", [])
                except api_client.ApiError as ex:
                    answer = f"Error: {ex.detail}"
                    citations = []
            st.write(answer)
            if citations:
                st.caption(
                    "  ·  ".join(
                        f"[{c['citation_number']}] {c['document_name']}, p.{c['page_number']}"
                        for c in citations
                    )
                )

        st.session_state.chat_messages.append(
            {"role": "assistant", "content": answer, "citations": citations}
        )


def main() -> None:
    init_session_state()
    st.title("Document Intelligence")

    documents_tab, chat_tab = st.tabs(["Documents", "Chat"])
    with documents_tab:
        render_documents_tab()
    with chat_tab:
        render_chat_tab()


if __name__ == "__main__":
    main()
