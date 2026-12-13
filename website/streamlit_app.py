"""Python code similarity: find programs that solve the same task in a corpus of accepted solutions, or compare
two programs.

Run from the folder that holds lexstruct/ (or from its app/ subfolder):
    streamlit run streamlit_app.py -- --bundle PATH/TO/app_bundle      # or set LEXSTRUCT_BUNDLE=PATH
Without a local index (for example on Streamlit Community Cloud) the app downloads app_bundle.tar once: from
LEXSTRUCT_BUNDLE_URL (a secret or environment variable), from the address in bundle_url.txt, or else from the
latest GitHub release of the repository it was deployed from.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
ROOT = next((p for p in (HERE, HERE.parent) if (p / "lexstruct").is_dir()), HERE.parent)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lexstruct.search import Engine, QueryError, display_text  # noqa: E402

BUNDLE_ASSET = "app_bundle.tar"
RESULTS = 10                      # programs listed per search
MAX_UPLOAD_MB = 1
INPUT_MODES = ("Upload a file", "Paste code")
COMPONENTS = {"lssi": "Learned index (LSSI)", "raw": "Raw tokens", "lit": "Literals", "api_nm": "API-aware tokens"}

st.set_page_config(page_title="Python code similarity", page_icon=":material/code:", layout="wide")
st.markdown("<style>.block-container{max-width:1240px;padding-top:2.6rem;padding-bottom:4rem}"
            ".stTextArea textarea{font-family:'Source Code Pro',ui-monospace,Menlo,Consolas,monospace;"
            "font-size:.88rem}</style>", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- the search index
def bundle_path() -> Path:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--bundle")
    known, _ = parser.parse_known_args(sys.argv[1:])
    return Path(known.bundle or os.environ.get("LEXSTRUCT_BUNDLE") or ROOT / "app_bundle").expanduser().resolve()


def setting(name: str) -> str | None:
    value = os.environ.get(name)
    if value:
        return value
    try:  # Streamlit secrets (Community Cloud: Settings > Secrets); absent locally
        value = st.secrets.get(name)
    except Exception:
        value = None
    return str(value) if value else None


def release_url_from_git() -> str | None:
    """The latest GitHub release asset of the repository this checkout came from."""
    config = ROOT / ".git" / "config"
    if not config.exists():
        return None
    match = re.search(r"url\s*=\s*(?:https://(?:[^@/\s]+@)?github\.com/|git@github\.com:)([\w.-]+)/([\w.-]+?)(?:\.git)?/?\s*$",
                      config.read_text(errors="ignore"), re.M)
    if not match:
        return None
    return f"https://github.com/{match.group(1)}/{match.group(2)}/releases/latest/download/{BUNDLE_ASSET}"


def bundle_url() -> str | None:
    url_file = ROOT / "bundle_url.txt"
    from_file = url_file.read_text().strip() if url_file.exists() else ""
    return setting("LEXSTRUCT_BUNDLE_URL") or from_file or release_url_from_git()


def cache_dir() -> Path:
    for base in (os.environ.get("LEXSTRUCT_CACHE"), Path.home() / ".cache" / "lexstruct",
                 Path(tempfile.gettempdir()) / "lexstruct"):
        if not base:
            continue
        try:
            Path(base).mkdir(parents=True, exist_ok=True)
            return Path(base)
        except OSError:
            continue
    raise OSError("no writable cache folder")


@st.cache_resource(show_spinner="Downloading the search index (about 1.4 GB, only on the first start)…")
def fetch_bundle(url: str) -> str:
    """Download and unpack app_bundle.tar once per server; later sessions and reruns reuse it."""
    folder = cache_dir() / hashlib.sha1(url.encode()).hexdigest()[:12]
    target = folder / "app_bundle"
    if (folder / "complete").exists() and (target / "meta.json").exists():
        return str(target)
    shutil.rmtree(folder, ignore_errors=True)
    staging = folder / "staging"
    staging.mkdir(parents=True)
    request = urllib.request.Request(url, headers={"User-Agent": "python-code-similarity"})
    with urllib.request.urlopen(request, timeout=120) as response, tarfile.open(fileobj=response, mode="r|*") as tar:
        try:
            tar.extractall(staging, filter="data")
        except TypeError:  # Python without extraction filters
            tar.extractall(staging)
    meta = next(staging.rglob("meta.json"), None)
    if meta is None:
        raise ValueError("the downloaded file holds no meta.json; is it an app_bundle.tar made by "
                         "`python -m lexstruct.search build`?")
    meta.parent.rename(target)
    shutil.rmtree(staging, ignore_errors=True)
    (folder / "complete").write_text(url)
    return str(target)


@st.cache_resource(show_spinner="Loading the search index…")
def load_engine(path: str) -> Engine:
    engine = Engine(path, mmap=True)
    engine.warm_up()
    return engine


@st.cache_resource(show_spinner=False)
def reference_pairs(path: str) -> dict:
    return load_engine(path).reference_pairs()


@st.cache_resource(max_entries=256, show_spinner=False)
def corpus_program(path: str, program_id: str):
    engine = load_engine(path)
    return engine.featurize(engine.source(program_id))


@st.cache_data(max_entries=4096, show_spinner=False)
def line_count(path: str, program_id: str) -> int:
    return len(load_engine(path).source(program_id).splitlines())


path = bundle_path()
if not (path / "meta.json").exists():
    url = bundle_url()
    if not url:
        st.error(f"No search index found at `{path}`, and no download address is set. Start the app with "
                 "`streamlit run streamlit_app.py -- --bundle PATH/TO/app_bundle`, or set `LEXSTRUCT_BUNDLE_URL` "
                 "to the address of `app_bundle.tar`.")
        st.stop()
    try:
        path = Path(fetch_bundle(url))
    except Exception as error:  # noqa: BLE001 - shown to the person who deploys the app
        st.error(f"Could not download the search index from {url}: {error}. Check that the repository is public "
                 "and that its latest release has a file named `app_bundle.tar`, or set `LEXSTRUCT_BUNDLE_URL`.")
        st.stop()
engine = load_engine(str(path))
corpus_size = engine.meta["counts"]["gallery"]
ss = st.session_state
for name, value in (("search", None), ("search_error", None), ("compare", None), ("compare_error", None),
                    ("runs", 0)):
    ss.setdefault(name, value)


# ----------------------------------------------------------------------------- pieces of the page
def clear_search() -> None:
    ss.search, ss.search_error = None, None


def clear_compare() -> None:
    ss.compare, ss.compare_error = None, None


def program_input(slot: str, title: str, on_change) -> None:
    """One program, uploaded as a file or pasted."""
    st.markdown(f"**{title}**")
    mode = st.segmented_control(title, INPUT_MODES, default=INPUT_MODES[0], required=True, key=f"{slot}_mode",
                                label_visibility="collapsed", on_change=on_change)
    if mode == INPUT_MODES[0]:
        st.file_uploader(title, type=["py", "txt"], key=f"{slot}_file", max_upload_size=MAX_UPLOAD_MB,
                         label_visibility="collapsed", on_change=on_change)
    else:
        st.text_area(title, key=f"{slot}_text", height=240, label_visibility="collapsed",
                     placeholder="Paste a Python 3 program", on_change=on_change)


def read_program(slot: str) -> tuple[str | None, str]:
    """(code, name) of one input, or (None, "") while it is empty."""
    if ss.get(f"{slot}_mode", INPUT_MODES[0]) == INPUT_MODES[0]:
        upload = ss.get(f"{slot}_file")
        return (display_text(upload.getvalue()), upload.name) if upload is not None else (None, "")
    text = ss.get(f"{slot}_text") or ""
    return (text, "pasted code") if text.strip() else (None, "")


def plain(text: str) -> str:
    """Text shown in Markdown as typed (file names can hold *, _ or brackets)."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>~])", r"\\\1", text)


def percent(share: float) -> str:
    value = 100 * share
    return f"{math.floor(value * 10) / 10:.1f}%" if 99 <= value < 100 else f"{math.floor(value):.0f}%"


def reference_line(score: float) -> str:
    ref = reference_pairs(str(path))
    same = np.searchsorted(ref["same"], score) / len(ref["same"])
    different = np.searchsorted(ref["different"], score) / len(ref["different"])
    return (f"Higher than {percent(same)} of benchmark pairs that solve the same task and "
            f"{percent(different)} of pairs that solve different tasks.")


def show_pair(a, b, a_title: str, b_title: str, key: str, reference: bool) -> None:
    """The similarity of two programs, its components, and both programs side by side."""
    score, parts = engine.similarity(a, b)
    left, right = st.columns([2, 3], gap="large")
    with left:
        st.metric("Similarity", f"{score:.2f}",
                  help="Weighted mean of the component similarities in the table; the same score orders the "
                       "search results.")
        if reference:
            st.caption(reference_line(score))
    with right:
        components = pd.DataFrame({"Component": [COMPONENTS.get(n, n) for n, _, _ in parts],
                                   "Similarity": [c for _, c, _ in parts],
                                   "Weight": [w for _, _, w in parts]})
        st.dataframe(components, hide_index=True, column_config={
            "Similarity": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.2f"),
            "Weight": st.column_config.NumberColumn(format="%.2f")})
    normalized = st.toggle("Show normalized code", key=f"{key}_normalized")
    columns = st.columns(2, gap="medium")
    for column, program, title in ((columns[0], a, a_title), (columns[1], b, b_title)):
        with column:
            st.markdown(f"**{plain(title)}**")
            shown = program.normalized if normalized and program.normalized else program.text
            st.code(shown, language="python", line_numbers=True, wrap_lines=True)


# ----------------------------------------------------------------------------- page
st.title("Python code similarity")
search_tab, compare_tab = st.tabs(["Search the dataset", "Compare two programs"])

with search_tab:
    program_input("query", "Your program", clear_search)
    if st.button("Search", type="primary", key="search_button"):
        text, name = read_program("query")
        if text is None:
            ss.search, ss.search_error = None, "Upload a Python file or paste a program first."
        else:
            try:
                with st.spinner("Searching…"):
                    program = engine.featurize(text)
                    result = engine.search(program, "ours", k=RESULTS, expand=False)
                ss.runs += 1
                ss.search, ss.search_error = {"program": program, "name": name, "result": result, "run": ss.runs}, None
            except QueryError as error:
                ss.search, ss.search_error = None, str(error)
    if ss.search_error:
        st.error(ss.search_error)
    if ss.search:
        found, result = ss.search, ss.search["result"]
        st.caption(f"{corpus_size:,} programs searched in {result.seconds:.2f} s")
        table = pd.DataFrame({"Rank": [h.rank for h in result.hits],
                              "Problem": [h.problem for h in result.hits],
                              "Submission": [h.program_id.split("/")[1] for h in result.hits],
                              "Lines": [line_count(str(path), h.program_id) for h in result.hits],
                              "Similarity": [h.similarity for h in result.hits]})
        event = st.dataframe(table, hide_index=True, on_select="rerun", selection_mode="single-row-required",
                             key=f"results_{found['run']}", column_config={
                                 "Similarity": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0,
                                                                               format="%.2f")})
        st.caption("Select a row to compare that program with yours.")
        chosen = event.selection.rows[0] if event.selection.rows else 0
        hit = result.hits[chosen]
        st.divider()
        show_pair(found["program"], corpus_program(str(path), hit.program_id), f"Your program · {found['name']}",
                  f"Result {hit.rank} · {hit.program_id}", key="search", reference=False)

with compare_tab:
    first, second = st.columns(2, gap="large")
    with first:
        program_input("first", "Program 1", clear_compare)
    with second:
        program_input("second", "Program 2", clear_compare)
    if st.button("Compare", type="primary", key="compare_button"):
        programs, problem = [], None
        for slot, title in (("first", "Program 1"), ("second", "Program 2")):
            text, name = read_program(slot)
            if text is None:
                problem = f"{title} is missing: upload a Python file or paste a program."
                break
            try:
                programs.append((engine.featurize(text), name))
            except QueryError as error:
                problem = f"{title}: {error}"
                break
        ss.compare, ss.compare_error = (None, problem) if problem else (programs, None)
    if ss.compare_error:
        st.error(ss.compare_error)
    if ss.compare:
        (a, a_name), (b, b_name) = ss.compare
        st.divider()
        show_pair(a, b, f"Program 1 · {a_name}", f"Program 2 · {b_name}", key="compare", reference=True)
