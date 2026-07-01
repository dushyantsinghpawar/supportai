from app.ingest import chunk_text


def test_chunk_text_basic_window_and_overlap():
    text = " ".join(f"word{i}" for i in range(10))
    chunks = chunk_text(text, chunk_size=4, overlap=1)
    assert chunks[0] == "word0 word1 word2 word3"
    # each subsequent window starts on the last token of the previous one
    assert chunks[1].split()[0] == "word3"
    assert chunks[2].split()[0] == "word6"


def test_chunk_text_short_text_single_chunk():
    text = "short text here"
    chunks = chunk_text(text, chunk_size=600, overlap=80)
    assert chunks == ["short text here"]


def test_chunk_text_empty_text():
    assert chunk_text("", chunk_size=600, overlap=80) == []


def test_chunk_text_covers_all_tokens():
    text = " ".join(f"w{i}" for i in range(25))
    chunks = chunk_text(text, chunk_size=10, overlap=2)
    seen = set()
    for c in chunks:
        seen.update(c.split())
    assert seen == {f"w{i}" for i in range(25)}
