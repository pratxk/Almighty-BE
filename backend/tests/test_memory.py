from app.memory import answer_from_memory, build_summary, is_memory_question

def test_memory_intent():
    assert is_memory_question("what were we studying previously?")
    assert is_memory_question("What did we discuss last time?")
    assert is_memory_question("remember our previous conversation?")
    assert not is_memory_question("What does the guide say about RAG?")
    assert not is_memory_question("Summarize document part3")

def test_summary_excludes_memory_turns():
    turns=[{"question":"what were we studying previously?","answer":"x","sources":[],"trace":{"route":"memory"}},
           {"question":"Explain RAG grading","answer":"Grading checks relevance. More.","sources":[{"source":"nablon-guide-part3"}],"trace":{"route":"retrieve"}}]
    s=build_summary(turns)
    assert "RAG grading" in s and "nablon-guide-part3" in s
    assert "previously" not in s
    assert "From memory" in answer_from_memory(s)
    assert "first chat" in answer_from_memory("")
