from app.rag_pipeline import RAGPipeline


def test_safety_concern_detected_for_crisis_language():
    assert RAGPipeline._is_safety_concern("I think someone has been stalking me")
    assert RAGPipeline._is_safety_concern("I want to kill myself")
    assert RAGPipeline._is_safety_concern("My partner has been abusing me")
    assert RAGPipeline._is_safety_concern("i am being molested help me")


def test_safety_concern_not_triggered_for_normal_policy_questions():
    assert not RAGPipeline._is_safety_concern("How can students appeal academic probation?")
    assert not RAGPipeline._is_safety_concern("What GPA do I need to keep my FAFSA aid?")


def test_looks_conversational_for_short_non_questions():
    assert RAGPipeline._looks_conversational("Ok")
    assert RAGPipeline._looks_conversational("thanks so much")
    assert RAGPipeline._looks_conversational("")


def test_looks_conversational_false_for_real_questions():
    assert not RAGPipeline._looks_conversational("What are advising office hours?")
    assert not RAGPipeline._looks_conversational("What about for graduate students")
