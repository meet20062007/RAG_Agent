from agent_pipeline.graph import AgentPipeline


def test_pipeline_runs_without_gemini_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    pipeline = AgentPipeline()

    result = pipeline.run_pipeline(
        query="What is the company cash runway?",
        recipient="student@example.com",
        content_type="executive report",
    )

    assert "rag" in result
    assert "content" in result
    assert "email" in result
    assert result["email"]["delivery"]["status"] in {"written", "sent"}
