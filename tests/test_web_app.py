"""End-to-end API & HTML/CSS/JS/Bootstrap frontend tests for Study Buddy."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from starlette.testclient import TestClient

from app import ServiceContainer, create_app
from database.db import DatabaseManager
from services.analytics_service import AnalyticsService
from services.chroma_service import ChromaService
from services.document_service import DocumentService
from services.quiz_service import QuizService
from services.rag_service import RAGService
from services.summary_service import SummaryService


def _make_test_client(tmp_path: Path) -> tuple[TestClient, MagicMock]:
    db = DatabaseManager(tmp_path / "web_test.db")
    embed_svc = MagicMock()
    embed_svc.embed_texts.side_effect = lambda texts: [[0.9, 0.1, 0.0] for _ in texts]
    embed_svc.embed_query.return_value = [0.9, 0.1, 0.0]

    chroma_svc = ChromaService(
        persist_directory=tmp_path / "chroma_web",
        collection_name="test_web_notes",
    )
    doc_svc = DocumentService(
        db=db,
        embedding_service=embed_svc,
        chroma_service=chroma_svc,
        upload_dir=tmp_path / "uploads",
    )
    analytics_svc = AnalyticsService(db=db)

    gemini_svc = MagicMock()
    gemini_svc.is_configured.return_value = True
    gemini_svc.model_name = "gemini-2.5-flash"
    gemini_svc.generate_text.return_value = "### Summary\n- Key concept covered in notes."
    gemini_svc.test_connection.return_value = (True, "Connected successfully.")

    def _fake_json(prompt: str, temperature: float = 0.2) -> str:
        if "flashcards" in prompt.lower():
            return json.dumps(
                [{"front": "What is L2?", "back": "Ridge penalty", "topic": "ML"}]
            )
        return json.dumps(
            [
                {
                    "question": "What does L2 regularization penalize?",
                    "options": {
                        "A": "Large weights",
                        "B": "Zero bias",
                        "C": "Learning rate",
                        "D": "Batch size",
                    },
                    "correct_answer": "A",
                    "explanation": "L2 penalizes squared weight magnitudes.",
                    "difficulty": "Medium",
                }
            ]
        )

    gemini_svc.generate_json.side_effect = _fake_json

    voice_svc = MagicMock()
    voice_svc.synthesize_wav.return_value = (b"RIFF\x24\x00\x00\x00WAVEfmt ", "en-IN", "sarvam")

    services = ServiceContainer(
        db=db,
        embedding_service=embed_svc,
        chroma_service=chroma_svc,
        document_service=doc_svc,
        analytics_service=analytics_svc,
        gemini_service=gemini_svc,
        summary_service=SummaryService(document_service=doc_svc, gemini_service=gemini_svc),
        quiz_service=QuizService(db=db, document_service=doc_svc, gemini_service=gemini_svc),
        rag_service=RAGService(
            db=db,
            embedding_service=embed_svc,
            chroma_service=chroma_svc,
            gemini_service=gemini_svc,
        ),
        voice_service=voice_svc,
    )
    return TestClient(create_app(services=services)), gemini_svc


def test_serves_bootstrap_single_file_study_html(tmp_path: Path):
    from html.parser import HTMLParser

    client, _ = _make_test_client(tmp_path)

    home = client.get("/")
    assert home.status_code == 200
    assert "no-store" in home.headers.get("cache-control", "")
    alias = client.get("/study.html")
    assert alias.status_code == 200
    assert home.text == alias.text

    assert "bootstrap@5.3.3" in home.text
    assert "<style>" in home.text and "</style>" in home.text
    assert "<script>" in home.text and "</script>" in home.text
    assert "/static/css/" not in home.text
    assert "/static/js/" not in home.text
    assert '[data-bs-theme="dark"]' in home.text
    assert "/api/bootstrap" in home.text
    assert 'data-view="Study Studio"' in home.text
    assert 'id="uiScaleGroup"' not in home.text
    assert 'data-scale=' not in home.text
    assert 'clamp(' in home.text
    assert 'id="commandModal"' in home.text
    assert 'id="desktopDifficultyGroup"' not in home.text
    assert 'id="mobileDifficultyGroup"' not in home.text
    assert 'id="settingsDiffSelect"' not in home.text
    for removed_id in (
        "settingsApiStatusLine",
        "settingsModelInput",
        "settingsPersistEnv",
        "saveModelBtn",
        "testGeminiBtn",
        "settingsAppInfo",
        "settingsTopKRange",
        "settingsIncExamples",
        "settingsAllowGeneral",
        "settingsClearChatBtn",
        "settingsChunkCount",
        "settingsDocList",
        "settingsThemeSelect",
    ):
        assert f'id="{removed_id}"' not in home.text
    assert 'id="settingsThemeGroup"' in home.text
    assert 'id="settingsScaleGroup"' not in home.text
    assert 'id="saveSettingsBtn"' in home.text
    assert 'id="resetSettingsBtn"' in home.text
    assert "<title>Study Buddy AI</title>" in home.text
    assert "Study Buddy AI" in home.text
    assert "Study Bhooot" not in home.text
    assert "Studdy Bosss" not in home.text
    assert "Your Hard Time Partner" not in home.text
    assert 'id="sdaSplashOverlay"' in home.text
    assert 'id="menuDrawerBtn"' in home.text
    assert 'id="desktopSidebar"' not in home.text
    assert 'id="topRightLogoBtn"' not in home.text
    assert 'id="topRightLogoImg"' not in home.text
    assert 'id="mobileBarLogo"' in home.text
    assert 'id="mobileDrawerLogo"' in home.text
    assert "🎓" not in home.text
    assert "data:image/webp;base64," in home.text
    assert 'id="kpiTotalDocs"' not in home.text
    assert 'id="kpiTotalQuizzes"' not in home.text
    assert "Indexed in ChromaDB" not in home.text
    assert "Saved in SQLite" not in home.text
    assert 'id="kpiAvgScore"' in home.text
    assert 'id="kpiProgress"' in home.text
    assert "#b91c1c" in home.text
    assert "#d97706" in home.text
    assert "#6366f1" not in home.text.lower()
    assert 'id="summaryCustomPrompt"' in home.text
    assert "sets style, depth" not in home.text
    assert "ગુજરાતીમાં સરળ સારાંશ" not in home.text
    assert 'id="summaryStylePills"' not in home.text
    assert 'data-sum-style' not in home.text
    assert ">Summary Style<" not in home.text
    assert ">Additional Study Sections<" not in home.text
    for removed_sum_id in (
        "sumIncDefs",
        "sumIncConcepts",
        "sumIncKeywords",
        "sumIncExam",
        "sumIncChapters",
        "sumExportPdfOpt",
    ):
        assert f'id="{removed_sum_id}"' not in home.text
    assert "250 MB" in home.text
    assert 'id="downloadSummaryBtn"' in home.text
    assert home.text.count('id="downloadSummaryPdfBtn"') == 1
    assert 'id="summaryLoadingCard"' in home.text
    assert "sb-gemini-sparkle" not in home.text
    assert "sb-gemini-bar" not in home.text
    assert "Gemini is generating" not in home.text
    assert "sb-buddy-loader-card" in home.text
    assert "sb-buddy-orb" in home.text
    assert "sb-buddy-bar" in home.text
    assert "sb-buddy-dots" in home.text
    assert 'id="quizLoadingCard"' in home.text
    assert 'id="voiceSummaryBtn"' in home.text
    assert 'id="quizQuestionVoiceBtn"' in home.text
    assert "quiz-review-voice-btn" in home.text
    assert "chat-msg-voice-btn" in home.text
    assert "studio-voice-btn" in home.text
    assert "toggleVoiceSpeech" in home.text
    assert "playVoiceAudioFallback" in home.text
    assert "/api/voice" in home.text
    assert "setSummaryLoading" in home.text
    assert "/api/summary/pdf" in home.text
    assert 'id="quizCustomPrompt"' in home.text
    assert "understands Hindi, Gujarati" not in home.text
    assert "Start a conversation in Hindi, Gujarati, or English" not in home.text
    for polish_id in (
        "studioClearChatBtn",
        "studioSearchCount",
        "studioErrorAlert",
        "summaryErrorAlert",
        "quizErrorAlert",
        "copySummaryBtn",
        "clearSelectedFilesBtn",
        "chatClearAttachBtn",
    ):
        assert f'id="{polish_id}"' in home.text
    assert 'id="chatDocSelect"' in home.text
    for removed_view in ("Ask AI Tutor", "Flashcards", "Focus Studio", "AI Writing", "AI Coding", "AI Business"):
        assert f'data-view="{removed_view}"' not in home.text
    assert 'data-view="AI Chat"' in home.text
    for new_id in (
        "chatNewConvBtn",
        "chatModeSelect",
        "chatModelSelect",
        "chatWritingTask",
        "chatCodingAction",
        "chatBusinessTask",
    ):
        assert f'id="{new_id}"' in home.text
    for removed_old_id in (
        "tutorChatThread",
        "tutorScopeSelect",
        "flashcardsArea",
        "fcBuildBtn",
        "cheatDocSelect",
        "extractCheatBtn",
        "focusStartBtn",
        "plannerAddForm",
        "writingGenerateBtn",
        "codingGenerateBtn",
        "businessGenerateBtn",
    ):
        assert f'id="{removed_old_id}"' not in home.text
    assert ".btn-primary:hover:not(:disabled)" in home.text
    assert ".btn-outline-secondary:hover:not(:disabled)" in home.text

    fav = client.get("/favicon.ico")
    assert fav.status_code == 204

    # Validate balanced HTML tags & unique element IDs inside study.html
    void_tags = {"meta", "link", "input", "br", "hr", "img"}
    stack: list[str] = []
    ids: list[str] = []

    class _StructureValidator(HTMLParser):
        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            for k, v in attrs:
                if k == "id" and v:
                    ids.append(v)
            if tag.lower() not in void_tags:
                stack.append(tag.lower())

        def handle_endtag(self, tag: str) -> None:
            t = tag.lower()
            if t in void_tags:
                return
            assert stack and stack[-1] == t, f"Mismatched closing tag </{t}>; stack={stack}"
            stack.pop()

    _StructureValidator().feed(home.text)
    assert stack == [], f"Unclosed HTML tags: {stack}"
    assert len(ids) == len(set(ids)), "Duplicate DOM id attributes found in study.html"


def test_full_api_workflow_upload_summary_quiz_tutor_flashcards_settings(tmp_path: Path):
    client, _ = _make_test_client(tmp_path)

    boot = client.get("/api/bootstrap")
    assert boot.status_code == 200
    assert boot.json()["app"]["title"] == "Study Buddy AI"
    assert boot.json()["app"]["subtitle"] == "AI EdTech Tutor"
    assert boot.json()["config"]["max_upload_size_mb"] == 250
    assert boot.json()["preferences"]["gemini_configured"] is True

    # 1. Upload TXT note
    up = client.post(
        "/api/documents/upload",
        files=[("files", ("ml_notes.txt", b"L2 regularization penalizes large squared weights.", "text/plain"))],
    )
    assert up.status_code == 200
    uploaded = up.json()["uploaded"]
    assert len(uploaded) == 1
    doc_id = uploaded[0]["id"]

    # 1b. Study Studio chunks endpoint
    chunks_resp = client.get(f"/api/documents/{doc_id}/chunks")
    assert chunks_resp.status_code == 200
    assert chunks_resp.json()["pages"][0]["page_number"] == 1

    # 2. Summary with automatic prompt-driven style & Beginner inference
    summ = client.post(
        "/api/summary",
        json={
            "document_id": doc_id,
            "summary_type": "Auto",
            "difficulty": "Auto",
            "user_prompt": "Explain simply from scratch for a beginner",
        },
    )
    assert summ.status_code == 200
    assert summ.json()["adapted_difficulty"] == "Beginner"
    assert summ.json()["adapted_summary_type"] == "Medium Summary"
    assert summ.json()["filename"] == "ml_notes.txt"
    assert "Key concept" in summ.json()["content"]

    summ_bullets = client.post(
        "/api/summary",
        json={
            "document_id": doc_id,
            "summary_type": "Auto",
            "difficulty": "Auto",
            "user_prompt": "Summarize technical edge cases in bullet points",
        },
    )
    assert summ_bullets.status_code == 200
    assert summ_bullets.json()["adapted_summary_type"] == "Bullet Point Summary"
    assert summ_bullets.json()["adapted_difficulty"] == "Advanced"

    summ_short = client.post(
        "/api/summary",
        json={
            "document_id": doc_id,
            "summary_type": "Auto",
            "difficulty": "Auto",
            "sections_mode": "Auto",
            "user_prompt": "Give a brief overview",
        },
    )
    assert summ_short.status_code == 200
    assert summ_short.json()["adapted_summary_type"] == "Short Summary"
    assert summ_short.json()["included_sections"] == ["Definitions", "Key Concepts", "Keywords", "Exam Points"]

    summ_sections = client.post(
        "/api/summary",
        json={
            "document_id": doc_id,
            "summary_type": "Auto",
            "difficulty": "Auto",
            "sections_mode": "Auto",
            "user_prompt": "Give only definitions and chapter-wise breakdown",
        },
    )
    assert summ_sections.status_code == 200
    assert summ_sections.json()["included_sections"] == ["Definitions", "Chapter-wise"]
    assert summ_sections.json()["adapted_sections"]["include_definitions"] is True
    assert summ_sections.json()["adapted_sections"]["include_chapter_wise"] is True
    assert summ_sections.json()["adapted_sections"]["include_keywords"] is False

    # 2b. Summary PDF export endpoint
    pdf_resp = client.post(
        "/api/summary/pdf",
        json={
            "content": summ.json()["content"],
            "document_name": summ.json()["filename"],
            "summary_type": summ.json()["summary_type"],
            "difficulty": summ.json()["adapted_difficulty"],
        },
    )
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers.get("content-type") == "application/pdf"
    assert "ml_notes_summary.pdf" in pdf_resp.headers.get("content-disposition", "")
    assert pdf_resp.content.startswith(b"%PDF-1.4")

    empty_pdf = client.post("/api/summary/pdf", json={"content": "   "})
    assert empty_pdf.status_code == 400

    # 3. Quiz generate + submit + performance
    q_gen = client.post(
        "/api/quiz/generate",
        json={"document_id": doc_id, "quiz_difficulty": "Medium", "num_questions": 1},
    )
    assert q_gen.status_code == 200
    quiz = q_gen.json()

    q_sub = client.post(
        "/api/quiz/submit",
        json={
            "quiz_id": quiz["quiz_id"],
            "questions": [{**quiz["questions"][0], "correct_answer": "B"}],
            "user_answers": {"0": "A"},
        },
    )
    assert q_sub.status_code == 200
    assert q_sub.json()["score_percentage"] == 100.0
    assert q_sub.json()["review"][0]["correct_answer"] == "A"
    result_id = q_sub.json()["result_id"]

    perf = client.get("/api/performance")
    assert perf.status_code == 200
    assert perf.json()["summary"]["total_quizzes"] == 1

    detail = client.get(f"/api/performance/{result_id}")
    assert detail.status_code == 200
    assert len(detail.json()["questions"]) == 1

    # 4. AI Tutor ask with Advanced prompt inference + history + clear
    tutor = client.post(
        "/api/tutor/ask",
        json={"question": "Give a rigorous mathematical derivation and edge cases of L2", "document_id": doc_id},
    )
    assert tutor.status_code == 200
    assert tutor.json()["adapted_difficulty"] == "Advanced"
    assert len(tutor.json()["sources"]) >= 1

    hist = client.get("/api/tutor/history")
    assert hist.status_code == 200
    assert len(hist.json()["history"]) == 1

    clr = client.delete("/api/tutor/history")
    assert clr.status_code == 200
    assert clr.json()["cleared"] == 1

    # 5. Flashcards & Cheat Sheet
    fc = client.post("/api/flashcards/generate", json={"document_id": doc_id, "card_count": 5})
    assert fc.status_code == 200
    assert fc.json()["cards"][0]["front"] == "What is L2?"

    cheat = client.post("/api/focus/cheatsheet", json={"document_id": doc_id})
    assert cheat.status_code == 200
    assert "Summary" in cheat.json()["content"]

    # 6. Settings save & theme + scaling toggle
    saved = client.post(
        "/api/settings",
        json={"theme": "Dark", "ui_scale": "large", "default_difficulty": "Advanced"},
    )
    assert saved.status_code == 200
    assert saved.json()["preferences"]["theme"] == "Dark"
    assert saved.json()["preferences"]["ui_scale"] == "large"
    assert saved.json()["preferences"]["default_difficulty"] == "Advanced"

    # 7. Delete document
    deleted = client.delete(f"/api/documents/{doc_id}")
    assert deleted.status_code == 200
    assert deleted.json()["documents"] == []


def test_infer_difficulty_from_prompt():
    from utils.prompts import infer_difficulty_from_prompt

    assert infer_difficulty_from_prompt("Explain simply like I'm new to this") == "Beginner"
    assert infer_difficulty_from_prompt("Give a rigorous proof and edge cases") == "Advanced"
    assert infer_difficulty_from_prompt("Summarize chapter 2") == "Intermediate"


def test_infer_summary_type_from_prompt():
    from utils.prompts import infer_summary_type_from_prompt

    assert infer_summary_type_from_prompt("Give a short quick overview") == "Short Summary"
    assert infer_summary_type_from_prompt("Summarize in bullet points cleanly") == "Bullet Point Summary"
    assert infer_summary_type_from_prompt("Prepare an exam revision sheet with pitfalls") == "Exam-Oriented Summary"
    assert infer_summary_type_from_prompt("Write a detailed in-depth breakdown") == "Detailed Summary"
    assert infer_summary_type_from_prompt("Explain chapter 2 with an example") == "Medium Summary"
    assert infer_summary_type_from_prompt("") == "Medium Summary"


def test_infer_summary_sections_from_prompt():
    from utils.prompts import infer_summary_sections_from_prompt

    assert infer_summary_sections_from_prompt("") == {
        "include_definitions": True,
        "include_key_concepts": True,
        "include_keywords": True,
        "include_exam_points": True,
        "include_chapter_wise": False,
    }
    assert infer_summary_sections_from_prompt("Explain chapter-wise for quick study")["include_chapter_wise"] is True
    assert infer_summary_sections_from_prompt("Give only definitions and keywords") == {
        "include_definitions": True,
        "include_key_concepts": False,
        "include_keywords": True,
        "include_exam_points": False,
        "include_chapter_wise": False,
    }
    assert infer_summary_sections_from_prompt("Summarize without keywords or exam points") == {
        "include_definitions": True,
        "include_key_concepts": True,
        "include_keywords": False,
        "include_exam_points": False,
        "include_chapter_wise": False,
    }


def test_summary_pdf_exporter_multipage_parses_cleanly():
    import io
    from pypdf import PdfReader
    from utils.pdf_exporter import build_summary_pdf

    long_md = "# Neural Networks Summary\n\n## Core Concepts\n" + "\n".join(
        f"- **Concept {i}**: Backpropagation computes gradients cleanly across layer {i} (weight update — step)."
        for i in range(1, 65)
    )
    pdf_bytes = build_summary_pdf(
        content=long_md,
        document_name="deep_learning_ch1.pdf",
        summary_type="Detailed Summary",
        difficulty="Advanced",
    )
    reader = PdfReader(io.BytesIO(pdf_bytes), strict=True)
    assert len(reader.pages) >= 2
    first_text = reader.pages[0].extract_text()
    last_text = reader.pages[-1].extract_text()
    assert "Study Buddy AI - Summary" in first_text
    assert "Neural Networks Summary" in first_text
    assert "Concept 1:" in first_text
    assert f"Page {len(reader.pages)} of {len(reader.pages)}" in last_text


def test_summary_prompt_matches_uploaded_pdf_language_and_unicode_pdf_export():
    import io
    from pypdf import PdfReader
    from utils.pdf_exporter import build_summary_pdf
    from utils.prompts import build_summary_prompt, detect_document_language_hint

    hindi_notes = "ऑपरेटिंग सिस्टम कंप्यूटर हार्डवेयर और उपयोगकर्ता के बीच एक इंटरफेस है। मेमोरी प्रबंधन मुख्य कार्य है।"
    guj_notes = "ઓપરેટિંગ સિસ્ટમ કમ્પ્યુટર હાર્ડવેર અને વપરાશકર્તા વચ્ચેનો સેતુ છે."
    assert detect_document_language_hint(hindi_notes) == "Devanagari (Hindi / Marathi)"
    assert detect_document_language_hint(guj_notes) == "Gujarati"
    assert detect_document_language_hint("Virtual memory uses paging.") == ""

    prompt = build_summary_prompt(
        document_name="os_hindi.pdf",
        notes_content=hindi_notes,
        summary_type="Medium Summary",
        difficulty="Intermediate",
    )
    assert "LANGUAGE RULE" in prompt
    assert "Devanagari (Hindi / Marathi)" in prompt
    assert "Respond in THAT EXACT SAME LANGUAGE" in prompt

    unicode_pdf = build_summary_pdf(
        content="# सारांश\n\n- **मुख्य बिंदु**: ऑपरेटिंग सिस्टम मेमोरी और प्रोसेस का प्रबंधन करता है।",
        document_name="os_hindi.pdf",
        summary_type="Medium Summary",
        difficulty="Intermediate",
    )
    assert unicode_pdf.startswith(b"%PDF-")
    reader = PdfReader(io.BytesIO(unicode_pdf), strict=True)
    assert len(reader.pages) >= 1


def test_voice_api_and_sarvam_tts_service(tmp_path: Path, monkeypatch):
    import base64
    import pytest
    from unittest.mock import MagicMock
    from services.voice_service import VoiceService, VoiceServiceError, detect_tts_language_code

    client, _ = _make_test_client(tmp_path)
    ok = client.post("/api/voice", json={"text": "Hello Study Bhooot", "language": "en-IN"})
    assert ok.status_code == 200
    assert ok.headers.get("content-type") == "audio/wav"
    assert ok.headers.get("x-voice-provider") == "sarvam"
    assert ok.content.startswith(b"RIFF")

    bad = client.post("/api/voice", json={"text": "   "})
    assert bad.status_code == 400

    assert detect_tts_language_code("નમસ્તે સ્ટડી ભૂત") == "gu-IN"
    assert detect_tts_language_code("नमस्ते स्टडी भूत") == "hi-IN"
    assert detect_tts_language_code("Welcome to Study Bhooot") == "en-IN"

    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_wav = b"RIFF\x24\x00\x00\x00WAVEfmt "
    fake_resp.json.return_value = {"audios": [base64.b64encode(fake_wav).decode("ascii")]}

    captured: dict = {}

    def _fake_post(url, headers=None, json=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return fake_resp

    monkeypatch.setattr("services.voice_service.httpx.post", _fake_post)

    sarvam_svc = VoiceService(api_key="test_sarvam_key", model_name="bulbul:v3", speaker="shubh")
    wav, lang, provider = sarvam_svc.synthesize_wav("તમારો અભ્યાસ સારો રહે")
    assert wav == fake_wav
    assert lang == "gu-IN"
    assert provider == "sarvam"
    assert captured["url"] == "https://api.sarvam.ai/text-to-speech"
    assert captured["headers"]["api-subscription-key"] == "test_sarvam_key"
    assert captured["json"]["target_language_code"] == "gu-IN"
    assert captured["json"]["model"] == "bulbul:v3"
    assert captured["json"]["speaker"] == "shubh"

    no_key_svc = VoiceService(api_key="")
    with pytest.raises(VoiceServiceError):
        no_key_svc.synthesize_wav("   ")
    with pytest.raises(VoiceServiceError, match="SARVAM_API_KEY"):
        no_key_svc.synthesize_wav("નમસ્તે")


def test_multilingual_prompt_understanding_hindi_gujarati_english():
    from utils.prompts import (
        build_rag_tutor_prompt,
        build_summary_prompt,
        infer_difficulty_from_prompt,
        infer_requested_output_language,
        infer_summary_sections_from_prompt,
        infer_summary_type_from_prompt,
    )

    assert infer_difficulty_from_prompt("सरल भाषा में समझाओ") == "Beginner"
    assert infer_difficulty_from_prompt("સરળ શબ્દોમાં સમજાવો") == "Beginner"
    assert infer_difficulty_from_prompt("કઠિન અને ઊંડાણપૂર્વક સમજાવો") == "Advanced"
    assert infer_summary_type_from_prompt("ટૂંકો સારાંશ આપો") == "Short Summary"
    assert infer_summary_type_from_prompt("मुख्य बिंदु बुलेट में लिखें") == "Bullet Point Summary"
    assert infer_summary_type_from_prompt("પરીક્ષા માટે મહત્વના પ્રશ્નો") == "Exam-Oriented Summary"
    assert infer_summary_type_from_prompt("વિગતવાર આખું સમજાવો") == "Detailed Summary"

    sec_gu = infer_summary_sections_from_prompt("માત્ર વ્યાખ્યા અને મુખ્ય શબ્દો")
    assert sec_gu == {
        "include_definitions": True,
        "include_key_concepts": False,
        "include_keywords": True,
        "include_exam_points": False,
        "include_chapter_wise": False,
    }
    sec_hi = infer_summary_sections_from_prompt("प्रकरण अनुसार सारांश, कीवर्ड के बिना")
    assert sec_hi["include_chapter_wise"] is True
    assert sec_hi["include_keywords"] is False

    assert infer_requested_output_language("આ નોટ્સ સમજાવો") == "Gujarati"
    assert infer_requested_output_language("हिंदी में समझाओ") == "Hindi"
    assert infer_requested_output_language("Explain in Gujarati cleanly") == "Gujarati"
    assert infer_requested_output_language("Explain in Spanish please") == "Spanish"
    assert infer_requested_output_language("こんにちは、簡単に説明して") == "Japanese"
    assert infer_requested_output_language("اشرح هذا باختصار") == "Arabic / Urdu"
    assert infer_requested_output_language("Give a short overview") == ""

    guj_summary_prompt = build_summary_prompt(
        document_name="python.pdf",
        notes_content="Functions are reusable code blocks.",
        summary_type="Short Summary",
        difficulty="Beginner",
        user_prompt="ગુજરાતીમાં સરળ સારાંશ આપો",
    )
    assert "Gujarati" in guj_summary_prompt

    hi_tutor_prompt = build_rag_tutor_prompt(
        question="हिन्दी में इस टॉपिक को समझाओ",
        retrieved_chunks=[{"text": "Recursion calls itself.", "metadata": {"filename": "py.pdf", "page_number": 3}}],
        chat_history=[],
        difficulty="Beginner",
    )
    assert "Hindi" in hi_tutor_prompt


def test_ai_chat_writing_coding_business_endpoints(tmp_path: Path):
    client, gemini_svc = _make_test_client(tmp_path)
    gemini_svc.generate_text.return_value = "```python\ndef add(a, b):\n    return a + b\n```"

    # 1. AI Chat send, list/search, rename, regenerate, delete
    chat1 = client.post(
        "/api/chat/send",
        json={"message": "Write a Python add function", "attachment_text": "# helper file"},
    )
    assert chat1.status_code == 200
    conv_id = chat1.json()["conversation"]["id"]
    assert len(chat1.json()["messages"]) == 2

    listed = client.get("/api/chat/conversations?search=Python")
    assert listed.status_code == 200
    assert len(listed.json()["conversations"]) == 1

    renamed = client.patch(f"/api/chat/conversations/{conv_id}", json={"title": "Python Helpers"})
    assert renamed.status_code == 200
    assert renamed.json()["conversation"]["title"] == "Python Helpers"

    regen = client.post("/api/chat/send", json={"conversation_id": conv_id, "regenerate": True})
    assert regen.status_code == 200
    assert len(regen.json()["messages"]) == 2

    deleted = client.delete(f"/api/chat/conversations/{conv_id}")
    assert deleted.status_code == 200
    assert deleted.json()["conversations"] == []

    # 1b. AI Chat with RAG Study Note Grounding (integrated Ask AI Tutor)
    up = client.post(
        "/api/documents/upload",
        files=[("files", ("rag_notes.txt", b"Gradient descent minimizes the loss function.", "text/plain"))],
    )
    assert up.status_code == 200
    doc_id = up.json()["uploaded"][0]["id"]
    rag_chat = client.post(
        "/api/chat/send",
        json={
            "message": "What does gradient descent minimize?",
            "rag_mode": "doc",
            "document_id": doc_id,
        },
    )
    assert rag_chat.status_code == 200
    assert rag_chat.json()["sources"][0]["filename"] == "rag_notes.txt"
    assert rag_chat.json()["messages"][1]["sources"][0]["page_number"] == 1

    # 1c. Unified AI Chat with specialist mode + model selection
    mode_chat = client.post(
        "/api/chat/send",
        json={
            "message": "Write a Python binary search function",
            "chat_mode": "AI Coding",
            "model_name": "gemini-2.5-pro",
            "task_options": {"coding_action": "Generate Code", "coding_language": "Python"},
        },
    )
    assert mode_chat.status_code == 200
    assert mode_chat.json()["chat_mode"] == "AI Coding"
    assert mode_chat.json()["model_name"] == "gemini-2.5-pro"

    # 2. Writing Assistant
    w_ok = client.post(
        "/api/writing/generate",
        json={"task_type": "Email", "content": "Request internship certificate", "tone": "Professional"},
    )
    assert w_ok.status_code == 200
    assert "content" in w_ok.json()
    assert client.post("/api/writing/generate", json={"content": "   "}).status_code == 400

    # 3. Coding Assistant
    c_ok = client.post(
        "/api/coding/generate",
        json={"action": "Generate Code", "language": "Python", "code_or_prompt": "Binary search"},
    )
    assert c_ok.status_code == 200
    assert "def add" in c_ok.json()["content"]
    assert client.post("/api/coding/generate", json={"code_or_prompt": "   "}).status_code == 400

    # 4. Business Assistant
    b_ok = client.post(
        "/api/business/generate",
        json={"task_type": "Marketing Ideas", "context_text": "Launch Study Buddy AI for colleges"},
    )
    assert b_ok.status_code == 200
    assert "content" in b_ok.json()
    assert client.post("/api/business/generate", json={"context_text": "   "}).status_code == 400


def test_gemini_service_transient_retry_and_fallback():
    from types import SimpleNamespace
    from unittest.mock import patch
    from services.gemini_service import GeminiService

    svc = GeminiService(api_key="test-key-123456", model_name="gemini-2.5-flash")
    assert GeminiService._is_transient_error(RuntimeError("503 UNAVAILABLE"))
    assert svc._is_transient_error(RuntimeError("429 RESOURCE_EXHAUSTED"))
    assert not svc._is_transient_error(ValueError("Invalid argument"))

    calls: list[str] = []

    class _FakeModels:
        def generate_content(self, model: str, contents: str, config):
            calls.append(model)
            if len(calls) < 3:
                raise RuntimeError("503 high demand")
            return SimpleNamespace(text="Recovered OK")

    fake_client = SimpleNamespace(models=_FakeModels())
    with patch.object(svc, "_get_client", return_value=fake_client), patch("services.gemini_service.time.sleep"):
        out = svc.generate_text("Say OK")
    assert out == "Recovered OK"
    assert calls == ["gemini-2.5-flash", "gemini-2.5-flash", "gemini-3.5-flash-lite"]


def test_gemini_service_builds_multiturn_contents():
    from types import SimpleNamespace
    from unittest.mock import patch
    from services.gemini_service import GeminiService

    svc = GeminiService(api_key="test-key-123456", model_name="gemini-2.5-flash")
    captured = {}

    class _FakeModels:
        def generate_content(self, model: str, contents, config):
            captured["contents"] = contents
            captured["system_instruction"] = getattr(config, "system_instruction", None)
            return SimpleNamespace(text="Sure! Here is a friendly follow-up.")

    fake_client = SimpleNamespace(models=_FakeModels())
    msgs = [
        {"role": "user", "content": "Hi!"},
        {"role": "assistant", "content": "Hello! How can I help?"},
        {"role": "user", "content": "Explain lists in Python."},
    ]
    with patch.object(svc, "_get_client", return_value=fake_client):
        reply = svc.generate_text("fallback", system_instruction="Be conversational", messages=msgs)

    assert "friendly follow-up" in reply
    assert isinstance(captured["contents"], list)
    assert [c.role for c in captured["contents"]] == ["user", "model", "user"]
    assert captured["system_instruction"] == "Be conversational"
