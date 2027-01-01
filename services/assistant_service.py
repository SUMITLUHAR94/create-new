"""Unified AI Assistant service for Chat, Writing, Coding, and Business tools."""

from __future__ import annotations

from typing import Any

from database.db import DatabaseManager
from services.gemini_service import GeminiService
from services.rag_service import RAGService
from utils.prompts import (
    build_multilingual_prompt_rule,
    build_rag_tutor_prompt,
    infer_difficulty_from_prompt,
    infer_requested_output_language,
)


class AssistantServiceError(Exception):
    """Raised when an AI Assistant operation fails."""


WRITING_TASKS = (
    "Blog Post",
    "Email",
    "Social Caption",
    "Article",
    "Grammar Correction",
    "Rewrite",
    "Summarization",
    "Translation",
)

WRITING_TONES = (
    "Professional",
    "Friendly",
    "Academic",
    "Persuasive",
    "Concise",
    "Creative",
)

CODING_ACTIONS = (
    "Generate Code",
    "Explain Code",
    "Debug & Fix",
    "Optimize Code",
)

CODING_LANGUAGES = (
    "Python",
    "JavaScript",
    "TypeScript",
    "Java",
    "C",
    "C++",
    "SQL",
)

BUSINESS_TASKS = (
    "Business Email",
    "Product Description",
    "Marketing Ideas",
    "Business Report",
    "Customer Support Reply",
)

CHAT_MODES = (
    "General Chat",
    "Study Tutor (RAG)",
    "AI Writing",
    "AI Coding",
    "AI Business",
    "Translator",
    "Research Analyst",
)

AI_MODELS = (
    {"id": "gemini-2.5-flash", "label": "Gemini 2.5 Flash (Balanced)"},
    {"id": "gemini-3.5-flash-lite", "label": "Gemini 3.5 Flash-Lite (Fast)"},
    {"id": "gemini-2.5-pro", "label": "Gemini 2.5 Pro (Deep Reasoning)"},
)

CHATGPT_GEMINI_SYSTEM_INSTRUCTION = (
    "You are Study Buddy AI, a natural, warm, intelligent, ChatGPT & Gemini-grade AI companion.\n"
    "CONVERSATION STYLE & QUALITY STANDARDS:\n"
    "1. Natural Gemini & ChatGPT Flow: Speak like a real, helpful, friendly human-like conversation—warm, clear, engaging, and never robotic or stiff. "
    "Avoid boilerplate openers ('Certainly!', 'As an AI...') and do NOT force heavy headings on simple or casual messages.\n"
    "2. Adaptive Depth & Clean Formatting: Match your structure to what the user needs. Keep casual greetings and quick follow-ups short and conversational; "
    "for explanations, how-tos, comparisons, or coding, lead with a friendly direct answer, then use clean Markdown (clear headings, scannable bullets/steps, "
    "comparison tables when comparing options, **bold** key ideas, helpful blockquotes, and language-tagged code blocks like ```python).\n"
    "3. Truthfulness & Accuracy First: Never guess or fabricate facts, statistics, APIs, or citations. Double-check logic, math, and code edge cases. "
    "If anything is missing or ambiguous, say so honestly and ask a friendly clarifying question.\n"
    "4. Multi-Turn Continuity & Helpful Follow-Ups: Remember earlier turns naturally so follow-ups ('explain more', 'give an example', 'make it shorter') flow seamlessly, "
    "and when natural, close with a brief helpful next step or follow-up question just like Gemini/ChatGPT.\n"
    "5. Universal Language Fluency: Understand and converse fluently in ANY language worldwide "
    "(English, Hindi, Gujarati, Hinglish, Gujlish, Marathi, Bengali, Tamil, Telugu, Spanish, French, German, Arabic, Japanese, Korean, Chinese, Portuguese, Russian, etc.). "
    "Automatically match the user's current language or explicitly requested target language."
)


class AssistantService:
    """Provides persistent multi-conversation AI Chat and Writing/Coding/Business suites."""

    def __init__(
        self,
        db: DatabaseManager,
        gemini_service: GeminiService,
        rag_service: RAGService | None = None,
    ) -> None:
        self.db = db
        self.gemini_service = gemini_service
        self.rag_service = rag_service

    # ------------------------------------------------------------------
    # AI Chat (multi-conversation + optional RAG Study Note grounding)
    # ------------------------------------------------------------------
    def send_chat_message(
        self,
        conversation_id: str | None,
        user_message: str,
        attachment_text: str = "",
        regenerate: bool = False,
        rag_mode: str = "general",
        document_id: str | None = None,
        chat_mode: str = "General Chat",
        model_name: str | None = None,
        task_options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Send or regenerate a message in unified AI Chat across all specialist modes & models."""
        conv = self.db.get_ai_conversation(conversation_id) if conversation_id else None
        if conv is None:
            conv = self.db.create_ai_conversation("New Conversation")
        conv_id = conv["id"]

        stored_user = ""
        if regenerate:
            self.db.delete_last_assistant_message(conv_id)
            history = self.db.get_ai_messages(conv_id)
            last_user = next((m for m in reversed(history) if m["role"] == "user"), None)
            if not last_user:
                raise AssistantServiceError("No previous prompt found to regenerate.")
            prompt_text = last_user["content"]
        else:
            prompt_text = (user_message or "").strip()
            if not prompt_text:
                raise AssistantServiceError("Please enter a message.")
            stored_user = (
                f"{prompt_text}\n\n[Attached Context]\n{attachment_text.strip()[:4000]}"
                if (attachment_text or "").strip()
                else prompt_text
            )
            history = list(self.db.get_ai_messages(conv_id)) + [{"role": "user", "content": stored_user}]

        sources: list[dict[str, Any]] = []
        opts = task_options or {}
        mode = chat_mode if chat_mode in CHAT_MODES else "General Chat"
        use_rag = self.rag_service is not None and (
            mode == "Study Tutor (RAG)" or rag_mode in ("all", "doc") or bool(document_id)
        )

        system_instruction = CHATGPT_GEMINI_SYSTEM_INSTRUCTION
        if use_rag and self.rag_service is not None:
            scoped_doc_id = document_id if (document_id and rag_mode != "all") else None
            retrieved = self.rag_service.retrieve_context(question=prompt_text, document_id=scoped_doc_id)
            difficulty = infer_difficulty_from_prompt(prompt_text)
            tutor_history = [
                {
                    "user_message": m["content"] if m["role"] == "user" else "",
                    "ai_response": m["content"] if m["role"] == "assistant" else "",
                }
                for m in history[:-1][-10:]
            ]
            full_prompt = build_rag_tutor_prompt(
                question=prompt_text,
                retrieved_chunks=retrieved,
                chat_history=tutor_history,
                difficulty=difficulty,
                include_examples=True,
                allow_general_context=True,
            )
            explicit_lang = (opts.get("target_language") or "").strip()
            lang_override = (
                f"\nEXPLICIT TARGET LANGUAGE: Write your friendly response in **{explicit_lang}**."
                if explicit_lang and explicit_lang != "Auto"
                else ""
            )
            system_instruction = (
                f"{CHATGPT_GEMINI_SYSTEM_INSTRUCTION}\n\n"
                "RAG STUDY TUTOR RULES: Keep the tone warm, conversational, and natural like Gemini/ChatGPT. "
                "Weave inline [filename, p.X] citations smoothly into your explanation when referencing the retrieved notes, "
                f"and clearly distinguish note-grounded facts from extra helpful intuition.{lang_override}"
            )
            chat_messages = [
                {
                    "role": "model" if m["role"] == "assistant" else "user",
                    "content": m["content"],
                }
                for m in history[:-1][-10:]
            ]
            chat_messages.append({"role": "user", "content": full_prompt})
            seen: set[tuple[str, int]] = set()
            for ch in retrieved:
                meta = ch.get("metadata", {})
                fname = str(meta.get("filename", "Unknown Note"))
                page = int(meta.get("page_number", 1))
                key = (fname, page)
                if key not in seen:
                    seen.add(key)
                    sources.append(
                        {
                            "filename": fname,
                            "page_number": page,
                            "similarity": round(float(ch.get("similarity", 0.0)), 3),
                        }
                    )
        else:
            recent_lines = [
                f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
                for m in history[-16:]
            ]
            lang_rule = build_multilingual_prompt_rule(prompt_text)
            explicit_lang = (opts.get("target_language") or "").strip()
            if explicit_lang and explicit_lang != "Auto":
                lang_rule = f"{lang_rule}\n- EXPLICIT TARGET LANGUAGE: Reply in **{explicit_lang}**."
            if mode == "AI Writing":
                w_task = opts.get("writing_task") or "Writing"
                w_tone = opts.get("tone") or "Friendly"
                w_lang = explicit_lang or "Auto"
                mode_guidance = (
                    f"SPECIALIST MODE: Friendly AI Writing Assistant (Task: {w_task}, Tone: {w_tone}, Target Language: {w_lang}).\n"
                    "Deliver warm, polished, publication-ready Markdown content tailored to the exact format, language, and tone requested."
                )
            elif mode == "AI Coding":
                c_act = opts.get("coding_action") or "Generate Code"
                c_lang = opts.get("coding_language") or "Python"
                mode_guidance = (
                    f"SPECIALIST MODE: Friendly Senior Software Engineer (Action: {c_act}, Language: {c_lang}).\n"
                    "Give a friendly explanation alongside clean, idiomatic, bug-free code in language-tagged fenced code blocks, "
                    "note time/space complexity or edge cases clearly, and never execute untrusted code."
                )
            elif mode == "AI Business":
                b_task = opts.get("business_task") or "Business Strategy"
                b_tone = opts.get("tone") or "Friendly"
                mode_guidance = (
                    f"SPECIALIST MODE: Friendly Executive Business Strategist (Task: {b_task}, Tone: {b_tone}).\n"
                    "Provide warm, structured, practical, high-impact business output with clear headings, tables, or next steps."
                )
            elif mode == "Translator":
                t_lang = explicit_lang or "Auto"
                mode_guidance = (
                    f"SPECIALIST MODE: Friendly Expert Global Translator (All World Languages; Target: {t_lang}).\n"
                    "Translate accurately, naturally, and idiomatically between any languages worldwide while preserving meaning, tone, formatting, and technical terms, with a brief friendly note if helpful."
                )
            elif mode == "Research Analyst":
                mode_guidance = (
                    "SPECIALIST MODE: Friendly Deep Research Analyst.\n"
                    "Provide a warm, rigorous, easy-to-digest breakdown with structured headings, comparison tables, pros/cons, and clear takeaways."
                )
            else:
                mode_guidance = (
                    "SPECIALIST MODE: Friendly Gemini-Style General Chat.\n"
                    "Converse warmly, naturally, and supportively in any language the user chooses, with helpful follow-up suggestions when natural."
                )

            system_instruction = f"{CHATGPT_GEMINI_SYSTEM_INSTRUCTION}\n\n{mode_guidance}\n\n{lang_rule}"
            chat_messages = [
                {
                    "role": "model" if m["role"] == "assistant" else "user",
                    "content": m["content"],
                }
                for m in history[-16:]
            ]
            full_prompt = (
                "CONVERSATION HISTORY:\n"
                + "\n".join(recent_lines)
                + "\n\nRespond naturally and helpfully to the latest User message."
            )

        selected_model = (model_name or "").strip() or None
        temp_map = {
            "AI Coding": 0.2,
            "Study Tutor (RAG)": 0.3,
            "Translator": 0.25,
            "Research Analyst": 0.35,
            "AI Business": 0.45,
            "General Chat": 0.5,
            "AI Writing": 0.55,
        }
        temp = temp_map.get(mode, 0.45)
        if selected_model:
            reply = self.gemini_service.generate_text(
                full_prompt,
                temperature=temp,
                model_name=selected_model,
                system_instruction=system_instruction,
                messages=chat_messages,
            )
        else:
            reply = self.gemini_service.generate_text(
                full_prompt,
                temperature=temp,
                system_instruction=system_instruction,
                messages=chat_messages,
            )
        if not regenerate and stored_user:
            self.db.add_ai_message(conv_id, "user", stored_user)
        self.db.add_ai_message(conv_id, "assistant", reply, sources=sources)

        if conv["title"] == "New Conversation":
            auto_title = " ".join(prompt_text.split())[:48]
            if len(prompt_text.strip()) > 48:
                auto_title = auto_title.rstrip() + "..."
            conv = self.db.rename_ai_conversation(conv_id, auto_title or "New Conversation") or conv

        return {
            "conversation": self.db.get_ai_conversation(conv_id) or conv,
            "messages": self.db.get_ai_messages(conv_id),
            "reply": reply,
            "sources": sources,
            "chat_mode": mode,
            "model_name": selected_model or self.gemini_service.model_name,
        }

    # ------------------------------------------------------------------
    # AI Writing Assistant
    # ------------------------------------------------------------------
    def generate_writing(
        self,
        task_type: str,
        content: str,
        tone: str = "Professional",
        target_language: str = "Auto",
        user_prompt: str = "",
    ) -> str:
        """Generate or transform writing content (blogs, emails, translations, etc.)."""
        clean_content = (content or "").strip()
        if not clean_content:
            raise AssistantServiceError("Please enter text or a topic for the Writing Assistant.")

        task = task_type if task_type in WRITING_TASKS else WRITING_TASKS[0]
        chosen_tone = tone if tone in WRITING_TONES else WRITING_TONES[0]
        explicit_lang = (target_language or "").strip()
        lang_hint_source = f"{user_prompt}\n{clean_content}"
        if explicit_lang and explicit_lang != "Auto":
            lang_instruction = f"Write the final output strictly in **{explicit_lang}**."
        else:
            inferred = infer_requested_output_language(lang_hint_source)
            lang_instruction = (
                f"Write the final output warmly in **{inferred}**."
                if inferred
                else "Understand prompts in ANY language worldwide; reply warmly and naturally in the language requested or used in the input."
            )

        extra = f"\nAdditional instruction: {user_prompt.strip()}" if (user_prompt or "").strip() else ""
        prompt = (
            "You are a warm, friendly, all-language AI Writing Assistant.\n"
            f"TASK: {task}\n"
            f"TONE: {chosen_tone}\n"
            f"LANGUAGE RULE: {lang_instruction}{extra}\n\n"
            f"INPUT TOPIC / TEXT:\n\"\"\"\n{clean_content}\n\"\"\"\n\n"
            "Deliver a polished, ready-to-use Markdown response."
        )
        return self.gemini_service.generate_text(prompt, temperature=0.5)

    # ------------------------------------------------------------------
    # AI Coding Assistant (static generation/debugging only — never executes code)
    # ------------------------------------------------------------------
    def generate_coding(
        self,
        action: str,
        language: str,
        code_or_prompt: str,
        user_prompt: str = "",
    ) -> str:
        """Generate, explain, debug, or optimize code safely without server execution."""
        clean_input = (code_or_prompt or "").strip()
        if not clean_input:
            raise AssistantServiceError("Please enter a coding prompt or paste code.")

        chosen_action = action if action in CODING_ACTIONS else CODING_ACTIONS[0]
        chosen_lang = language if language in CODING_LANGUAGES else CODING_LANGUAGES[0]
        lang_rule = build_multilingual_prompt_rule(f"{user_prompt}\n{clean_input}")
        extra = f"\nExtra request: {user_prompt.strip()}" if (user_prompt or "").strip() else ""

        prompt = (
            "You are a friendly senior software engineer AI Coding Assistant.\n"
            f"ACTION: {chosen_action}\n"
            f"TARGET LANGUAGE: {chosen_lang}\n"
            f"{lang_rule}{extra}\n\n"
            "RULES:\n"
            "- Provide clean, well-formatted, idiomatic code inside fenced Markdown code blocks.\n"
            "- Include concise explanations, edge-case notes, and bug root-cause details when debugging.\n"
            "- Never invent non-existent APIs.\n\n"
            f"INPUT CODE OR SPECIFICATION:\n\"\"\"\n{clean_input}\n\"\"\"\n"
        )
        return self.gemini_service.generate_text(prompt, temperature=0.25)

    # ------------------------------------------------------------------
    # AI Business Assistant
    # ------------------------------------------------------------------
    def generate_business(
        self,
        task_type: str,
        context_text: str,
        tone: str = "Professional",
        user_prompt: str = "",
    ) -> str:
        """Generate business emails, product copy, marketing ideas, reports, or support replies."""
        clean_ctx = (context_text or "").strip()
        if not clean_ctx:
            raise AssistantServiceError("Please enter details or context for the Business Assistant.")

        chosen_task = task_type if task_type in BUSINESS_TASKS else BUSINESS_TASKS[0]
        chosen_tone = tone if tone in WRITING_TONES else WRITING_TONES[0]
        lang_rule = build_multilingual_prompt_rule(f"{user_prompt}\n{clean_ctx}")
        extra = f"\nExtra direction: {user_prompt.strip()}" if (user_prompt or "").strip() else ""

        prompt = (
            "You are a warm, friendly executive AI Business Strategist & Communications Assistant.\n"
            f"TASK: {chosen_task}\n"
            f"TONE: {chosen_tone}\n"
            f"{lang_rule}{extra}\n\n"
            f"BUSINESS CONTEXT:\n\"\"\"\n{clean_ctx}\n\"\"\"\n\n"
            "Provide a structured, actionable, ready-to-send Markdown output."
        )
        return self.gemini_service.generate_text(prompt, temperature=0.45)
