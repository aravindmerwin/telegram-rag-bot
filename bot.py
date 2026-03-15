"""
Telegram Mini-RAG Bot
Uses Hugging Face models for embeddings and text generation.
"""

import logging
import os
from telegram import Update
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)
from rag_engine import RAGEngine

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# ── RAG Engine (loaded once at startup) ──────────────────────────────────────
rag = RAGEngine(docs_dir="knowledge_base")

# ── Per-user conversation history (last 3 turns) ─────────────────────────────
user_history: dict[int, list[dict]] = {}

MAX_HISTORY = 3


def get_history(user_id: int) -> list[dict]:
    return user_history.get(user_id, [])


def update_history(user_id: int, role: str, content: str):
    history = user_history.setdefault(user_id, [])
    history.append({"role": role, "content": content})
    # Keep only last MAX_HISTORY exchanges (each exchange = 2 entries)
    if len(history) > MAX_HISTORY * 2:
        user_history[user_id] = history[-(MAX_HISTORY * 2):]


# ── Handlers ─────────────────────────────────────────────────────────────────

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "👋 *Welcome to the Mini-RAG Bot!*\n\n"
        "I can answer questions from my knowledge base.\n\n"
        "Commands:\n"
        "• `/ask <your question>` — Query the knowledge base\n"
        "• `/sources <your question>` — Show answer + source snippets\n"
        "• `/history` — Show your recent conversation\n"
        "• `/clear` — Clear your conversation history\n"
        "• `/help` — Show this message",
        parse_mode="Markdown",
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await start(update, context)


async def ask(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    query = " ".join(context.args).strip()

    if not query:
        await update.message.reply_text("❓ Usage: `/ask <your question>`", parse_mode="Markdown")
        return

    await update.message.reply_text("🔍 Searching knowledge base...")

    history = get_history(user_id)
    answer, sources = rag.query(query, history=history)

    update_history(user_id, "user", query)
    update_history(user_id, "assistant", answer)

    await update.message.reply_text(f"💬 *Answer:*\n{answer}", parse_mode="Markdown")


async def sources_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    query = " ".join(context.args).strip()

    if not query:
        await update.message.reply_text("❓ Usage: `/sources <your question>`", parse_mode="Markdown")
        return

    await update.message.reply_text("🔍 Searching knowledge base...")

    history = get_history(user_id)
    answer, chunks = rag.query(query, history=history, return_sources=True)

    update_history(user_id, "user", query)
    update_history(user_id, "assistant", answer)

    source_text = "\n\n".join(
        [f"📄 *{c['source']}*\n_{c['text'][:200]}..._" for c in chunks]
    )

    await update.message.reply_text(
        f"💬 *Answer:*\n{answer}\n\n---\n📚 *Sources Used:*\n{source_text}",
        parse_mode="Markdown",
    )


async def history_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    history = get_history(user_id)

    if not history:
        await update.message.reply_text("🗒️ No conversation history yet. Use `/ask` to start!")
        return

    lines = []
    for turn in history:
        icon = "🧑" if turn["role"] == "user" else "🤖"
        lines.append(f"{icon} *{turn['role'].capitalize()}:* {turn['content'][:150]}")

    await update.message.reply_text(
        "🗒️ *Your Recent History:*\n\n" + "\n\n".join(lines),
        parse_mode="Markdown",
    )


async def clear_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    user_history.pop(user_id, None)
    await update.message.reply_text("🗑️ Conversation history cleared!")


async def unknown(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "❓ Unknown command. Type /help to see available commands."
    )


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise ValueError("❌ TELEGRAM_BOT_TOKEN environment variable is not set!")

    app = ApplicationBuilder().token(token).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("ask", ask))
    app.add_handler(CommandHandler("sources", sources_command))
    app.add_handler(CommandHandler("history", history_command))
    app.add_handler(CommandHandler("clear", clear_command))
    app.add_handler(MessageHandler(filters.COMMAND, unknown))

    logger.info("🤖 Bot is running...")
    app.run_polling()


if __name__ == "__main__":
    main()
