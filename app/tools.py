import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Literal

from pydantic import BaseModel, Field, ValidationError

from app import tracker
from app.rag import is_relevant, retrieve

logger = logging.getLogger(__name__)

Status = Literal["saved", "applied", "interview", "offer", "rejected", "withdrawn"]


# 1) The arguments of every tool, as Pydantic models
class SearchArgs(BaseModel):
    question: str = Field(min_length=3, max_length=500, description="What to look for")
    document: str | None = Field(default=None, description="Title of one document to search, or null for all")


class AddArgs(BaseModel):
    company: str = Field(min_length=1, max_length=100)
    role: str = Field(min_length=1, max_length=150)
    status: Status = "applied"
    followup_in_days: int = Field(default=7, ge=0, le=90, description="Days until the follow-up")
    notes: str | None = Field(default=None, max_length=500)


class UpdateArgs(BaseModel):
    company: str = Field(min_length=1, max_length=100)
    status: Status
    role: str | None = Field(default=None, description="Only needed if the company has several roles")


class ListArgs(BaseModel):
    status: Status | None = Field(default=None, description="Only show this status, or null for all")


class FollowupArgs(BaseModel):
    days: int = Field(default=0, ge=0, le=60, description="0 means due today or overdue")


# 2) What each tool does
async def _search_documents(args: SearchArgs) -> dict:
    found = await retrieve(args.question, args.document)
    chunks = [item for item in found["fused"] if is_relevant(item)][:4]
    if not chunks:
        return {"passages": [], "note": "Nothing relevant was found in the saved documents."}
    return {"passages": [
        {"document": c["title"], "part": c["chunk_index"] + 1, "text": c["content"]}
        for c in chunks
    ]}


async def _add_application(args: AddArgs) -> dict:
    application = await asyncio.to_thread(
        tracker.add_application, args.company, args.role, args.status,
        args.followup_in_days, args.notes,
    )
    return {"application": application}


async def _update_status(args: UpdateArgs) -> dict:
    result = await asyncio.to_thread(tracker.update_status, args.company, args.status, args.role)
    return result if "error" in result else {"application": result}


async def _list_applications(args: ListArgs) -> dict:
    rows = await asyncio.to_thread(tracker.list_applications, args.status)
    return {"count": len(rows), "applications": rows}


async def _list_followups(args: FollowupArgs) -> dict:
    rows = await asyncio.to_thread(tracker.list_followups, args.days)
    return {"count": len(rows), "followups": rows}


# 3) The registry: one place that lists every tool
@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args: type[BaseModel]
    run: Callable[[Any], Awaitable[dict]]


TOOLS: dict[str, Tool] = {tool.name: tool for tool in [
    Tool("search_documents",
         "Search the user's saved documents (CV, job posts, notes) for passages that answer a question. "
         "Use this before answering any question about the user's documents.",
         SearchArgs, _search_documents),
    Tool("add_application",
         "Add a job application to the tracker, or update it if the same company and role already exist. "
         "Use only when the user says they applied for, saved, or want to track a job.",
         AddArgs, _add_application),
    Tool("update_status",
         "Change the status of an application that is already in the tracker. "
         "Use when the user says an application moved on, for example to interview, offer or rejected.",
         UpdateArgs, _update_status),
    Tool("list_applications",
         "List the applications in the tracker, newest first. Optionally filter by status.",
         ListArgs, _list_applications),
    Tool("list_followups",
         "List applications (applied or interview) whose follow-up date is today, overdue, "
         "or within the next N days.",
         FollowupArgs, _list_followups),
]}


def ollama_tools() -> list[dict]:
    """The tool list in the format Ollama expects. The schema comes from the Pydantic models."""
    return [
        {"type": "function",
         "function": {"name": t.name, "description": t.description,
                      "parameters": t.args.model_json_schema()}}
        for t in TOOLS.values()
    ]


async def run_tool(name: str, arguments: dict | None) -> dict:
    """Validate the arguments and run the tool. Always returns a dict, never raises."""
    tool = TOOLS.get(name)
    if tool is None:
        return {"error": f"Unknown tool '{name}'. Available tools: {', '.join(TOOLS)}."}
    try:
        args = tool.args.model_validate(arguments or {})
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in e['loc'])}: {e['msg']}" for e in error.errors()
        )
        return {"error": f"Invalid arguments for {name}: {problems}"}
    try:
        return await tool.run(args)
    except Exception:
        logger.exception("Tool %s failed", name)
        return {"error": f"The tool {name} failed. Do not repeat the same call."}


class LocalTools:
    """Tools that run inside this process. The agent only needs .schemas and .call()."""

    @property
    def schemas(self) -> list[dict]:
        return ollama_tools()

    async def call(self, name: str, arguments: dict) -> dict:
        return await run_tool(name, arguments)