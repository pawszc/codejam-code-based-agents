import asyncio
import json
import os
import re

from fastapi import Request, Response

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.apps.jsonrpc import A2AFastAPIApplication
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentSkill,
    Part,
    Role,
    Task,
    TaskState,
    TextPart,
)
from a2a.utils import get_message_text, new_agent_text_message


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# The Grounding pipeline only knows these three suspects, so a deterministic
# name match is enough to understand the user's reply - no LLM call needed.
KNOWN_SUSPECTS = ["Sophie Dubois", "Marcus Chen", "Viktor Petrov"]

# Words that count as a decision when the reply contains no suspect name.
YES_WORDS = {"yes", "y", "ok", "okay", "approve", "approved", "go", "all", "tak"}
NO_WORDS = {"no", "n", "cancel", "stop", "abort", "nie"}

# Quick mode skips the real investigation graph and returns a stub report.
# It lets you test the whole human-in-the-loop round trip in seconds, with no
# AI Core cost and no risk of hitting Joule's 60-second timeout.
QUICK_MODE = os.environ.get("HITL_QUICK_MODE", "true").lower() == "true"

CLARIFY_QUESTION = (
    "Which suspects should I investigate?\n\n"
    "Known suspects: **Sophie Dubois**, **Marcus Chen**, **Viktor Petrov**.\n\n"
    "Reply with one or more names, or **all**."
)

REASK_QUESTION = (
    "I did not recognize a decision.\n\n"
    "Reply **yes** to start, **no** to cancel, **all** for every suspect, "
    "or one or more suspect names (Sophie Dubois, Marcus Chen, Viktor Petrov)."
)


def approval_question(suspects: list[str]) -> str:
    names = ", ".join(f"**{s}**" for s in suspects)
    return (
        f"I am ready to investigate the art theft for: {names}.\n\n"
        "The full run calls RPT-1, the Grounding Service and a web search "
        "and takes about 2 minutes.\n\n"
        "Reply **yes** to start, send a **different list of suspects**, or **no** to cancel."
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def extract_suspects(text: str) -> list[str]:
    """Return the known suspects mentioned in `text`, in canonical order.

    Matches the full name or just the surname, ignoring case, so "chen" and
    "Marcus Chen" both resolve to "Marcus Chen".
    """
    lowered = text.lower()
    return [
        suspect
        for suspect in KNOWN_SUSPECTS
        if suspect.lower() in lowered or suspect.split()[-1].lower() in lowered
    ]


def decision_words(text: str) -> set[str]:
    """Lower-cased words of the reply, used to detect yes/no answers."""
    return set(re.findall(r"[a-ząćęłńóśźż]+", text.lower()))


def first_user_text(task: Task) -> str:
    """The request that opened this dialog.

    The A2A task keeps every exchanged message in `history`, so the agent does
    not need any memory of its own between turns.
    """
    for message in task.history or []:
        if message.role == Role.user:
            return get_message_text(message)
    return ""


def run_investigation(suspects: list[str]) -> str:
    """Run the existing investigator graph for the approved suspects (or a stub in quick mode)."""
    names = ", ".join(suspects)
    if QUICK_MODE:
        return (
            f"**Quick mode** - the full investigation for {names} would run here.\n\n"
            "Set `HITL_QUICK_MODE=false` on the app to run the real investigator graph."
        )

    # Lazy import: investigator_graph creates the RPT-1 and LLM clients at import
    # time, which needs AI Core credentials. Importing here keeps quick mode and
    # the approval turn independent of those credentials.
    from investigator_graph import investigator_graph
    from payload import payload

    result = investigator_graph.invoke({
        "payload": payload,
        "suspect_names": names,
        "appraisal_result": None,
        "evidence_analysis": None,
        "intelligence_report": None,
        "final_conclusion": None,
        "messages": [],
    })
    return result["final_conclusion"] or "Investigation completed but no conclusion was reached."


# ---------------------------------------------------------------------------
# Executor - the human-in-the-loop gate
# ---------------------------------------------------------------------------

class HitlExecutor(AgentExecutor):
    """Two-turn executor: ask the human first, investigate only after their decision."""

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        text = context.get_user_input().strip()
        task = context.current_task  # None for a new task, the paused task on a follow-up

        async def ask(question: str) -> None:
            # input-required pauses the task. final=True closes this message/send
            # immediately; the task itself stays open and can be resumed by a new
            # message that carries the same taskId and contextId.
            await updater.requires_input(
                new_agent_text_message(question, context.context_id, context.task_id),
                final=True,
            )

        # ---- TURN 1: a brand-new task. Never act without a human decision. ----
        if task is None or task.status.state != TaskState.input_required:
            suspects = extract_suspects(text)
            if suspects:
                await ask(approval_question(suspects))  # names given -> ask for approval
            else:
                await ask(CLARIFY_QUESTION)             # no names -> ask which suspects
            return

        # ---- TURN 2+: the task was paused, `text` is the human's answer. ----
        suspects = extract_suspects(text)
        words = decision_words(text)

        if not suspects and words & NO_WORDS:
            # canceled is a terminal state - this task cannot be resumed afterwards.
            await updater.cancel(
                new_agent_text_message(
                    "Investigation cancelled by the user.", context.context_id, context.task_id
                )
            )
            return

        if not suspects and "all" in words:
            suspects = list(KNOWN_SUSPECTS)
        elif not suspects and words & YES_WORDS:
            # "yes" approves the names from the original request; if that request
            # had no names, approve every known suspect.
            suspects = extract_suspects(first_user_text(task)) or list(KNOWN_SUSPECTS)

        if not suspects:
            await ask(REASK_QUESTION)  # stay in input-required and ask again
            return

        # The human decided - now (and only now) do the expensive work.
        await updater.start_work()
        loop = asyncio.get_event_loop()
        report = await loop.run_in_executor(None, run_investigation, suspects)

        await updater.add_artifact(
            [Part(root=TextPart(text=report))],
            artifact_id="investigation_result",
            name="investigation_result",
        )
        await updater.complete()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        await updater.cancel()


# ---------------------------------------------------------------------------
# Agent Card and app - same wiring as server.py, without the XSUAA middleware
# ---------------------------------------------------------------------------

app_url = (
    lambda d: f"https://{d.get('application_uris', [])[0]}"
    if d.get("application_uris")
    else None
)(json.loads(os.environ.get("VCAP_APPLICATION", "{}")))
if not app_url:
    app_url = "http://localhost:8080"


agent_card = AgentCard(
    name="Investigator HITL Gate",
    description=(
        "Human-in-the-loop gate in front of the art theft investigation graph: "
        "asks which suspects to investigate and for approval before running it"
    ),
    url=app_url,
    version="1.0.0",
    capabilities=AgentCapabilities(streaming=False),
    skills=[
        AgentSkill(
            id="investigate_with_approval",
            name="Investigate Art Theft with Approval",
            description="Asks for the suspects and for approval, then runs the multi-agent investigation",
            tags=["investigation", "art", "theft", "human-in-the-loop"],
            inputModes=["text/plain"],
            outputModes=["text/markdown"],
        )
    ],
    defaultInputModes=["text/plain"],
    defaultOutputModes=["text/markdown"],
)

handler = DefaultRequestHandler(
    agent_executor=HitlExecutor(),
    task_store=InMemoryTaskStore(),
)
app = A2AFastAPIApplication(agent_card=agent_card, http_handler=handler).build()


# ---------------------------------------------------------------------------
# A2A traffic log - one line per request and per response.
# Read it with `cf logs <app> --recent` to see exactly which taskId/contextId
# the client (Joule) sends on each turn and which state the agent answers.
# ---------------------------------------------------------------------------

@app.middleware("http")
async def log_a2a_traffic(request: Request, call_next):
    if request.method != "POST":
        return await call_next(request)

    raw = await request.body()
    try:
        msg = json.loads(raw).get("params", {}).get("message", {})
        text = " ".join(p.get("text", "") for p in msg.get("parts", []) if p.get("kind") == "text")
        print(f"A2A IN   taskId={msg.get('taskId')} contextId={msg.get('contextId')} text={text!r}", flush=True)
    except (ValueError, AttributeError):
        print(f"A2A IN   unparsable body: {raw[:200]!r}", flush=True)

    response = await call_next(request)
    body = b"".join([chunk async for chunk in response.body_iterator])
    try:
        data = json.loads(body)
        if "error" in data:
            print(f"A2A OUT  error {data['error'].get('code')}: {data['error'].get('message')}", flush=True)
        else:
            result = data.get("result") or {}
            print(f"A2A OUT  state={(result.get('status') or {}).get('state')} "
                  f"taskId={result.get('id')} contextId={result.get('contextId')}", flush=True)
    except ValueError:
        print(f"A2A OUT  non-JSON response ({len(body)} bytes)", flush=True)
    return Response(content=body, status_code=response.status_code,
                    headers=dict(response.headers), media_type=response.media_type)


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))
