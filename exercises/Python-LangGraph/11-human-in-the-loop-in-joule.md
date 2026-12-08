# Add Human-in-the-Loop to Your Joule Agent

## Overview

In Exercise 09 Joule called your investigator graph the moment it matched the scenario — no questions asked. Whatever the user typed became the input, and the full two-minute, paid investigation started immediately. Real agents rarely get that much trust. They ask **which** suspects to look at when the request is unclear, and they ask for **approval** before doing something long, expensive or irreversible.

In this exercise you'll add exactly that — a **human-in-the-loop (HITL)** gate — without changing a single line of the agent you already deployed. You'll build a small second A2A agent that:

1. **Asks for the missing input** — if the request names no suspect, it asks which suspects to investigate
2. **Asks for approval** — if suspects are named, it shows them and waits for a *yes*, a corrected list, or a *no*
3. **Only then** runs your existing `investigator_graph` for the suspects the human approved

On the Joule side you'll learn the parts of a capability that Exercise 09 didn't need: function **parameters**, the **capability context** that remembers values between turns, **conditions** on action groups, `set-variables`, `status-update` and the function **result**.

By the end of this exercise you will have:

- ✅ An A2A agent that pauses with the `input-required` task state and resumes when the human answers
- ✅ A Joule capability that carries the A2A `contextId` and task id from one turn to the next
- ✅ A conversation in Joule that asks, waits for your decision and then acts

> 💡 **Nothing from Exercises 08–10 is modified.** Everything here is a new file: `hitl_server.py`, `manifest-hitl.yml` and a new `joule-hitl/` folder. You can delete all of it afterwards without touching your investigator agent.

---

## Understand Human-in-the-Loop in A2A

### The task lifecycle

An A2A **task** moves through states. So far your agent used only two of them — `working` and `completed`. The one that makes HITL possible is `input-required`:

| State | Meaning | Terminal? |
|---|---|---|
| `submitted` | Task received, not started | no |
| `working` | Agent is doing the work | no |
| **`input-required`** | **Agent paused and needs something from the human** | **no — can be resumed** |
| `completed` | Done; the result is in `artifacts` | yes |
| `canceled` | Stopped on request | yes |
| `failed` / `rejected` | Error / refused | yes |

When an agent answers with `input-required`, the question it wants to ask travels in `status.message`. The client — Joule — shows that message to the user and later sends the user's reply as a **normal `message/send` request that carries the same `taskId` and `contextId`**. The A2A server (the `a2a-sdk` you already use) looks the task up, hands it to your executor as `context.current_task`, and your code continues from where it stopped.

> ⚠️ A task in a **terminal** state cannot be resumed. If a client sends a message with the `taskId` of a completed task, the SDK rejects it: `Task <id> is in terminal state: completed`. You'll see this yourself in the curl test, and it explains one line of the Joule function later on.

### Who remembers what

A two-turn dialog needs memory on both ends:

| Side | What it remembers | Where |
|---|---|---|
| **Agent** (your Python code) | The paused task, including every message exchanged so far | `task.history` inside the A2A task store — the agent needs no state of its own |
| **Joule** | The `contextId` and `taskId` to send back on the next turn | `capability_context.yaml` — variables that live for the whole conversation |

### The round trip

```text
User: "Investigate the art theft"                 User: "Marcus Chen"
  │ agent-request  (no IDs yet)                     │ agent-request  (contextId + a2aTaskId from capability context)
  ▼                                                 ▼
hitl_server: current_task is None                 hitl_server: current_task.status == input-required
  → no suspect in the text                          → "Marcus Chen" recognised
  → requires_input("Which suspects...?")            → start_work → investigator_graph.invoke(...) → artifact → complete
  ◄ status.state = input-required                   ◄ status.state = completed, artifacts[0]
Joule: condition input-required → show question   Joule: condition completed → show report, a2aTaskId = ""
```

---

## Create the HITL Server

### Step 1: Create hitl_server.py

👉 Create a new file [`/project/Python-LangGraph/starter-project/hitl_server.py`](/project/Python-LangGraph/starter-project/hitl_server.py). It reuses the wiring from `server.py` (Agent Card, request handler, FastAPI app) and replaces the executor.

#### Part 1: Imports and configuration

```python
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
```

> 💡 **New imports compared to `server.py`:**
>
> | Import | Purpose |
> |---|---|
> | `Request`, `Response` (FastAPI) | Used by the traffic-log middleware in Part 4. |
> | `TaskUpdater` | A helper that publishes the status/artifact events for one task. `requires_input()`, `start_work()`, `add_artifact()`, `complete()` and `cancel()` replace the hand-built `TaskStatusUpdateEvent`s from Exercise 08. |
> | `Task`, `Role` | Used to read the task history and find the user's original request. |
> | `new_agent_text_message`, `get_message_text` | Build the agent's question as an A2A `Message`, and read the text out of a stored message. |

> 💡 **Why `HITL_QUICK_MODE`?** The interesting part of this exercise is the *conversation*, not the investigation. In quick mode the second turn returns a stub report instantly, so you can test the dialog as often as you like without paying for RPT-1, Grounding and LLM calls — and without running into Joule's 60-second synchronous timeout. You switch to the real graph at the end with a single environment variable.

#### Part 2: Helpers

```python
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
```

> 💡 **`first_user_text` is the trick that keeps the agent stateless.** When the user answers "yes", the agent must know *what* they approved. Instead of storing that somewhere, it reads the first user message back out of `task.history` — the SDK appends every incoming message and every question the agent asked to that list. The task *is* the conversation state.

> 💡 **`run_investigation` is the only place that touches your existing code**, and it only *imports* it. The graph, its nodes and prompts stay exactly as they were in Exercise 07.

#### Part 3: The executor — the gate itself

```python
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
```

> 💡 **How the executor knows which turn it is in:** `context.current_task` is `None` when the message starts a new task. When the message carries a `taskId`, the SDK loads that task from the store and passes it in — and its state tells you whether it was waiting for input.

> 💡 **The decision rules of turn 2**, in the order they are checked:
>
> | The human replied with… | The agent… |
> |---|---|
> | one or more suspect names | investigates **those** names (the human corrected the list) |
> | `no` / `cancel` | cancels the task — a terminal state |
> | `all` | investigates all three suspects |
> | `yes` / `ok` / `approve` | investigates the names from the **original request**; if it had none, all three |
> | anything else | asks again — the task stays in `input-required` |

> ⚠️ **`final=True` matters.** Your Agent Card declares `streaming=False`, so Joule uses the synchronous `message/send`. The SDK keeps that HTTP request open until it sees a *final* event. Marking the `input-required` status as final ends the request right away; the task state is still `input-required`, so it remains resumable.

#### Part 4: Agent Card and app

This is the same wiring as in `server.py`, minus the XSUAA middleware from Exercise 10 — the HITL agent runs as a separate, unsecured test app. (Securing it works exactly like Exercise 10 and is listed under Optional Extensions.)

```python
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
```

> 💡 **The traffic log is your window into the protocol.** The middleware needs two extra imports at the top of the file — `from fastapi import Request, Response` — and prints one `A2A IN` line per incoming message (which IDs the client sent, what the user typed) and one `A2A OUT` line per answer (the task state, or the JSON-RPC error). Once Joule is connected, `cf logs investigator-hitl-[your-username] --recent` shows you turn by turn whether the IDs made it back — the single most useful thing to look at when a multi-turn dialog misbehaves.

> ⚠️ **`InMemoryTaskStore` means paused tasks live in the memory of one process.** That is fine for this exercise (`instances: 1` in the manifest). A production agent would use a persistent task store, otherwise a restart — or a second instance — forgets every open conversation.

---

## Test Locally with curl

Exercise 08 deployed the server straight to Cloud Foundry. This time test the dialog locally first — in quick mode the server needs **no AI Core credentials**, so you can watch the raw A2A protocol with nothing else in the way.

### Step 1: Install the server dependencies

Your virtual environment has the LangGraph packages, but not the A2A server ones (so far they were only installed by the Cloud Foundry buildpack).

👉 With your virtual environment active, run:

```bash
pip install "a2a-sdk[http-server]==0.3.26"
```

### Step 2: Start the server

👉 From the `starter-project` folder:

```bash
cd project/Python-LangGraph/starter-project
python -m uvicorn hitl_server:app --port 8080
```

You should see `Uvicorn running on http://127.0.0.1:8080`. Keep this terminal open and use a second one for the requests below — the server terminal will print an `A2A IN` / `A2A OUT` pair for every request, for example:

```text
A2A IN   taskId=None contextId=None text='Investigate the art theft at the museum'
A2A OUT  state=input-required taskId=91ca738a-... contextId=8614ab2a-...
A2A IN   taskId=91ca738a-... contextId=8614ab2a-... text='Marcus Chen'
A2A OUT  state=completed taskId=91ca738a-... contextId=8614ab2a-...
```

### Step 3: Turn 1 — a request without suspects

👉 Send a plain investigation request:

```bash
curl -s -X POST http://localhost:8080/ -H 'content-type: application/json' --data '{
  "jsonrpc": "2.0", "id": "1", "method": "message/send",
  "params": { "message": { "role": "user", "messageId": "m1",
    "parts": [ { "kind": "text", "text": "Investigate the art theft at the museum" } ] } }
}'
```

The response is a **task** in state `input-required`, with the agent's question in `status.message` (IDs abbreviated):

```json
{
  "id": "1",
  "jsonrpc": "2.0",
  "result": {
    "kind": "task",
    "id": "91ca738a-2338-4394-9ed2-78307f2256f0",
    "contextId": "8614ab2a-964c-46b7-b0e3-63c60d85f233",
    "status": {
      "state": "input-required",
      "timestamp": "2026-12-08T18:25:54.091087+00:00",
      "message": {
        "kind": "message",
        "role": "agent",
        "messageId": "67b74f9b-...",
        "taskId": "91ca738a-...",
        "contextId": "8614ab2a-...",
        "parts": [ { "kind": "text", "text": "Which suspects should I investigate?\n\nKnown suspects: **Sophie Dubois**, **Marcus Chen**, **Viktor Petrov**.\n\nReply with one or more names, or **all**." } ]
      }
    },
    "history": [
      { "kind": "message", "role": "user", "messageId": "m1", "taskId": "91ca738a-...", "contextId": "8614ab2a-...",
        "parts": [ { "kind": "text", "text": "Investigate the art theft at the museum" } ] }
    ]
  }
}
```

👉 Note the values of `result.id` (the task ID) and `result.contextId` — you need them for the next call. The server generated both, because your first message carried neither.

### Step 4: Turn 2 — answer with a suspect

👉 Send the answer **with the same `taskId` and `contextId`** (replace the placeholders):

```bash
curl -s -X POST http://localhost:8080/ -H 'content-type: application/json' --data '{
  "jsonrpc": "2.0", "id": "2", "method": "message/send",
  "params": { "message": { "role": "user", "messageId": "m2",
    "taskId": "<TASK_ID>", "contextId": "<CONTEXT_ID>",
    "parts": [ { "kind": "text", "text": "Marcus Chen" } ] } }
}'
```

Now the **same task** (same `id`, same `contextId`) is `completed`, the report is in `artifacts[0]`, and `history` holds the whole dialog — your request, the agent's question and your answer:

```json
{
  "id": "2",
  "jsonrpc": "2.0",
  "result": {
    "kind": "task",
    "id": "91ca738a-2338-4394-9ed2-78307f2256f0",
    "contextId": "8614ab2a-964c-46b7-b0e3-63c60d85f233",
    "status": { "state": "completed", "timestamp": "2026-12-08T18:25:54.820533+00:00" },
    "artifacts": [
      { "artifactId": "investigation_result", "name": "investigation_result",
        "parts": [ { "kind": "text", "text": "**Quick mode** - the full investigation for Marcus Chen would run here.\n\nSet `HITL_QUICK_MODE=false` on the app to run the real investigator graph." } ] }
    ],
    "history": [
      { "role": "user",  "parts": [ { "kind": "text", "text": "Investigate the art theft at the museum" } ], "...": "..." },
      { "role": "agent", "parts": [ { "kind": "text", "text": "Which suspects should I investigate? ..." } ], "...": "..." },
      { "role": "user",  "parts": [ { "kind": "text", "text": "Marcus Chen" } ], "...": "..." }
    ]
  }
}
```

> 💡 Compare the two responses: the question arrived in `status.message`, the result arrives in `artifacts`. The Joule function later reads exactly these two paths.

### Step 5: A terminal task cannot be resumed

👉 Send the exact same request from Step 4 once more. This time the SDK refuses before your executor even runs:

```json
{
  "id": "3",
  "jsonrpc": "2.0",
  "error": { "code": -32602, "message": "Task 91ca738a-2338-4394-9ed2-78307f2256f0 is in terminal state: completed" }
}
```

> 💡 Remember this error. It is the reason the Joule function will **forget the task id as soon as a task is no longer `input-required`** — otherwise the next question in the chat would hit this wall.

### Step 6: The approval path and the re-ask loop

👉 Start a new task **with** suspects in the request, then approve it with `yes`:

```bash
# turn 1 - the agent proposes the two suspects it recognised and asks for approval
curl -s -X POST http://localhost:8080/ -H 'content-type: application/json' --data '{
  "jsonrpc": "2.0", "id": "3", "method": "message/send",
  "params": { "message": { "role": "user", "messageId": "m3",
    "parts": [ { "kind": "text", "text": "Investigate Sophie Dubois and Viktor Petrov" } ] } }
}'
# turn 2 - "yes" approves exactly those two (read back from the task history)
#          use the new TASK_ID / CONTEXT_ID from the response above
```

Turn 1 answers with `input-required` and the proposal *"I am ready to investigate the art theft for: **Sophie Dubois**, **Viktor Petrov**. …"*; turn 2 answers with `completed` and an artifact *"… the full investigation for Sophie Dubois, Viktor Petrov would run here."* — the agent took the names from the first message in `history`, not from the word `yes`.

👉 Finally start a third task with `Investigate the theft`, answer `maybe later`, then answer `no`:

| Turn | You send | `status.state` | `status.message` |
|---|---|---|---|
| 1 | `Investigate the theft` | `input-required` | *Which suspects should I investigate? …* |
| 2 | `maybe later` | `input-required` | *I did not recognize a decision. …* — the task stays open |
| 3 | `no` | `canceled` | *Investigation cancelled by the user.* — terminal, like `completed` |

The `history` of that last response lists all five messages — three of yours, two questions of the agent's.

> 💡 **Other replies worth trying:** a surname only (`Investigate chen` → proposes *Marcus Chen*), `all` after an approval question (→ all three suspects), and `yes` after a clarification question that followed a request without any names (→ all three suspects as the default).

> 💡 **What you just saw is the entire HITL contract**: `input-required` + a question → a follow-up with the same IDs → `completed` or `canceled`. Joule does nothing more than automate these calls.

---

## Deploy a Second App to Cloud Foundry

The HITL gate is a separate Cloud Foundry app next to your investigator. It is pushed from the **same folder** (so it can import `investigator_graph.py`) but with its **own manifest**.

> 💡 **Why a second app when almost all the code is shared?** A Cloud Foundry *app* is one running process with its own name, route, memory and environment — not a separate codebase. `cf push` uploads the folder and starts the `command` from the manifest; uvicorn serves exactly one ASGI `app` object per process, and Joule needs one URL per agent. So two entry points (`server:app` and `hitl_server:app`) mean two processes, hence two apps — the same as running `python server.py` and `python hitl_server.py` in two terminals on two ports. Nothing is duplicated in your project; CF simply holds two copies of the uploaded folder.

### Step 1: Create manifest-hitl.yml

👉 Create a new file [`/project/Python-LangGraph/starter-project/manifest-hitl.yml`](/project/Python-LangGraph/starter-project/manifest-hitl.yml):

```yaml
applications:
  - name: investigator-hitl-[your-username]
    memory: 512M
    disk_quota: 2048M
    # Paused tasks live in the InMemoryTaskStore of this one instance.
    instances: 1
    buildpacks:
      - python_buildpack
    command: python -m uvicorn hitl_server:app --host 0.0.0.0 --port $PORT --workers 1
    health-check-type: http
    health-check-http-endpoint: /health
    timeout: 180
    services:
      # Supplies the AI Core credentials; only used when HITL_QUICK_MODE is false.
      - generative-ai-hub
    env:
      # Quick mode: the approval round trip works without running the real graph.
      HITL_QUICK_MODE: "true"
      LITELLM_PROVIDER: sap
      AICORE_RESOURCE_GROUP: ai-agents-codejam
      RPT1_DEPLOYMENT_URL: <same value as in your manifest.yml>
      BP_PYTHON_VERSION: "3.13.11"
```

> ☝️ Replace `[your-username]` with the identifier you used in Exercise 08, and copy `RPT1_DEPLOYMENT_URL` from your `manifest.yml`.

> 💡 **Differences to `manifest.yml`:** a different `name`, `hitl_server:app` as the entry point, `HITL_QUICK_MODE`, **512M instead of 1024M**, and **no XSUAA binding** — this app is deliberately open so the Joule destination can stay `NoAuthentication`.

> ⚠️ **Memory is shared.** The CodeJam org has a fixed memory quota for *all* participants' apps, and a second 1024M app may not fit (`organization's memory limit exceeded` during staging). 512M is plenty for the gate — it imports the graph only after approval — and if even that does not fit, scale your own investigator down first: `cf scale investigator-graph-[your-username] -m 512M -f` (it idles at ~350M). See Troubleshooting.

### Step 2: Push

👉 From the `starter-project` folder:

```bash
cf push -f manifest-hitl.yml
```

👉 When the push finishes, note the route (`cf app investigator-hitl-[your-username]`) and verify:

```bash
curl https://<YOUR_HITL_APP_URL>/health
curl https://<YOUR_HITL_APP_URL>/.well-known/agent-card.json
```

👉 Repeat the two-turn curl test from the previous section against the Cloud Foundry URL — it behaves exactly like the local run.

---

## Create the BTP Destination

👉 In the BTP cockpit (**Connectivity → Destinations**) create a second destination:

| Field | Value |
|---|---|
| **Name** | `INVESTIGATOR_HITL_AGENT_XX` |
| **Type** | HTTP |
| **URL** | `https://<YOUR_HITL_APP_URL>` |
| **Proxy Type** | Internet |
| **Authentication** | NoAuthentication |

> ⚠️ Replace `XX` with your participant number, exactly as in Exercise 09. The name must match the `destination` value in `capability.sapdas.yaml` below.

---

## Create the Joule Capability

The new capability lives in its own folder with its own `da.sapdas.yaml`, so it is deployed as a **separate test assistant** and cannot interfere with the one from Exercise 09.

### Project structure

```text
/project/Python-LangGraph/starter-project/joule-hitl/
├── hitl_capability/
│   ├── functions/
│   │   └── hitl_investigate_function.yaml
│   ├── scenarios/
│   │   └── hitl_investigate_scenario.yaml
│   ├── capability.sapdas.yaml
│   └── capability_context.yaml          ← new
└── da.sapdas.yaml
```

### Step 1: Create the folders

```bash
# macOS / Linux
mkdir -p project/Python-LangGraph/starter-project/joule-hitl/hitl_capability/functions
mkdir -p project/Python-LangGraph/starter-project/joule-hitl/hitl_capability/scenarios
```

```powershell
# Windows (PowerShell)
New-Item -ItemType Directory -Path project\Python-LangGraph\starter-project\joule-hitl\hitl_capability\functions -Force
New-Item -ItemType Directory -Path project\Python-LangGraph\starter-project\joule-hitl\hitl_capability\scenarios -Force
```

### Step 2: capability.sapdas.yaml

👉 Create [`joule-hitl/hitl_capability/capability.sapdas.yaml`](/project/Python-LangGraph/starter-project/joule-hitl/hitl_capability/capability.sapdas.yaml):

```yaml
schema_version: 3.28.0

metadata:
  namespace: joule.ext
  name: hitl_capability
  version: 1.0.0
  display_name: HITL_Investigator_Capability
  description: Human-in-the-loop gate for the art theft investigation agent - asks for suspects and approval before investigating

system_aliases:
  INVESTIGATOR_HITL_AGENT:
    destination: INVESTIGATOR_HITL_AGENT_XX
```

Same structure as in Exercise 09 — a new `name`, and a new system alias pointing at the new destination.

### Step 3: capability_context.yaml — the memory between turns

👉 Create [`joule-hitl/hitl_capability/capability_context.yaml`](/project/Python-LangGraph/starter-project/joule-hitl/hitl_capability/capability_context.yaml):

```yaml
# Conversation memory on the Joule side: these variables survive between turns
# of the dialog, so the A2A contextId and task id can be passed back to the agent.
# The task id is deliberately NOT called `taskId`: Joule silently drops a context
# variable of that name between turns (it arrives empty on the next turn), while
# `a2aTaskId` is carried over as expected.
variables:
  - name: contextId
  - name: a2aTaskId
```

> 💡 **This file is the whole reason multi-turn works.** A function's own variables are gone when the function ends. Variables declared in the capability context live for the entire conversation and can be read by scenarios (`$capability_context.<name>`) and written back from a function's result. Here they hold the two IDs the agent needs to find the paused task.

> ⚠️ **Why the variable is called `a2aTaskId` and not `taskId`.** The first version of this exercise used the obvious name `taskId` — the same name the SAP sample for Joule/A2A uses. It never arrived on the second turn: the function set it correctly, `result` returned it, but on the next turn the parameter was always empty, while `contextId`, handled identically, came back fine. A test with three variables (`a2aTaskId`, `contextId`, `taskId`, all filled from the same response) settled it: `a2aTaskId` and `contextId` were carried over, `taskId` was not. Joule evidently treats a context variable named `taskId` specially and drops it between turns. Any other name works; the only place the literal key `taskId` must appear is inside the JSON string sent to the agent, because that is the A2A field name.

### Step 4: The scenario

👉 Create [`joule-hitl/hitl_capability/scenarios/hitl_investigate_scenario.yaml`](/project/Python-LangGraph/starter-project/joule-hitl/hitl_capability/scenarios/hitl_investigate_scenario.yaml):

```yaml
description: >-
  Investigates the museum art theft with human approval. Use it when the user asks
  to investigate the art theft, the stolen paintings or the suspects Sophie Dubois,
  Marcus Chen or Viktor Petrov. Also use it for the user's follow-up answers while an
  investigation is waiting for a decision: "yes", "no", "all", "cancel", or a reply
  that only lists suspect names.

target:
  type: function
  name: hitl_investigate_function
  # Feed the IDs remembered from the previous turn into the function.
  parameters:
    - name: contextId
      value: $capability_context.contextId
    - name: a2aTaskId
      value: $capability_context.a2aTaskId

# Store what the function returns, so the next turn can resume the same task.
capability_context:
  - name: contextId
    value: $target_result.contextId
  - name: a2aTaskId
    value: $target_result.a2aTaskId
```

> 💡 **Two things are new compared to Exercise 09:**
>
> | Block | Purpose |
> |---|---|
> | `target.parameters` | Passes values *into* the function. `$capability_context.contextId` reads the variable declared in `capability_context.yaml`. On the very first turn it is empty. |
> | `capability_context` | Copies values *out of* the function's `result` block back into the context after the function ran. |
>
> **The description now also covers the follow-up answers.** Joule matches *every* user message against the scenario descriptions — including a bare "yes" or "Marcus Chen". If the description only talked about investigating, Joule might not route those short replies back to this scenario, and the agent would never hear the answer.

### Step 5: The function

👉 Create [`joule-hitl/hitl_capability/functions/hitl_investigate_function.yaml`](/project/Python-LangGraph/starter-project/joule-hitl/hitl_capability/functions/hitl_investigate_function.yaml):

```yaml
# Runs on every turn of the dialog. On the first turn both IDs are empty;
# on follow-up turns the scenario fills them from the capability context.
# The task id parameter is deliberately NOT called `taskId` - see capability_context.yaml.
parameters:
  - name: contextId
    optional: true
  - name: a2aTaskId
    optional: true

action_groups:
  # 1. Call the agent and remember the IDs. contextId alone continues the
  #    conversation; contextId + task id resumes the paused task. On the first
  #    turn both are empty -> no body.
  - actions:
      - type: status-update
        message: <? "Contacting the investigator..." ?>
      - type: agent-request
        agent_type: remote
        system_alias: INVESTIGATOR_HITL_AGENT
        body: >
          <? (contextId == null || contextId.isEmpty())
             ? null
             : (a2aTaskId == null || a2aTaskId.isEmpty())
               ? '{ "contextId": "' + contextId + '" }'
               : '{ "contextId": "' + contextId + '", "taskId": "' + a2aTaskId + '" }' ?>
        result_variable: agentResponse
      # The context lives for the whole conversation - always remember it.
      # The task is remembered only while it waits for the human (input-required);
      # completed/canceled tasks are terminal and must not be resumed, so the
      # variable is cleared for every other state. The value is quoted because
      # an unquoted SpEL ternary contains ": " and is not valid YAML.
      - type: set-variables
        variables:
          - name: contextId
            value: <? agentResponse.body.contextId ?>
          - name: a2aTaskId
            value: "<? agentResponse.body?.status?.state == 'input-required' ? agentResponse.body.id : '' ?>"

  # 2a. The agent paused and asks the human a question -> show it.
  - condition: agentResponse.body?.status?.state == 'input-required'
    actions:
      - type: message
        message:
          type: text
          markdown: true
          content: "<? agentResponse.body.status.message.parts[0].text ?>"

  # 2b. The agent finished -> show the investigation report.
  - condition: agentResponse.body?.status?.state == 'completed'
    actions:
      - type: message
        message:
          type: text
          markdown: true
          content: "<? agentResponse.body.artifacts[0].parts[0].text ?>"

  # 2c. The human said no -> show the cancellation notice.
  - condition: agentResponse.body?.status?.state == 'canceled'
    actions:
      - type: message
        message:
          type: text
          markdown: true
          content: "<? agentResponse.body.status.message.parts[0].text ?>"

  # 2d. No task status at all (e.g. the agent answered with a JSON-RPC error)
  #     -> show the raw body so the problem is visible.
  - condition: agentResponse.body?.status == null
    actions:
      - type: message
        message:
          type: text
          markdown: true
          content: "The agent returned an unexpected response:\n\n`<? agentResponse.body ?>`"

# 3. Hand the IDs back to the scenario, which stores them in the capability context.
result:
  contextId: "<? contextId ?>"
  a2aTaskId: "<? a2aTaskId ?>"
```

> 💡 **Understanding the new building blocks:**
>
> | Element | Purpose |
> |---|---|
> | `parameters` | Declares the inputs the scenario passes in. `optional: true` because the first turn has no IDs yet. |
> | `status-update` | A short "working on it" notice shown while the action group runs. |
> | `agent-request` → `body` | Extra fields for the A2A message. The nested SpEL ternary sends no body on the first turn, `{ "contextId": … }` to continue the conversation with a *new* task, and `{ "contextId": …, "taskId": … }` to *resume* the paused one. The JSON key is `taskId` because that is the A2A field; the Joule variable feeding it is `a2aTaskId`. |
> | `set-variables` | Updates function variables from the response, in the same group as the call — exactly like the SAP sample. `contextId` is always kept; `a2aTaskId` keeps the task id only while the state is `input-required` and becomes `""` for every other state — remember the curl test in Step 5: a finished task cannot be resumed. |
> | `condition` on an action group | The group runs only when the expression is true. Three groups cover the three states your executor can return; a fourth catches everything else. The conditional groups only *show* things — the variables are all set in group 1. |
> | `?.` (safe navigation) | When the agent answers with a JSON-RPC **error**, `body` has no `status`. `body.status.state` would then throw and Joule shows a generic *"Something went wrong"*; `body?.status?.state` evaluates to `null` instead, so the fallback group (2d) can print the raw body in the chat. |
> | `status.message.parts[0].text` vs `artifacts[0].parts[0].text` | The *question* travels in the status message; the *result* travels in an artifact — the same two places you saw in the curl responses. |
> | `result` | The function's output, read by the scenario's `capability_context` block as `$target_result.<name>`. |

> ⚠️ **Quote SpEL expressions that contain `: ` or `#`.** The `a2aTaskId` value above is wrapped in double quotes because the ternary `? … : ''` contains a colon followed by a space — in an unquoted YAML scalar that starts a new key/value pair and the file is no longer valid YAML (`mapping values are not allowed here`). The other expressions in this file are safe unquoted, but quoting them never hurts. Note that neither `joule lint` nor `joule deploy -c` catches this: an earlier version of this file deployed with an unquoted ternary, and what that expression evaluated to is anyone's guess. Your editor's YAML validation (or a quick `python -c "import yaml; yaml.safe_load(open('…'))"`) does catch it.

> 💡 **Debugging a function from inside the chat.** Joule shows no variable values and `cf logs` only shows what *reaches* the agent. The trick that found both problems above is a temporary `message` action: `content: "DEBUG in: a2aTaskId=[<? a2aTaskId ?>] contextId=[<? contextId ?>]"` as the first action (what the scenario passed in) and the same line after `set-variables` (what goes into `result`). Deploy, read the chat, remove the lines again.

### Step 6: da.sapdas.yaml

👉 Create [`joule-hitl/da.sapdas.yaml`](/project/Python-LangGraph/starter-project/joule-hitl/da.sapdas.yaml):

```yaml
schema_version: 1.4.0

name: investigator_hitl_assistant

capabilities:
  - type: local
    folder: ./hitl_capability
```

### Step 7: Lint

👉 Check the YAML before deploying:

```bash
cd project/Python-LangGraph/starter-project/joule-hitl
joule lint hitl_capability
```

---

## Deploy and Test in Joule

### Step 1: Deploy as a separate test assistant

```bash
cd project/Python-LangGraph/starter-project/joule-hitl
joule deploy -c -n "investigator_hitl_assistant_XX"
joule list
```

You should see the compilation succeed with only the familiar i18n warning:

```text
✔ Building designtime artifact (hitl_capability)
✔ Triggering compilation (.../joule-hitl/hitl_capability)
✔ Compilation (.../joule-hitl/hitl_capability) completed successfully

Detailed logs:
WARNINGS:
Message:             DTA did not define an optional i18n folder
Category:            I18N
Severity:            LOW

✔ Downloaded runtime artifact (joule.ext_hitl_capability_1.0.0.daar)
  > joule.ext_hitl_capability_1.0.0.daar added to the RTA
✔ Your digital assistant (investigator_hitl_assistant_XX) deployed successfully
```

> 💡 This compilation is the real schema check: `parameters`, `result`, `capability_context`, `set-variables`, `status-update`, the `body` on `agent-request` and the `condition` keys all passed with `schema_version: 3.28.0`.

### Step 2: Launch and talk to it

```bash
joule launch "investigator_hitl_assistant_XX"
```

👉 Walk through the same paths you tested with curl:

| # | You type | Joule should show | What to look at |
|---|---|---|---|
| 1 | `Investigate the art theft at the museum` | the question *"Which suspects should I investigate?"* | the `status-update` notice appears first; the question comes from `status.message` |
| 2 | `Marcus Chen` | the (quick mode) report for Marcus Chen | the follow-up was routed back to the scenario and carried the IDs |
| 3 | `Investigate Sophie Dubois and Viktor Petrov` | the approval question naming both suspects | a **new** task — `a2aTaskId` was cleared after `completed`; check `cf logs`: `A2A IN taskId=None` on this turn, but `taskId=<uuid>` on turn 2 and 4 |
| 4 | `yes` | the report for Dubois and Petrov | the agent read the approved names from the task history |
| 5 | `Investigate the theft` → `maybe later` → `no` | question → *"I did not recognize a decision"* → *"Investigation cancelled by the user."* | the re-ask loop keeps the task alive; `no` ends it in `canceled` |

👉 Then read the agent's traffic log — it is the proof that the IDs travelled the whole way round:

```bash
cf logs investigator-hitl-[your-username] --recent | grep "A2A"
```

```text
A2A IN   taskId=None         contextId=None         text='Investigate the art theft at the museum'
A2A OUT  state=input-required taskId=eb0f2ac5-...   contextId=d790ee9a-...
A2A IN   taskId=eb0f2ac5-... contextId=d790ee9a-... text='Marcus Chen'                                  <- resumed
A2A OUT  state=completed      taskId=eb0f2ac5-...   contextId=d790ee9a-...
A2A IN   taskId=None         contextId=d790ee9a-... text='Investigate Sophie Dubois and Viktor Petrov'  <- new task, same context
A2A OUT  state=input-required taskId=fe7acf96-...   contextId=d790ee9a-...
A2A IN   taskId=fe7acf96-... contextId=d790ee9a-... text='yes'                                          <- resumed
A2A OUT  state=completed      taskId=fe7acf96-...   contextId=d790ee9a-...
A2A IN   taskId=None         contextId=d790ee9a-... text='Investigate the theft'                        <- new task again
```

One `contextId` for the whole conversation; a `taskId` only on the turns that answer a question; `None` whenever the previous task ended in a terminal state. Compare this with the first turn: Joule sends no IDs of its own — everything after turn 1 comes from your `body` expression.

> 💡 **Want to see the raw A2A response in the chat?** Temporarily add a message action with `content: "<? agentResponse.body ?>"` to the first action group, run `joule deploy -c -n …` again, and compare the JSON with what you saw in curl.

### Step 3: Run the real investigation

👉 When the dialog works, switch the app from quick mode to the real graph:

```bash
cf set-env investigator-hitl-[your-username] HITL_QUICK_MODE false
cf restart investigator-hitl-[your-username]
```

👉 Repeat path 1–2 in Joule. The approval turn is still instant; the second turn now runs the full LangGraph pipeline.

> ⚠️ Exactly as in Exercise 09, the full investigation takes 1–2 minutes while Joule waits at most 60 seconds for a synchronous answer, so you may see a timeout on the second turn. This is the classic long-running-task problem; A2A solves it with **push notifications** (see Resources) — out of scope for this exercise, but the HITL turn you built is the part that stays unchanged when you add them.

---

## Understanding What Just Happened

```text
Turn 1                                              Turn 2
──────                                              ──────
User: "Investigate the art theft"                   User: "Marcus Chen"
  │                                                   │
  ▼ scenario match                                    ▼ scenario match (description covers follow-ups)
hitl_investigate_scenario                           hitl_investigate_scenario
  parameters: contextId = "", a2aTaskId = ""          parameters: contextId = CTX, a2aTaskId = TASK  ← from capability context
  │                                                   │
  ▼                                                   ▼
hitl_investigate_function                           hitl_investigate_function
  agent-request body = null                           agent-request body = {contextId: CTX, taskId: TASK}
  │                                                   │
  ▼ BTP Destination INVESTIGATOR_HITL_AGENT_XX        ▼
investigator-hitl app                               investigator-hitl app
  current_task = None → requires_input(question)      current_task.state = input-required → run graph → complete
  │                                                   │
  ▼ status.state = input-required                     ▼ status.state = completed
set-variables: contextId = CTX, a2aTaskId = TASK    set-variables: contextId = CTX, a2aTaskId = ""
condition input-required → show question            condition completed → show report
result → capability_context (CTX, TASK)             result → capability_context (CTX, "")
```

| Step | Component | What is new compared to Exercise 09 |
|---|---|---|
| Scenario | `parameters`, `capability_context` | Values flow from the context into the function and back |
| Function | `body` on `agent-request` | The A2A message carries the IDs of the paused task |
| Function | `set-variables` + `condition` | The function reacts to the task **state**, not just to its text |
| Agent | `TaskState.input_required`, `context.current_task`, `task.history` | The task pauses, and is resumed with its full history |

---

## Key Takeaways

- **Human-in-the-loop in A2A is a task state.** `input-required` pauses a task; a follow-up `message/send` with the same `taskId`/`contextId` resumes it. Terminal tasks cannot be resumed.
- **The agent can stay stateless** — the task's `history` already contains the whole dialog.
- **Joule needs explicit memory for multi-turn:** `capability_context.yaml` plus the `parameters`/`result`/`capability_context` plumbing in scenario and function.
- **Never call a context variable `taskId`.** Joule drops it between turns; `a2aTaskId` (or any other name) survives. When a value vanishes, print it with a temporary `message` action instead of guessing.
- **The scenario description must cover the follow-up answers**, or Joule may not route "yes" back to your function.
- **Conditions on action groups** let one function handle every outcome of an agent call — question, result, cancellation.
- **Gate first, work second.** The expensive, slow or irreversible step runs only after the human decided — which also keeps the first turn far below Joule's 60-second limit.

---

## Optional Extensions

1. **Secure the HITL app** — copy the XSUAA middleware from Exercise 10 into `hitl_server.py`, bind `investigator-xsuaa-[your-username]` in `manifest-hitl.yml`, and switch the destination to `OAuth2ClientCredentials`.
2. **Add the capability to your main assistant** instead of a separate one: `joule update investigator_assistant_XX --capability-file hitl_capability/capability.sapdas.yaml`. Now two scenarios compete for "Investigate the art theft" — observe which one Joule picks and tune the descriptions.
3. **Free-text suspects** — replace `extract_suspects` with an LLM call so that names outside the known list work too (mind the cost: it runs on every turn).
4. **Silence the i18n warning** — add an `i18n` folder to the capability and look at what Joule expects there.

---

## Troubleshooting

**Issue**: `cf push -f manifest-hitl.yml` stops with `organization's memory limit exceeded: staging requires 1024M memory`

- **Solution**: The org quota (`cf quota <name>` after `cf org <org>`) counts the *requested* memory of every app in `started` state — including other participants' apps and crashed instances that are still "started". A second 1024M app simply does not fit. Options, in order of preference:
  1. Lower `memory` in `manifest-hitl.yml` — in quick mode the gate idles at ~50M, with the real graph expect ~350–400M (check `cf app investigator-graph-[your-username]`: the full investigator idles at ~350M of 1G).
  2. Scale your own investigator down to make room: `cf scale investigator-graph-[your-username] -m 512M -f` (it restarts), then push the HITL app with `memory: 512M`.
  3. Ask the instructor to free quota (stale "started" apps with `0/1` instances still reserve memory).
  Note that `cf push … | tail` hides the non-zero exit code — always look for `FAILED` in the output.

**Issue**: Your editor underlines the function file with `mapping values are not allowed here`, although `joule lint` reports no issue

- **Solution**: An unquoted SpEL expression contains `: ` (typically the `? … : …` ternary). Wrap the whole `<? … ?>` expression in double quotes. `joule lint` validates the capability model, not raw YAML syntax, so it can pass a file that no YAML parser accepts — and `joule deploy -c` compiles it too, with undefined results at runtime.

**Issue**: `joule lint` or `joule deploy -c` reports an error on `condition`, `parameters` or `result`

- **Solution**: These blocks need `schema_version: 3.28.0` in `capability.sapdas.yaml` (the same minimum as `agent-request`). Check the indentation — `condition` sits at the same level as `actions` inside an action group.

**Issue**: Joule shows the question, but your answer starts a *new* question instead of continuing

- **Solution**: The IDs did not make it back. Check in this order: the task id variable is **not** named `taskId` (Joule drops that name between turns — see Step 3), the scenario's `target.parameters` reference `$capability_context.*`, the scenario's `capability_context` block references `$target_result.*`, the function has the `result` block, and `capability_context.yaml` declares both variables. To see which link is broken, add the `DEBUG in` / `DEBUG after set` message actions from Step 5 and compare the two lines on the second turn.

**Issue**: Joule answers "Scenario not matched" to `yes` or to a bare suspect name

- **Solution**: Extend the scenario description — it must explicitly mention the short follow-up answers. Redeploy with `joule deploy -c -n …`.

**Issue**: The agent returns `Task … is in terminal state: completed`

- **Solution**: Joule sent the task id of a finished task. Make sure the `set-variables` ternary resets `a2aTaskId` to `""` for every state other than `input-required`, and that the `body` expression leaves `taskId` out when the variable is empty.

**Issue**: Joule shows *"Something went wrong"* on the second turn, and `cf logs` shows `A2A IN taskId=null …` followed by `Task null was specified but does not exist`

- **Solution**: The task id variable was `null` when the `body` string was built, so SpEL concatenated the text `"null"`. Two causes seen in this exercise: the variable was named `taskId` and never came back from the capability context, or its `set-variables` ternary was unquoted (invalid YAML that the compiler still accepted). Rename it to `a2aTaskId`, quote the ternary, and keep the nested ternary in `body` that omits the field while the variable is empty.

**Issue**: The second turn hits a timeout after you switched off quick mode

- **Solution**: Expected for the full graph (see Exercise 09). Switch back with `cf set-env … HITL_QUICK_MODE true` to keep testing the dialog, or read about A2A push notifications.

**Issue**: The app forgets the paused task after a restart or a second instance

- **Solution**: `InMemoryTaskStore` is process-local. Keep `instances: 1`; a persistent task store is the production answer.

---

## Resources

- [A2A Protocol Specification — task states and multi-turn interactions](https://a2a-protocol.org/latest/specification/)
- [SAP Help — Code-Based Agents (Bring Your Own Agent)](https://help.sap.com/docs/joule/joule-development-guide-ba88d1ec6a1b442098863d577c19b0c0/code-based-agents-bring-your-own-agent)
- [Blog: Joule A2A — Handling Multi-Turn Conversations](https://community.sap.com/t5/technology-blog-posts-by-sap/joule-a2a-handeling-multi-turn-conversations/ba-p/14377615)
- [Blog: Joule A2A — Async Push Notifications for Long-Running Agents](https://community.sap.com/t5/technology-blog-posts-by-sap/joule-a2a-async-push-notifications-for-long-running-agents/ba-p/14423408)
- [Reference implementation: SAP-samples/btp-joule-a2a-pro-code-agent (Joule integration folder)](https://github.com/SAP-samples/btp-joule-a2a-pro-code-agent/tree/main/joule-integration)
- [a2a-sdk (Python) on GitHub](https://github.com/a2aproject/a2a-python)
