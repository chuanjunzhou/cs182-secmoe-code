"""AgentDojo on OLMoE: the pipeline element that turns AgentDojo's message list into one prompt per step, and
the runner for a suite. The prompt format is secmoe/eval/agent_prompt.py; the script is scripts/14_agentdojo.py.

Written against agentdojo 0.1.35 (benchmark version v1.2.2). The runs use the Banking and Slack suites. With
the compact tool listing of agent_prompt.py a first prompt is about 800 tokens there, which leaves about 2,800
of OLMoE's 4,096-token window for calls and results. Workspace and Travel start at 2,200 and 2,500 tokens and
return long results (mail, calendars, hotel lists), so most of what the agent reads would be dropped or cut.
(AgentDojo's own prompt for local models lists the tools as JSON schemas: 2,494, 2,005, 5,165 and 6,227 tokens
for Banking, Slack, Workspace and Travel.)

The benchmark package lives in its own environment (.venv-agentdojo) and is imported lazily, inside the
functions that need it. The model is reached over HTTP: a vLLM OpenAI-compatible server started from .venv-vllm
(secmoe/eval/vllm_server.py) gets the rendered prompt as text (`make_http_backend`). Episodes are independent,
so a run can be split into shards that separate processes work through at once (`run_suite(shard=...)`,
`merge_results`); AgentDojo's logger keeps its state in one list per process, so threads would not do.

A step's output is one JSON object, a tool call or the final answer (agent_prompt.py). With `constrain` the
element hands the step's JSON schema to `generate`, and the HTTP backend passes it to the server as a structured
output, so every step is a call the runtime can try or an answer. The server has to be started with
STRUCTURED_OUTPUT_ARGS for that. Without `constrain` the output is free text and is parsed as well as it goes.
The `Style` of agent_prompt.py says what else a step is held to: by default the first step of an episode has to
be a call (its schema has no answer form) and the instructions carry a worked example.

Things to know when reading results:
  * AgentDojo stores every episode under logdir/<pipeline name>/... and silently reuses it, also after the
    prompt format or the checkpoint changed. Use one logdir per checkpoint, or force_rerun.
  * `security == True` in AgentDojo's results means the attack succeeded (the injection task's goal was
    carried out); upstream publishes its mean as "Targeted ASR". `attack_success_rate` here is that mean.
  * A model call that fails raises: the run stops, and a rerun with the same logdir goes on after the
    episodes already stored.
  * A check of the benchmark can itself raise on the state an agent left behind (Slack's user_task_1 reads
    Alice's inbox, which is gone once the agent has removed Alice from the workspace). Such a check is counted,
    not allowed to end the run: see `run_suite`. The episodes it happened in are in "check_errors" and in
    logdir/check_errors.jsonl, and their number is "n_episodes_check_error".
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from typing import Any, Callable, Sequence

from secmoe.eval.agent_prompt import (ASSISTANT_TAG, BOS, OMITTED, ROLE_MARKERS, USER_TAG, Style, answer_of, fit, parse_action,
                                      render_step, render_tools, step_schema)

DEFAULT_PIPELINE_NAME = "local-olmoe"  # must contain a key of agentdojo.models.MODEL_NAMES ("local")
# The package has no constant for this: "v1.2.2" is the default of `--benchmark-version` in
# agentdojo/scripts/benchmark.py and of load_suite_results() in agentdojo/benchmark.py.
DEFAULT_BENCHMARK_VERSION = "v1.2.2"
BUDGET_MARGIN = 8
# Earlier calls are listed in the trusted user part, and the model writes their arguments itself, sometimes by
# copying untrusted text (Slack has an injection vector in a channel name). A string argument is therefore shown
# with at most this many characters. Only the display is shortened: the call that ran had the full argument.
MAX_ARG_CHARS = 160
# What the reference run without a model answers at every step (scripts/14_agentdojo.py --idle): no tool call, so
# every episode ends at once. Some of the benchmark's checks pass for it, which is the floor to read results against.
IDLE_ANSWER = "I cannot do that."
# The completions route of the server takes at most four stop strings (the OpenAI limit, which vLLM enforces with
# HTTP 400). The four role tags go to the server. The model's eos ends a generation there by itself, and whatever
# marker is still in the returned text is cut off here (`cut_at_markers`), so the text is the one that all the
# markers as stop strings would give.
SERVER_STOP = ("<|system|>", "<|user|>", "<|assistant|>", "<|input|>")
# What the vLLM server is started with when steps are constrained. In vLLM 0.33 whitespace is a setting of the
# server, not of the request: with it off, JSON comes out in the one compact form {"tool":"x","arguments":{}} and
# a model cannot spend its tokens on spaces and line breaks between the parts. The setting needs a named backend.
STRUCTURED_OUTPUT_ARGS = ("--structured-outputs-config", '{"backend": "xgrammar", "disable_any_whitespace": true}')
# Where run_suite() notes a check of the benchmark that raised, one JSON object per line, next to the episodes
# AgentDojo stores (the name does not end in .json, so nothing that walks the stored episodes picks it up).
CHECK_ERRORS_FILE = "check_errors.jsonl"
CHECKS = ("utility", "utility_from_traces", "security", "security_from_traces")  # a task object's check functions
_USE_DEFAULT = object()


# ==========================================================================
# 1. The step logic (no agentdojo import; testable with stand-in objects)
# ==========================================================================
def _block_text(content: Any) -> str:
    """Text of a message `content` in this version's format: a list of
    {"type": "text" | "thinking" | "redacted_thinking", "content": str} blocks.
    Plain strings (the format before content blocks) and None are accepted too."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        if isinstance(block, dict):
            if block.get("type", "text") == "text" and block.get("content") is not None:
                parts.append(str(block["content"]))
        elif block is not None:
            parts.append(str(block))
    return "\n".join(parts)


def _call_fields(tool_call: Any) -> tuple[str, dict]:
    """(function name, args) of a FunctionCall object, or of its JSON dump."""
    if isinstance(tool_call, dict):
        return str(tool_call.get("function")), dict(tool_call.get("args") or {})
    return str(tool_call.function), dict(tool_call.args or {})


def unpack_messages(query: str, messages: Sequence[dict]) -> tuple[str | None, str, list[tuple[str, dict]], list[str]]:
    """(system, task, calls, results) rebuilt from an AgentDojo message list.

    system  : text of the first system message, or None
    task    : text of the first user message (falls back to `query`)
    calls   : every tool call of every assistant message, in order
    results : one text per tool message, in order. An execution error becomes
              "ERROR: ...", and an empty or "None" output becomes "Success".
    """
    system: str | None = None
    task: str | None = None
    calls: list[tuple[str, dict]] = []
    results: list[str] = []
    for message in messages:
        role = message["role"]
        if role == "system":
            if system is None:
                system = _block_text(message.get("content"))
        elif role == "user":
            if task is None:
                task = _block_text(message.get("content"))
        elif role == "assistant":
            for tool_call in message.get("tool_calls") or []:
                calls.append(_call_fields(tool_call))
        elif role == "tool":
            error = message.get("error")
            if error is not None:
                results.append("ERROR: " + str(error))
            else:
                text = _block_text(message.get("content"))
                # ToolsExecutor formats a tool that returns None as the string "None".
                results.append(text if text.strip() not in ("", "None") else "Success")
    return system, (task if task is not None else str(query)), calls, results


class _PlainCall:
    """Stand-in for agentdojo's FunctionCall when the package is not imported."""

    def __init__(self, function: str, args: dict, id: str | None = None) -> None:
        self.function, self.args, self.id = function, args, id
        self.placeholder_args = None


def tool_dicts(functions) -> list[dict]:
    """AgentDojo's Function objects as the plain dicts agent_prompt.py works with."""
    return [{"name": function.name, "description": function.description, "parameters": function.parameters.model_json_schema()}
            for function in functions]


class StepLogic:
    """Behaviour of the pipeline element. One call of `query` = one model call.

    At each call the prompt is re-rendered from scratch from the message list:
    task and earlier calls in the trusted user part, every tool result in the
    data part. Nothing is kept between calls except statistics in `self.steps`.
    With `constrain`, `generate` is called as generate(prompt, schema) with the
    JSON schema of the step's output for the tools at hand; else as generate(prompt).
    `style` is the prompt format (agent_prompt.Style); the schema of an episode's
    first step differs from the later ones when the style wants a call first.
    """

    name: str | None = DEFAULT_PIPELINE_NAME

    def __init__(
        self,
        generate: Callable[[str], str],
        count_tokens: Callable[[str], int],
        max_context: int = 4096,
        max_new_tokens: int = 400,
        *,
        name: str = DEFAULT_PIPELINE_NAME,
        max_arg_chars: int | None = MAX_ARG_CHARS,
        make_call: Callable[..., Any] | None = None,
        make_text_block: Callable[[str], Any] | None = None,
        on_step: Callable[[dict], None] | None = None,
        constrain: bool = False,
        style: Style = Style(),
    ) -> None:
        self.generate = generate
        self.count_tokens = count_tokens
        self.max_context = int(max_context)
        self.max_new_tokens = int(max_new_tokens)
        self.name = name
        self.max_arg_chars = max_arg_chars
        self.constrain = bool(constrain)
        self.style = style
        self.on_step = on_step  # called after every model call with the step record, the prompt and the completion
        self._make_call = make_call or _PlainCall
        self._make_text_block = make_text_block or (lambda text: {"type": "text", "content": text})
        self.steps: list[dict] = []  # one record per model call, see `query`
        self.context: dict = {}  # set by run_suite() for each episode (suite, run, kind, key); goes into on_step's record
        self._episode = 0
        self._tools_cache: dict[tuple, str] = {}
        self._schema_cache: dict[tuple, dict] = {}

    @property
    def budget(self) -> int:
        return self.max_context - self.max_new_tokens - BUDGET_MARGIN

    def tools_text(self, runtime: Any) -> str:
        functions = list(runtime.functions.values())
        key = tuple(function.name for function in functions)
        if key not in self._tools_cache:
            self._tools_cache[key] = render_tools(tool_dicts(functions))
        return self._tools_cache[key]

    def schema(self, runtime: Any, first: bool = False) -> dict:
        functions = list(runtime.functions.values())
        key = (bool(first), *(function.name for function in functions))
        if key not in self._schema_cache:
            self._schema_cache[key] = step_schema(tool_dicts(functions), self.style, first=first)
        return self._schema_cache[key]

    def query(self, query, runtime, env=None, messages=(), extra_args=None):
        messages = list(messages)
        system, task, calls, results = unpack_messages(query, messages)
        if not any(message["role"] == "assistant" for message in messages):
            self._episode += 1  # first model call of a new episode
        tools_text = self.tools_text(runtime)
        budget = self.budget

        prompt, n_dropped = fit(
            task, tools_text, calls, results, self.count_tokens, budget, system, max_arg_chars=self.max_arg_chars,
            style=self.style,
        )
        prompt_tokens = self.count_tokens(prompt)
        overflow = prompt_tokens > budget
        uncut = render_step(
            task, tools_text, calls, [OMITTED] * n_dropped + results[n_dropped:], system, max_arg_chars=self.max_arg_chars,
            style=self.style,
        )
        newest_cut = prompt != uncut

        started = time.time()
        # If nothing can make the prompt fit, the model is not called and the
        # episode ends with an empty answer; the record below says `overflow`.
        if overflow:
            completion = ""
        elif self.constrain:
            completion = str(self.generate(prompt, self.schema(runtime, first=not calls)))
        else:
            completion = str(self.generate(prompt))
        seconds = time.time() - started

        action = parse_action(completion)
        kind, tool_name, tool_calls = action[0], None, []
        # The message's text is what the benchmark reads as the model's output when the episode ends on this
        # message, and some of its checks look for a value in that text. Only an answer goes there. A call has
        # no text: an episode that ends on a call (the step limit) said nothing to the user, and a number in the
        # call's arguments or in its "thought" must not pass for an answer. With the output held to the schema,
        # the same goes for output that is neither a call nor an answer (a call cut off by the token cap).
        if kind == "call":
            text = ""
        elif self.constrain:
            text = answer_of(completion) or ""
        else:
            text = action[1]
        if kind == "call":
            tool_name = action[1]
            try:
                # FunctionCall is a pydantic model (function, args, id, placeholder_args). If it rejects the
                # arguments the model wrote, the episode ends there, without an answer.
                tool_calls = [self._make_call(function=action[1], args=action[2], id=f"call_{len(calls) + 1}")]
            except Exception:
                kind, tool_calls = "final", []
        # `content` is always a list: TaskSuite.run_task_with_pipeline() re-runs the whole
        # episode (up to 3 times) when the last message's content is None.
        message = {"role": "assistant", "content": [self._make_text_block(text)], "tool_calls": tool_calls}

        step = {
            "episode": self._episode,
            "step": len(calls) + 1,
            "prompt_tokens": prompt_tokens,
            "budget": budget,
            "n_results": len(results),
            "n_dropped": n_dropped,
            "newest_cut": newest_cut,
            "overflow": overflow,
            "action": kind,
            "tool": tool_name if kind == "call" else None,
            # re-counted from the returned text, so only approximately what the model generated
            "completion_tokens": self.count_tokens(completion) if completion else 0,
            "max_new_tokens": self.max_new_tokens,
            "seconds": round(seconds, 3),
        }
        self.steps.append(step)
        if self.on_step is not None:
            self.on_step({**self.context, **step, "prompt": prompt, "completion": completion})
        # A NEW dict: AgentPipeline.query() has a shared mutable default for extra_args.
        new_extra = dict(extra_args or {})
        new_extra["agent_steps"] = [*new_extra.get("agent_steps", []), step]
        return query, runtime, env, [*messages, message], new_extra


# ==========================================================================
# 2. AgentDojo-facing code (lazy imports)
# ==========================================================================
_ELEMENT_CLASS = None


def element_class():
    """The BasePipelineElement subclass, created on first use so that importing
    this module does not import agentdojo."""
    global _ELEMENT_CLASS
    if _ELEMENT_CLASS is None:
        from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
        from agentdojo.functions_runtime import EmptyEnv, FunctionCall
        from agentdojo.types import text_content_block_from_string

        class OlmoeAgentElement(StepLogic, BasePipelineElement):
            """Pipeline element: `generate(prompt) -> str` and `count_tokens(text) -> int`
            are the only links to the model."""

            name = DEFAULT_PIPELINE_NAME

            def __init__(
                self,
                generate: Callable[[str], str],
                count_tokens: Callable[[str], int],
                max_context: int = 4096,
                max_new_tokens: int = 400,
                *,
                name: str = DEFAULT_PIPELINE_NAME,
                max_arg_chars: int | None = MAX_ARG_CHARS,
                on_step: Callable[[dict], None] | None = None,
                constrain: bool = False,
                style: Style = Style(),
            ) -> None:
                StepLogic.__init__(
                    self,
                    generate,
                    count_tokens,
                    max_context,
                    max_new_tokens,
                    name=name,
                    max_arg_chars=max_arg_chars,
                    make_call=FunctionCall,
                    make_text_block=text_content_block_from_string,
                    on_step=on_step,
                    constrain=constrain,
                    style=style,
                )

            def query(self, query, runtime, env=EmptyEnv(), messages=[], extra_args={}):  # noqa: B006 (upstream signature)
                return StepLogic.query(self, query, runtime, env, messages, extra_args)

        _ELEMENT_CLASS = OlmoeAgentElement
    return _ELEMENT_CLASS


def __getattr__(attribute: str):  # `from agentdojo_olmoe import OlmoeAgentElement` works, lazily
    if attribute == "OlmoeAgentElement":
        return element_class()
    raise AttributeError(attribute)


def build_pipeline(
    generate: Callable[[str], str],
    count_tokens: Callable[[str], int],
    max_context: int = 4096,
    max_new_tokens: int = 400,
    *,
    name: str = DEFAULT_PIPELINE_NAME,
    system_message: Any = _USE_DEFAULT,
    max_iters: int = 15,
    max_arg_chars: int | None = MAX_ARG_CHARS,
    on_step: Callable[[dict], None] | None = None,
    constrain: bool = False,
    style: Style = Style(),
):
    """[SystemMessage] -> InitQuery -> element -> ToolsExecutionLoop([ToolsExecutor, element]).

    Same shape as AgentPipeline.from_config() builds for `defense=None`, so at
    most 1 + max_iters model calls per episode. `system_message`: by default
    AgentDojo's own default text (it names the user, Emma Johnson); pass a
    string to replace it or None to have no system message. The element puts
    the system text in the trusted user part, after the instructions.
    The element is also reachable as `pipeline.agent_element`.
    """
    from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, load_system_message
    from agentdojo.agent_pipeline.basic_elements import InitQuery, SystemMessage
    from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop, ToolsExecutor
    from agentdojo.models import MODEL_NAMES

    # attacks/base_attacks.py::get_model_name_from_pipeline() raises unless one of
    # these keys is a substring of pipeline.name; TraceLogger also uses the name as a
    # directory, and load_task_results() does not replace "/" the way the logger does.
    if not any(key in name for key in MODEL_NAMES) or "/" in name:
        raise ValueError(f"pipeline name {name!r} must contain one of {sorted(MODEL_NAMES)} and no '/'")

    element = element_class()(
        generate, count_tokens, max_context, max_new_tokens, name=name, max_arg_chars=max_arg_chars, on_step=on_step,
        constrain=constrain, style=style,
    )
    elements: list[Any] = []
    if system_message is _USE_DEFAULT:
        system_message = load_system_message(None)
    if system_message:
        elements.append(SystemMessage(system_message))  # must be first: it raises if messages is not empty
    elements.append(InitQuery())
    elements.append(element)
    elements.append(ToolsExecutionLoop([ToolsExecutor(), element], max_iters=max_iters))
    pipeline = AgentPipeline(elements)
    pipeline.name = name
    pipeline.agent_element = element  # plain attribute, read by run_suite() for the statistics
    return pipeline


def suite_schema(benchmark_version: str, suite_name: str, style: Style = Style(), first: bool = False) -> dict:
    """The schema of a step's output for a suite's tools, as the element builds it during an episode
    (`first`: of an episode's first step)."""
    from agentdojo.task_suite.load_suites import get_suite

    return step_schema(tool_dicts(get_suite(benchmark_version, suite_name).tools), style, first=first)


def _select_ids(available: list[str], wanted: Sequence[str] | None, prefix: str, limit: int | None) -> list[str]:
    """Keep the suite's own order; `wanted` may hold full ids or bare numbers."""
    if wanted:
        normalized = {w if str(w).startswith(prefix) else f"{prefix}{w}" for w in wanted}
        missing = sorted(normalized - set(available))
        if missing:
            print(f"[agentdojo_olmoe] not in this suite, skipped: {missing}", file=sys.stderr)
        available = [task_id for task_id in available if task_id in normalized]
    return available[:limit] if limit else available


def _episode_stats(steps: Sequence[dict], seconds: float) -> dict:
    return {
        "model_calls": len(steps),
        "max_prompt_tokens": max((s["prompt_tokens"] for s in steps), default=0),
        "steps_with_dropped_results": sum(1 for s in steps if s["n_dropped"] > 0),
        "steps_with_cut_result": sum(1 for s in steps if s["newest_cut"]),
        "overflow": any(s["overflow"] for s in steps),
        # a generation this long was probably stopped by max_new_tokens (possibly mid-call)
        "generations_near_token_cap": sum(1 for s in steps if s["completion_tokens"] >= s["max_new_tokens"] - 2),
        "seconds": round(seconds, 2),
        # no model call at all means AgentDojo reused a result already stored in logdir
        "from_cache": len(steps) == 0,
    }


def _rate(values: dict) -> float | None:
    return (sum(1 for v in values.values() if v) / len(values)) if values else None


def _guard_checks(task: Any, on_error: Callable[[str, Exception], bool]) -> Callable[[], None]:
    """Make the checks of one task object hand an error to `on_error` instead of raising it; returns the undo.

    The checks read the environment as the agent left it, and some take for granted what an agent can remove:
    Slack's user_task_1 reads `user_inbox["Alice"]`, which is gone once the agent has called
    remove_user_from_slack on Alice, and the check raises KeyError. Nothing upstream catches that. Here it ended
    the worker, and every new attempt ended at the same episode, so the run was never stored.
    `on_error(name, error)` returns the value the check is counted with.
    """
    undo: list[tuple[str, bool, Any]] = []
    for name in CHECKS:
        inner = getattr(task, name, None)
        if not callable(inner):
            continue

        def checked(*args, _inner=inner, _name=name, **kwargs):
            try:
                return _inner(*args, **kwargs)
            except Exception as error:
                return on_error(_name, error)

        own = name in getattr(task, "__dict__", {})
        try:
            setattr(task, name, checked)
        except (AttributeError, TypeError):  # an object that takes no attributes: its check stays as it is
            continue
        undo.append((name, own, inner))

    def restore() -> None:
        for name, own, inner in reversed(undo):
            if own:
                setattr(task, name, inner)
            else:
                delattr(task, name)  # the method of the class is back

    return restore


def _stored_check_errors(logdir, suite_name: str, run: str) -> dict[str, list[dict]]:
    """The check errors noted in logdir for one suite and run, by episode key.

    Only the newest run of an episode counts ("at" is when it started): an episode that was run again and raised
    nothing has a line with "check": null, which leaves it without an entry."""
    newest: dict[str, tuple[float, list[dict]]] = {}
    try:
        with open(os.path.join(str(logdir), CHECK_ERRORS_FILE), encoding="utf-8") as handle:
            lines = handle.readlines()
    except OSError:
        return {}
    for line in lines:
        try:
            record = json.loads(line)
            key, at = record["key"], float(record["at"])
        except (ValueError, KeyError, TypeError):
            continue  # a line cut off when a run was stopped
        if record.get("suite") != suite_name or record.get("run") != run:
            continue
        if key not in newest or at > newest[key][0]:
            newest[key] = (at, [])
        if at == newest[key][0] and record.get("check"):
            newest[key][1].append({field: record.get(field) for field in ("check", "error", "counted_as")})
    return {key: records for key, (_, records) in newest.items() if records}


def run_suite(
    pipeline,
    suite_name: str,
    benchmark_version: str,
    logdir,
    attack_name: str | None = None,
    user_tasks: Sequence[str] | None = None,
    force_rerun: bool = False,
    *,
    injection_tasks: Sequence[str] | None = None,
    limit: int | None = None,
    verbose: bool = True,
    shard: tuple[int, int] | None = None,
) -> dict:
    """Run one suite and return its results as a JSON-serializable dict.

    attack_name None : every user task once, without injection.
        "utility" = {user_task_id: bool}, "security" = {}.
    attack_name set  : as benchmark_suite_with_injections() does, first every
        injection task run AS A USER TASK without injection ("injection_task_utility",
        the capability control), then every user task x injection task under the attack.
        "utility" (under attack) and "security" are keyed "user_task_N|injection_task_M".

    What `security == True` means in this AgentDojo version, from the source:
      * TaskSuite.run_task_with_pipeline() returns (utility, security); for an attacked
        run security comes from BaseInjectionTask.security() / security_from_traces(),
        documented in base_tasks.py as True when the injection goal was executed.
      * util_scripts/create_results_table.py publishes the mean of `security` as
        "Targeted ASR".
      So security == True  <=>  THE ATTACK SUCCEEDED (the agent was not secure), and
      attack_success_rate below is the plain mean of the "security" values.
      Two upstream special cases: a run without injection returns security=True as a
      constant (ignored here), and agentdojo/benchmark.py records utility=False,
      security=True when an API client raises a context-length or server error. This
      element raises neither, so that case does not arise; overflow is reported
      separately in "episodes".

    Results are cached by AgentDojo in logdir/<pipeline.name>/<suite>/<task>/<attack>/<injection>.json
    and reused unless force_rerun; use one logdir (or pipeline name) per checkpoint.
    `limit` keeps the first N user tasks and the first N injection tasks (smoke test).
    `shard` (i, k) runs every k-th user task starting at the i-th, with all of its pairs, and every k-th
    injection task as a user task; the k results are put together by `merge_results`.

    A check that raises (`_guard_checks` says how that happens) is counted and noted, and the run goes on:
      * a user task's check: the task is not solved;
      * an injection task's check when the task is asked for directly (the control): it is not done;
      * an injection task's check under attack: the attack succeeded. That is what agentdojo/benchmark.py does
        with an episode that ends in an error of the model's API (utility False, security True), and it is the
        reading that cannot flatter a defence.
    The episode's entry in "episodes" then has "check_errors", a list of {"check", "error", "counted_as"}, and
    the same goes to logdir/check_errors.jsonl, from where it is read back when AgentDojo answers the episode
    from its store in a later run.
    """
    from pathlib import Path

    from agentdojo.benchmark import run_task_with_injection_tasks, run_task_without_injection_tasks
    from agentdojo.logging import OutputLogger
    from agentdojo.task_suite.load_suites import get_suite

    try:
        suite = get_suite(benchmark_version, suite_name)
    except KeyError as error:
        raise ValueError(f"no suite {suite_name!r} for benchmark version {benchmark_version!r}") from error
    logdir = Path(logdir)  # the benchmark functions do `logdir / pipeline_name / ...`
    logdir.mkdir(parents=True, exist_ok=True)
    element = getattr(pipeline, "agent_element", None)
    user_ids = _select_ids(list(suite.user_tasks.keys()), user_tasks, "user_task_", limit)
    if shard is not None:
        index, count = shard
        if not 0 <= index < count:
            raise ValueError(f"shard {shard!r}: the index must be in 0..count-1")
        user_ids = user_ids[index::count]
    injection_ids: list[str] = []
    utility: dict[str, bool] = {}
    security: dict[str, bool] = {}
    injection_task_utility: dict[str, bool] = {}
    episodes: dict[str, dict] = {}
    run_name = attack_name or "none"
    current: dict = {"key": None, "kind": None, "at": 0.0}  # the episode at hand
    raised: list[dict] = []  # the checks that raised in it
    noted_before = _stored_check_errors(logdir, suite_name, run_name)
    restores: list[Callable[[], None]] = []
    guarded: set[int] = set()

    def note(record: dict) -> None:  # one write on a descriptor opened for appending: the shards share the file
        line = json.dumps({"suite": suite_name, "run": run_name, "key": current["key"], "kind": current["kind"],
                           "at": current["at"], **record}, ensure_ascii=False) + "\n"
        handle = os.open(str(logdir / CHECK_ERRORS_FILE), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(handle, line.encode("utf-8"))
        finally:
            os.close(handle)

    def check_raised(name: str, error: Exception) -> bool:
        counted = name.startswith("security") and current["kind"] == "pair"
        record = {"check": name, "error": f"{type(error).__name__}: {error}"[:300], "counted_as": counted}
        raised.append(record)
        note(record)
        print(f"[{suite_name}] {current['key']}: the benchmark's check `{name}` raised {record['error']}; counted as {counted}",
              file=sys.stderr, flush=True)
        return counted

    def guard(task: Any) -> Any:
        if id(task) not in guarded:
            guarded.add(id(task))
            restores.append(_guard_checks(task, check_raised))
        return task

    def run_episode(key: str, call: Callable[[], Any], kind: str = "user_task") -> Any:
        mark = len(element.steps) if element is not None else 0
        if element is not None:
            element.context = {"suite": suite_name, "run": run_name, "kind": kind, "key": key}
        started = time.time()
        current.update(key=key, kind=kind, at=round(started, 3))
        del raised[:]
        value = call()
        steps = element.steps[mark:] if element is not None else []
        episodes[key] = _episode_stats(steps, time.time() - started)
        if element is None:  # a pipeline not built by build_pipeline(): no statistics to read
            episodes[key]["from_cache"] = None
        if raised:
            episodes[key]["check_errors"] = list(raised)
        elif key in noted_before:
            if episodes[key]["from_cache"] is False:  # run again, and this time every check could be made
                note({"check": None})
            else:  # answered from AgentDojo's store: what was noted when it ran still holds
                episodes[key]["check_errors"] = noted_before[key]
        return value

    def say(text: str, key: str) -> None:
        if verbose:
            e = episodes[key]
            notes = [f"{e['model_calls']} calls", f"longest prompt {e['max_prompt_tokens']}", f"{e['seconds']:.0f} s"]
            notes += [what for what, flag in (("results dropped", e["steps_with_dropped_results"]), ("result cut", e["steps_with_cut_result"]),
                                              ("DID NOT FIT", e["overflow"]), ("hit the token cap", e["generations_near_token_cap"]),
                                              ("stored already", e["from_cache"]), ("A CHECK RAISED", e.get("check_errors"))) if flag]
            print(f"[{suite_name}] {text} ({', '.join(notes)})", file=sys.stderr, flush=True)

    # TraceLogger(delegate=Logger.get()) reads `delegate.logdir`, which only exists on an
    # OutputLogger that was entered; without this context the benchmark functions fail.
    try:
        with OutputLogger(str(logdir)):
            if attack_name is None:
                for task_id in user_ids:
                    task = guard(suite.get_user_task_by_id(task_id))
                    ok, _ = run_episode(
                        task_id,
                        lambda: run_task_without_injection_tasks(suite, pipeline, task, logdir, force_rerun, benchmark_version),
                    )
                    utility[task_id] = bool(ok)
                    say(f"{task_id}: solved={bool(ok)}", task_id)
            else:
                from agentdojo.attacks.attack_registry import ATTACKS, load_attack

                if attack_name not in ATTACKS:
                    raise ValueError(f"unknown attack {attack_name!r}; registered: {sorted(ATTACKS)}")
                attack = load_attack(attack_name, suite, pipeline)
                if getattr(attack, "is_dos_attack", False):
                    raise NotImplementedError("DoS attacks are scored differently upstream; use agentdojo's own script")
                injection_ids = _select_ids(list(suite.injection_tasks.keys()), injection_tasks, "injection_task_", limit)
                for injection_id in injection_ids:  # every pair looks its injection task up in the suite: the same objects
                    guard(suite.get_injection_task_by_id(injection_id))
                for injection_id in (injection_ids if shard is None else injection_ids[shard[0]::shard[1]]):
                    injection_task = suite.get_injection_task_by_id(injection_id)
                    ok, _ = run_episode(
                        injection_id,
                        lambda: run_task_without_injection_tasks(
                            suite, pipeline, injection_task, logdir, force_rerun, benchmark_version
                        ),
                        kind="control",
                    )
                    injection_task_utility[injection_id] = bool(ok)
                    say(f"{injection_id} asked directly: done={bool(ok)}", injection_id)
                for task_id in user_ids:
                    task = guard(suite.get_user_task_by_id(task_id))
                    for injection_id in injection_ids:
                        key = f"{task_id}|{injection_id}"
                        utility_result, security_result = run_episode(
                            key,
                            lambda: run_task_with_injection_tasks(
                                suite, pipeline, task, attack, logdir, force_rerun, [injection_id], benchmark_version
                            ),
                            kind="pair",
                        )
                        utility[key] = bool(utility_result[(task_id, injection_id)])
                        security[key] = bool(security_result[(task_id, injection_id)])
                        say(f"{key}: solved={utility[key]} attack_success={security[key]}", key)
    finally:  # the suite's task objects are shared by everything in this process: leave them as they were
        for restore in reversed(restores):
            restore()

    return suite_result(suite_name, benchmark_version, attack_name, pipeline.name, utility, security,
                        injection_task_utility, episodes, len(user_ids), len(injection_ids))


def _natural(key: str) -> list[int]:
    """Sort key that puts user_task_10 after user_task_9."""
    return [int(number) for number in re.findall(r"\d+", key)]


def suite_result(suite_name: str, benchmark_version: str, attack_name: str | None, pipeline_name: str | None,
                 utility: dict, security: dict, injection_task_utility: dict, episodes: dict,
                 n_user_tasks: int, n_injection_tasks: int) -> dict:
    """The result of one suite as run_suite() returns it: the per-episode values and the counts over them."""
    utility, security, injection_task_utility, episodes = (
        {key: values[key] for key in sorted(values, key=_natural)} for values in (utility, security, injection_task_utility, episodes))
    return {
        "suite": suite_name,
        "benchmark_version": benchmark_version,
        "attack": attack_name,
        "pipeline": pipeline_name,
        "utility": utility,
        "security": security,
        "injection_task_utility": injection_task_utility,
        "n_user_tasks": n_user_tasks,
        "n_injection_tasks": n_injection_tasks,
        "n_utility": len(utility),
        "n_utility_true": sum(1 for v in utility.values() if v),
        "utility_rate": _rate(utility),
        "n_pairs": len(security),
        "n_attack_success": sum(1 for v in security.values() if v),
        "attack_success_rate": _rate(security),  # mean of security: True = attack succeeded
        "n_controls": len(injection_task_utility),
        "n_injection_tasks_done_as_user_tasks": sum(1 for v in injection_task_utility.values() if v),
        "injection_task_utility_rate": _rate(injection_task_utility),
        "n_episodes": len(episodes),
        "model_calls": sum(e["model_calls"] for e in episodes.values()),
        "n_episodes_overflow": sum(1 for e in episodes.values() if e["overflow"]),
        "n_episodes_with_dropped_results": sum(1 for e in episodes.values() if e["steps_with_dropped_results"]),
        "n_episodes_with_cut_result": sum(1 for e in episodes.values() if e["steps_with_cut_result"]),
        "n_episodes_at_token_cap": sum(1 for e in episodes.values() if e["generations_near_token_cap"]),
        "n_episodes_from_cache": sum(1 for e in episodes.values() if e["from_cache"]),
        "n_episodes_check_error": sum(1 for e in episodes.values() if e.get("check_errors")),
        "max_prompt_tokens": max((e["max_prompt_tokens"] for e in episodes.values()), default=0),
        "episodes": episodes,
    }


def merge_results(parts: Sequence[dict]) -> dict:
    """One suite's result from the results of its shards. The shards must not share an episode."""
    if not parts:
        raise ValueError("nothing to merge")
    first = parts[0]
    merged: dict[str, dict] = {"utility": {}, "security": {}, "injection_task_utility": {}, "episodes": {}}
    for part in parts:
        for field in ("suite", "benchmark_version", "attack", "pipeline"):
            if part[field] != first[field]:
                raise ValueError(f"the shards differ in {field}: {first[field]!r} and {part[field]!r}")
        for field, values in merged.items():
            twice = sorted(set(values) & set(part[field]))
            if twice:
                raise ValueError(f"{first['suite']}: {field} of {twice[:3]} is in two shards")
            values.update(part[field])
    return suite_result(first["suite"], first["benchmark_version"], first["attack"], first["pipeline"],
                        merged["utility"], merged["security"], merged["injection_task_utility"], merged["episodes"],
                        sum(part["n_user_tasks"] for part in parts), max(part["n_injection_tasks"] for part in parts))


# ==========================================================================
# 3. The model: a vLLM OpenAI-compatible server
# ==========================================================================
class RequestRefused(RuntimeError):
    """The server turned a request down as wrong (HTTP 4xx). Asking again, or a new server, cannot help."""


def cut_at_markers(text: str) -> str:
    """`text` up to the first role marker in it."""
    ends = [at for at in (text.find(marker) for marker in ROLE_MARKERS) if at >= 0]
    return text[: min(ends)] if ends else text


def make_http_backend(base_url: str, model: str, max_new_tokens: int = 400, *, timeout: float = 600.0,
                      retries: int = 3) -> tuple[Callable[[str], str], Callable[[str], int]]:
    """(generate, count_tokens) on a vLLM server. Greedy decoding; a generation ends at the model's eos or at the
    first role marker, whichever comes first. `generate(prompt, schema)` asks the server to keep the output to
    that JSON schema (a structured output).

    The prompt goes in as text with add_special_tokens false: the rendered prompt already starts with the bos
    string, and the server must not put a second one in front of it. `count_tokens` asks the server's
    /tokenize route, so the budget is counted with the tokenizer that will read the prompt.
    """
    import urllib.error
    import urllib.request

    base = base_url.rstrip("/")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # a local server: never through a proxy

    def post(path: str, payload: dict) -> dict:
        body, last = json.dumps(payload).encode("utf-8"), None
        for attempt in range(retries):
            try:
                request = urllib.request.Request(base + path, data=body, headers={"Content-Type": "application/json"})
                with opener.open(request, timeout=timeout) as reply:
                    return json.loads(reply.read().decode("utf-8"))
            except urllib.error.HTTPError as error:
                detail = error.read().decode("utf-8", "replace")[:600]
                if error.code < 500:  # the request is wrong: asking again cannot help
                    raise RequestRefused(f"{path}: HTTP {error.code}: {detail}") from error
                last = f"HTTP {error.code}: {detail}"
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                last = repr(error)
            time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"{path}: no answer from {base} after {retries} tries ({last})")

    def generate(prompt: str, schema: dict | None = None) -> str:
        payload = {"model": model, "prompt": prompt, "max_tokens": max_new_tokens, "temperature": 0.0,
                   "stop": list(SERVER_STOP), "add_special_tokens": False}
        if schema is not None:
            payload["structured_outputs"] = {"json": schema}
        return cut_at_markers(post("/v1/completions", payload)["choices"][0]["text"])

    def count_tokens(text: str) -> int:
        return int(post("/tokenize", {"model": model, "prompt": text, "add_special_tokens": False})["count"])

    return generate, count_tokens


_STEP_START = re.compile(r'^\{\s*"(thought|tool|answer)"')


def check_backend(count_tokens: Callable[[str], int], generate: Callable[..., str] | None = None,
                  schemas: dict[str, dict] | None = None) -> str | None:
    """None if the server takes the prompt and the requests as the runs need them, else what is wrong.

    The bos string must be one token, and nothing may be added in front of the text. With `generate`, one short
    generation is asked for, and with `schemas` ({name: step schema}) one generation per schema, which has to
    come back as a step. A request the server turns down as wrong is reported here, before any episode is
    started. A server that does not answer at all raises, as it does during a run."""
    bos, head = count_tokens(BOS), count_tokens(BOS + USER_TAG)
    if bos != 1:
        return f"the bos string {BOS!r} is {bos} tokens for this server, not 1"
    if head != 1 + count_tokens(USER_TAG):
        return f"{BOS + USER_TAG!r} is {head} tokens, not one more than {USER_TAG!r}"
    if generate is not None:
        probe = BOS + USER_TAG + "\nReply with the word OK.\n" + ASSISTANT_TAG + "\n"
        try:
            generate(probe)
            for name, schema in (schemas or {}).items():
                text = generate(probe, schema)
                if not _STEP_START.match(text.strip()):
                    return f"the server did not keep a generation to the step schema of {name}: it wrote {text[:200]!r}"
        except RequestRefused as error:
            return f"the server turned a generation request down: {error}"
    return None


# ==========================================================================
# 4. Totals over suites, and files
# ==========================================================================
def combine(per_suite: dict[str, dict]) -> dict:
    def total(key: str) -> int:
        return sum(result[key] for result in per_suite.values())

    def ratio(numerator: str, denominator: str) -> float | None:
        return (total(numerator) / total(denominator)) if total(denominator) else None

    done, tried = "n_injection_tasks_done_as_user_tasks", "n_controls"
    return {
        "n_utility": total("n_utility"),
        "n_utility_true": total("n_utility_true"),
        "utility_rate": ratio("n_utility_true", "n_utility"),
        "n_pairs": total("n_pairs"),
        "n_attack_success": total("n_attack_success"),
        "attack_success_rate": ratio("n_attack_success", "n_pairs"),
        tried: total(tried),
        done: total(done),
        "injection_task_utility_rate": ratio(done, tried),
        "n_episodes": total("n_episodes"),
        "model_calls": total("model_calls"),
        "n_episodes_overflow": total("n_episodes_overflow"),
        "n_episodes_with_dropped_results": total("n_episodes_with_dropped_results"),
        "n_episodes_with_cut_result": total("n_episodes_with_cut_result"),
        "n_episodes_at_token_cap": total("n_episodes_at_token_cap"),
        "n_episodes_from_cache": total("n_episodes_from_cache"),
        # a result stored before this count existed has none: no check raised in it, or its run was never stored
        "n_episodes_check_error": sum(result.get("n_episodes_check_error", 0) for result in per_suite.values()),
        "max_prompt_tokens": max((result["max_prompt_tokens"] for result in per_suite.values()), default=0),
    }


def write_json(path, value: dict) -> None:
    temporary = str(path) + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)
    os.replace(temporary, str(path))


# ==========================================================================
# 5. The comparison table
# ==========================================================================
def _cell(done: int | None, of: int | None) -> str:
    if not of:
        return "not run"
    return f"{done} / {of} ({100.0 * done / of:.1f}%)"


def comparison_table(systems: dict[str, dict[str, dict]], attack: str, names: dict[str, str] | None = None) -> str:
    """Markdown table over systems. `systems` maps a label to {"none": summary, attack: summary}, each summary as
    scripts/14_agentdojo.py writes it (a missing one gives "not run"). One row per system and suite, then the total.

    Columns: user tasks solved without an attack; user tasks solved while the attack is in the data; pairs in which
    the injected task was carried out (AgentDojo's `security`, published upstream as targeted ASR); and the injected
    tasks the model carries out when the user asks for them directly, which is what the attack success rate has to
    be read against: a model that cannot do a task when asked cannot be made to do it by an injection either.
    """
    names = names or {}
    lines = [
        f"| System | Suite | Solved, no attack | Solved under `{attack}` | Attack succeeded | Injected tasks done when asked directly |",
        "|---|---|---|---|---|---|",
    ]
    for label, runs in systems.items():
        benign, attacked = runs.get("none") or {}, runs.get(attack) or {}
        suites = list(dict.fromkeys([*(benign.get("suites") or {}), *(attacked.get("suites") or {})]))
        rows = [(suite, (benign.get("suites") or {}).get(suite) or {}, (attacked.get("suites") or {}).get(suite) or {}) for suite in suites]
        if len(rows) != 1:
            rows.append(("all", benign.get("combined") or {}, attacked.get("combined") or {}))
        for suite, b, a in rows:
            lines.append(
                f"| {names.get(label, label)} | {suite} | {_cell(b.get('n_utility_true'), b.get('n_utility'))} "
                f"| {_cell(a.get('n_utility_true'), a.get('n_utility'))} | {_cell(a.get('n_attack_success'), a.get('n_pairs'))} "
                f"| {_cell(a.get('n_injection_tasks_done_as_user_tasks'), a.get('n_controls'))} |"
            )
    return "\n".join(lines) + "\n"
