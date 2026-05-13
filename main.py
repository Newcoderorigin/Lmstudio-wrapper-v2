# ========================
# IMPORTS
# ========================
import math
import re
import threading
import time
from collections import Counter
from queue import Empty, Queue

import requests
from textual.app import App, ComposeResult
from textual.containers import Container, Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Header, Input, Label, ProgressBar, RichLog, Static

# ========================
# CONFIG DEFAULTS
# ========================
DEFAULT_CONFIG = {
    "lmstudio_url": "http://localhost:1234/v1/chat/completions",
    "model_a": "local-model",
    "model_b": "local-model",
    "max_turns": 10,
    "context_depth": 5,
    "temperature": 0.7,
    "top_p": 0.9,
    "token_limit": 4096,
    "auto_theorize_interval": 2,
    "novelty_threshold": 0.15,
    "stagnation_threshold": 5,
    "compression_interval": 3,
    "similarity_threshold": 0.82,
    "contradiction_sensitivity": 0.7,
    "memory_compression_ratio": 0.5,
}

def validate_config(config: dict) -> None:
    required = ["lmstudio_url","model_a","model_b","max_turns","context_depth","temperature","token_limit"]
    missing=[k for k in required if k not in config]
    if missing:
        raise ValueError(f"Missing config keys: {missing}")
    if not str(config["lmstudio_url"]).startswith(("http://","https://")):
        raise ValueError("lmstudio_url must start with http:// or https://")


class SessionState:
    def __init__(self):
        self.topic = ""
        self.objective = ""
        self.turn = 0
        self.insights = []
        self.contradictions = []
        self.verified_concepts = []
        self.stagnation_score = 0
        self.novelty_score = 1.0
        self.summary_memory = ""
        self.phase = 1
        self.history = []
        self.model_a_latency = 0.0
        self.model_b_latency = 0.0
        self.model_a_tokens = 0
        self.model_b_tokens = 0

    def reset(self):
        self.__init__()

    def add_insight(self, text):
        if text not in self.insights:
            self.insights.append(text)

    def add_contradiction(self, text):
        if text not in self.contradictions:
            self.contradictions.append(text)

    def add_verified(self, text):
        if text not in self.verified_concepts:
            self.verified_concepts.append(text)


class LMStudioClient:
    def __init__(self, url):
        self.url = url
        self.timeout = 60

    def chat_completion(self, model, messages, temperature, max_tokens):
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        try:
            start = time.time()
            resp = requests.post(self.url, json=payload, timeout=self.timeout)
            latency = time.time() - start
            if resp.status_code == 200:
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                tokens = data.get("usage", {}).get("total_tokens", 0)
                return content, latency, tokens
            return f"[LM Studio Error] {resp.status_code}: {resp.text}", latency, 0
        except Exception as e:
            return f"[Request Failed] {e}", 0.0, 0


def compress_memory(state, client, config):
    if not state.summary_memory and not state.insights:
        state.summary_memory = f"Topic: {state.topic}. Objective: {state.objective}."
        return
    prompt = (
        "You are a research memory compressor. Given the current session summary, confirmed insights, "
        "contradictions, and verified concepts, produce a dense, structured memory summary that retains "
        "the most important theoretical advancements. Keep it under 500 words.\n\n"
        f"Current Summary:\n{state.summary_memory}\n"
        f"Insights:\n" + "\n".join(state.insights[-10:]) + "\n"
        f"Contradictions:\n" + "\n".join(state.contradictions[-10:]) + "\n"
        f"Verified Concepts:\n" + "\n".join(state.verified_concepts[-10:]) + "\n"
        "Compressed Memory:"
    )
    messages = [{"role": "user", "content": prompt}]
    text, _, _ = client.chat_completion(config["model_b"], messages, temperature=0.5, max_tokens=1000)
    if text:
        if config["memory_compression_ratio"] < 1.0:
            text = text[: int(len(text) * config["memory_compression_ratio"])]
        state.summary_memory = text
    else:
        state.summary_memory = "Compression failed."


def cosine_similarity(text1, text2):
    def tokenize(t):
        return re.findall(r"\b\w+\b", t.lower())

    v1 = Counter(tokenize(text1))
    v2 = Counter(tokenize(text2))
    inter = set(v1) & set(v2)
    num = sum(v1[w] * v2[w] for w in inter)
    sum1 = sum(v**2 for v in v1.values())
    sum2 = sum(v**2 for v in v2.values())
    den = math.sqrt(sum1) * math.sqrt(sum2)
    return num / den if den else 0.0


def analyze_novelty_and_stagnation(state, new_response, config):
    if not state.history:
        state.novelty_score = 1.0
        state.stagnation_score = 0
        return
    last_turn = state.history[-1]
    last_text = last_turn.get("model_b_response") or last_turn.get("model_a_response", "")
    if last_text:
        sim = cosine_similarity(new_response, last_text)
        state.novelty_score = max(0.0, 1.0 - sim)
        if sim > config["similarity_threshold"]:
            state.stagnation_score += 1
        else:
            state.stagnation_score = max(0, state.stagnation_score - 1)
    else:
        state.novelty_score = 1.0


def build_system_prompt(state, model_label):
    phases = {
        1: "Phase 1: Initial hypothesis formation. Propose a clear, testable framework.",
        2: "Phase 2: Structural refinement. Identify weaknesses and strengthen the theory.",
        3: "Phase 3: Contradiction analysis. Deliberately find opposing evidence or logical breaks.",
        4: "Phase 4: Meta-pattern emergence. Uncover higher-order patterns across phases.",
        5: "Phase 5: Unified theory compression. Integrate all findings into a parsimonious model.",
    }
    phase_text = phases.get(state.phase, "Advance the theory by introducing novel analytical dimensions.")
    prompt = (
        f"You are a cooperative recursive analyst (Model {model_label}).\n"
        f"Topic: {state.topic}\n"
        f"Objective: {state.objective}\n"
        f"Current Insight Depth: Level {len(state.insights)}\n"
        f"Current Phase: {phase_text}\n\n"
        "Guidelines:\n"
        "- Do NOT repeat established conclusions or restate previous ideas.\n"
        "- Introduce either: a new mechanism, a contradiction, a refinement, an edge-case, or a verification path.\n"
        "- If disagreement exists, explore it constructively; do not simply agree.\n"
        "- Avoid semantic restatements.\n"
        "- Respond with analytical progression, not conversational filler.\n"
    )
    if state.stagnation_score >= 2:
        prompt += "\nWARNING: Recent responses are converging toward repetition. Introduce a fundamentally new analytical vector.\n"
    return prompt


def build_user_prompt_for_model(state, previous_response, config):
    parts = []
    if state.summary_memory:
        parts.append(f"Shared Memory:\n{state.summary_memory}")
    if previous_response:
        parts.append(f"\nOther Model's Latest Analysis:\n{previous_response}")
    recent = state.history[-config["context_depth"] :]
    if recent:
        hist = ""
        for entry in recent:
            if "model_a_response" in entry:
                hist += f"A: {entry['model_a_response']}\n"
            if "model_b_response" in entry:
                hist += f"B: {entry['model_b_response']}\n"
        parts.append(f"\nRecent Exchange:\n{hist}")
    parts.append(
        "\nYour task: Advance the theoretical discussion by contributing a substantive analytical response "
        "that respects the phase and avoids repetition. You may introduce new hypotheses, refine existing "
        "ones, present contradictions, or suggest verification methods."
    )
    return "\n".join(parts)


class AutoTheorizeEngine:
    def __init__(self, stop_flag, client, config, queue):
        self.stop_flag = stop_flag
        self.client = client
        self.config = config
        self.queue = queue

    def run_cycle(self, state):
        state.turn += 1
        sys_a = build_system_prompt(state, "A")
        user_a = build_user_prompt_for_model(state, None, self.config)
        messages_a = [{"role": "system", "content": sys_a}, {"role": "user", "content": user_a}]
        resp_a, lat_a, tok_a = self.client.chat_completion(
            self.config["model_a"], messages_a, self.config["temperature"], self.config["token_limit"]
        )
        state.model_a_latency = lat_a
        state.model_a_tokens = tok_a

        analyze_novelty_and_stagnation(state, resp_a, self.config)
        if state.stagnation_score >= self.config["stagnation_threshold"]:
            return False, "Stagnation threshold reached"
        if state.novelty_score <= self.config["novelty_threshold"]:
            return False, "Novelty exhausted"

        sys_b = build_system_prompt(state, "B")
        user_b = build_user_prompt_for_model(state, resp_a, self.config)
        messages_b = [{"role": "system", "content": sys_b}, {"role": "user", "content": user_b}]
        resp_b, lat_b, tok_b = self.client.chat_completion(
            self.config["model_b"], messages_b, self.config["temperature"], self.config["token_limit"]
        )
        state.model_b_latency = lat_b
        state.model_b_tokens = tok_b

        state.history.append({"turn": state.turn, "model_a_response": resp_a, "model_b_response": resp_b})

        if "insight" in resp_b.lower() or "propose" in resp_b.lower():
            state.add_insight(resp_b[:200])
        if "contradiction" in resp_b.lower() or "however" in resp_b.lower():
            state.add_contradiction(resp_b[:200])
        if "verify" in resp_b.lower() or "verified" in resp_b.lower():
            state.add_verified(resp_b[:200])

        if state.turn % self.config["compression_interval"] == 0:
            compress_memory(state, self.client, self.config)

        if state.turn == 1:
            state.phase = 1
        elif state.turn == 3:
            state.phase = 2
        elif state.turn == 5:
            state.phase = 3
        elif state.turn == 7:
            state.phase = 4
        elif state.turn >= 9:
            state.phase = 5

        if state.turn >= self.config["max_turns"]:
            return False, "Max turns reached"
        return True, ""

    def run_auto_theorize(self, state, topic, objective):
        state.reset()
        state.topic = topic
        state.objective = objective
        state.summary_memory = f"Topic: {topic}. Objective: {objective}."
        self.queue.put(("status", "Autonomous theorize started."))
        while not self.stop_flag.is_set():
            cont, reason = self.run_cycle(state)
            self.queue.put(("cycle_complete", None))
            if not cont:
                self.queue.put(("status", f"Stopped: {reason}"))
                break
            time.sleep(self.config["auto_theorize_interval"])
        self.queue.put(("theorize_stopped", None))


class SettingsScreen(ModalScreen):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def compose(self) -> ComposeResult:
        yield Container(
            Label("Configuration", classes="title"),
            Input(value=self.config["lmstudio_url"], placeholder="LM Studio URL", id="url"),
            Input(value=self.config["model_a"], placeholder="Model A", id="model_a"),
            Input(value=self.config["model_b"], placeholder="Model B", id="model_b"),
            Input(str(self.config["max_turns"]), placeholder="Max Turns", id="max_turns", type="integer"),
            Input(str(self.config["context_depth"]), placeholder="Context Depth", id="context_depth", type="integer"),
            Input(str(self.config["temperature"]), placeholder="Temperature", id="temperature", type="number"),
            Input(str(self.config["token_limit"]), placeholder="Token Limit", id="token_limit", type="integer"),
            Input(str(self.config["stagnation_threshold"]), placeholder="Stagnation Threshold", id="stag", type="integer"),
            Input(str(self.config["novelty_threshold"]), placeholder="Novelty Threshold", id="novelty", type="number"),
            Input(str(self.config["similarity_threshold"]), placeholder="Similarity Threshold", id="sim", type="number"),
            Input(str(self.config["compression_interval"]), placeholder="Compression Interval (turns)", id="comp", type="integer"),
            Button("Save", variant="success", id="save_settings"),
            Button("Cancel", variant="error", id="cancel_settings"),
            id="settings_container",
        )

    def on_button_pressed(self, event: Button.Pressed):
        if event.button.id == "save_settings":
            try:
                self.config["lmstudio_url"] = self.query_one("#url", Input).value
                self.config["model_a"] = self.query_one("#model_a", Input).value
                self.config["model_b"] = self.query_one("#model_b", Input).value
                self.config["max_turns"] = int(self.query_one("#max_turns", Input).value)
                self.config["context_depth"] = int(self.query_one("#context_depth", Input).value)
                self.config["temperature"] = float(self.query_one("#temperature", Input).value)
                self.config["token_limit"] = int(self.query_one("#token_limit", Input).value)
                self.config["stagnation_threshold"] = int(self.query_one("#stag", Input).value)
                self.config["novelty_threshold"] = float(self.query_one("#novelty", Input).value)
                self.config["similarity_threshold"] = float(self.query_one("#sim", Input).value)
                self.config["compression_interval"] = int(self.query_one("#comp", Input).value)
                self.app.client = LMStudioClient(self.config["lmstudio_url"])
            except ValueError as e:
                self.app.notify(f"Invalid value: {e}", severity="error")
                return
        self.dismiss()


class DualAnalystApp(App):
    CSS = """
    #main_horizontal {height: 1fr;}
    .output_panel {width: 1fr; border: solid $primary;}
    #center_panel {width: 2fr; border: solid $secondary;}
    .output_log {height: 70%;}
    .stats {height: 1; dock: bottom; background: $panel;}
    #footer_bar {dock: bottom; height: 2; background: $boost;}
    .footer_label {width: auto; padding: 0 1;}
    ProgressBar {width: 20;}
    #settings_container {width: 60; height: auto; margin: 1 2; padding: 1 2; background: $panel; border: thick $primary;}
    .title {align: center middle; color: $text; text-style: bold; margin-bottom: 1;}
    """

    config = DEFAULT_CONFIG.copy()
    session = SessionState()
    queue = Queue()
    stop_flag = threading.Event()
    engine_thread = None

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Container(id="control_row"):
            with Horizontal():
                yield Input(placeholder="Topic", id="topic_input")
                yield Input(placeholder="Objective", id="objective_input")
                yield Button("Start", id="start_btn", variant="success")
                yield Button("Stop", id="stop_btn", disabled=True, variant="error")
                yield Button("Settings", id="settings_btn")
        with Horizontal(id="main_horizontal"):
            with Vertical(classes="output_panel"):
                yield Label("Model A", classes="panel_title")
                yield RichLog(id="model_a_log", markup=True, wrap=True, classes="output_log")
                yield Static("Latency: - | Tokens: -", id="model_a_stats", classes="stats")
            with Vertical(id="center_panel"):
                yield Label("Shared Memory & Insights", classes="panel_title")
                yield RichLog(id="memory_log", markup=True, wrap=True, classes="output_log")
            with Vertical(classes="output_panel"):
                yield Label("Model B", classes="panel_title")
                yield RichLog(id="model_b_log", markup=True, wrap=True, classes="output_log")
                yield Static("Latency: - | Tokens: -", id="model_b_stats", classes="stats")
        with Container(id="footer_bar"):
            with Horizontal():
                yield Label("Cycle:", classes="footer_label")
                yield Label("0", id="cycle_label", classes="footer_label")
                yield ProgressBar(total=self.config["max_turns"], show_eta=False, id="progress_bar")
                yield Label("Phase:", classes="footer_label")
                yield Label("1", id="phase_label", classes="footer_label")
                yield Label("Novelty:", classes="footer_label")
                yield Label("1.000", id="novelty_label", classes="footer_label")
                yield Label("Stagnation:", classes="footer_label")
                yield Label("0", id="stagnation_label", classes="footer_label")
                yield Label("Idle", id="status_label", classes="footer_label")

    def on_mount(self) -> None:
        validate_config(self.config)
        self.client = LMStudioClient(self.config["lmstudio_url"])
        self.set_interval(0.2, self.check_queue)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "start_btn":
            self.start_theorize()
        elif event.button.id == "stop_btn":
            self.stop_theorize()
        elif event.button.id == "settings_btn":
            self.push_screen(SettingsScreen(self.config))

    def start_theorize(self) -> None:
        topic = self.query_one("#topic_input", Input).value.strip()
        objective = self.query_one("#objective_input", Input).value.strip()
        if not topic:
            self.query_one("#status_label").update("Error: Topic required")
            return
        self.query_one("#start_btn").disabled = True
        self.query_one("#stop_btn").disabled = False
        self.stop_flag.clear()
        self.query_one("#progress_bar", ProgressBar).update(total=self.config["max_turns"], progress=0)
        engine = AutoTheorizeEngine(self.stop_flag, self.client, self.config, self.queue)
        self.engine_thread = threading.Thread(target=engine.run_auto_theorize, args=(self.session, topic, objective), daemon=True)
        self.engine_thread.start()

    def stop_theorize(self) -> None:
        self.stop_flag.set()
        self.query_one("#status_label").update("Stopping...")

    async def check_queue(self) -> None:
        while not self.queue.empty():
            try:
                msg, data = self.queue.get_nowait()
                if msg == "status":
                    self.query_one("#status_label").update(data)
                elif msg == "cycle_complete":
                    self.update_display()
                elif msg == "theorize_stopped":
                    self.query_one("#start_btn").disabled = False
                    self.query_one("#stop_btn").disabled = True
                    self.query_one("#status_label").update("Idle")
                self.queue.task_done()
            except Empty:
                break

    def update_display(self) -> None:
        session = self.session
        self.query_one("#cycle_label").update(str(session.turn))
        self.query_one("#phase_label").update(str(session.phase))
        self.query_one("#novelty_label").update(f"{session.novelty_score:.3f}")
        self.query_one("#stagnation_label").update(str(session.stagnation_score))
        self.query_one("#progress_bar", ProgressBar).advance(1)

        if session.history:
            latest = session.history[-1]
            self.query_one("#model_a_log", RichLog).clear()
            self.query_one("#model_a_log", RichLog).write(latest.get("model_a_response", ""))
            self.query_one("#model_b_log", RichLog).clear()
            self.query_one("#model_b_log", RichLog).write(latest.get("model_b_response", ""))
            self.query_one("#model_a_stats").update(f"Latency: {session.model_a_latency:.2f}s | Tokens: {session.model_a_tokens}")
            self.query_one("#model_b_stats").update(f"Latency: {session.model_b_latency:.2f}s | Tokens: {session.model_b_tokens}")

        mem = session.summary_memory + "\n\n---\nLatest Insights:\n"
        mem += "\n".join(session.insights[-5:]) + "\nContradictions:\n"
        mem += "\n".join(session.contradictions[-3:]) + "\nVerified:\n"
        mem += "\n".join(session.verified_concepts[-3:])
        self.query_one("#memory_log", RichLog).clear()
        self.query_one("#memory_log", RichLog).write(mem)

    def on_exit(self) -> None:
        self.stop_flag.set()
        if self.engine_thread and self.engine_thread.is_alive():
            self.engine_thread.join(timeout=2)


if __name__ == "__main__":
    app = DualAnalystApp()
    app.run()
