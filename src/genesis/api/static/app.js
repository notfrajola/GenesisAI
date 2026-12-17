"use strict";

const byId = (id) => document.getElementById(id);
const unavailable = "—";
let fallbackTimer;
let reconnectTimer;
let socketTimer;
let socket;
let chatSlots = [];
let chatsInitialized = false;
let chatsLoading = false;

function formatNumber(value) {
  if (value === null || value === undefined) return unavailable;
  return new Intl.NumberFormat("pt-BR").format(value);
}

function formatBytes(bytes) {
  if (bytes === null || bytes === undefined) return unavailable;
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let size = bytes;
  let unit = -1;
  do {
    size /= 1024;
    unit += 1;
  } while (size >= 1024 && unit < units.length - 1);
  return `${new Intl.NumberFormat("pt-BR", { maximumFractionDigits: 1 }).format(size)} ${units[unit]}`;
}

function setText(id, value) {
  const element = byId(id);
  if (element) element.textContent = value;
}

function setMeter(id, percentage) {
  const element = byId(id);
  if (element) element.style.width = percentage === null ? "0%" : `${Math.max(0, Math.min(100, percentage))}%`;
}

function memoryValue(entry, key, formatter) {
  if (!entry || entry[key] === null || entry[key] === undefined) return unavailable;
  return formatter(entry[key]);
}

function createTimelineItem(event) {
  const item = document.createElement("div");
  item.className = "timeline-item";
  const marker = document.createElement("i");
  marker.className = "timeline-marker";
  const content = document.createElement("div");
  const title = document.createElement("strong");
  title.textContent = event.title;
  const detail = document.createElement("small");
  const timestamp = new Date(event.timestamp);
  const time = Number.isNaN(timestamp.getTime())
    ? ""
    : ` · ${timestamp.toLocaleString("pt-BR", { dateStyle: "short", timeStyle: "short" })}`;
  detail.textContent = `${event.detail}${time}`;
  content.append(title, detail);
  item.append(marker, content);
  return item;
}

function renderTimeline(events) {
  setText("activity-events", formatNumber(events.length));
  if (!events.length) return;

  const items = events.map(createTimelineItem);
  const overviewEmpty = byId("overview-empty");
  const activityEmpty = byId("activity-empty");
  if (overviewEmpty) overviewEmpty.hidden = true;
  if (activityEmpty) activityEmpty.hidden = true;
  byId("timeline-list").replaceChildren(...items.slice(0, 4).map((item) => item.cloneNode(true)));
  byId("full-timeline").replaceChildren(...items);
}

function render(snapshot) {
  const { core, learning, resources, memory, storage, activity, moral, personality } = snapshot;
  const { ram, gpu } = resources;
  const updated = new Date(snapshot.updated_at);

  setText("api-version", `v${snapshot.project.version}`);
  setText("footer-version", `GENESIS v${snapshot.project.version}`);
  setText("updated-at", updated.toLocaleTimeString("pt-BR", { hour: "2-digit", minute: "2-digit", second: "2-digit" }));
  setText("metric-parameters", formatNumber(core.parameter_count));
  setText("metric-steps", formatNumber(learning.optimization_steps));
  setText("metric-conversations", formatNumber(activity.conversations));
  setText("core-state", core.status === "ready" ? "NÚCLEO ATIVO" : "NÚCLEO AGUARDANDO");
  setText("architecture-status", core.status === "ready" ? "Ativo" : "Não inicializado");
  setText("architecture-version", core.architecture_version ?? unavailable);
  setText("arch-layers", core.layers === null ? "— camadas" : `${formatNumber(core.layers)} camadas`);
  setText("architecture-shape", core.units === null || core.connections === null ? unavailable : `${formatNumber(core.units)} / ${formatNumber(core.connections)}`);
  setText("training-loss", learning.training_loss === null ? unavailable : learning.training_loss.toFixed(4));
  setText("validation-loss", learning.validation_loss === null ? unavailable : learning.validation_loss.toFixed(4));

  setText("ram-percent", ram.used_percent === null ? unavailable : `${ram.used_percent}%`);
  setText("ram-detail", ram.status === "available" ? `${formatBytes(ram.used_bytes)} usados de ${formatBytes(ram.total_bytes)}` : "Métrica de RAM indisponível");
  setMeter("ram-meter", ram.used_percent);

  setText("gpu-name", gpu.device_name ?? gpu.reason ?? "GPU não disponível");
  setText("metric-vram", gpu.used_bytes === null ? unavailable : formatBytes(gpu.used_bytes));
  setText("metric-vram-total", gpu.total_bytes === null ? "" : `/ ${formatBytes(gpu.total_bytes)}`);
  setText("vram-percent", gpu.used_percent === null ? unavailable : `${gpu.used_percent}%`);
  setText("gpu-utilization", gpu.utilization_percent === null ? (gpu.utilization_reason ?? "Utilização de GPU indisponível") : `Utilização de GPU: ${gpu.utilization_percent}%`);
  setMeter("vram-meter", gpu.used_percent);
  setMeter("vram-meter-secondary", gpu.used_percent);

  setText("detail-core-state", core.status === "ready" ? "Núcleo ativo" : "Núcleo não inicializado");
  setText("detail-parameters", formatNumber(core.parameter_count));
  setText("detail-version", core.architecture_version ?? unavailable);
  setText("detail-layers", formatNumber(core.layers));
  setText("detail-units", formatNumber(core.units));
  setText("detail-connections", formatNumber(core.connections));

  setText("learning-state", learning.status === "not_started" ? "Não iniciado" : learning.status);
  setText("learning-steps", formatNumber(learning.optimization_steps));
  setText("learning-train-loss", learning.training_loss === null ? unavailable : learning.training_loss.toFixed(4));
  setText("learning-validation-loss", learning.validation_loss === null ? unavailable : learning.validation_loss.toFixed(4));
  const replay = learning.replay_buffer;
  setText(
    "replay-buffer-summary",
    replay.items === null
      ? "Replay buffer indisponível"
      : `Replay buffer: ${formatNumber(replay.items)} / ${formatNumber(replay.capacity)} exemplos aprovados · treino não iniciado`,
  );

  setText("working-items", memoryValue(memory.working, "items", formatNumber));
  setText("working-bytes", memoryValue(memory.working, "bytes", formatBytes));
  setText("episodic-items", memoryValue(memory.episodic, "items", formatNumber));
  setText("episodic-bytes", memoryValue(memory.episodic, "bytes", formatBytes));
  setText(
    "episodic-memory-status",
    memory.episodic.status === "available" ? "ATIVA" : "DESATIVADA",
  );
  setText(
    "episodic-archive-summary",
    `Arquivados: ${formatNumber(memory.episodic.archived_items)} · limite ativo: ${formatNumber(memory.episodic.active_limit)}`,
  );
  setText("semantic-items", memoryValue(memory.semantic, "items", formatNumber));
  setText("semantic-bytes", memoryValue(memory.semantic, "bytes", formatBytes));
  setText("checkpoint-count", memoryValue(storage.checkpoints, "count", formatNumber));
  setText("checkpoint-bytes", memoryValue(storage.checkpoints, "bytes", formatBytes));
  setText("activity-conversations", formatNumber(activity.conversations));
  setText("activity-moral", formatNumber(moral.assessed_memories));
  setText(
    "activity-moral-status",
    moral.status === "ready"
      ? "Modelo validado · sem ações automáticas"
      : "Sem modelo treinado e validado",
  );
  setText("preferences-count", `${formatNumber(activity.preferences)} preferências`);
  setText(
    "personality-status",
    personality.status === "recording_only" ? "REGISTRO APENAS" : personality.status,
  );
  renderTimeline(activity.timeline);
}

function setConnection(connected, live = connected) {
  byId("connection-dot").classList.toggle("connected", connected);
  setText("connection-label", connected ? "API conectada" : "API offline");
  setText("live-status", live ? "AO VIVO" : connected ? "HTTP" : "OFFLINE");
}

async function requestApi(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(options.headers ?? {}),
    },
  });
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(typeof payload.detail === "string" ? payload.detail : `API respondeu ${response.status}`);
  }
  return payload;
}

function setChatStatus(slot, message, error = false) {
  const status = byId(`chat-status-${slot}`);
  status.textContent = message;
  status.classList.toggle("error", error);
}

function renderChatMessage(slot, message) {
  const item = document.createElement("article");
  item.className = `chat-message ${message.role}`;

  const heading = document.createElement("div");
  heading.className = "chat-message-heading";
  heading.textContent = message.role === "user" ? "Você" : "Genesis";
  const content = document.createElement("p");
  content.textContent = message.content;
  item.append(heading, content);

  for (const correction of message.corrections ?? []) {
    const recorded = document.createElement("div");
    recorded.className = "correction-record";
    const label = document.createElement("strong");
    if (correction.training_event_status === "pending_review") {
      label.textContent = "Correção explícita · pendente de revisão";
    } else if (correction.training_event_status === "ineligible") {
      label.textContent = "Correção explícita · sem contexto de treino";
    } else if (correction.training_event_status === "approved") {
      label.textContent = correction.replay_buffered
        ? "Correção aprovada · no replay, ainda não treinada"
        : "Correção aprovada · fora do replay por limite";
    } else if (correction.training_event_status === "rejected") {
      label.textContent = "Correção rejeitada · não treinada";
    } else {
      label.textContent = "Correção explícita · não treinada";
    }
    const correctedContent = document.createElement("p");
    correctedContent.textContent = correction.corrected_content;
    recorded.append(label, correctedContent);
    item.append(recorded);
  }

  if (message.role === "assistant") {
    const correctionButton = document.createElement("button");
    correctionButton.className = "correction-toggle";
    correctionButton.type = "button";
    correctionButton.textContent = "Corrigir resposta";

    const correctionForm = document.createElement("form");
    correctionForm.className = "correction-form";
    correctionForm.hidden = true;
    const correctionInput = document.createElement("textarea");
    correctionInput.id = `correction-${message.id}`;
    correctionInput.maxLength = 16_000;
    correctionInput.rows = 2;
    correctionInput.placeholder = "Escreva a correção explícita...";
    correctionInput.required = true;
    const correctionLabel = document.createElement("label");
    correctionLabel.className = "sr-only";
    correctionLabel.htmlFor = correctionInput.id;
    correctionLabel.textContent = "Correção explícita da resposta";
    const submit = document.createElement("button");
    submit.className = "send-button";
    submit.type = "submit";
    submit.textContent = "Registrar correção";
    correctionForm.append(correctionLabel, correctionInput, submit);

    correctionButton.addEventListener("click", () => {
      correctionForm.hidden = false;
      correctionInput.focus();
    });
    correctionForm.addEventListener("submit", async (event) => {
      event.preventDefault();
      submit.disabled = true;
      try {
        const correction = await requestApi(`/api/messages/${encodeURIComponent(message.id)}/corrections`, {
          method: "POST",
          body: JSON.stringify({ content: correctionInput.value }),
        });
        correctionInput.value = "";
        correctionForm.hidden = true;
        await loadChat(slot);
        setChatStatus(
          slot,
          correction.training_event_status === "pending_review"
            ? "Correção registrada com proveniência; pendente de aprovação explícita."
            : "Correção salva, mas sem contexto suficiente para treinamento.",
        );
      } catch (error) {
        setChatStatus(slot, error.message, true);
      } finally {
        submit.disabled = false;
      }
    });
    item.append(correctionButton, correctionForm);
  }

  return item;
}

async function loadChat(slot) {
  const conversation = chatSlots[slot];
  if (!conversation) return;
  const detail = await requestApi(`/api/conversations/${encodeURIComponent(conversation.id)}`);
  setText(`chat-title-${slot}`, detail.title);
  setText(
    `chat-count-${slot}`,
    `${detail.message_count} ${detail.message_count === 1 ? "mensagem" : "mensagens"}`,
  );
  const log = byId(`chat-log-${slot}`);
  if (detail.messages.length) {
    log.replaceChildren(...detail.messages.map((message) => renderChatMessage(slot, message)));
  } else {
    const empty = document.createElement("p");
    empty.className = "chat-empty";
    empty.textContent = "Nenhuma mensagem neste histórico.";
    log.replaceChildren(empty);
  }
  log.scrollTop = log.scrollHeight;
  byId(`chat-form-${slot}`).querySelector('button[type="submit"]').disabled = false;
}

async function loadChats() {
  if (chatsLoading) return;
  chatsLoading = true;
  try {
    if (!chatsInitialized) {
      const conversations = await requestApi("/api/conversations");
      chatSlots = conversations.slice(0, 2);
      while (chatSlots.length < 2) {
        const slot = chatSlots.length + 1;
        const conversation = await requestApi("/api/conversations", {
          method: "POST",
          body: JSON.stringify({ title: `Chat ${slot}` }),
        });
        chatSlots.push(conversation);
      }
      chatsInitialized = true;
    }
    await Promise.all(chatSlots.map((_, slot) => loadChat(slot)));
    chatSlots.forEach((_, slot) => setChatStatus(slot, ""));
  } catch (error) {
    for (let slot = 0; slot < 2; slot += 1) {
      setChatStatus(slot, `Não foi possível carregar o histórico: ${error.message}`, true);
    }
  } finally {
    chatsLoading = false;
  }
}

document.querySelectorAll(".chat-composer").forEach((form, slot) => {
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const input = byId(`chat-input-${slot}`);
    const submit = form.querySelector('button[type="submit"]');
    const content = input.value;
    submit.disabled = true;
    setChatStatus(slot, "Salvando mensagem...");
    try {
      const result = await requestApi(
        `/api/conversations/${encodeURIComponent(chatSlots[slot].id)}/messages`,
        { method: "POST", body: JSON.stringify({ content }) },
      );
      input.value = "";
      await loadChat(slot);
      setChatStatus(slot, result.generation.reason);
    } catch (error) {
      setChatStatus(slot, `Falha ao salvar: ${error.message}`, true);
    } finally {
      submit.disabled = false;
    }
  });
});

function showView(name) {
  document.querySelectorAll(".view").forEach((view) => view.classList.toggle("active", view.id === `view-${name}`));
  document.querySelectorAll(".nav-item").forEach((item) => item.classList.toggle("active", item.dataset.view === name));
  const active = document.querySelector(`.nav-item[data-view="${name}"]`);
  setText("current-section", active ? active.textContent.trim() : "Visão geral");
  if (name === "conversations") void loadChats();
}

document.querySelectorAll(".nav-item").forEach((item) => {
  item.addEventListener("click", () => showView(item.dataset.view));
});
document.querySelectorAll("[data-open-view]").forEach((item) => {
  item.addEventListener("click", () => showView(item.dataset.openView));
});

async function fetchSnapshot() {
  const response = await fetch("/api/dashboard/summary", { cache: "no-store" });
  if (!response.ok) throw new Error(`Dashboard API respondeu ${response.status}`);
  render(await response.json());
}

function connectSocket() {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  socket = new WebSocket(`${protocol}//${window.location.host}/ws/dashboard`);
  socket.addEventListener("open", () => {
    window.clearInterval(fallbackTimer);
    window.clearTimeout(reconnectTimer);
    setConnection(true);
    socket.send("refresh");
    socketTimer = window.setInterval(() => {
      if (socket.readyState === WebSocket.OPEN) socket.send("refresh");
    }, 5000);
  });
  socket.addEventListener("message", (event) => {
    render(JSON.parse(event.data));
    setConnection(true);
  });
  socket.addEventListener("close", () => {
    window.clearInterval(socketTimer);
    setConnection(false);
    if (!fallbackTimer) {
      fallbackTimer = window.setInterval(
        () => fetchSnapshot().then(() => setConnection(true, false)).catch(() => setConnection(false)),
        10000,
      );
    }
    reconnectTimer = window.setTimeout(connectSocket, 5000);
  });
  socket.addEventListener("error", () => setConnection(false));
}

connectSocket();
byId("refresh-button").addEventListener("click", () => {
  if (socket.readyState === WebSocket.OPEN) socket.send("refresh");
  else fetchSnapshot().then(() => setConnection(true, false)).catch(() => setConnection(false));
  if (document.getElementById("view-conversations").classList.contains("active")) {
    void loadChats();
  }
});
