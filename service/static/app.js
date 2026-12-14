"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const state = {mode: "answer", busy: false, results: [], selected: null};
  const modes = {
    answer: {label: "Черновик RAG", send: "Подготовить черновик", description: "Ансамбль → поиск → Mistral → проверка цитат"},
    classify: {label: "Классификация", send: "Определить интент", description: "Только ансамбль · без поиска и LLM"},
    retrieve: {label: "Поиск", send: "Найти материалы", description: "Пять документов · без классификации и LLM"}
  };
  const errors = {
    llm_busy: "Генерация занята другим запросом. Повторите попытку после его завершения.",
    llm_timeout: "Модель не ответила за отведённое время. Проверьте состояние сервиса перед повтором.",
    llm_unavailable: "LLM недоступна. Проверьте контейнер llm. Классификация и поиск могут оставаться доступными.",
    llm_invalid_evidence: "Черновик отклонён: источник или точная цитата не прошли проверку.",
    llm_incomplete_output: "Модель не завершила ответ. Черновик не показан.",
    llm_invalid_response: "Ответ модели имеет некорректный формат. Черновик не показан.",
    llm_request_rejected: "Провайдер отклонил параметры запроса. Проверьте конфигурацию модели и формат API.",
    llm_model_mismatch: "Провайдер вернул ответ от другой модели. Черновик отклонён.",
    pipeline_not_initialized: "RAG не инициализирован. Запустите полный стек скриптом 20 или 22.",
    retrieval_not_ready: "Поиск ещё не готов. Проверьте загрузку индекса базы знаний.",
    classifier_not_ready: "Классификатор ещё не готов. Проверьте загрузку моделей.",
    network: "Нет связи с API. Проверьте Docker и адрес сервиса.",
    client_timeout: "Ожидание ответа превысило 145 секунд. Обработка на сервере могла продолжиться; проверьте его состояние перед повтором."
  };
  function node(tag, text, cls) {
    const element = document.createElement(tag);
    if (text !== undefined && text !== null) element.textContent = String(text);
    if (cls) element.className = cls;
    return element;
  }
  function percent(value) {
    return typeof value === "number" && Number.isFinite(value) ? (value * 100).toFixed(1) + "%" : "—";
  }
  function actionButton(label, callback) {
    const button = node("button", label, "text-button");
    button.type = "button";
    button.addEventListener("click", callback);
    return button;
  }
  async function copy(text, button) {
    try { await navigator.clipboard.writeText(text); button.textContent = "Скопировано"; }
    catch { button.textContent = "Не удалось скопировать"; }
  }
  function switchTab(id) {
    document.querySelectorAll("[data-tab]").forEach(button => {
      const active = button.dataset.tab === id;
      button.setAttribute("aria-selected", String(active));
      button.tabIndex = active ? 0 : -1;
      $(button.dataset.tab).hidden = !active;
    });
  }
  document.querySelectorAll("[data-tab]").forEach((button, index, buttons) => {
    button.addEventListener("click", () => switchTab(button.dataset.tab));
    button.addEventListener("keydown", event => {
      if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
      event.preventDefault();
      const next = event.key === "Home" ? 0 : event.key === "End" ? buttons.length - 1 : (index + (event.key === "ArrowRight" ? 1 : -1) + buttons.length) % buttons.length;
      switchTab(buttons[next].dataset.tab); buttons[next].focus();
    });
  });
  function setMode(mode) {
    if (state.busy) return;
    state.mode = mode;
    document.querySelectorAll("[data-mode]").forEach(button => {
      const active = button.dataset.mode === mode;
      button.classList.toggle("active", active);
      button.setAttribute("aria-pressed", String(active));
    });
    $("method-wrap").hidden = mode !== "retrieve";
    $("send").textContent = modes[mode].send + " ↑";
    $("mode-description").textContent = modes[mode].description;
  }
  document.querySelectorAll("[data-mode]").forEach(button => button.addEventListener("click", () => setMode(button.dataset.mode)));
  document.querySelectorAll("[data-example]").forEach(button => button.addEventListener("click", () => {
    $("question").value = button.dataset.example;
    updateCount(); $("question").focus();
  }));
  function updateCount() { $("counter").textContent = $("question").value.length + " / 4000"; $("question").setCustomValidity(""); }
  $("question").addEventListener("input", updateCount);
  $("question").addEventListener("keydown", event => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); $("composer").requestSubmit(); }
  });
  function scrollBottom() { $("timeline").scrollTop = $("timeline").scrollHeight; }
  function block(title) {
    const element = node("div", null, "analysis-block");
    element.append(node("h3", title, "section-label")); return element;
  }
  function inspect(result) {
    state.selected = result;
    document.querySelectorAll(".result-card").forEach(card => card.classList.remove("selected"));
    result.card.classList.add("selected");
    $("selection-label").textContent = result.text.length > 95 ? result.text.slice(0, 95) + "…" : result.text;
    $("analysis").replaceChildren(); $("sources").replaceChildren(); $("json-panel").replaceChildren();
    const data = result.data;
    const classification = result.mode === "classify" ? data : data.classification;
    const documents = result.mode === "retrieve" ? (data.documents || []) : (data.sources || []);
    $("source-count").textContent = documents.length;
    const summary = block(result.error ? "ОШИБКА ОБРАБОТКИ" : "РЕЗУЛЬТАТ");
    summary.append(node("span", result.label, "badge" + (result.error ? " error" : data.status === "draft" ? " warn" : "")));
    if (data.reason) summary.append(node("p", data.reason, "reason"));
    if (result.mode === "answer" && !result.error) {
      summary.append(node("p", "Требуется проверка оператором. Автоматическая отправка отключена.", "info-note"));
      summary.append(node("p", "Черновик составлен из дословных фрагментов источников. Релевантность цитат вопросу автоматически не подтверждена.", "info-note"));
      if (data.escalate_to_human) summary.append(node("span", "Нужна передача оператору", "badge warn"));
    }
    if (result.error) { const errorText = node("p", result.message, "reason"); errorText.dataset.localizeUi = "true"; summary.append(errorText); }
    $("analysis").append(summary);
    if (classification) {
      const model = block("ПРЕДСКАЗАНИЕ АНСАМБЛЯ");
      model.append(node("div", classification.intent, "intent-name"));
      const confidence = node("div", percent(classification.confidence), "confidence");
      confidence.append(node("small", "уверенность")); model.append(confidence);
      model.append(node("span", classification.fallback ? "Низкая уверенность · review" : "Интент назначен · classified", "badge" + (classification.fallback ? " warn" : "")));
      model.append(node("p", "Вероятности не откалиброваны. Уверенность в интенте не означает правильность ответа.", "info-note"));
      if (result.mode === "classify") model.append(node("p", "Флаг fallback не запускает LLM автоматически. Для ответа выберите «Черновик RAG».", "info-note"));
      $("analysis").append(model);
      const candidates = block("КАНДИДАТЫ КЛАССИФИКАТОРА");
      (classification.candidates || []).forEach(item => {
        const row = node("div", null, "candidate");
        const label = node("div", null, "candidate-label");
        label.append(node("span", item.intent), node("span", percent(item.confidence)));
        const bar = node("progress"); bar.max = 1;
        bar.value = Number.isFinite(item.confidence) ? Math.min(1, Math.max(0, item.confidence)) : 0;
        bar.setAttribute("aria-label", item.intent + ": " + percent(item.confidence));
        row.append(label, bar); candidates.append(row);
      });
      $("analysis").append(candidates);
    }
    if (result.mode === "retrieve" && !result.error) {
      const retrieval = block("ПОИСК ДОКУМЕНТОВ");
      retrieval.append(node("p", "Метод: " + data.method + " · " + data.score_kind, "reason"));
      retrieval.append(node("p", "Оценки поиска не являются вероятностями. Наличие кандидатов не подтверждает, что база может ответить на вопрос.", "info-note"));
      $("analysis").append(retrieval);
    }
    if (data.timings_ms) {
      const timing = block("ВРЕМЯ ОБРАБОТКИ");
      const labels = {classification: "Классификация", retrieval: "Поиск", generation: "Генерация", validation: "Проверка цитат", total: "Всего"};
      Object.entries(labels).forEach(([key, label]) => {
        if (typeof data.timings_ms[key] === "number") timing.append(node("div", label + ": " + (data.timings_ms[key] / 1000).toFixed(2) + " с", "metadata"));
      });
      $("analysis").append(timing);
    }
    const meta = node("div", null, "metadata");
    [["Запрос", data.request_id || result.requestId], ["Модель", data.llm_model], ["Ансамбль", classification?.model_version], ["База", data.kb_version], ["Промпт", data.prompt_version]].forEach(([key, value]) => { if (value) meta.append(node("div", key + ": " + value)); });
    $("analysis").append(meta);
    if (!documents.length) $("sources").append(node("p", result.error ? "Запрос завершился ошибкой. Проверенные источники отсутствуют." : result.mode === "classify" ? "Классификация не обращается к базе знаний. Источники не запрашивались." : "Ответ с источниками не сформирован. Идентификаторы найденных кандидатов можно посмотреть в JSON.", "muted"));
    documents.forEach(doc => {
      const article = node("article", null, "source");
      article.append(node("h3", doc.title), node("div", doc.document_id + " · v" + doc.version, "metadata"));
      article.append(node("div", doc.source, "metadata"));
      if (typeof doc.score === "number") article.append(node("div", "Оценка поиска: " + doc.score.toFixed(4) + " · не вероятность", "metadata"));
      article.append(node("p", "Демонстрационная статья · правила банка не проверены", "info-note"));
      (data.claims || []).filter(claim => claim.document_id === doc.document_id).forEach(claim => {
        article.append(node("p", claim.text), node("blockquote", claim.quote));
      });
      const details = node("details"); details.append(node("summary", "Полный текст статьи"), node("p", doc.content)); article.append(details);
      $("sources").append(article);
    });
    const pre = node("pre", JSON.stringify(data, null, 2), "raw-json");
    $("json-panel").append(actionButton("Копировать JSON", event => copy(pre.textContent, event.currentTarget)), pre);
  }
  function renderResult(result, pending) {
    pending.remove();
    const wrapper = node("article", null, "message");
    const label = node("div", "SUPPORT INTELLIGENCE · " + modes[result.mode].label, "message-label");
    const card = node("div", null, "result-card"); result.card = card;
    const header = node("div", null, "result-header");
    const data = result.data;
    let message;
    if (result.error) { result.label = "Запрос не выполнен"; message = result.message; }
    else if (result.mode === "classify") { result.label = "Интент определён"; message = data.intent; }
    else if (result.mode === "retrieve") { result.label = "Материалы найдены"; message = "Найдено документов: " + data.documents.length + ". Откройте вкладку «Источники», чтобы проверить выдачу."; }
    else if (data.status === "draft") { result.label = "Черновик по цитатам · проверьте"; message = data.suggested_reply; }
    else if (data.status === "clarify") { result.label = "Нужно уточнение"; message = data.clarification; }
    else if (data.status === "out_of_scope") { result.label = "Вне тематики сервиса"; message = data.user_message || data.reason; }
    else if (data.status === "unsupported") { result.label = "Нет инструкции в базе"; message = data.user_message || data.reason; }
    else if (data.status === "escalate") { result.label = "Требуется сотрудник банка"; message = data.user_message || data.reason; }
    else { result.label = "Неизвестный результат API"; message = "Откройте JSON для проверки контракта ответа."; }
    header.append(node("span", result.label, "badge" + (result.error ? " error" : result.mode === "answer" ? " warn" : "")));
    header.append(node("span", result.seconds.toFixed(1) + " с", "metadata"));
    const responseText = node("p", message, "result-text");
    if (result.error || result.mode === "retrieve") responseText.dataset.localizeUi = "true";
    card.append(header, responseText);
    if (result.mode === "answer" && !result.error) card.append(node("div", {
      draft: "Не отправляйте клиенту без проверки источников и содержания.",
      out_of_scope: "Модель определила запрос как посторонний. Передача банковскому оператору не назначена.",
      unsupported: "Пробел в базе знаний. Предсказание интента не заменяет отсутствующую инструкцию.",
      clarify: "Для следующего запроса опишите проблему целиком: история не передаётся модели.",
      escalate: "Нужен сотрудник банка. Реальная передача в поддержку не выполняется автоматически."
    }[data.status] || "Проверьте исходный ответ API.", "review-note"));
    const footer = node("div", null, "result-footer");
    footer.append(node("span", result.error ? "Ответ не сформирован" : "Каждый запрос обработан независимо"));
    const actions = node("div", null, "result-actions");
    actions.append(actionButton("Разбор", () => { inspect(result); switchTab("analysis"); }));
    if (!result.error && result.mode === "answer" && data.status === "draft") actions.append(actionButton("Копировать", event => copy(data.suggested_reply, event.currentTarget)));
    footer.append(actions); card.append(footer); wrapper.append(label, card); $("timeline").append(wrapper);
    state.results.push(result); inspect(result); switchTab("analysis"); scrollBottom();
    $("announcement").textContent = result.label;
  }
  function setBusy(busy) {
    state.busy = busy;
    document.querySelectorAll("[data-mode], [data-example], #send, #clear, #clear-mobile, #method").forEach(button => { button.disabled = busy; });
    $("question").disabled = busy;
    if (!busy) { setMode(state.mode); $("question").focus(); }
  }
  $("composer").addEventListener("submit", async event => {
    event.preventDefault();
    const text = $("question").value.trim();
    if (state.busy) return;
    if (!text || text.length > 4000) {
      $("question").setCustomValidity(window.SupportI18n.translate("Введите от 1 до 4000 символов, кроме пробелов."));
      $("question").reportValidity(); return;
    }
    const mode = state.mode;
    const payload = mode === "retrieve" ? {text, method: $("method").value, top_k: 5} : {text};
    $("welcome").hidden = true;
    const user = node("article", null, "message user"); user.append(node("div", "ОБРАЩЕНИЕ КЛИЕНТА", "message-label"), node("div", text, "user-text"));
    $("timeline").append(user);
    const pending = node("div", null, "message result-card pending");
    const pendingText = node("span", "Обрабатываем запрос…"); pending.append(node("span", null, "spinner"), pendingText); $("timeline").append(pending);
    $("question").value = ""; updateCount(); setBusy(true); scrollBottom();
    $("announcement").textContent = "Запрос отправлен. Ожидайте результат.";
    const started = performance.now();
    const timer = setInterval(() => { pendingText.textContent = "Обрабатываем запрос · " + Math.floor((performance.now() - started) / 1000) + " с"; }, 1000);
    const controller = new AbortController(); const timeout = setTimeout(() => controller.abort(), 145000);
    const result = {text, mode, data: {}, error: false};
    try {
      const response = await fetch("/v1/" + mode, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload), signal: controller.signal});
      result.requestId = response.headers.get("X-Request-ID");
      result.data = await response.json();
      if (!response.ok) {
        result.error = true;
        result.message = errors[result.data.error] || (response.status === 422 ? "Запрос не прошёл проверку. Допустимо от 1 до 4000 символов." : "Сервис не смог обработать запрос. Проверьте состояние контейнеров.");
        result.message += " HTTP " + response.status + ".";
      }
    } catch (error) {
      result.error = true; const code = error.name === "AbortError" ? "client_timeout" : "network";
      result.data = {error: code}; result.message = errors[code];
    } finally {
      clearInterval(timer); clearTimeout(timeout); result.seconds = (performance.now() - started) / 1000;
      renderResult(result, pending); setBusy(false); refreshHealth();
    }
  });
  function clearSession() {
    if (state.busy) return;
    $("timeline").querySelectorAll(".message").forEach(element => element.remove());
    $("welcome").hidden = false; state.results = []; state.selected = null;
    $("analysis").replaceChildren(node("p", "Отправьте новое обращение, чтобы увидеть разбор.", "muted"));
    $("sources").replaceChildren(node("p", "Источники ещё не выбраны.", "muted"));
    $("json-panel").replaceChildren(node("p", "Исходный ответ API ещё не получен.", "muted"));
    $("selection-label").textContent = "Результат ещё не выбран"; $("source-count").textContent = "0";
    $("question").value = ""; updateCount(); switchTab("analysis"); $("question").focus();
    $("announcement").textContent = "Сессия очищена. Сообщения не сохранялись в браузере.";
  }
  $("clear").addEventListener("click", clearSession);
  $("clear-mobile").addEventListener("click", clearSession);
  async function refreshHealth() {
    if (state.busy) return;
    const controller = new AbortController(); const timeout = setTimeout(() => controller.abort(), 6000);
    try {
      const response = await fetch("/health/ready", {signal: controller.signal, cache: "no-store"});
      const health = await response.json(); const ready = response.ok && health.answer_ready;
      $("health").className = "health " + (ready ? "ready" : "offline");
      $("health-text").textContent = ready ? "RAG доступен" : "RAG не готов";
      $("health").title = "Проверка доступности компонентов, не качества ответа";
      if (health.kb_version) {
        const kb = await fetch("/v1/knowledge", {signal: controller.signal});
        if (kb.ok) { const data = await kb.json(); $("kb-label").textContent = data.documents + " демо-статей · правила не проверены"; }
      }
    } catch (error) {
      $("health").className = "health offline";
      $("health-text").textContent = error.name === "AbortError" ? "Проверка задерживается" : "Нет связи с API";
    } finally { clearTimeout(timeout); }
  }
  refreshHealth(); setInterval(refreshHealth, 30000);
})();
