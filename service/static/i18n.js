"use strict";
(() => {
  // Only interface text is localized. Customer input, evidence and API JSON stay intact.
  const pairs = `
ЛОКАЛЬНЫЙ СТЕНД|LOCAL WORKSPACE
Рабочее место|Workspace
Очистить сессию|Clear session
РЕЖИМ РАБОТЫ|WORKSPACE MODE
Помощник оператора|Operator assistant
Черновики требуют проверки. Автоматическая отправка отключена.|Drafts require review. Automatic sending is disabled.
Локальная обработка|Local processing
Обращения клиентов|Customer requests
Проверяем сервис|Checking service
Режим обработки|Processing mode
Черновик RAG|RAG draft
Классификация|Classification
Поиск|Retrieval
Метод|Method
Каждый запрос независим. История не передаётся модели. Вопросы — на английском.|Requests are independent. History is not sent to the model. Ask in English.
ОТ ОБРАЩЕНИЯ К ЧЕРНОВИКУ|FROM REQUEST TO REVIEWABLE DRAFT
Разберите вопрос.|Understand the request.
Проверьте основания ответа.|Check the supporting evidence.
Модели определят тему, найдут материалы и подготовят черновик. Источники и разбор появятся справа.|Identify the intent, retrieve guidance and prepare a draft. Inspect the evidence on the right.
Карта в банкомате|Card retained by an ATM
Активация карты|Activate a card
Вне возможностей сервиса|Requires account access
Неоднозначный вопрос|Ambiguous request
Обращение клиента на английском|Customer request in English
Введите обращение клиента на английском…|Enter a customer request in English…
Ансамбль → поиск → Mistral → проверка цитат|Ensemble → retrieval → Mistral → evidence checks
Подготовить черновик|Prepare draft
Enter — отправить · Shift + Enter — новая строка|Enter to submit · Shift + Enter for a new line
ПРОЗРАЧНОСТЬ РЕШЕНИЯ|DECISION TRANSPARENCY
Разбор обращения|Request analysis
Результат ещё не выбран|No result selected
Решение|Decision
Источники|Sources
Решение с основаниями|Evidence behind the decision
Здесь появятся интент, кандидаты ансамбля и ограничения ответа.|Intent, classifier candidates and response limitations will appear here.
Источники появятся после поиска или генерации.|Sources will appear after retrieval or drafting.
Исходный ответ API появится после запроса.|The raw API response will appear after a request.
Демонстрационная база знаний|Demonstration knowledge base
Язык интерфейса|Interface language
Определить интент|Classify intent
Только ансамбль · без поиска и LLM|Ensemble only · no retrieval or LLM
Найти материалы|Find documents
Пять документов · без классификации и LLM|Five documents · no classification or LLM
Генерация занята другим запросом. Повторите попытку после его завершения.|Generation is busy. Try again after the current request finishes.
Модель не ответила за отведённое время. Проверьте состояние сервиса перед повтором.|The model timed out. Check the service before retrying.
LLM недоступна. Проверьте контейнер llm. Классификация и поиск могут оставаться доступными.|The LLM is unavailable. Check the llm container. Classification and retrieval may still be available.
Черновик отклонён: источник или точная цитата не прошли проверку.|Draft rejected: a source or quotation failed validation.
Модель не завершила ответ. Черновик не показан.|The model did not finish its response. No draft is shown.
Ответ модели имеет некорректный формат. Черновик не показан.|Invalid model response format. No draft is shown.
Провайдер отклонил параметры запроса. Проверьте конфигурацию модели и формат API.|The provider rejected the request parameters. Check model and API configuration.
Провайдер вернул ответ от другой модели. Черновик отклонён.|The provider returned a different model. Draft rejected.
RAG не инициализирован. Запустите полный стек скриптом 20 или 22.|RAG is not initialized. Start the full stack with script 20 or 22.
Поиск ещё не готов. Проверьте загрузку индекса базы знаний.|Retrieval is not ready. Check the knowledge index.
Классификатор ещё не готов. Проверьте загрузку моделей.|The classifier is not ready. Check model loading.
Нет связи с API. Проверьте Docker и адрес сервиса.|Cannot reach the API. Check Docker and the service address.
Ожидание ответа превысило 145 секунд. Обработка на сервере могла продолжиться; проверьте его состояние перед повтором.|The response exceeded 145 seconds. Server processing may continue; check its state before retrying.
Скопировано|Copied
Не удалось скопировать|Copy failed
ОШИБКА ОБРАБОТКИ|PROCESSING ERROR
РЕЗУЛЬТАТ|RESULT
Требуется проверка оператором. Автоматическая отправка отключена.|Operator review is required. Automatic sending is disabled.
Черновик составлен из дословных фрагментов источников. Релевантность цитат вопросу автоматически не подтверждена.|The draft uses exact source quotations. Their relevance to the question is not automatically verified.
Нужна передача оператору|Staff assistance required
ПРЕДСКАЗАНИЕ АНСАМБЛЯ|ENSEMBLE PREDICTION
уверенность|confidence
Низкая уверенность · review|Low confidence · review
Интент назначен · classified|Intent assigned · classified
Вероятности не откалиброваны. Уверенность в интенте не означает правильность ответа.|Probabilities are uncalibrated. Intent confidence does not establish answer correctness.
Флаг fallback не запускает LLM автоматически. Для ответа выберите «Черновик RAG».|The fallback flag does not invoke the LLM. Select RAG draft to prepare a response.
КАНДИДАТЫ КЛАССИФИКАТОРА|CLASSIFIER CANDIDATES
ПОИСК ДОКУМЕНТОВ|DOCUMENT RETRIEVAL
Оценки поиска не являются вероятностями. Наличие кандидатов не подтверждает, что база может ответить на вопрос.|Retrieval scores are not probabilities. Candidates do not establish answerability.
ВРЕМЯ ОБРАБОТКИ|PROCESSING TIME
Генерация|Generation
Проверка цитат|Evidence validation
Всего|Total
Запрос|Request
Модель|Model
Ансамбль|Ensemble
База|Knowledge base
Промпт|Prompt
Запрос завершился ошибкой. Проверенные источники отсутствуют.|The request failed. No validated sources are available.
Классификация не обращается к базе знаний. Источники не запрашивались.|Classification does not query the knowledge base. No sources were requested.
Ответ с источниками не сформирован. Идентификаторы найденных кандидатов можно посмотреть в JSON.|No sourced draft was produced. Retrieved candidate IDs are available in JSON.
Оценка поиска|Retrieval score
не вероятность|not a probability
Демонстрационная статья · правила банка не проверены|Demo article · bank policies are unverified
Полный текст статьи|Full article
Копировать JSON|Copy JSON
Запрос не выполнен|Request failed
Интент определён|Intent classified
Материалы найдены|Documents retrieved
Найдено документов|Documents found
Откройте вкладку «Источники», чтобы проверить выдачу.|Open Sources to inspect the results.
Черновик по цитатам · проверьте|Extractive draft · review required
Нужно уточнение|Clarification needed
Вне тематики сервиса|Out of scope
Нет инструкции в базе|Not covered by the knowledge base
Требуется сотрудник банка|Bank staff required
Неизвестный результат API|Unknown API result
Откройте JSON для проверки контракта ответа.|Inspect JSON to check the response contract.
Не отправляйте клиенту без проверки источников и содержания.|Review the sources and content before sending to a customer.
Модель определила запрос как посторонний. Передача банковскому оператору не назначена.|The model classified this request as out of scope. No bank staff escalation was assigned.
Пробел в базе знаний. Предсказание интента не заменяет отсутствующую инструкцию.|Knowledge coverage gap. An intent prediction cannot replace missing guidance.
Для следующего запроса опишите проблему целиком: история не передаётся модели.|Describe the full issue in the next request: history is not sent to the model.
Нужен сотрудник банка. Реальная передача в поддержку не выполняется автоматически.|Bank staff assistance is needed. No actual support handoff occurs automatically.
Проверьте исходный ответ API.|Inspect the raw API response.
Ответ не сформирован|No draft produced
Каждый запрос обработан независимо|Each request is processed independently
Разбор|Analysis
Копировать|Copy
Введите от 1 до 4000 символов, кроме пробелов.|Enter 1–4000 characters, not just whitespace.
ОБРАЩЕНИЕ КЛИЕНТА|CUSTOMER REQUEST
Обрабатываем запрос…|Processing request…
Обрабатываем запрос|Processing request
Запрос отправлен. Ожидайте результат.|Request submitted. Waiting for the result.
Запрос не прошёл проверку. Допустимо от 1 до 4000 символов.|Invalid request. Enter 1–4000 characters.
Сервис не смог обработать запрос. Проверьте состояние контейнеров.|The service could not process the request. Check container health.
Отправьте новое обращение, чтобы увидеть разбор.|Submit a new request to see the analysis.
Источники ещё не выбраны.|No sources selected yet.
Исходный ответ API ещё не получен.|No API response received yet.
Сессия очищена. Сообщения не сохранялись в браузере.|Session cleared. Messages were not persisted in browser storage.
RAG доступен|RAG available
RAG не готов|RAG not ready
Проверка доступности компонентов, не качества ответа|Component availability check, not an answer quality assessment
демо-статей · правила не проверены|demo articles · policies unverified
Проверка задерживается|Availability check delayed
Нет связи с API|API unreachable
Сообщения и результаты|Messages and results
Разбор выбранного результата|Selected result analysis
Раздел разбора|Analysis section
Навигация|Navigation
Support Intelligence, главная|Support Intelligence, home
Support Intelligence — рабочее место|Support Intelligence — workspace
`.trim().split("\n").map(line => line.split("|"));
  const entries = pairs.sort((a,b) => b[0].length - a[0].length);
  let language = "en";
  try { const saved = localStorage.getItem("support.ui.language"); if (["en","ru"].includes(saved)) language = saved; } catch {}
  const originals = new WeakMap();
  const rendered = new WeakMap();
  const attributes = new WeakMap();
  function translate(text, lang = language) {
    if (lang === "ru") return text;
    let result = text;
    // Replace complete authored UI phrases first; never apply this to API content.
    for (const [ru,en] of entries) result = result.split(ru).join(en);
    return result.replace(/(\d(?:\.\d+)?) с\b/gu, "$1 s").replace(/(\d(?:\.\d+)?) с$/u, "$1 s");
  }
  function protectedContent(element) {
    if (element.closest("[data-localize-ui]")) return false;
    return Boolean(element.closest(".user-text, .result-text, .reason, .raw-json, .intent-name, #selection-label, .source h3, .source blockquote") ||
      (element.closest(".source p") && !element.closest(".info-note")));
  }
  function refresh() {
    document.documentElement.lang = language;
    document.title = translate("Support Intelligence — рабочее место");
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    let text;
    while ((text = walker.nextNode())) {
      const parent = text.parentElement;
      if (!parent || parent.closest("script,style,select,option") || protectedContent(parent)) continue;
      if (!originals.has(text) || text.nodeValue !== rendered.get(text)) originals.set(text, text.nodeValue);
      const next = translate(originals.get(text));
      rendered.set(text, next);
      if (text.nodeValue !== next) text.nodeValue = next;
    }
    for (const element of document.querySelectorAll("[aria-label],[placeholder],[title]")) {
      if (protectedContent(element)) continue;
      let saved = attributes.get(element); if (!saved) { saved = {}; attributes.set(element,saved); }
      for (const attr of ["aria-label","placeholder","title"]) {
        if (!element.hasAttribute(attr)) continue;
        const current = element.getAttribute(attr);
        if (!saved[attr] || current !== saved[attr].rendered) saved[attr] = {original:current};
        saved[attr].rendered = translate(saved[attr].original);
        if (current !== saved[attr].rendered) element.setAttribute(attr,saved[attr].rendered);
      }
    }
    document.getElementById("ui-language").value = language;
  }
  document.getElementById("ui-language").addEventListener("change", event => {
    language = event.target.value;
    try { localStorage.setItem("support.ui.language",language); } catch {}
    refresh();
  });
  const observer = new MutationObserver(refresh);
  refresh();
  observer.observe(document.body,{subtree:true,childList:true,characterData:true,attributes:true,attributeFilter:["placeholder","title","aria-label"]});
  window.SupportI18n = {translate, get language() { return language; }};
})();
