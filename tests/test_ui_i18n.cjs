const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const path = require('node:path');
const source = fs.readFileSync(path.join(__dirname, '../service/static/i18n.js'), 'utf8');

function fixture(saved, blocked = false) {
  const handlers = {};
  const stored = {};
  const select = {value: '', addEventListener: (name, callback) => handlers[name] = callback};
  const parent = (protectedText = false) => ({closest: selector => {
    if (selector === '[data-localize-ui]') return false;
    return protectedText && selector.includes('.user-text');
  }});
  const label = {nodeValue: 'Классификация', parentElement: parent()};
  const customer = {nodeValue: 'Классификация', parentElement: parent(true)};
  const dynamic = {nodeValue: 'Найдено документов: 5. Откройте вкладку «Источники», чтобы проверить выдачу.', parentElement: parent()};
  const nodes = [label, customer, dynamic];
  let observer;
  const document = {documentElement: {}, body: {}, title: '',
    getElementById: () => select, querySelectorAll: () => [],
    createTreeWalker: () => {let i = 0; return {nextNode: () => nodes[i++] || null};}};
  const context = {window: {}, document, NodeFilter: {SHOW_TEXT:4},
    localStorage: {getItem: () => {if (blocked) throw Error('blocked'); return saved;},
      setItem: (key,value) => {if (blocked) throw Error('blocked'); stored[key] = value;}},
    MutationObserver: class {constructor(callback) {observer = callback;} observe() {}}};
  vm.runInNewContext(source, context);
  return {context, label, customer, dynamic, stored, refresh: () => observer(),
    change: language => handlers.change({target:{value:language}})};
}

test('English default, Russian restore, persistence, no translation of customer text', () => {
  const f = fixture(null);
  assert.equal(f.label.nodeValue, 'Classification');
  assert.equal(f.customer.nodeValue, 'Классификация');
  assert.match(f.dynamic.nodeValue, /^Documents found: 5/);
  f.change('ru');
  assert.equal(f.label.nodeValue, 'Классификация');
  assert.equal(f.stored['support.ui.language'], 'ru');
  f.change('en');
  assert.equal(f.label.nodeValue, 'Classification');
  f.refresh(); // Observer must not treat its own output as new authored text.
  f.change('ru');
  assert.equal(f.label.nodeValue, 'Классификация');
});

test('Saved language and dynamic updates use current language', () => {
  const f = fixture('ru');
  assert.equal(f.context.document.documentElement.lang, 'ru');
  f.change('en');
  f.label.nodeValue = 'Запрос не выполнен';
  f.refresh();
  assert.equal(f.label.nodeValue, 'Request failed');
  f.change('ru');
  assert.equal(f.label.nodeValue, 'Запрос не выполнен');
});

test('Storage denial is harmless; seconds are localized', () => {
  const f = fixture(null,true);
  f.change('ru'); f.change('en');
  assert.equal(f.context.window.SupportI18n.translate('Обрабатываем запрос · 17 с'), 'Processing request · 17 s');
  assert.equal(f.context.window.SupportI18n.translate('10 демо-статей · правила не проверены'), '10 demo articles · policies unverified');
});
