const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { createRequire } = require('node:module');
const ts = require('typescript');

// Load the renderer's real initialization and bundled resources without a DOM.
// The detector falls back to English; tests select their language explicitly.
const entry = path.join(__dirname, '../src/i18n/index.ts');
const { outputText } = ts.transpileModule(fs.readFileSync(entry, 'utf8'), {
  compilerOptions: {
    module: ts.ModuleKind.CommonJS,
    target: ts.ScriptTarget.ES2020,
    esModuleInterop: true,
  },
});
const renderer = {};
new Function('require', 'exports', 'window', outputText)(
  createRequire(entry), renderer, {}
);
const i18n = renderer.default;

test('the French dashboard donut keeps its intentionally hidden label', async () => {
  for (const language of ['fr', 'fr-FR']) {
    await i18n.changeLanguage(language);
    assert.equal(i18n.resolvedLanguage, 'fr');
    assert.equal(i18n.t('composition.entities', { ns: 'dashboard' }), '');
  }
});

test('nonempty donut labels and missing-key fallbacks still render', async () => {
  await i18n.changeLanguage('en');
  assert.equal(i18n.t('composition.entities', { ns: 'dashboard' }), 'entities');
  await i18n.changeLanguage('fr');
  assert.equal(i18n.t('__missing_donut_label__', {
    ns: 'dashboard', defaultValue: '{{count}} entities', count: 3,
  }), '3 entities');
});
