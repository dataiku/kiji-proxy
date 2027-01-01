const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const ts = require('typescript');
const source = fs.readFileSync(path.join(__dirname, '../src/components/settings/disabledEntities.ts'), 'utf8');
const compiled = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 } });
const exported = {};
new Function('exports', compiled.outputText)(exported);
const after = exported.disabledAfterPatternChange;
const model = ['AGE', 'EMAIL'];

test('renaming or deleting a pattern keeps a built-in type of the same name unchecked', () => {
  assert.deepEqual(after(['AGE', 'EMAIL'], ['EMAIL'], ['COMPANY_EMAIL'], model), ['AGE', 'EMAIL']);
  assert.deepEqual(after(['EMAIL'], ['EMAIL'], [], model), ['EMAIL']);
});
test('a name that only the removed pattern produced is dropped', () => {
  assert.deepEqual(after(['AGE', 'MRN'], ['MRN'], ['PATIENT'], model), ['AGE']);
});
test('a name still used by another pattern is kept', () => {
  assert.deepEqual(after(['MRN'], ['MRN', 'X'], ['MRN'], model), ['MRN']);
});
test('without the model labels the name of a removed pattern is dropped', () => {
  assert.deepEqual(after(['AGE', 'EMAIL'], ['EMAIL'], [], null), ['AGE']);
});
