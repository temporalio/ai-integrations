import { readFileSync, writeFileSync } from 'node:fs';
import { basename } from 'node:path/posix';

const { exports, imports } = JSON.parse(readFileSync('package.json', 'utf8'));
const esmPackage = { type: 'module' };
if (imports) {
  esmPackage.imports = Object.fromEntries(
    Object.entries(imports).map(([specifier, target]) => {
      const entry = typeof target === 'string' ? target : target.import;
      return [specifier, entry.replace(/^\.\/(?:lib|esm)\//, './')];
    })
  );
}
writeFileSync('esm/package.json', JSON.stringify(esmPackage) + '\n');

// A native entry keeps Node's former CommonJS default import alongside its named exports.
for (const conditions of Object.values(exports ?? {})) {
  const entry = conditions?.import;
  if (!entry?.default?.endsWith('.mjs') || !conditions.require) continue;

  const implementation = JSON.stringify(`./${basename(entry.default, '.mjs')}.js`);
  const facade = `import * as integration from ${implementation};\nexport * from ${implementation};\n`;
  writeFileSync(entry.default, `${facade}export default { ...integration };\n`);
  writeFileSync(entry.types, `${facade}export default integration;\n`);
}
