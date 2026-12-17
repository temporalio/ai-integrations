import { readFileSync, writeFileSync } from 'node:fs';

const { imports } = JSON.parse(readFileSync('package.json', 'utf8'));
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
