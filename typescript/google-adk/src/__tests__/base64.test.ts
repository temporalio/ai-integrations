import test from 'ava';

import { decodeBase64 } from '../base64';

test('decodeBase64 matches atob', (t) => {
  const bytes = String.fromCharCode(...Array.from({ length: 256 }, (_, i) => i));
  for (const input of [
    '',
    'aGVsbG8=',
    'aGVsbG8',
    'aGVs bG8=\n',
    'YQ==',
    'YWI=',
    'YWJj',
    Buffer.from(bytes, 'latin1').toString('base64'),
  ]) {
    t.is(decodeBase64(input), atob(input), input);
  }
  for (const input of ['a', 'aGVsbG8*', 'YQ=a', '====']) {
    t.throws(() => atob(input), undefined, input);
    t.throws(() => decodeBase64(input), { name: 'InvalidCharacterError' }, input);
  }
});
