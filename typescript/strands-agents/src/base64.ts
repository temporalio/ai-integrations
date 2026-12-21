// atob and btoa for the Workflow sandbox of SDK 1.24.0, which has neither. These follow the Web
// API rules.

const ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';

function invalidCharacter(): Error {
  return Object.assign(new Error('Invalid character'), { name: 'InvalidCharacterError' });
}

/** Encode a Latin-1 string, as the Web `btoa` does. */
export function encodeBase64(value: string): string {
  const input = String(value);
  let output = '';
  for (let i = 0; i < input.length; i += 3) {
    const codes = [input.charCodeAt(i), input.charCodeAt(i + 1), input.charCodeAt(i + 2)];
    if (codes.some((code) => code > 255)) throw invalidCharacter();
    const [a, b, c] = codes as [number, number, number];
    const bits = (a << 16) | ((b || 0) << 8) | (c || 0);
    output += ALPHABET[(bits >> 18) & 63]! + ALPHABET[(bits >> 12) & 63]!;
    output += i + 1 < input.length ? ALPHABET[(bits >> 6) & 63]! : '=';
    output += i + 2 < input.length ? ALPHABET[bits & 63]! : '=';
  }
  return output;
}

/** Decode with the forgiving base64 rules of the Web `atob`, to a Latin-1 string. */
export function decodeBase64(value: string): string {
  let input = String(value).replace(/[\t\n\f\r ]/g, '');
  if (input.length % 4 === 0) input = input.replace(/={1,2}$/, '');
  if (input.length % 4 === 1 || /[^A-Za-z0-9+/]/.test(input)) throw invalidCharacter();
  let output = '';
  let bits = 0;
  let count = 0;
  for (const char of input) {
    // Keep only the bits not yet written. At most 14 are pending.
    bits = ((bits << 6) | ALPHABET.indexOf(char)) & 0xffff;
    count += 6;
    if (count >= 8) {
      count -= 8;
      output += String.fromCharCode((bits >> count) & 255);
    }
  }
  return output;
}
