/**
 * Base64 decoding for the Workflow sandbox, which has no `atob`. `NexusMCPToolset` installs
 * it as `atob` in the Workflows that construct one.
 *
 * IMPORTANT: this module is part of the Workflow-sandbox import graph. It must
 * not import any worker-only module.
 */

const ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';

function invalidCharacter(): Error {
  return Object.assign(new Error('Invalid character'), { name: 'InvalidCharacterError' });
}

/**
 * Decode base64 to a binary string with the forgiving rules of the Web `atob` API: ASCII
 * whitespace is removed, and padding is optional.
 *
 * @throws Error named `InvalidCharacterError` if the input is not base64.
 */
export function decodeBase64(value: unknown): string {
  let input = String(value).replace(/[\t\n\f\r ]/g, '');
  if (input.length % 4 === 0) input = input.replace(/={1,2}$/, '');
  if (input.length % 4 === 1 || /[^A-Za-z0-9+/]/.test(input)) throw invalidCharacter();
  let output = '';
  let buffer = 0;
  let bits = 0;
  for (const char of input) {
    buffer = (buffer << 6) | ALPHABET.indexOf(char);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      output += String.fromCharCode((buffer >> bits) & 0xff);
      buffer &= (1 << bits) - 1;
    }
  }
  return output;
}
