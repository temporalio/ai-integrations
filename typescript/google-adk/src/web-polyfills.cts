// Keep the synchronous loads inside the sandbox polyfill guards.
export function installStreamsPolyfill(): void {
  require('web-streams-polyfill/polyfill');
}

export function loadStructuredClone(): typeof globalThis.structuredClone {
  return require('@ungap/structured-clone').default;
}
