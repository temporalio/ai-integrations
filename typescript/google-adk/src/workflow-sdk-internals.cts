// The older SDK resolves these extensionless paths through CommonJS. Newer
// versions expose the same paths through their package exports.
export { getActivator } from '@temporalio/workflow/lib/global-attributes';
export { untrackPromise } from '@temporalio/workflow/lib/stack-helpers';
