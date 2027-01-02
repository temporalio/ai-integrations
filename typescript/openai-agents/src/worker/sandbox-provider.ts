import { AsyncLocalStorage } from 'node:async_hooks';
import { randomUUID } from 'node:crypto';
import {
  UserError,
  getCurrentTrace,
  withCustomSpan,
  type ApplyPatchOperation,
  type ApplyPatchResult,
  type Editor,
} from '@openai/agents-core';
import type {
  SandboxClient,
  SandboxClientOptions,
  SandboxClientResumeOptions,
  SandboxSession,
  SandboxSessionSerializationOptions,
  SandboxSessionState,
} from '@openai/agents-core/sandbox';
import * as sandboxSdk from '@openai/agents-core/sandbox';
import * as sandboxInternalSdk from '@openai/agents-core/sandbox/internal';
import { ApplicationFailure } from '@temporalio/common';
import { requireFromPlugin } from '../node-require.cjs';
import { registerWorkerEnvVarContext } from '../common/worker-env-vars.js';
import {
  SANDBOX_CLIENT_CAN_REUSE_PRESERVED_OWNED_SESSION_SUFFIX,
  SANDBOX_CLIENT_CREATE_SUFFIX,
  SANDBOX_CLIENT_DELETE_SUFFIX,
  SANDBOX_CLIENT_RESUME_SUFFIX,
  SANDBOX_CLIENT_SERIALIZE_SESSION_STATE_SUFFIX,
  SANDBOX_CLIENT_WORKSPACE_ROOT_SUFFIX,
  SANDBOX_EDITOR_CREATE_FILE_SUFFIX,
  SANDBOX_EDITOR_DELETE_FILE_SUFFIX,
  SANDBOX_EDITOR_UPDATE_FILE_SUFFIX,
  SANDBOX_SESSION_APPLY_MANIFEST_SUFFIX,
  SANDBOX_SESSION_DELETE_SUFFIX,
  SANDBOX_SESSION_EXEC_COMMAND_SUFFIX,
  SANDBOX_SESSION_EXEC_SUFFIX,
  SANDBOX_SESSION_HYDRATE_WORKSPACE_SUFFIX,
  SANDBOX_SESSION_LIST_DIR_SUFFIX,
  SANDBOX_SESSION_MATERIALIZE_ENTRY_SUFFIX,
  SANDBOX_SESSION_PATH_EXISTS_SUFFIX,
  SANDBOX_SESSION_PERSIST_WORKSPACE_SUFFIX,
  SANDBOX_SESSION_READ_FILE_SUFFIX,
  SANDBOX_SESSION_RESOLVE_EXPOSED_PORT_SUFFIX,
  SANDBOX_SESSION_RUNNING_SUFFIX,
  SANDBOX_SESSION_SHUTDOWN_SUFFIX,
  SANDBOX_SESSION_START_SUFFIX,
  SANDBOX_SESSION_STOP_SUFFIX,
  SANDBOX_SESSION_VIEW_IMAGE_SUFFIX,
  SANDBOX_SESSION_WRITE_STDIN_SUFFIX,
  decodeEntry,
  decodeManifest,
  encodeManifest,
  encodeToolOutputImage,
  sandboxManifestFailure,
  sandboxSpanName,
  serializeSessionEnvelope,
  toSdkStateRecord,
  withTrustedManifest,
  type EncodedManifest,
  type SandboxApplyManifestInput,
  type SandboxCanReusePreservedOwnedSessionInput,
  type SandboxCreateSessionInput,
  type SandboxEditorInput,
  type SandboxExecInput,
  type SandboxHydrateWorkspaceInput,
  type SandboxLifecycleInput,
  type SandboxListDirInput,
  type SandboxMaterializeEntryInput,
  type SandboxPathExistsInput,
  type SandboxPersistWorkspaceInput,
  type SandboxReadFileInput,
  type SandboxResolveExposedPortInput,
  type SandboxResumeSessionInput,
  type SandboxSerializeSessionStateInput,
  type SandboxSessionResult,
  type SandboxSessionStateInput,
  type SandboxViewImageInput,
  type SandboxWriteStdinInput,
  type SerializedSandboxSessionState,
} from '../common/sandbox-activity-types.js';
import {
  findOtherSandboxSdk,
  findSandboxSdkByFormat,
  findSandboxSdkForManifest,
  isUnregisteredSandboxReference,
  loadSandboxSdkBuilds,
} from './sandbox-sdk.js';

export type ActivityFunction = (...args: any[]) => Promise<any>;

const { Manifest, SandboxError, SandboxMountError } = sandboxSdk;
const localSandboxSdk = { sandbox: sandboxSdk, internal: sandboxInternalSdk };

function sandboxSdkForManifest(manifest: sandboxSdk.Manifest) {
  return findSandboxSdkForManifest(manifest) ?? localSandboxSdk;
}

/** The `backendId`s of the backends that run the sandbox on the Worker's own machine. */
const ON_HOST_BACKEND_IDS = new Set(['docker', 'unix_local']);

// Plugin metadata carried in the session's providerState across Workflow serialization.
const MANIFEST_SDK_FORMAT_KEY = '__temporal_openai_agents_manifest_sdk_format';

const workerEnvVarStorageKey = Symbol.for('@temporalio/openai-agents.workerEnvVarStorage');
const scope = globalThis as typeof globalThis & { [workerEnvVarStorageKey]?: AsyncLocalStorage<readonly string[]> };
const workerEnvVarStorage = (scope[workerEnvVarStorageKey] ??= new AsyncLocalStorage());
registerWorkerEnvVarContext(() => workerEnvVarStorage.getStore());

/**
 * Temporal retries every Activity exception by default, so a SandboxError the agents library has
 * classified as terminal (`retryable === false`) is turned into a non-retryable ApplicationFailure. So
 * is any other UserError, such as a backend's refusal to resume, which a retry won't change.
 */
function translateSandboxErrors(fn: ActivityFunction): ActivityFunction {
  return async (...args: unknown[]) => {
    try {
      return await fn(...args);
    } catch (err: unknown) {
      if (isUnregisteredSandboxReference(err)) throw sandboxManifestFailure(err);
      if (err instanceof Error) {
        const type = await nonRetryableSandboxErrorType(err);
        if (type !== undefined) {
          throw ApplicationFailure.create({ message: err.message, type, nonRetryable: true, cause: err });
        }
      }
      throw err;
    }
  };
}

/** Whether Temporal fails an Activity that throws `err` without a retry, as `translateSandboxErrors` sees it. */
export async function isNonRetryable(err: unknown): Promise<boolean> {
  if (err instanceof ApplicationFailure) return err.nonRetryable === true;
  return err instanceof Error && (await nonRetryableSandboxErrorType(err)) !== undefined;
}

async function nonRetryableSandboxErrorType(err: Error): Promise<string | undefined> {
  const types = await matchingErrorTypes(err);
  if (types === undefined) return undefined;
  if (err instanceof types.SandboxError) return err.retryable === false ? err.code : undefined;
  return err.name;
}

const localErrorTypes = { SandboxError, SandboxMountError };

async function matchingErrorTypes(err: unknown): Promise<typeof localErrorTypes | undefined> {
  if (err instanceof UserError) return localErrorTypes;
  if (!(err instanceof Error) || err instanceof ApplicationFailure) return undefined;

  // A backend can come from either loader. Check the real classes so an
  // unrelated error with the same name or properties remains retryable.
  const cjs = requireFromPlugin('@openai/agents-core') as typeof import('@openai/agents-core');
  if (err instanceof cjs.UserError) {
    return requireFromPlugin('@openai/agents-core/sandbox') as typeof import('@openai/agents-core/sandbox');
  }
  const [{ UserError: EsmUserError }, sandbox] = await Promise.all([
    import('@openai/agents-core'),
    import('@openai/agents-core/sandbox'),
  ]);
  return err instanceof EsmUserError ? sandbox : undefined;
}

function sessionIdOf(input: unknown): string | undefined {
  const sessionId = (input as { state?: { sessionId?: unknown } } | undefined)?.state?.sessionId;
  return typeof sessionId === 'string' ? sessionId : undefined;
}

function summarizeResult(result: unknown): Record<string, number> {
  if (result && typeof result === 'object' && typeof (result as { exitCode?: unknown }).exitCode === 'number') {
    return { exitCode: (result as { exitCode: number }).exitCode };
  }
  if (result instanceof Uint8Array) return { byteLength: result.byteLength };
  if (typeof result === 'string') return { length: result.length };
  if (Array.isArray(result)) return { count: result.length };
  return {};
}

function unsupportedOperation(name: string, operation: string): never {
  throw ApplicationFailure.create({
    message: `Sandbox backend '${name}' does not support ${operation}().`,
    type: 'SandboxOperationUnsupported',
    nonRetryable: true,
  });
}

/**
 * What both sandbox client providers share: the backend client, the live sessions they hold, and the
 * Activities that run an operation on a live session.
 *
 * @internal
 */
export abstract class SandboxProviderBase {
  protected readonly _sessions = new Map<string, SandboxSession>();
  protected _resolvableWorkerEnvVars: readonly string[] = [];
  private _workerEnvVarsConfigured = false;
  /** @internal */
  _addTemporalSpans = false;

  constructor(
    public readonly name: string,
    protected readonly client: SandboxClient<SandboxClientOptions, SandboxSessionState>
  ) {}

  _setResolvableWorkerEnvVars(names: readonly string[]): void {
    if (
      this._workerEnvVarsConfigured &&
      (this._resolvableWorkerEnvVars.length !== names.length ||
        this._resolvableWorkerEnvVars.some((name, index) => name !== names[index]))
    ) {
      throw new Error(
        `Sandbox client provider '${this.name}' cannot be shared by plugins with different Worker environment allowlists.`
      );
    }
    this._resolvableWorkerEnvVars = [...names];
    this._workerEnvVarsConfigured = true;
  }

  /** The live session `payload` names. */
  protected abstract session(payload: SerializedSandboxSessionState): Promise<SandboxSession>;

  /** The client-level Activities and session delete, which differ between the providers. */
  protected abstract ownActivities(): Record<string, ActivityFunction>;

  /** The Task Queue that a session the running create Activity makes records in its state. */
  protected createdTaskQueue(): string | undefined {
    return undefined;
  }

  /** Holds a session the Worker created or resumed. */
  protected track(sessionId: string, session: SandboxSession): SandboxSession {
    this._sessions.set(sessionId, session);
    return session;
  }

  protected async providerState(
    state: SandboxSessionState,
    options?: SandboxSessionSerializationOptions
  ): Promise<Record<string, unknown>> {
    if (this.client.serializeSessionState) {
      return await this.client.serializeSessionState(state, options);
    }
    // The envelope carries these fields itself; what is left is what the backend added.
    const {
      manifest: _manifest,
      snapshot: _snapshot,
      snapshotFingerprint: _snapshotFingerprint,
      snapshotFingerprintVersion: _snapshotFingerprintVersion,
      workspaceReady: _workspaceReady,
      exposedPorts: _exposedPorts,
      environment,
      ...rest
    } = state;
    if (environment === undefined) return rest;
    const { internal } = sandboxSdkForManifest(state.manifest);
    return { ...rest, environment: internal.sanitizeEnvironmentForPersistence(state) };
  }

  protected async sessionResult(
    sessionId: string,
    session: SandboxSession,
    taskQueue: string | undefined
  ): Promise<SandboxSessionResult> {
    return {
      state: serializeSessionEnvelope(sessionId, session.state, await this.providerState(session.state), {
        taskQueue,
        references: sandboxSdkForManifest(session.state.manifest).sandbox,
      }),
      supportsPty: session.supportsPty?.() ?? false,
    };
  }

  /** Runs the backend's own reuse check on a live session. */
  protected async backendCanReuse(
    state: SandboxSessionState,
    input: SandboxCanReusePreservedOwnedSessionInput
  ): Promise<boolean> {
    if (!this.client.canReusePreservedOwnedSession) return true;
    const { sandbox } = sandboxSdkForManifest(state.manifest);
    return await this.client.canReusePreservedOwnedSession(state, {
      clientOptions: input.clientOptions,
      revalidateManifestEntries: input.revalidateManifestEntries,
      trustedManifest:
        input.trustedManifest && decodeManifest(input.trustedManifest, this._resolvableWorkerEnvVars, sandbox.Manifest),
    });
  }

  /** Deletes a live session and stops holding it, even when the delete fails. */
  protected async deleteSession(
    sessionId: string,
    session: SandboxSession,
    input: SandboxLifecycleInput
  ): Promise<void> {
    try {
      await this.deleteLiveSession(session, input);
    } finally {
      this._sessions.delete(sessionId);
    }
  }

  /** Deletes a live session, without changing which sessions this provider holds. */
  protected async deleteLiveSession(session: SandboxSession, input: SandboxLifecycleInput): Promise<void> {
    if (session.delete) {
      await session.delete(input.options);
    } else if (!session.stop && !session.shutdown) {
      await session.close?.();
    }
  }

  private async editor(input: SandboxEditorInput): Promise<Editor> {
    const session = await this.session(input.state);
    if (!session.createEditor) unsupportedOperation(this.name, 'createEditor');
    return session.createEditor(input.runAs);
  }

  _getActivities(): Record<string, ActivityFunction> {
    const n = this.name;

    const activities: Record<string, ActivityFunction> = {
      [`${n}${SANDBOX_CLIENT_CREATE_SUFFIX}`]: async (
        input: SandboxCreateSessionInput
      ): Promise<SandboxSessionResult> => {
        if (!this.client.create) unsupportedOperation(n, 'create');
        // Pass ManifestInit so the backend hydrates environment entries using its own SDK registry.
        const manifest = input.manifest && {
          ...decodeManifest({ ...input.manifest, environment: {} }),
          environment: input.manifest.environment,
        };
        const session = await this.client.create({
          manifest,
          snapshot: input.snapshot,
          options: input.options,
          concurrencyLimits: input.concurrencyLimits,
          archiveLimits: input.archiveLimits,
        });
        // At-least-once Activity execution: `SandboxClient.create` takes no
        // idempotency key, so a retry after the backend session is created but
        // before this result is recorded leaks that first session.
        const sessionId = randomUUID();
        return this.sessionResult(sessionId, this.track(sessionId, session), this.createdTaskQueue());
      },

      [`${n}${SANDBOX_CLIENT_SERIALIZE_SESSION_STATE_SUFFIX}`]: async (
        input: SandboxSerializeSessionStateInput
      ): Promise<SerializedSandboxSessionState> => {
        const session = await this.session(input.state);
        const providerState = await this.providerState(session.state, input.options);
        return serializeSessionEnvelope(input.state.sessionId, session.state, providerState, {
          defaultWorkspaceReady: false,
          taskQueue: input.state.taskQueue,
          references: sandboxSdkForManifest(session.state.manifest).sandbox,
        });
      },

      ...this.ownActivities(),

      [`${n}${SANDBOX_CLIENT_WORKSPACE_ROOT_SUFFIX}`]: async (clientOptions?: Record<string, unknown>) =>
        this.client.resolveTrustedManifestForResume?.(new Manifest(), clientOptions).root ?? '/workspace',

      [`${n}${SANDBOX_SESSION_START_SUFFIX}`]: async (input: SandboxLifecycleInput): Promise<void> => {
        const session = await this.session(input.state);
        await session.start?.(input.options);
      },

      [`${n}${SANDBOX_SESSION_RUNNING_SUFFIX}`]: async (input: SandboxSessionStateInput): Promise<boolean> => {
        const session = await this.session(input.state);
        return session.running ? await session.running() : false;
      },

      [`${n}${SANDBOX_SESSION_STOP_SUFFIX}`]: async (input: SandboxLifecycleInput): Promise<void> => {
        const session = await this.session(input.state);
        await session.stop?.(input.options);
      },

      [`${n}${SANDBOX_SESSION_SHUTDOWN_SUFFIX}`]: async (input: SandboxLifecycleInput): Promise<void> => {
        const session = await this.session(input.state);
        await session.shutdown?.(input.options);
      },

      [`${n}${SANDBOX_SESSION_EXEC_SUFFIX}`]: async (input: SandboxExecInput) => {
        const session = await this.session(input.state);
        if (!session.exec) unsupportedOperation(n, 'exec');
        return session.exec(input.args);
      },

      [`${n}${SANDBOX_SESSION_EXEC_COMMAND_SUFFIX}`]: async (input: SandboxExecInput): Promise<string> => {
        const session = await this.session(input.state);
        if (!session.execCommand) unsupportedOperation(n, 'execCommand');
        return session.execCommand(input.args);
      },

      [`${n}${SANDBOX_SESSION_WRITE_STDIN_SUFFIX}`]: async (input: SandboxWriteStdinInput): Promise<string> => {
        const session = await this.session(input.state);
        if (!session.writeStdin) unsupportedOperation(n, 'writeStdin');
        return session.writeStdin(input.args);
      },

      [`${n}${SANDBOX_SESSION_VIEW_IMAGE_SUFFIX}`]: async (input: SandboxViewImageInput) => {
        const session = await this.session(input.state);
        if (!session.viewImage) unsupportedOperation(n, 'viewImage');
        return encodeToolOutputImage(await session.viewImage(input.args));
      },

      [`${n}${SANDBOX_SESSION_READ_FILE_SUFFIX}`]: async (
        input: SandboxReadFileInput
      ): Promise<string | Uint8Array> => {
        const session = await this.session(input.state);
        if (!session.readFile) unsupportedOperation(n, 'readFile');
        return session.readFile(input.args);
      },

      [`${n}${SANDBOX_SESSION_LIST_DIR_SUFFIX}`]: async (input: SandboxListDirInput) => {
        const session = await this.session(input.state);
        if (!session.listDir) unsupportedOperation(n, 'listDir');
        return session.listDir(input.args);
      },

      [`${n}${SANDBOX_SESSION_PATH_EXISTS_SUFFIX}`]: async (input: SandboxPathExistsInput): Promise<boolean> => {
        const session = await this.session(input.state);
        if (!session.pathExists) unsupportedOperation(n, 'pathExists');
        return session.pathExists(input.path, input.runAs);
      },

      [`${n}${SANDBOX_SESSION_MATERIALIZE_ENTRY_SUFFIX}`]: async (
        input: SandboxMaterializeEntryInput
      ): Promise<EncodedManifest> => {
        const session = await this.session(input.state);
        if (!session.materializeEntry) unsupportedOperation(n, 'materializeEntry');
        await session.materializeEntry({ path: input.path, entry: decodeEntry(input.entry), runAs: input.runAs });
        return encodeManifest(session.state.manifest, sandboxSdkForManifest(session.state.manifest).sandbox);
      },

      [`${n}${SANDBOX_SESSION_APPLY_MANIFEST_SUFFIX}`]: async (
        input: SandboxApplyManifestInput
      ): Promise<EncodedManifest> => {
        const session = await this.session(input.state);
        const { sandbox } = sandboxSdkForManifest(session.state.manifest);
        const manifest = decodeManifest(input.manifest, this._resolvableWorkerEnvVars, sandbox.Manifest);
        if (session.applyManifest) {
          await session.applyManifest(manifest, input.runAs);
        } else if (session.materializeEntry) {
          for (const [path, entry] of Object.entries(manifest.entries)) {
            await session.materializeEntry({ path, entry, runAs: input.runAs });
          }
        } else {
          unsupportedOperation(n, 'applyManifest');
        }
        return encodeManifest(session.state.manifest, sandboxSdkForManifest(session.state.manifest).sandbox);
      },

      [`${n}${SANDBOX_SESSION_PERSIST_WORKSPACE_SUFFIX}`]: async (
        input: SandboxPersistWorkspaceInput
      ): Promise<Uint8Array> => {
        const session = await this.session(input.state);
        if (!session.persistWorkspace) unsupportedOperation(n, 'persistWorkspace');
        if (input.archiveLimits !== undefined) session.setArchiveLimits?.(input.archiveLimits);
        return session.persistWorkspace();
      },

      [`${n}${SANDBOX_SESSION_HYDRATE_WORKSPACE_SUFFIX}`]: async (
        input: SandboxHydrateWorkspaceInput,
        data: string | Uint8Array
      ): Promise<void> => {
        const session = await this.session(input.state);
        if (!session.hydrateWorkspace) unsupportedOperation(n, 'hydrateWorkspace');
        await session.hydrateWorkspace(
          data,
          input.archiveLimits !== undefined ? { archiveLimits: input.archiveLimits } : undefined
        );
      },

      [`${n}${SANDBOX_SESSION_RESOLVE_EXPOSED_PORT_SUFFIX}`]: async (input: SandboxResolveExposedPortInput) => {
        const session = await this.session(input.state);
        if (!session.resolveExposedPort) unsupportedOperation(n, 'resolveExposedPort');
        return session.resolveExposedPort(input.port);
      },

      [`${n}${SANDBOX_EDITOR_CREATE_FILE_SUFFIX}`]: async (
        input: SandboxEditorInput
      ): Promise<ApplyPatchResult | void> => {
        const editor = await this.editor(input);
        return editor.createFile(input.operation as Extract<ApplyPatchOperation, { type: 'create_file' }>);
      },

      [`${n}${SANDBOX_EDITOR_UPDATE_FILE_SUFFIX}`]: async (
        input: SandboxEditorInput
      ): Promise<ApplyPatchResult | void> => {
        const editor = await this.editor(input);
        return editor.updateFile(input.operation as Extract<ApplyPatchOperation, { type: 'update_file' }>);
      },

      [`${n}${SANDBOX_EDITOR_DELETE_FILE_SUFFIX}`]: async (
        input: SandboxEditorInput
      ): Promise<ApplyPatchResult | void> => {
        const editor = await this.editor(input);
        return editor.deleteFile(input.operation as Extract<ApplyPatchOperation, { type: 'delete_file' }>);
      },
    };

    // Upstream copies manifests, in create() and applyManifest() for example, and each copy rebuilds its
    // Worker environment references, which take the allowlist from this context.
    return Object.fromEntries(
      Object.entries(activities).map(([name, fn]) => [
        name,
        this.withSpan(
          name,
          translateSandboxErrors(async (...args) => {
            await loadSandboxSdkBuilds();
            return workerEnvVarStorage.run(this._resolvableWorkerEnvVars, () => fn(...args));
          })
        ),
      ])
    );
  }

  private withSpan(name: string, fn: ActivityFunction): ActivityFunction {
    const spanName = `${sandboxSpanName(name.slice(this.name.length))}:result`;
    return async (...args: unknown[]) => {
      const sessionId = sessionIdOf(args[0]);
      if (!this._addTemporalSpans || !sessionId || !getCurrentTrace()) return fn(...args);
      return withCustomSpan(
        async (span) => {
          const result = await fn(...args);
          Object.assign(span.spanData.data, { sessionId, ...summarizeResult(result) });
          return result;
        },
        { data: { name: spanName, data: {} } }
      );
    };
  }
}

/**
 * A named sandbox client provider for Temporal Workflows, for hosted backends such as E2B or Daytona.
 *
 * Wraps a real `SandboxClient` with a unique name so multiple sandbox
 * backends can be registered on a single Temporal Worker. Each provider gets
 * its own set of Activities whose names are prefixed with the provider name.
 * Live sessions are cached by session id, and any Worker can serve a session's
 * Activities because a cache miss is self-healed via `client.resume()`, except
 * for a session whose manifest has an in-container mount, or a mount upstream
 * can't verify after persistence, such as one with `dockerVolumeMountStrategy()`
 * and `driverOptions`: upstream refuses to resume it, so its Activities fail on a
 * cache miss.
 *
 * Docker and Unix-local run the sandbox on the Worker's own machine, so this
 * provider refuses them: use `OnHostSandboxClientProvider` for those.
 *
 * On the Worker side, pass providers to the plugin:
 *
 * ```ts
 * const plugin = new OpenAIAgentsPlugin({
 *   modelProvider,
 *   sandboxClientProviders: [new SandboxClientProvider('e2b', new E2BSandboxClient())],
 * });
 * ```
 *
 * On the Workflow side, reference a provider by name via
 * `temporalSandboxClient` from `@temporalio/openai-agents/workflow`:
 *
 * ```ts
 * runConfig: { sandbox: { client: temporalSandboxClient('e2b') } }
 * ```
 *
 * @experimental Sandbox support is experimental and may change without notice.
 */
export class SandboxClientProvider extends SandboxProviderBase {
  private readonly _resuming = new Map<string, Promise<SandboxSession>>();

  /**
   * @throws Error if `client` is a Docker or Unix-local client.
   */
  constructor(name: string, client: SandboxClient<SandboxClientOptions, SandboxSessionState>) {
    if (ON_HOST_BACKEND_IDS.has(client.backendId)) {
      throw new Error(
        `Sandbox client provider '${name}': the '${client.backendId}' backend runs the sandbox on the Worker's ` +
          "own machine, where other Workers can't reach it. Use OnHostSandboxClientProvider for it, with one " +
          'Worker or several.'
      );
    }
    super(name, client);
  }

  protected override async providerState(
    state: SandboxSessionState,
    options?: SandboxSessionSerializationOptions
  ): Promise<Record<string, unknown>> {
    const serialized = await super.providerState(state, options);
    if (this.client.deserializeSessionState) return serialized;
    const sdk = findSandboxSdkForManifest(state.manifest);
    return sdk ? { ...serialized, [MANIFEST_SDK_FORMAT_KEY]: sdk.format } : serialized;
  }

  private decodeSavedManifest(encoded: EncodedManifest, sdkFormat: unknown): sandboxSdk.Manifest {
    const savedSdk = findSandboxSdkByFormat(sdkFormat);
    const { sandbox } = savedSdk ?? localSandboxSdk;
    try {
      return decodeManifest(encoded, this._resolvableWorkerEnvVars, sandbox.Manifest);
    } catch (err) {
      // Older session state has no format. Try the other registry only when the local registry lacks the reference.
      if (savedSdk || !(err instanceof ApplicationFailure) || !isUnregisteredSandboxReference(err.cause)) throw err;
      const other = findOtherSandboxSdk(sandbox.Manifest);
      if (!other) throw err;
      return decodeManifest(encoded, this._resolvableWorkerEnvVars, other.sandbox.Manifest);
    }
  }

  private async rehydrateState(payload: SerializedSandboxSessionState): Promise<SandboxSessionState> {
    const { [MANIFEST_SDK_FORMAT_KEY]: sdkFormat, ...record } = toSdkStateRecord(payload);
    if (this.client.deserializeSessionState) {
      return await this.client.deserializeSessionState(record);
    }
    // Mirrors `deserializeLocalSandboxSessionStateValues`: Worker-injected keys are not
    // in the manifest and cannot be re-derived, so they sit under the rehydrated set.
    const manifest = this.decodeSavedManifest(payload.manifest, sdkFormat);
    const { internal } = sandboxSdkForManifest(manifest);
    const persisted = internal.isStringRecord(record.environment) ? { ...record.environment } : {};
    const injected = Object.fromEntries(
      Object.entries(persisted).filter(([key]) => !Object.hasOwn(manifest.environment, key))
    );
    return {
      ...record,
      manifest,
      environment: { ...injected, ...(await internal.rehydratePersistedEnvironmentForRuntime(manifest, persisted)) },
    } as SandboxSessionState;
  }

  /**
   * Backends refuse a resumed state whose mounts or path grant `hostPath`s weren't rebound from a trusted
   * manifest: the one the Workflow sends, or else the envelope's own.
   */
  private async resumableState(
    payload: SerializedSandboxSessionState,
    trustedManifest?: EncodedManifest
  ): Promise<SandboxSessionState> {
    const saved = trustedManifest ? withTrustedManifest(payload, trustedManifest) : payload;
    // Rebound onto the backend's own object, as upstream's `resumeSandboxSession` does: Cloudflare refuses
    // to resume one its `deserializeSessionState` returned, and a copy would get past that.
    const state = await this.rehydrateState(saved);
    const { sandbox, internal } = sandboxSdkForManifest(state.manifest);
    const trusted = decodeManifest(trustedManifest ?? payload.manifest, this._resolvableWorkerEnvVars, sandbox.Manifest);
    const rebound = internal.rebindPersistedMountCredentials(state, trusted);
    state.manifest = rebound.manifest;
    for (const key of Object.keys(state)) if (!(key in rebound)) delete state[key];
    const grants = new Map(trusted.extraPathGrants.map((grant) => [grant.path, grant]));
    const { extraPathGrants } = state.manifest;
    for (const [index, grant] of extraPathGrants.entries()) extraPathGrants[index] = grants.get(grant.path) ?? grant;
    for (const [key, paths] of Object.entries(internal.deserializeHostPathGrantRedactionMetadata(state))) {
      if ((paths as string[]).every((path) => grants.get(path)?.hostPath !== undefined)) delete state[key];
    }
    return state;
  }

  /**
   * Also records the session's live mount authority, as upstream's runner does for a session it owns, so
   * the reuse check compares the trusted manifest with it.
   */
  protected override track(sessionId: string, session: SandboxSession): SandboxSession {
    const { internal } = sandboxSdkForManifest(session.state.manifest);
    internal.captureLiveMountCredentialAuthorityIfAbsent(session.state.manifest, session.state.environment);
    return super.track(sessionId, session);
  }

  protected override async session(
    payload: SerializedSandboxSessionState,
    trustedManifest?: EncodedManifest,
    options?: SandboxClientResumeOptions
  ): Promise<SandboxSession> {
    const existing = this._sessions.get(payload.sessionId);
    if (existing) return existing;
    // The agents run loop executes tools in parallel, so several Activities can
    // cache-miss the same session at once; share one resume and clear the entry
    // in `finally` so a failed resume isn't memoized and a later call can retry.
    const inFlight = this._resuming.get(payload.sessionId);
    if (inFlight) return inFlight;
    if (!this.client.resume) {
      throw ApplicationFailure.create({
        message: `Sandbox backend '${this.name}' does not support resume(); session '${payload.sessionId}' cannot be recovered on this Worker.`,
        type: 'SandboxOperationUnsupported',
        nonRetryable: true,
      });
    }
    const resume = this.client.resume.bind(this.client);
    const resumePromise = (async (): Promise<SandboxSession> => {
      return this.track(payload.sessionId, await resume(await this.resumableState(payload, trustedManifest), options));
    })();
    this._resuming.set(payload.sessionId, resumePromise);
    try {
      return await resumePromise;
    } finally {
      this._resuming.delete(payload.sessionId);
    }
  }

  protected override ownActivities(): Record<string, ActivityFunction> {
    const n = this.name;
    return {
      [`${n}${SANDBOX_CLIENT_RESUME_SUFFIX}`]: async (
        input: SandboxResumeSessionInput
      ): Promise<SandboxSessionResult> => {
        if (!this.client.resume) unsupportedOperation(n, 'resume');
        const session = await this.client.resume(await this.resumableState(input.state, input.trustedManifest), {
          archiveLimits: input.archiveLimits,
          clientOptions: input.clientOptions,
        });
        return this.sessionResult(input.state.sessionId, this.track(input.state.sessionId, session), undefined);
      },

      [`${n}${SANDBOX_CLIENT_DELETE_SUFFIX}`]: async (input: SandboxSessionStateInput): Promise<void> => {
        const state = this._sessions.get(input.state.sessionId)?.state ?? (await this.rehydrateState(input.state));
        try {
          await this.client.delete?.(state);
        } finally {
          this._sessions.delete(input.state.sessionId);
        }
      },

      [`${n}${SANDBOX_CLIENT_CAN_REUSE_PRESERVED_OWNED_SESSION_SUFFIX}`]: async (
        input: SandboxCanReusePreservedOwnedSessionInput
      ): Promise<boolean> => {
        let session: SandboxSession;
        try {
          session = await this.session(input.state, input.trustedManifest, { clientOptions: input.clientOptions });
        } catch (err) {
          // On a cache miss, upstream refuses to resume some sessions, such as one with an in-container mount.
          const types = await matchingErrorTypes(err);
          if (types && err instanceof types.SandboxMountError && err.code === 'mount_config_invalid') return false;
          throw err;
        }
        if (this.client.canReusePreservedOwnedSession || !input.trustedManifest) {
          return this.backendCanReuse(session.state, input);
        }
        // For a backend with no check of its own, upstream refuses a change to the credentials that mounts
        // take from the environment.
        const { sandbox, internal } = sandboxSdkForManifest(session.state.manifest);
        const trustedManifest = decodeManifest(input.trustedManifest, this._resolvableWorkerEnvVars, sandbox.Manifest);
        const environment = await trustedManifest.resolveEnvironment();
        return internal.liveMountEnvironmentAuthorityMatches(session.state.manifest, trustedManifest, environment);
      },

      [`${n}${SANDBOX_SESSION_DELETE_SUFFIX}`]: async (input: SandboxLifecycleInput): Promise<void> => {
        await this.deleteSession(input.state.sessionId, await this.session(input.state), input);
      },
    };
  }
}
