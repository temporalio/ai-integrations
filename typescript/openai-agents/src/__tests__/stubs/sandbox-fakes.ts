import type { ToolOutputImage } from '@openai/agents-core';
import {
  Manifest,
  cloneManifest,
  isEnvValueReference,
  serializeEnvValueReference,
  type ExecCommandArgs,
  type ListDirectoryArgs,
  type MaterializeEntryArgs,
  type ReadFileArgs,
  type SandboxArchiveLimits,
  type SandboxClient,
  type SandboxClientCreateArgs,
  type SandboxDirectoryEntry,
  type SandboxExecResult,
  type SandboxSession,
  type SandboxSessionState,
  type ViewImageArgs,
  type WriteStdinArgs,
} from '@openai/agents-core/sandbox';
import {
  assertHostPathGrantsRebound,
  deserializeManifest,
  mergeManifestDelta,
  mergeManifestEntryDelta,
  serializeHostPathGrantRedactionMetadata,
} from '@openai/agents-core/sandbox/internal';
import { ApplicationFailure } from '@temporalio/common';

export class FakeSandboxSession implements SandboxSession {
  state: SandboxSessionState;
  execCalls: ExecCommandArgs[] = [];
  readFileCalls: ReadFileArgs[] = [];
  materializedEntries: MaterializeEntryArgs[] = [];
  appliedManifests: Manifest[] = [];
  hydrateCalls: Array<{ data: string | ArrayBuffer | Uint8Array; archiveLimits?: SandboxArchiveLimits | null }> = [];
  editorOperations: string[] = [];
  archiveLimits: SandboxArchiveLimits | null | undefined;
  startCalls = 0;
  stopCalls = 0;
  shutdownCalls = 0;
  deleteCalls = 0;
  persistCalls = 0;

  constructor(manifest?: Manifest) {
    this.state = {
      manifest: manifest ?? new Manifest(),
      workspaceReady: true,
      workspacePath: '/tmp/fake-workspace',
    };
  }

  async start(): Promise<void> {
    this.startCalls += 1;
  }

  async running(): Promise<boolean> {
    return this.startCalls > 0;
  }

  async stop(): Promise<void> {
    this.stopCalls += 1;
  }

  async shutdown(): Promise<void> {
    this.shutdownCalls += 1;
  }

  async delete(): Promise<void> {
    this.deleteCalls += 1;
  }

  createEditor(): {
    createFile: (op: any) => Promise<{ status: 'completed'; output: string }>;
    updateFile: (op: any) => Promise<{ status: 'completed'; output: string }>;
    deleteFile: (op: any) => Promise<{ status: 'completed'; output: string }>;
  } {
    const record = (kind: string) => async (op: { path: string }) => {
      this.editorOperations.push(`${kind}:${op.path}`);
      return { status: 'completed' as const, output: kind };
    };
    return { createFile: record('create'), updateFile: record('update'), deleteFile: record('delete') };
  }

  async exec(args: ExecCommandArgs): Promise<SandboxExecResult> {
    this.execCalls.push(args);
    return { output: 'ok', stdout: 'ok', stderr: '', wallTimeSeconds: 0.1, exitCode: 0 };
  }

  async execCommand(args: ExecCommandArgs): Promise<string> {
    this.execCalls.push(args);
    return `ran:${args.cmd}`;
  }

  async writeStdin(args: WriteStdinArgs): Promise<string> {
    return `stdin:${args.chars ?? ''}`;
  }

  async viewImage(_args: ViewImageArgs): Promise<ToolOutputImage> {
    return { type: 'image', image: { data: new Uint8Array([0x89, 0x50, 0x4e, 0x47]), mediaType: 'image/png' } };
  }

  async readFile(args: ReadFileArgs): Promise<Uint8Array> {
    this.readFileCalls.push(args);
    return new TextEncoder().encode('file-content');
  }

  async listDir(_args: ListDirectoryArgs): Promise<SandboxDirectoryEntry[]> {
    return [{ name: 'file.txt', path: '/workspace/file.txt', type: 'file' }];
  }

  async pathExists(_path: string): Promise<boolean> {
    return true;
  }

  async materializeEntry(args: MaterializeEntryArgs): Promise<void> {
    this.materializedEntries.push(args);
    this.state.manifest = mergeManifestEntryDelta(this.state.manifest, args.path, args.entry);
  }

  async applyManifest(manifest: Manifest): Promise<void> {
    this.appliedManifests.push(manifest);
    this.state.manifest = mergeManifestDelta(this.state.manifest, manifest);
  }

  async persistWorkspace(): Promise<Uint8Array> {
    this.persistCalls += 1;
    return new Uint8Array([10, 20, 30]);
  }

  async hydrateWorkspace(
    data: string | ArrayBuffer | Uint8Array,
    options?: { archiveLimits?: SandboxArchiveLimits | null }
  ): Promise<void> {
    this.hydrateCalls.push({ data, archiveLimits: options?.archiveLimits });
  }

  setArchiveLimits(limits?: SandboxArchiveLimits | null): void {
    this.archiveLimits = limits;
  }

  supportsPty(): boolean {
    return false;
  }
}

export class FakeSandboxClient implements SandboxClient {
  readonly backendId = 'fake';
  session: FakeSandboxSession;
  createCalls: SandboxClientCreateArgs[] = [];
  resumeCalls = 0;
  /** The manifest environment each `resume()` got, with references in their serialized form. */
  resumeEnvironments: Record<string, unknown>[] = [];
  deleteCalls = 0;

  constructor(session?: FakeSandboxSession) {
    this.session = session ?? new FakeSandboxSession();
  }

  async create(args?: SandboxClientCreateArgs | Manifest): Promise<SandboxSession> {
    const createArgs = args instanceof Manifest ? { manifest: args } : args ?? {};
    this.createCalls.push(createArgs);
    if (createArgs.manifest) {
      const manifest = createArgs.manifest instanceof Manifest ? createArgs.manifest : new Manifest(createArgs.manifest);
      this.session.state.manifest = manifest;
      // create resolves the manifest's environment, ephemeral values included.
      this.session.state.environment = await manifest.resolveEnvironment();
    }
    return this.session;
  }

  async resume(state: SandboxSessionState): Promise<SandboxSession> {
    assertHostPathGrantsRebound(state);
    this.resumeCalls += 1;
    this.resumeEnvironments.push(
      Object.fromEntries(
        Object.entries(state.manifest.environment).map(([key, value]) => [
          key,
          isEnvValueReference(value) ? serializeEnvValueReference(value) : value.value,
        ])
      )
    );
    this.session.state = state;
    return this.session;
  }

  async delete(_state: SandboxSessionState): Promise<void> {
    this.deleteCalls += 1;
  }

  async serializeSessionState(state: SandboxSessionState): Promise<Record<string, unknown>> {
    // Persist non-ephemeral, non-reference env only.
    const environment = Object.fromEntries(
      Object.entries(state.environment ?? {}).filter(
        ([key]) => !state.manifest.environment[key]?.ephemeral && !isEnvValueReference(state.manifest.environment[key])
      )
    );
    return {
      ...serializeHostPathGrantRedactionMetadata(state),
      workspacePath: state.workspacePath,
      ...(Object.keys(environment).length > 0 ? { environment } : {}),
    };
  }

  async deserializeSessionState(state: Record<string, unknown>): Promise<SandboxSessionState> {
    // Env comes from the persisted (stripped) state — never re-resolved from the manifest.
    return {
      ...state,
      manifest: deserializeManifest(state.manifest as Record<string, unknown>),
    } as SandboxSessionState;
  }
}

type LifecycleSandboxState = SandboxSessionState & { sandboxId: number };

/**
 * A backend of numbered sandboxes that records each one's lifecycle in `events`. Like a real backend, it
 * can't use a deleted sandbox.
 */
export class LifecycleSandboxClient implements SandboxClient {
  readonly backendId = 'lifecycle';
  events: string[] = [];
  private nextId = 1;
  private readonly deleted = new Set<number>();
  private readonly commands = new Map<number, string[]>();

  async create(args?: SandboxClientCreateArgs | Manifest): Promise<SandboxSession> {
    const manifest = (args instanceof Manifest ? args : args?.manifest) ?? new Manifest();
    const sandboxId = this.nextId++;
    this.events.push(`create#${sandboxId}`);
    this.commands.set(sandboxId, []);
    const state: LifecycleSandboxState = {
      manifest: manifest instanceof Manifest ? manifest : new Manifest(manifest),
      workspaceReady: true,
      sandboxId,
    };
    state.environment = await state.manifest.resolveEnvironment();
    return this.session(state);
  }

  async resume(state: SandboxSessionState): Promise<SandboxSession> {
    const sandboxId = this.use(state as LifecycleSandboxState);
    this.events.push(`resume#${sandboxId}`);
    state.environment = await state.manifest.resolveEnvironment();
    return this.session(state as LifecycleSandboxState);
  }

  async serializeSessionState(state: SandboxSessionState): Promise<Record<string, unknown>> {
    return { sandboxId: (state as LifecycleSandboxState).sandboxId };
  }

  async deserializeSessionState(state: Record<string, unknown>): Promise<SandboxSessionState> {
    return {
      manifest: deserializeManifest(state.manifest as Record<string, unknown>),
      workspaceReady: true,
      sandboxId: state.sandboxId,
    } as LifecycleSandboxState;
  }

  /** The sandboxes created and not deleted. */
  liveSandboxes(): number[] {
    return [...this.commands.keys()].filter((sandboxId) => !this.deleted.has(sandboxId));
  }

  private use(state: LifecycleSandboxState): number {
    if (this.deleted.has(state.sandboxId)) {
      throw ApplicationFailure.create({ message: `sandbox #${state.sandboxId} was deleted`, nonRetryable: true });
    }
    return state.sandboxId;
  }

  private session(state: LifecycleSandboxState): SandboxSession {
    const record = (event: string) => async () => {
      this.events.push(`${event}#${this.use(state)}`);
    };
    return {
      state,
      start: async () => {},
      running: async () => true,
      stop: record('stop'),
      shutdown: record('shutdown'),
      delete: async () => {
        await record('delete')();
        this.deleted.add(state.sandboxId);
      },
      // Lists the commands this sandbox ran, so the output shows whether its workspace survived.
      execCommand: async (args: ExecCommandArgs) => {
        const commands = this.commands.get(this.use(state))!;
        commands.push(args.cmd);
        this.events.push(`exec#${state.sandboxId}`);
        return `#${state.sandboxId} ran ${commands.join(',')} with KEY=${state.environment?.KEY ?? ''}`;
      },
    };
  }
}

/** Like Daytona and Vercel, moves the default `/workspace` root on create and in a resume's trusted manifest. */
export class RootMovingSandboxClient extends LifecycleSandboxClient {
  override async create(args?: SandboxClientCreateArgs | Manifest): Promise<SandboxSession> {
    const manifest = (args instanceof Manifest ? args : args?.manifest) ?? new Manifest();
    return super.create(this.resolveTrustedManifestForResume(cloneManifest(manifest)));
  }

  resolveTrustedManifestForResume(manifest: Manifest): Manifest {
    if (manifest.root !== '/workspace') return manifest;
    const moved = cloneManifest(manifest);
    (moved as { root: string }).root = '/home/lifecycle/workspace';
    return moved;
  }
}
