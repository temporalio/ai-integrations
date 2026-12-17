import { EnvValueReference, registerEnvValueReference, type Environment } from '@openai/agents-core/sandbox';
import { ApplicationFailure } from '@temporalio/common';

type ReferenceRegistry = Pick<
  typeof import('@openai/agents-core/sandbox'),
  'EnvValueReference' | 'registerEnvValueReference'
>;
type WorkerEnvValueConstructor = new (name: string) => EnvValueReference;

interface WorkerEnvValueState {
  types: WeakMap<typeof EnvValueReference, WorkerEnvValueConstructor>;
  allowlists: WeakMap<Environment, readonly string[]>;
  context?: () => readonly string[] | undefined;
}

// Each SDK loader has its own reference registry. The integration builds share their registrations and allowlists.
const workerEnvValueKey = Symbol.for('@temporalio/openai-agents.workerEnvValues');
const scope = globalThis as typeof globalThis & { [workerEnvValueKey]?: WorkerEnvValueState };
const state: WorkerEnvValueState = (scope[workerEnvValueKey] ??= { types: new WeakMap(), allowlists: new WeakMap() });

export function registerWorkerEnvVarContext(context: () => readonly string[] | undefined): void {
  state.context ??= context;
}

/** Returns the value of an allowlisted variable, or an empty string if it is unset. */
function readWorkerEnvVar(name: string, resolvable: readonly string[]): string | undefined {
  if (!resolvable.includes('*') && !resolvable.includes(name)) return undefined;
  const value = process.env[name];
  return typeof value === 'string' ? value : '';
}

export function registerWorkerEnvValueType({
  EnvValueReference: BaseReference,
  registerEnvValueReference: registerReference,
}: ReferenceRegistry): WorkerEnvValueConstructor {
  const registered = state.types.get(BaseReference);
  if (registered) return registered;

  class WorkerEnvValue extends BaseReference {
    static readonly type = 'temporal.worker-env-value';

    constructor(readonly name: string) {
      // SDK persistence also excludes ephemeral entries when it cannot recognize the reference class.
      super({ ephemeral: true });
      state.allowlists.set(this, state.context?.() ?? []);
    }

    serialize(): Record<string, unknown> {
      return { name: this.name };
    }

    async resolve(): Promise<string> {
      const value = readWorkerEnvVar(this.name, state.allowlists.get(this) ?? []);
      if (value === undefined) {
        throw ApplicationFailure.create({
          message:
            `Cannot resolve Worker environment variable '${this.name}': it is not in the OpenAIAgentsPlugin ` +
            "'resolvableWorkerEnvVars' allowlist.",
          type: 'WorkerEnvValueError',
          nonRetryable: true,
        });
      }
      return value;
    }
  }

  registerReference(WorkerEnvValue, (payload) => {
    if (typeof payload.name !== 'string') {
      throw ApplicationFailure.create({
        message: `A persisted Worker environment value must name a variable: got ${typeof payload.name}, not a string.`,
        type: 'WorkerEnvValueError',
        nonRetryable: true,
      });
    }
    return new WorkerEnvValue(payload.name);
  });
  state.types.set(BaseReference, WorkerEnvValue);
  return WorkerEnvValue;
}

const WorkerEnvValue = registerWorkerEnvValueType({ EnvValueReference, registerEnvValueReference });

export function isWorkerEnvValue(value: Environment): value is EnvValueReference {
  return state.allowlists.has(value);
}

export function bindWorkerEnvVarReferences(environment: Record<string, Environment>, names: readonly string[]): void {
  for (const value of Object.values(environment)) {
    if (isWorkerEnvValue(value)) state.allowlists.set(value, names);
  }
}

/**
 * Returns a Manifest environment value that names a Worker environment variable
 * instead of holding a credential. Only the variable name crosses into the
 * Activity arguments that every sandbox operation records in Workflow history;
 * the Worker reads the value from its own environment when the sandbox backend
 * materializes the environment.
 *
 * The name must be in the plugin's `resolvableWorkerEnvVars` allowlist — a
 * sandbox environment value has no way to say "leave this one out", so any other
 * name fails the Activity non-retryably with a `WorkerEnvValueError`, naming the
 * variable. An allowlisted variable that is unset or empty reads as the empty
 * string.
 *
 * ```ts
 * new Manifest({ environment: { DB_PASSWORD: workerEnvValue('WORKER_DB_PASSWORD') } })
 * ```
 */
export function workerEnvValue(name: string): EnvValueReference {
  return new WorkerEnvValue(name);
}
