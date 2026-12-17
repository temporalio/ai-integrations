import { getGlobalTraceProvider } from '@openai/agents-core';
import type { Span as AgentSpan, SpanData, Trace as AgentTrace } from '@openai/agents-core';
import { BaseAgentTracingProcessor, type SpanEntry } from './base-tracing-processor.js';
import { isSuppressOtelBridge } from './agent-sink-bridge.js';

export class ActivityTracingProcessor extends BaseAgentTracingProcessor {
  private readonly spans = new Map<string, SpanEntry>();

  protected getEntry(id: string): SpanEntry | undefined {
    return this.spans.get(id);
  }

  protected setEntry(id: string, entry: SpanEntry): void {
    this.spans.set(id, entry);
  }

  protected deleteEntry(id: string): void {
    this.spans.delete(id);
  }

  protected allEntries(): Iterable<SpanEntry> {
    return this.spans.values();
  }

  protected clearAllEntries(): void {
    this.spans.clear();
  }

  override async onTraceStart(trace: AgentTrace): Promise<void> {
    if (isSuppressOtelBridge(trace)) return;
    await super.onTraceStart(trace);
  }

  override async onTraceEnd(trace: AgentTrace): Promise<void> {
    if (isSuppressOtelBridge(trace)) return;
    await super.onTraceEnd(trace);
  }

  override async onSpanStart(span: AgentSpan<SpanData>): Promise<void> {
    if (isSuppressOtelBridge(span)) return;
    await super.onSpanStart(span);
  }

  override async onSpanEnd(span: AgentSpan<SpanData>): Promise<void> {
    if (isSuppressOtelBridge(span)) return;
    await super.onSpanEnd(span);
  }
}

// Both module formats register with the same Agents trace provider.
const registeredProvidersKey = Symbol.for('@temporalio/openai-agents.activityTracingProviders');
const scope = globalThis as typeof globalThis & { [registeredProvidersKey]?: WeakSet<object> };
const registeredProviders = (scope[registeredProvidersKey] ??= new WeakSet());

export function ensureActivityTracingProcessorRegistered(): void {
  const provider = getGlobalTraceProvider();
  if (registeredProviders.has(provider)) return;
  provider.registerProcessor(new ActivityTracingProcessor());
  registeredProviders.add(provider);
}
