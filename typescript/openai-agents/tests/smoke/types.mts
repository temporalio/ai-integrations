import {
  OpenAIAgentsPlugin,
  type OnHostSandboxClientProvider,
  type OpenAIAgentsPluginOptions,
  type SandboxClientProvider,
  type StatefulMCPServerProvider,
  type StatelessMCPServerProvider,
} from '@temporalio/openai-agents';
import cjs = require('@temporalio/openai-agents');

declare const esmModelProvider: OpenAIAgentsPluginOptions['modelProvider'];
declare const cjsModelProvider: cjs.OpenAIAgentsPluginOptions['modelProvider'];
declare const esmOnHost: OnHostSandboxClientProvider;
declare const cjsOnHost: cjs.OnHostSandboxClientProvider;
declare const esmRemote: SandboxClientProvider;
declare const cjsRemote: cjs.SandboxClientProvider;

declare const esmStatefulMcp: StatefulMCPServerProvider;
declare const cjsStatefulMcp: cjs.StatefulMCPServerProvider;
declare const esmStatelessMcp: StatelessMCPServerProvider;
declare const cjsStatelessMcp: cjs.StatelessMCPServerProvider;

new OpenAIAgentsPlugin({
  modelProvider: esmModelProvider,
  sandboxClientProviders: [cjsOnHost, cjsRemote],
  mcpServerProviders: [cjsStatefulMcp, cjsStatelessMcp],
});
new cjs.OpenAIAgentsPlugin({
  modelProvider: cjsModelProvider,
  sandboxClientProviders: [esmOnHost, esmRemote],
  mcpServerProviders: [esmStatefulMcp, esmStatelessMcp],
});
