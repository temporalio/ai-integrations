import {
  OpenAIAgentsPlugin,
  type OnHostSandboxClientProvider,
  type OpenAIAgentsPluginOptions,
  type SandboxClientProvider,
} from '@temporalio/openai-agents';
import cjs = require('@temporalio/openai-agents');

declare const esmModelProvider: OpenAIAgentsPluginOptions['modelProvider'];
declare const cjsModelProvider: cjs.OpenAIAgentsPluginOptions['modelProvider'];
declare const esmOnHost: OnHostSandboxClientProvider;
declare const cjsOnHost: cjs.OnHostSandboxClientProvider;
declare const esmRemote: SandboxClientProvider;
declare const cjsRemote: cjs.SandboxClientProvider;

new OpenAIAgentsPlugin({ modelProvider: esmModelProvider, sandboxClientProviders: [cjsOnHost, cjsRemote] });
new cjs.OpenAIAgentsPlugin({ modelProvider: cjsModelProvider, sandboxClientProviders: [esmOnHost, esmRemote] });
