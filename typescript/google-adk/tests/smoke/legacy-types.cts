import type { BaseLlm, BaseTool, BaseToolset } from '@google/adk';
import { GoogleAdkPlugin } from '@temporalio/google-adk';
import { FakeLlm } from '@temporalio/google-adk/testing';
import { activityAsTool, TemporalMCPToolset, TemporalModel } from '@temporalio/google-adk/workflow';

export const plugin = new GoogleAdkPlugin({ modelProvider: (model) => new FakeLlm({ model }) });
export const model: BaseLlm = new TemporalModel('smoke-model');
export const toolset: BaseToolset = new TemporalMCPToolset({ name: 'smoke' });
export const tool: BaseTool = activityAsTool({ name: 'smoke', description: 'Smoke test tool' });
