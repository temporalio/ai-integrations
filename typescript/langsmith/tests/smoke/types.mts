import type { Client } from 'langsmith';
import type commonJsLangSmith = require('langsmith');
import { LangSmithPlugin, type LangSmithPluginOptions } from '@temporalio/langsmith';
import commonJsPlugin = require('@temporalio/langsmith');

declare const esmClient: Client;
declare const commonJsClient: commonJsLangSmith.Client;

const esmOptions: LangSmithPluginOptions = { client: commonJsClient };
const commonJsOptions: commonJsPlugin.LangSmithPluginOptions = { client: esmClient };

new LangSmithPlugin(esmOptions);
new commonJsPlugin.LangSmithPlugin(commonJsOptions);
