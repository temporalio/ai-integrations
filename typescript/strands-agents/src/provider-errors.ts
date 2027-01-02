import { ModelError, ModelThrottledError } from '@strands-agents/sdk';
import { ApplicationFailure } from '@temporalio/common';

/** The 4xx statuses that stay retryable, as in the Google ADK and OpenAI Agents plugins. */
const RETRYABLE_STATUS = new Set<unknown>([408, 409, 429]);

/**
 * The error codes the AWS SDK retries whatever their HTTP status, such as a 400 `RequestTimeout`:
 * the throttling and transient codes of its `service-error-classification`.
 */
const AWS_RETRYABLE_CODES = new Set<unknown>([
  'BandwidthLimitExceeded',
  'EC2ThrottledException',
  'LimitExceededException',
  'PriorRequestNotComplete',
  'ProvisionedThroughputExceededException',
  'RequestLimitExceeded',
  'RequestThrottled',
  'RequestThrottledException',
  'RequestTimeout',
  'RequestTimeoutException',
  'SlowDown',
  'ThrottledException',
  'Throttling',
  'ThrottlingException',
  'TimeoutError',
  'TooManyRequestsException',
  'TransactionInProgressException',
]);

/** What the providers' SDKs put on an error about its HTTP response. */
interface ProviderError {
  name?: unknown;
  message?: unknown;
  /** AWS SDK. */
  $metadata?: { httpStatusCode?: unknown; clockSkewCorrected?: unknown };
  /** AWS SDK: set on the errors a service's model marks as retryable. */
  $retryable?: unknown;
  /** Bedrock's 424 `ModelErrorException`: the status the model itself returned. */
  originalStatusCode?: unknown;
  /** OpenAI, Anthropic and Google GenAI SDKs. */
  status?: unknown;
  /** OpenAI and Anthropic SDKs. */
  headers?: { get?: unknown };
  /** AI SDK: its own verdict, set on every `APICallError`. */
  isRetryable?: unknown;
}

/** A signature that expired on the way, which the AWS SDK retries: the next attempt signs again. */
function isExpiredSignature({ name, message }: ProviderError): boolean {
  return name === 'InvalidSignatureException' && String(message).includes('Signature expired');
}

function isPermanentStatus(status: unknown): boolean {
  return typeof status === 'number' && status >= 400 && status < 500 && !RETRYABLE_STATUS.has(status);
}

/** Whether the provider's answer says that the same request cannot succeed later. */
function isPermanent(err: ProviderError): boolean {
  const { $metadata, headers } = err;
  if ($metadata) {
    if (err.$retryable !== undefined || $metadata.clockSkewCorrected || AWS_RETRYABLE_CODES.has(err.name)) return false;
    if (isExpiredSignature(err)) return false;
    return isPermanentStatus($metadata.httpStatusCode === 424 ? err.originalStatusCode : $metadata.httpStatusCode);
  }
  // The AI SDK's verdict is final whatever the status, as in the Vercel AI SDK plugin.
  if (typeof err.isRetryable === 'boolean') return !err.isRetryable;
  // `x-should-retry` overrides the status, as it does in those SDKs.
  const shouldRetry = typeof headers?.get === 'function' ? headers.get('x-should-retry') : undefined;
  if (shouldRetry === 'true') return false;
  return shouldRetry === 'false' || isPermanentStatus(err.status);
}

/**
 * Strands' models throw their own errors for throttling and context overflow, and pass on any other
 * provider error: as it is, or, from `VercelModel`, as the cause of a `ModelError`. Temporal retries
 * those without limit, so a request that cannot succeed (Bedrock's 403 `AccessDeniedException` for a
 * model without access, a 400 validation error, a 401 from a bad API key) would keep the run open
 * for good. Such an error becomes a non-retryable failure of the error's name. Any other value,
 * including an error without an HTTP status, is returned as it is, for the retry policy.
 */
export function classifyProviderError(err: unknown): unknown {
  if (!(err instanceof Error) || err instanceof ApplicationFailure || err instanceof ModelThrottledError) return err;
  const source = err instanceof ModelError && err.cause instanceof Error ? err.cause : err;
  if (!isPermanent(source as ProviderError)) return err;
  return ApplicationFailure.fromError(err, { type: err.name, nonRetryable: true });
}
