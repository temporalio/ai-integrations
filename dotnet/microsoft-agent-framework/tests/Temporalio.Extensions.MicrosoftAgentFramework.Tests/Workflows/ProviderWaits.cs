using Temporalio.Workflows;

namespace Temporalio.Extensions.MicrosoftAgentFramework.Tests.Workflows;

/// <summary>The waits a provider must not make inside the Workflow, by name.</summary>
public static class ProviderWaits
{
    /// <summary>Awaits <c>Task.Delay</c>: a .NET timer, off the Workflow scheduler.</summary>
    public const string TaskDelay = "task";

    /// <summary>Awaits <c>Workflow.DelayAsync</c>: a Workflow timer the provider cannot wait for.</summary>
    public const string WorkflowTimer = "timer";

    /// <summary>Awaits an Activity the provider cannot wait for.</summary>
    public const string WorkflowActivity = "activity";

    /// <summary>Schedules thread-pool work and returns a completed task.</summary>
    public const string ThreadHop = "thread";

    public static Task WaitAsync(string kind, CancellationToken cancellationToken)
    {
        switch (kind)
        {
            case WorkflowTimer:
                return Workflow.DelayAsync(TimeSpan.FromMilliseconds(10));
            case WorkflowActivity:
                return Workflow.ExecuteActivityAsync(
                    () => StaticActivities.LookupTimeZone("Kingston"),
                    new ActivityOptions { StartToCloseTimeout = TimeSpan.FromSeconds(10) });
            case ThreadHop:
                // Scheduling alone triggers the SDK listener. Waiting here can hit its deadlock timeout.
                _ = Task.Run(static () => { }, CancellationToken.None);
                return Task.CompletedTask;
            default:
                return Task.Delay(50, cancellationToken);
        }
    }
}
