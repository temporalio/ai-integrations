import { traceable } from 'langsmith/traceable';

export const smokeWorkflow = traceable(async () => 'smoke reply', {
  name: 'smokeWorkflow',
  tracingEnabled: false,
});
