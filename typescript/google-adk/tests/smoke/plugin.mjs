export async function createPlugin(load) {
  const { GoogleAdkPlugin } = await load('@temporalio/google-adk');
  const { fakeModelProvider } = await load('@temporalio/google-adk/testing');
  return new GoogleAdkPlugin({
    modelProvider: fakeModelProvider([{ content: { role: 'model', parts: [{ text: 'smoke reply' }] } }]),
  });
}
