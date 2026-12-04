const { APIError } = require('openai');

exports.openAIErrorAliasWorkflow = async function () {
  return APIError.makeMessage(400, { message: 'alias works' });
};
