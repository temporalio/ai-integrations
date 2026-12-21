const { TemporalMCPClient } = require('@temporalio/strands-agents');

exports.createMcpClient = () => new TemporalMCPClient({ server: 'smoke', cacheTools: false });
