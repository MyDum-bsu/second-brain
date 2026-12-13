// Import before the engine in project tests. Node isolates each test file in its own process.
process.env.SB_PROJECTS = "alpha,beta,gamma,lab,review";
delete process.env.SB_PROJECT;
delete process.env.SB_INTEGRATIONS_FILE;
delete process.env.SB_DECISION_SCHEMA;
