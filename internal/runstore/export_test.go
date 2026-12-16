package runstore

// The credential provider depends on runstore. Inject it from the external
// test package so the internal transaction checks can use the real cipher.
var CheckpointPartsScenario = checkpointPartsScenario
