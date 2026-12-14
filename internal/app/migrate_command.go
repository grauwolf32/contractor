package app

import (
	"context"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"os"
	"strings"
	"time"

	artifactpostgres "github.com/grauwolf32/contractor/internal/artifacts/postgres"
	"github.com/grauwolf32/contractor/internal/config"
	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	persistencepostgres "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/settingsstore"
)

func runMigrateCLI(
	ctx context.Context,
	args []string,
	getenv func(string) string,
	logger *slog.Logger,
) error {
	inputs, err := parseMigrationInputs(args, getenv)
	if err != nil {
		return err
	}
	plan, err := inputs.readModelAllocation()
	if err != nil {
		return fmt.Errorf("validate model allocation: %w", err)
	}
	pool, err := persistencepostgres.OpenPool(ctx, inputs.databaseURL, persistencepostgres.PoolOptions{Logger: logger})
	if err != nil {
		return fmt.Errorf("open migration database: %w", err)
	}
	defer pool.Close()
	var result persistencepostgres.MigrationResult
	blobs := artifactpostgres.StageMigrationBlobs(inputs.blobPath)
	if plan == nil {
		result, err = persistencepostgres.ApplyMigrations(ctx, pool, inputs.budgets, blobs)
	} else {
		result, err = persistencepostgres.ApplyOfflineMigrations(ctx, pool, inputs.budgets, controlPlaneLeaseKey, plan.apply, blobs, settingsstore.StageModelAllocation(&plan.allocation))
		if err == nil {
			logger.Info("model allocation verified", "catalog_digest", plan.models.Inventory.Digest, "revision", plan.revision, "unavailable_project_defaults", plan.unavailable, "executable_pins", plan.checked)
		}
	}
	if err != nil {
		return fmt.Errorf("migrate database: %w", err)
	}
	logger.Info(
		"database migrations complete",
		"applied", len(result.AppliedVersions),
		"current_version", result.CurrentVersion,
	)
	return nil
}

type migrationInputs struct {
	allocationPath string
	operatorRoot   string
	managedRoot    string
	databaseURL    string
	blobPath       string
	budgets        persistencepostgres.MigrationBudgets
}

// Format redacts the inputs as a whole for every verb (SEC-R88): the database
// URL may carry a password.
func (migrationInputs) Format(state fmt.State, _ rune) {
	_, _ = io.WriteString(state, "app.migrationInputs([REDACTED])")
}

// Migration timeouts are deliberately separate from ServerConfig database
// budgets: schema changes may legitimately run longer than request work.
func parseMigrationInputs(args []string, getenv func(string) string) (migrationInputs, error) {
	inputs := migrationInputs{
		operatorRoot: getenv("CONTRACTOR_OPERATOR_CONFIG_ROOT"),
		managedRoot:  getenv("CONTRACTOR_MANAGED_CONFIG_ROOT"),
		blobPath:     getenv("CONTRACTOR_ARTIFACT_BLOB_PATH"),
		databaseURL:  getenv("CONTRACTOR_DATABASE_URL"),
		budgets:      persistencepostgres.DefaultMigrationBudgets(),
	}
	for _, setting := range []struct {
		env    string
		target *time.Duration
	}{
		{"CONTRACTOR_MIGRATE_STATEMENT_TIMEOUT", &inputs.budgets.StatementTimeout},
		{"CONTRACTOR_MIGRATE_LOCK_TIMEOUT", &inputs.budgets.LockTimeout},
	} {
		if encoded := getenv(setting.env); encoded != "" {
			parsed, err := time.ParseDuration(encoded)
			if err != nil {
				return migrationInputs{}, fmt.Errorf("%s must be a duration", setting.env)
			}
			*setting.target = parsed
		}
	}
	flags := flag.NewFlagSet("contractor-server migrate", flag.ContinueOnError)
	flags.SetOutput(io.Discard)
	flags.StringVar(&inputs.allocationPath, "model-allocation", "", "complete model limits and expected revision for an initialized database")
	flags.StringVar(&inputs.operatorRoot, "operator-config-root", inputs.operatorRoot, "target operator configuration root")
	flags.StringVar(&inputs.managedRoot, "managed-config-root", inputs.managedRoot, "managed configuration root")
	flags.StringVar(&inputs.blobPath, "artifact-blob-path", inputs.blobPath, "existing filesystem blob directory for offline migration")
	flags.StringVar(&inputs.databaseURL, "database-url", inputs.databaseURL, "PostgreSQL connection URL")
	flags.DurationVar(&inputs.budgets.StatementTimeout, "statement-timeout", inputs.budgets.StatementTimeout, "per-statement migration timeout")
	flags.DurationVar(&inputs.budgets.LockTimeout, "lock-timeout", inputs.budgets.LockTimeout, "migration lock wait timeout")
	if err := parseCommandFlags(flags, args); err != nil {
		return migrationInputs{}, fmt.Errorf("parse migrate flags: %w", err)
	}
	if flags.NArg() != 0 {
		return migrationInputs{}, fmt.Errorf("unexpected positional arguments: %v", flags.Args())
	}
	if strings.TrimSpace(inputs.databaseURL) == "" {
		return migrationInputs{}, fmt.Errorf("database URL is required; set CONTRACTOR_DATABASE_URL or --database-url")
	}
	if inputs.budgets.StatementTimeout <= 0 || inputs.budgets.LockTimeout <= 0 {
		return migrationInputs{}, fmt.Errorf("migration statement and lock timeouts must be positive")
	}
	if err := inputs.budgets.Validate(); err != nil {
		return migrationInputs{}, err
	}
	return inputs, nil
}

func (inputs migrationInputs) readModelAllocation() (*offlineAllocation, error) {
	if inputs.allocationPath == "" {
		return nil, nil
	}
	if inputs.operatorRoot == "" {
		return nil, fmt.Errorf("operator configuration root is required with a model allocation")
	}
	if inputs.managedRoot == "" {
		inputs.managedRoot = defaultManagedConfigRoot(inputs.operatorRoot)
	}
	f, err := os.Open(inputs.allocationPath)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	const maxBytes = 16 << 10
	data, err := io.ReadAll(io.LimitReader(f, maxBytes+1))
	if err != nil {
		return nil, err
	}
	var plan settingsstore.ModelAllocation
	if len(data) > maxBytes || strictjson.Decode(data, &plan) != nil {
		return nil, settingsstore.ErrInvalid
	}
	snapshot, _, err := configload.LoadUnionReadOnly(inputs.operatorRoot, inputs.managedRoot)
	if err != nil {
		return nil, err
	}
	models, err := config.ReadOfflineModels(inputs.operatorRoot, snapshot)
	if err != nil {
		return nil, err
	}
	if err = plan.Validate(models.Inventory); err != nil {
		return nil, err
	}
	return &offlineAllocation{allocation: plan, models: models}, nil
}
