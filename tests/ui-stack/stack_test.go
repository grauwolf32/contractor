//go:build e2e

package uistack

import (
	"archive/zip"
	"bytes"
	"context"
	cryptorand "crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"sort"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/auth"
	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/localpki"
	"github.com/grauwolf32/contractor/internal/persistence/postgrestest"
	"github.com/grauwolf32/contractor/tests/internal/catalogtest"
	"github.com/jackc/pgx/v5/pgxpool"
)

const (
	uiStackPassword    = "contractor ui stack local password"
	publicBearerCanary = "contractor-ui-stack-public-bearer-CANARY"
	modelGatewayCanary = "sk-contractor-ui-stack-model-CANARY"
	managerAdminCanary = "sk-contractor-ui-stack-admin-CANARY"
	generatedKeyCanary = "sk-contractor-ui-stack-generated-CANARY"
	projectSource      = `from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import httpx

app = FastAPI(title="Widget Service")
bearer = HTTPBearer()

@app.get("/widgets/{widget_id}")
async def get_widget(
    widget_id: str,
    credentials: HTTPAuthorizationCredentials = Depends(bearer),
) -> dict[str, object]:
    if credentials.credentials != "fixture-token":
        raise HTTPException(status_code=401, detail="invalid token")
    async with httpx.AsyncClient(base_url="https://inventory.example") as client:
        response = await client.get(f"/v1/items/{widget_id}")
    return {"id": widget_id, "available": response.status_code == 200}
`
)

type uiStack struct {
	t              *testing.T
	ctx            context.Context
	repositoryRoot string
	temporaryRoot  string
	pool           *pgxpool.Pool

	serverBinary      string
	serverEnv         []string
	uiEnv             []string
	serverInternalURL string
	uiInternalURL     string

	processMu            sync.Mutex
	server               *childProcess
	ui                   *childProcess
	runtime              *childProcess
	replaceAuthorRuntime func() error
	processes            []*childProcess

	modelGateway          *modelGateway
	credentialManager     *credentialManagerFixture
	controlToken          string
	controlServer         *http.Server
	controlURL            string
	apiProxy              *http.Server
	uiProxy               *http.Server
	eventConnectionsMu    sync.Mutex
	eventConnections      map[net.Conn]struct{}
	eventReconnectBlocked bool
	mcp                   *mcpProductFixture
	secrets               []string
}

func TestBrowserOperationsStack(t *testing.T) {
	runBrowserStack(t, "")
}

func TestBrowserHumanInput(t *testing.T) { runBrowserStack(t, "human-input") }

func TestBrowserProjectModelSelection(t *testing.T) { runBrowserStack(t, "project-model") }

func TestBrowserModelSettings(t *testing.T) { runBrowserStack(t, "models") }

func TestBrowserProjectMaterialIsolation(t *testing.T) {
	runBrowserStack(t, "materials")
}

func TestBrowserScanWidgetsStack(t *testing.T) {
	runBrowserStack(t, "widgets")
}

func TestManagedEvalsNativeStack(t *testing.T) {
	runBrowserStack(t, "native")
}

func TestManagedEvalsExternalStack(t *testing.T) {
	runBrowserStack(t, "external")
}

func runBrowserStack(t *testing.T, evalMode string) {
	heldAuthor := evalMode == "ask-human-held"
	questionAuthor := heldAuthor || evalMode == "ask-human"
	managedEvals := evalMode == "native" || evalMode == "external"
	widgets := evalMode == "widgets"
	materials := evalMode == "materials"
	mcpMode := evalMode == "mcp"
	var mcp *mcpProductFixture
	if mcpMode {
		mcp = loadMCPProductFixture(t)
	}
	if testing.Short() {
		t.Skip("browser end-to-end process test")
	}
	databaseURL := os.Getenv("CONTRACTOR_TEST_DATABASE_URL")
	if databaseURL == "" {
		t.Fatal("CONTRACTOR_TEST_DATABASE_URL is required")
	}
	repositoryRoot := repoRoot(t)
	temporaryRoot := t.TempDir()
	timeout := 5 * time.Minute
	if mcpMode {
		timeout = 9 * time.Minute
	}
	if managedEvals {
		// Each serial mode exercises eight Workflow Runs and eight Audit-owned
		// child Runs with the current two-assertion batch and production timing.
		timeout = 12 * time.Minute
	}
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()

	isolateURL := isolatedDatabase(t, ctx, databaseURL)
	serverBinary := sharedServerBinary(t)
	runChecked(t, repositoryRoot, inheritedEnvironment(map[string]string{
		"CONTRACTOR_DATABASE_URL": isolateURL,
	}), serverBinary, "migrate")

	modelGateway := newModelGateway(modelGatewayCanary)
	modelGateway.managedEvals = managedEvals
	if questionAuthor {
		modelGateway.domainStages = authorStages(heldAuthor)
	}
	credentialManager := newCredentialManagerFixture(managerAdminCanary, generatedKeyCanary)
	t.Cleanup(modelGateway.close)
	t.Cleanup(credentialManager.close)

	modelURL := modelGateway.URL()
	modelToken := modelGatewayCanary
	if mcpMode {
		modelURL, modelToken = mcp.proxy+"/v1", mcp.modelKey
	}
	configRoot := stageUIStackConfiguration(
		t, repositoryRoot, filepath.Join(temporaryRoot, "configs"),
		modelURL, credentialManager.URL(),
	)
	if mcpMode {
		stageMCPProductConfiguration(t, repositoryRoot, configRoot)
	}
	if questionAuthor {
		stageQuestionAuthor(t, repositoryRoot, configRoot)
	}
	if evalMode == "human-input" {
		fixture, err := os.ReadFile(filepath.Join(repositoryRoot, "testdata/human-input/workflow.yaml"))
		if err != nil {
			t.Fatal(err)
		}
		if err = os.WriteFile(filepath.Join(configRoot, "workflows", "question.yaml"), fixture, 0600); err != nil {
			t.Fatal(err)
		}
	}
	if materials {
		profile, err := os.ReadFile(filepath.Join(repositoryRoot, "tests", "ui-stack", "testdata", "document_review.yaml"))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(configRoot, "audit-profiles", "document_review.yaml"), profile, 0600); err != nil {
			t.Fatal(err)
		}
	}
	if managedEvals {
		stageManagedEvalConfiguration(t, configRoot)
	}
	managedConfigRoot := filepath.Join(temporaryRoot, "managed-configs")
	if err := os.MkdirAll(managedConfigRoot, 0o750); err != nil {
		t.Fatal(err)
	}
	snapshot, _, err := configload.LoadUnionReadOnly(configRoot, filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatalf("load staged UI configuration: %v", err)
	}
	gateway, err := snapshot.LLMGateway("local-litellm@1")
	if err != nil {
		t.Fatal(err)
	}
	masterKeyFile := writeCredentialMasterKey(t, temporaryRoot)
	adminKeyFile := writeSecureFile(t, temporaryRoot, "litellm-admin-key", []byte(managerAdminCanary))
	bindings := fmt.Sprintf(`bindings:
  - llmGateway:
      gatewayId: %s
      version: %q
      digest: %s
    adminKeyFile: %q
`, gateway.Ref.GatewayID, gateway.Ref.Version, gateway.Ref.Digest, adminKeyFile)
	bindingsFile := writeSecureFile(t, temporaryRoot, "gateway-admin-bindings.yaml", []byte(bindings))

	pkiRoot := filepath.Join(temporaryRoot, "pki")
	generator := localpki.Generator{}
	caPaths, err := generator.InitCA(pkiRoot, false)
	if err != nil {
		t.Fatalf("initialize test CA: %v", err)
	}
	leaf := localpki.LeafOptions{IPAddresses: []net.IP{net.ParseIP("127.0.0.1")}}
	controlPlanePaths, err := generator.IssueControlPlane(pkiRoot, localpki.ControlPlaneOptions{
		LeafOptions: leaf, URI: "urn:contractor:control-plane:ui-stack-e2e",
	})
	if err != nil {
		t.Fatalf("issue Control Plane certificate: %v", err)
	}
	agentPaths, err := generator.IssueAgent(pkiRoot, "ui-stack-e2e-agent", leaf)
	if err != nil {
		t.Fatalf("issue Runtime Agent certificate: %v", err)
	}
	proxyPaths, err := generator.IssueAgent(pkiRoot, "ui-stack-browser-proxy", localpki.LeafOptions{
		DNSNames: []string{"api.contractor.test", "ui.contractor.test"},
	})
	if err != nil {
		t.Fatalf("issue browser proxy certificate: %v", err)
	}

	addresses := freeAddresses(t, "127.0.0.1", 6)
	publicAddress, privateAddress, runtimeAddress := addresses[0], addresses[1], addresses[2]
	uiAddress, apiProxyAddress, uiProxyAddress := addresses[3], addresses[4], addresses[5]
	_, apiProxyPort, _ := net.SplitHostPort(apiProxyAddress)
	_, uiProxyPort, _ := net.SplitHostPort(uiProxyAddress)
	serverInternalURL := "http://" + publicAddress
	uiInternalURL := "http://" + uiAddress
	serverURL := "https://api.contractor.test:" + apiProxyPort
	apiDirectURL := "https://127.0.0.1:" + apiProxyPort
	privateURL := "https://" + privateAddress
	runtimeURL := "https://" + runtimeAddress
	uiURL := "https://ui.contractor.test:" + uiProxyPort
	uiDirectURL := "https://127.0.0.1:" + uiProxyPort
	_, uiPort, _ := net.SplitHostPort(uiAddress)
	userID := "ui-stack-user-" + randomHex(t, 8)
	localAuthFile := writeLocalAuth(t, temporaryRoot, userID)

	serverOverrides := map[string]string{
		"CONTRACTOR_DATABASE_URL":            isolateURL,
		"CONTRACTOR_OPERATOR_CONFIG_ROOT":    configRoot,
		"CONTRACTOR_MANAGED_CONFIG_ROOT":     managedConfigRoot,
		"CONTRACTOR_PUBLIC_LISTEN":           publicAddress,
		"CONTRACTOR_PRIVATE_LISTEN":          privateAddress,
		"CONTRACTOR_PRIVATE_URL":             privateURL,
		"CONTRACTOR_CA_FILE":                 caPaths.Certificate,
		"CONTRACTOR_CONTROL_PLANE_CERT_FILE": controlPlanePaths.Certificate,
		"CONTRACTOR_CONTROL_PLANE_KEY_FILE":  controlPlanePaths.PrivateKey,
		"CONTRACTOR_LLM_GATEWAY_TOKEN":       modelToken,
		"CONTRACTOR_PUBLIC_BEARER_TOKEN":     publicBearerCanary,
		"CONTRACTOR_LOCAL_AUTH_FILE":         localAuthFile,
		"CONTRACTOR_BROWSER_ORIGINS":         uiURL,
	}
	// Credential file options intentionally have no environment alias in the
	// production parser; startServerOrFatal passes their explicit flags.
	if heldAuthor {
		// Use the Server default even when the shell overrides the hold.
		serverOverrides["CONTRACTOR_SCHEDULER_ASK_HUMAN_HOLD"] = ""
	} else if evalMode == "ask-human" {
		// This scenario proves another Run uses the same slot before the reply.
		serverOverrides["CONTRACTOR_SCHEDULER_ASK_HUMAN_HOLD"] = "0s"
	}
	serverEnvironment := inheritedEnvironment(serverOverrides)
	uiDist := buildBrowserUI(t, filepath.Join(repositoryRoot, "ui"), temporaryRoot)
	uiEnvironment := cleanEnvironment(map[string]string{
		"NODE_ENV":                   "production",
		"CONTRACTOR_UI_API_BASE_URL": serverURL,
		"CONTRACTOR_UI_HOST":         "127.0.0.1",
		"CONTRACTOR_UI_PORT":         uiPort,
		"CONTRACTOR_UI_DIST_DIR":     uiDist,
	}, "PATH", "LANG", "LC_ALL", "TZ")
	secrets := []string{publicBearerCanary, modelToken, modelGatewayCanary, managerAdminCanary, generatedKeyCanary}
	if mcpMode {
		secrets = append(secrets, mcp.key)
	}
	assertEnvironmentHasNoSecrets(t, uiEnvironment, secrets)

	pool, err := pgxpool.New(ctx, isolateURL)
	if err != nil {
		t.Fatalf("open UI-stack assertion database: %v", err)
	}
	t.Cleanup(pool.Close)
	stack := &uiStack{
		t: t, ctx: ctx, repositoryRoot: repositoryRoot, temporaryRoot: temporaryRoot,
		pool: pool, serverBinary: serverBinary,
		serverEnv: serverEnvironment, uiEnv: uiEnvironment,
		serverInternalURL: serverInternalURL, uiInternalURL: uiInternalURL,
		modelGateway: modelGateway, credentialManager: credentialManager,
		controlToken: randomHex(t, 24), secrets: secrets, mcp: mcp,
	}
	t.Cleanup(stack.close)
	stack.startTLSProxies(proxyPaths, apiProxyAddress, uiProxyAddress)
	stack.startServerOrFatal(masterKeyFile, bindingsFile)

	python := filepath.Join(repositoryRoot, "runtime", ".venv", "bin", "python")
	if info, statErr := os.Stat(python); statErr != nil || info.IsDir() {
		t.Fatalf("Python Runtime environment is missing at %s; run 'cd runtime && uv sync --locked'", python)
	}
	validatorBin, _ := installValidators(t, temporaryRoot)
	workRoot := filepath.Join(temporaryRoot, "runtime-work")
	workspaceRoot := filepath.Join(temporaryRoot, "runtime-project-workspaces")
	runtimeEnv := inheritedEnvironment(map[string]string{
		"PATH":             validatorBin + string(os.PathListSeparator) + os.Getenv("PATH"),
		"PYTHONUNBUFFERED": "1",
	})
	runtimeArgs := []string{"-m", "contractor_runtime",
		"--control-plane-url", privateURL,
		"--advertised-control-url", runtimeURL,
		"--advertised-a2a-url", runtimeURL,
		"--ca-file", caPaths.Certificate,
		"--certificate-file", agentPaths.Certificate,
		"--private-key-file", agentPaths.PrivateKey,
		"--listen", runtimeAddress,
		"--work-root", workRoot,
		"--workspace-storage", "local",
		"--workspace-work-root", workspaceRoot,
		"--request-timeout-seconds", "90",
		"--shutdown-grace-seconds", "5",
	}
	if questionAuthor {
		runtimeArgs = append(runtimeArgs, "--allocation-slots", "1")
	}
	runtimeProcess := startProcess(t, "Python Runtime Agent", filepath.Join(repositoryRoot, "runtime"), runtimeEnv, python, runtimeArgs...)
	stack.processMu.Lock()
	stack.runtime = runtimeProcess
	stack.processes = append(stack.processes, runtimeProcess)
	stack.processMu.Unlock()
	controlClient := newMTLSClient(t, caPaths.Certificate, controlPlanePaths)
	waitForHTTP(t, ctx, runtimeProcess, controlClient, runtimeURL+"/healthz", http.StatusOK, secrets)
	waitForProcessLog(t, ctx, runtimeProcess, "runtime agent registered", secrets)

	if evalMode == "ask-human" {
		stack.replaceAuthorRuntime = func() error {
			stack.processMu.Lock()
			defer stack.processMu.Unlock()
			stack.runtime.stop(t)
			args := slices.Clone(runtimeArgs)
			for i, arg := range args {
				if arg == "--work-root" || arg == "--workspace-work-root" {
					args[i+1] += "-fresh"
				}
			}
			replacement, err := launchProcess("Replacement Runtime", filepath.Join(repositoryRoot, "runtime"), runtimeEnv, python, args...)
			if err != nil {
				return err
			}
			stack.runtime = replacement
			stack.processes = append(stack.processes, replacement)
			return waitForHTTPError(ctx, replacement, controlClient, runtimeURL+"/healthz", http.StatusOK)
		}
	}
	stack.startUIOrFatal()
	stack.startControlServer()
	if managedEvals {
		stack.runManagedEvals(userID, uiURL, serverURL, uiDirectURL, apiDirectURL, evalMode)
		return
	}

	sourceArchive := filepath.Join(temporaryRoot, "project-source.zip")
	if err := os.WriteFile(sourceArchive, projectSourceArchive(t, projectSource), 0o600); err != nil {
		t.Fatal(err)
	}
	findingSourceBefore, findingSourceAfter := filepath.Join(temporaryRoot, "finding-before.zip"), filepath.Join(temporaryRoot, "finding-after.zip")
	for path, code := range map[string]string{findingSourceBefore: findingSourceCode, findingSourceAfter: strings.ReplaceAll(findingSourceCode, "'fixture-only-key'", "''")} {
		if err := os.WriteFile(path, projectSourceArchive(t, code), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	evidencePath := filepath.Join(temporaryRoot, "browser-evidence.json")
	screenshotPath := filepath.Join(temporaryRoot, "browser-state.png")
	playwrightOutput := filepath.Join(temporaryRoot, "playwright-output")
	// These fixture journeys back the named Project, Audit, lifecycle, Run
	// repeat and Performance browser gates alongside the real stack.
	// Scan and managed Evals retain their own process fixtures and invocations.
	// studio-catalog loads every shipped definition in configs/ into Studio;
	// unit tests may not read configs/, so the real catalog is checked here.
	requiredBrowserSpecs := []string{
		"e2e/stack.spec.ts",
		"e2e/audits.spec.ts",
		"e2e/lifecycle-controls.spec.ts",
		"e2e/project-workspace.spec.ts",
		"e2e/run-repeat.spec.ts",
		"e2e/performance.spec.ts",
		"e2e/studio-catalog.spec.ts",
	}
	if mcpMode {
		requiredBrowserSpecs = []string{"e2e/mcp-stack.spec.ts"}
	} else if questionAuthor {
		requiredBrowserSpecs = []string{"e2e/ask-human-stack.spec.ts"}
	} else if evalMode == "human-input" {
		requiredBrowserSpecs = []string{"e2e/human-input-stack.spec.ts"}
	} else if evalMode == "project-model" {
		requiredBrowserSpecs = []string{"e2e/project-model-stack.spec.ts"}
	} else if evalMode == "models" {
		requiredBrowserSpecs = []string{"e2e/model-settings-stack.spec.ts"}
	} else if widgets {
		requiredBrowserSpecs = []string{"e2e/stack.spec.ts"}
	} else if materials {
		requiredBrowserSpecs = []string{"e2e/project-material-isolation.spec.ts"}
	}
	browserReport := filepath.Join(temporaryRoot, "browser-report.json")
	if evidence := os.Getenv("CONTRACTOR_UI_EVIDENCE_DIR"); evidence != "" {
		directory, err := filepath.Abs(evidence)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.MkdirAll(directory, 0o700); err != nil {
			t.Fatal(err)
		}
		invocationDirectory, err := os.MkdirTemp(directory, "run-")
		if err != nil {
			t.Fatal(err)
		}
		browserReport = filepath.Join(invocationDirectory, "browser-report.json")
		if mcpMode {
			playwrightOutput = filepath.Join(invocationDirectory, "output")
		}
	}
	playwrightEnvironment := cleanEnvironment(map[string]string{
		"CONTRACTOR_UI_STACK":                     "1",
		"CONTRACTOR_UI_E2E_BASE_URL":              uiURL,
		"CONTRACTOR_UI_E2E_API_URL":               serverURL,
		"CONTRACTOR_UI_E2E_API_DIRECT_URL":        apiDirectURL,
		"CONTRACTOR_UI_E2E_UI_DIRECT_URL":         uiDirectURL,
		"CONTRACTOR_UI_E2E_CONTROL_URL":           stack.controlURL,
		"CONTRACTOR_UI_E2E_CONTROL_TOKEN":         stack.controlToken,
		"CONTRACTOR_UI_E2E_USERNAME":              "admin",
		"CONTRACTOR_UI_E2E_PASSWORD":              uiStackPassword,
		"CONTRACTOR_UI_E2E_SOURCE_ARCHIVE":        sourceArchive,
		"CONTRACTOR_UI_E2E_FINDING_SOURCE_BEFORE": findingSourceBefore,
		"CONTRACTOR_UI_E2E_FINDING_SOURCE_AFTER":  findingSourceAfter,
		"CONTRACTOR_UI_E2E_EVIDENCE_PATH":         evidencePath,
		"CONTRACTOR_UI_E2E_SCREENSHOT_PATH":       screenshotPath,
		"CONTRACTOR_UI_E2E_OUTPUT_DIR":            playwrightOutput,
		"PLAYWRIGHT_JSON_OUTPUT_FILE":             browserReport,
	}, "PATH", "HOME", "XDG_CACHE_HOME", "COREPACK_HOME", "TMPDIR", "LANG", "LC_ALL", "TZ")
	if heldAuthor {
		playwrightEnvironment = append(playwrightEnvironment, "CONTRACTOR_UI_E2E_HELD_AUTHOR=1")
	}
	assertEnvironmentHasNoSecrets(t, playwrightEnvironment, secrets)
	browserArgs := append([]string{"pnpm", "exec", "playwright", "test", "--reporter=line,json"}, requiredBrowserSpecs...)
	if widgets {
		browserArgs = append(browserArgs, "--grep", "widget:")
	} else {
		browserArgs = append(browserArgs, "--grep-invert", "widget:")
	}
	runChecked(t, filepath.Join(repositoryRoot, "ui"), playwrightEnvironment, "corepack", browserArgs...)
	assertBrowserReport(t, browserReport, requiredBrowserSpecs)
	t.Logf("Playwright execution report: %s", browserReport)
	if mcpMode {
		stack.verifyMCPProduct(browserReport)
		return
	}
	if materials {
		// Browser filtering must never be the reason an internal output is absent.
		var bindings []string
		if err := pool.QueryRow(ctx, `SELECT array_agg(namespace || '/' || name)
			FROM artifact_bindings WHERE scope_kind = 'project'`).Scan(&bindings); err != nil {
			t.Fatal(err)
		}
		slices.Sort(bindings)
		want := []string{"docs/base", "docs/chosen", "docs/left", "docs/right", "materials/review", "outputs/merge_patch", "outputs/merged_document"}
		if !slices.Equal(bindings, want) {
			t.Fatalf("Project bindings = %v, want %v", bindings, want)
		}
	}
	if questionAuthor {
		stack.verifyQuestionAuthor(heldAuthor)
		stack.assertRunOwnerBoundaries(userID, 2)
		return
	}
	if widgets || materials || evalMode == "human-input" || evalMode == "models" || evalMode == "project-model" {
		calls, completedStages, failures := modelGateway.snapshot()
		if calls != 0 || completedStages != 0 || len(failures) != 0 {
			t.Fatalf("model-free %s called the model: calls=%d completed=%d failures=%v", evalMode, calls, completedStages, failures)
		}
		return
	}
	tracePaths := filesNamed(t, playwrightOutput, "trace.zip")

	stack.assertRunOwnerBoundaries(userID, 6)
	stack.assertCredentialLifecycle()
	stack.assertSecretBoundaries(evidencePath, tracePaths, screenshotPath)
	calls, completedStages, gatewayFailures := modelGateway.snapshot()
	if completedStages != 10 || len(gatewayFailures) != 0 {
		t.Fatalf("model Gateway stages/failures = %d/%v, want 10/none including HTTP and source Finding validation/retest (calls=%d)",
			completedStages, gatewayFailures, calls)
	}
	creates, deletes, managerFailures := credentialManager.snapshot()
	if creates != 1 || deletes != 1 || len(managerFailures) != 0 {
		t.Fatalf("credential manager creates/deletes/failures = %d/%d/%v, want 1/1/none", creates, deletes, managerFailures)
	}
}

// After the browser journey, restart the isolated Server with a different
// local-auth owner and verify that the same database does not expose the first
// owner's Runs or repeat drafts. No alternate credential enters the browser.
func (s *uiStack) assertRunOwnerBoundaries(ownerID string, expectedRuns int) {
	s.t.Helper()
	otherOwner := ownerID + "-other-owner"
	writeLocalAuth(s.t, s.temporaryRoot, otherOwner)
	if err := s.restartServer(); err != nil {
		s.t.Fatal(err)
	}
	rows, err := s.pool.Query(s.ctx, "SELECT run_id, owner_id FROM workflow_runs ORDER BY run_id")
	if err != nil {
		s.t.Fatal(err)
	}
	defer rows.Close()
	client := &http.Client{Timeout: 5 * time.Second}
	check := func(path string, status int) []byte {
		request, err := http.NewRequestWithContext(s.ctx, http.MethodGet, s.serverInternalURL+path, nil)
		if err != nil {
			s.t.Fatal(err)
		}
		request.Header.Set("Authorization", "Bearer "+publicBearerCanary)
		response, err := client.Do(request)
		if err != nil {
			s.t.Fatal(err)
		}
		defer response.Body.Close()
		body, err := io.ReadAll(io.LimitReader(response.Body, 64*1024))
		if err != nil {
			s.t.Fatal(err)
		}
		if response.StatusCode != status {
			s.t.Fatalf("other-owner GET %s: status %d, want %d", path, response.StatusCode, status)
		}
		return body
	}
	count := 0
	for rows.Next() {
		var runID, actualOwner string
		if err := rows.Scan(&runID, &actualOwner); err != nil {
			s.t.Fatal(err)
		}
		if actualOwner != ownerID {
			s.t.Fatalf("Run owner = %q, want browser owner", actualOwner)
		}
		check("/v1/runs/"+runID, http.StatusNotFound)
		check("/v1/runs/"+runID+"/repeat-draft", http.StatusNotFound)
		check("/v1/runs/"+runID+"/artifacts", http.StatusNotFound)
		count++
	}
	if err := rows.Err(); err != nil {
		s.t.Fatal(err)
	}
	if count != expectedRuns {
		s.t.Fatalf("retained %d Runs, want %d", count, expectedRuns)
	}
	var list struct {
		Items []json.RawMessage `json:"items"`
	}
	if err := json.Unmarshal(check("/v1/runs", http.StatusOK), &list); err != nil {
		s.t.Fatal(err)
	}
	if len(list.Items) != 0 {
		s.t.Fatal("other owner can list browser Runs")
	}
	check("/v1/artifacts/inputs/ui-stack-text/metadata", http.StatusNotFound)
}

func filesNamed(t *testing.T, root, name string) []string {
	t.Helper()
	var matches []string
	if err := filepath.WalkDir(root, func(path string, entry fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if !entry.IsDir() && entry.Name() == name {
			matches = append(matches, path)
		}
		return nil
	}); err != nil {
		t.Fatalf("find %s in %s: %v", name, root, err)
	}
	if len(matches) == 0 {
		t.Fatalf("found no files named %s in %s", name, root)
	}
	sort.Strings(matches)
	return matches
}

func (s *uiStack) serverCommand(masterKeyFile, bindingsFile string) (string, []string) {
	return s.serverBinary, []string{
		"serve", "--runtime-request-timeout", "90s", "--planner-timeout", "3m",
		"--credential-master-key-file", masterKeyFile,
		"--llm-gateway-admin-bindings-file", bindingsFile,
	}
}

func (s *uiStack) startServerOrFatal(masterKeyFile, bindingsFile string) {
	s.t.Helper()
	command, args := s.serverCommand(masterKeyFile, bindingsFile)
	process := startProcess(s.t, "Go Server", s.repositoryRoot, s.serverEnv, command, args...)
	s.processMu.Lock()
	s.server = process
	s.processes = append(s.processes, process)
	s.processMu.Unlock()
	waitForHTTP(s.t, s.ctx, process, &http.Client{Timeout: 5 * time.Second}, s.serverInternalURL+"/readyz", http.StatusOK, s.secrets)
}

func (s *uiStack) startUIOrFatal() {
	s.t.Helper()
	process := startProcess(
		s.t, "Node UI", filepath.Join(s.repositoryRoot, "ui"), s.uiEnv,
		"node", "server/index.mjs",
	)
	s.processMu.Lock()
	s.ui = process
	s.processes = append(s.processes, process)
	s.processMu.Unlock()
	waitForHTTP(s.t, s.ctx, process, &http.Client{Timeout: 5 * time.Second}, s.uiInternalURL+"/healthz", http.StatusOK, s.secrets)
}

func (s *uiStack) startTLSProxies(
	certificate localpki.Paths, apiAddress, uiAddress string,
) {
	s.t.Helper()
	start := func(name, address, target string, trackHijacked bool) *http.Server {
		upstream, err := url.Parse(target)
		if err != nil {
			s.t.Fatal(err)
		}
		proxy := httputil.NewSingleHostReverseProxy(upstream)
		proxy.ErrorHandler = func(w http.ResponseWriter, _ *http.Request, err error) {
			http.Error(w, name+" upstream unavailable", http.StatusBadGateway)
			_ = err
		}
		server := &http.Server{
			Handler: proxy, ReadHeaderTimeout: 5 * time.Second,
			TLSConfig: &tls.Config{MinVersion: tls.VersionTLS13},
			ErrorLog:  log.New(io.Discard, "", 0),
		}
		if trackHijacked {
			server.Handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				s.eventConnectionsMu.Lock()
				blocked := s.eventReconnectBlocked
				s.eventConnectionsMu.Unlock()
				if blocked && strings.EqualFold(r.Header.Get("Upgrade"), "websocket") {
					http.Error(w, "event reconnect is paused by the fixture", http.StatusServiceUnavailable)
					return
				}
				proxy.ServeHTTP(w, r)
			})
			server.ConnState = func(connection net.Conn, state http.ConnState) {
				s.eventConnectionsMu.Lock()
				defer s.eventConnectionsMu.Unlock()
				switch state {
				case http.StateHijacked:
					if s.eventConnections == nil {
						s.eventConnections = make(map[net.Conn]struct{})
					}
					s.eventConnections[connection] = struct{}{}
				case http.StateClosed:
					delete(s.eventConnections, connection)
				}
			}
		}
		listener, err := net.Listen("tcp", address)
		if err != nil {
			s.t.Fatal(err)
		}
		go func() {
			if serveErr := server.ServeTLS(listener, certificate.Certificate, certificate.PrivateKey); serveErr != nil && !errors.Is(serveErr, http.ErrServerClosed) {
				s.t.Errorf("%s TLS proxy: %v", name, serveErr)
			}
		}()
		return server
	}
	s.apiProxy = start("API proxy", apiAddress, s.serverInternalURL, true)
	s.uiProxy = start("UI proxy", uiAddress, s.uiInternalURL, false)
}

func (s *uiStack) interruptEvents() error {
	s.eventConnectionsMu.Lock()
	connections := make([]net.Conn, 0, len(s.eventConnections))
	for connection := range s.eventConnections {
		connections = append(connections, connection)
		delete(s.eventConnections, connection)
	}
	s.eventConnectionsMu.Unlock()
	if len(connections) == 0 {
		return errors.New("no active event WebSocket connection")
	}
	for _, connection := range connections {
		if err := connection.Close(); err != nil && !errors.Is(err, net.ErrClosed) {
			return err
		}
	}
	return nil
}

func (s *uiStack) restartUI() error {
	s.processMu.Lock()
	defer s.processMu.Unlock()
	s.ui.stop(s.t)
	process, err := launchProcess(
		"Node UI", filepath.Join(s.repositoryRoot, "ui"), s.uiEnv,
		"node", "server/index.mjs",
	)
	if err != nil {
		return err
	}
	s.ui = process
	s.processes = append(s.processes, process)
	return waitForHTTPError(s.ctx, process, &http.Client{Timeout: 3 * time.Second}, s.uiInternalURL+"/healthz", http.StatusOK)
}

func (s *uiStack) restartServer() error {
	s.processMu.Lock()
	defer s.processMu.Unlock()
	s.server.stop(s.t)
	masterKeyFile := filepath.Join(s.temporaryRoot, "credential-master-key")
	bindingsFile := filepath.Join(s.temporaryRoot, "gateway-admin-bindings.yaml")
	command, args := s.serverCommand(masterKeyFile, bindingsFile)
	process, err := launchProcess("Go Server", s.repositoryRoot, s.serverEnv, command, args...)
	if err != nil {
		return err
	}
	s.server = process
	s.processes = append(s.processes, process)
	return waitForHTTPError(s.ctx, process, &http.Client{Timeout: 3 * time.Second}, s.serverInternalURL+"/readyz", http.StatusOK)
}

func (s *uiStack) startControlServer() {
	s.t.Helper()
	listener, err := net.Listen("tcp", freeAddress(s.t, "127.0.0.1"))
	if err != nil {
		s.t.Fatal(err)
	}
	s.controlURL = "http://" + listener.Addr().String()
	mux := http.NewServeMux()
	mux.HandleFunc("POST /correlation-source/{projectId}", s.correlationSourceHandler)
	mux.HandleFunc("POST /{action}", func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer "+s.controlToken || r.ContentLength > 0 {
			http.Error(w, "forbidden", http.StatusForbidden)
			return
		}
		var actionErr error
		switch r.PathValue("action") {
		case "mcp-denied":
			if s.mcp == nil {
				http.NotFound(w, r)
				return
			}
			actionErr = s.stageDeniedMCPConnection()
		case "mcp-key":
			if s.mcp == nil {
				http.NotFound(w, r)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]string{"endpoint": s.mcp.proxy + "/mcp/", "key": s.mcp.key})
			return
		case "finding-target":
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]string{"url": s.modelGateway.findingServer.URL})
			return
		case "fix-finding-target":
			s.modelGateway.mu.Lock()
			s.modelGateway.findingTargetFixed = true
			s.modelGateway.mu.Unlock()
		case "release-worker":
			s.modelGateway.release()
		case "restart-ui":
			actionErr = s.restartUI()
		case "replace-author-runtime":
			if s.replaceAuthorRuntime == nil {
				http.NotFound(w, r)
				return
			}
			actionErr = s.replaceAuthorRuntime()
		case "restart-server":
			actionErr = s.restartServer()
		case "interrupt-events", "resume-events":
			s.eventConnectionsMu.Lock()
			s.eventReconnectBlocked = r.PathValue("action") == "interrupt-events"
			s.eventConnectionsMu.Unlock()
			if r.PathValue("action") == "interrupt-events" {
				actionErr = s.interruptEvents()
			}
		case "check-credential-storage":
			actionErr = s.checkCredentialStorage(r.Context())
		default:
			http.NotFound(w, r)
			return
		}
		if actionErr != nil {
			http.Error(w, "control action failed: "+actionErr.Error(), http.StatusInternalServerError)
			return
		}
		w.WriteHeader(http.StatusNoContent)
	})
	s.controlServer = &http.Server{Handler: mux, ReadHeaderTimeout: 3 * time.Second}
	go func() {
		if serveErr := s.controlServer.Serve(listener); serveErr != nil && !errors.Is(serveErr, http.ErrServerClosed) {
			s.t.Errorf("UI-stack control server: %v", serveErr)
		}
	}()
}

func (s *uiStack) checkCredentialStorage(ctx context.Context) error {
	var rows int
	var plaintextInCiphertext bool
	var safeColumns string
	err := s.pool.QueryRow(ctx, `
SELECT count(*),
       COALESCE(bool_or(position(convert_to($1, 'UTF8') in ciphertext) > 0), false),
       COALESCE(string_agg(concat_ws('|', credential_id, llm_gateway_id,
         llm_gateway_version, llm_gateway_digest, remote_key_id,
         COALESCE(label, ''), gateway_policy::text, encryption_schema_version,
         key_id), E'\n'), '')
FROM llm_credentials
WHERE credential_id = 'ui-stack-key'`, generatedKeyCanary).Scan(&rows, &plaintextInCiphertext, &safeColumns)
	if err != nil {
		return err
	}
	if rows != 1 || plaintextInCiphertext || containsAny(safeColumns, s.secrets) {
		return errors.New("active credential storage exposed a plaintext secret")
	}
	return nil
}

func (s *uiStack) assertCredentialLifecycle() {
	s.t.Helper()
	var active, tombstones int
	if err := s.pool.QueryRow(s.ctx, `SELECT
  (SELECT count(*) FROM llm_credentials WHERE credential_id = 'ui-stack-key'),
  (SELECT count(*) FROM credential_operations
    WHERE credential_id = 'ui-stack-key' AND operation_kind = 'delete' AND phase = 'completed')`).Scan(&active, &tombstones); err != nil {
		s.t.Fatal(err)
	}
	if active != 0 || tombstones != 1 {
		s.t.Fatalf("credential active/tombstone rows = %d/%d, want 0/1", active, tombstones)
	}
	var safeRows string
	if err := s.pool.QueryRow(s.ctx, `SELECT concat_ws(E'\n',
  COALESCE((SELECT string_agg(concat_ws('|', operation_id, idempotency_key,
    request_hash, credential_id, operation_kind, phase, request::text), E'\n')
    FROM credential_operations), ''))`).Scan(&safeRows); err != nil {
		s.t.Fatal(err)
	}
	if containsAny(safeRows, s.secrets) {
		s.t.Fatal("database safe columns contain a seeded secret canary")
	}
}

func (s *uiStack) assertSecretBoundaries(evidencePath string, tracePaths []string, screenshotPath string) {
	s.t.Helper()
	s.processMu.Lock()
	processes := append([]*childProcess(nil), s.processes...)
	s.processMu.Unlock()
	for _, process := range processes {
		if containsAny(process.logs.contents(), s.secrets) {
			s.t.Fatalf("%s logs contain a seeded secret canary", process.name)
		}
	}
	assertEvidenceHasNoSecrets(s.t, evidencePath, s.secrets)
	for _, tracePath := range tracePaths {
		assertZipHasNoSecrets(s.t, tracePath, s.secrets)
	}
	if data, err := os.ReadFile(screenshotPath); err != nil || containsAny(string(data), s.secrets) {
		s.t.Fatalf("screenshot binary secret scan failed or matched: %v", err)
	}
	if tesseract, err := exec.LookPath("tesseract"); err == nil {
		command := exec.Command(tesseract, screenshotPath, "stdout")
		command.Dir = s.repositoryRoot
		command.Env = cleanEnvironment(nil, "PATH", "LANG", "LC_ALL", "TESSDATA_PREFIX")
		outputBytes, runErr := command.CombinedOutput()
		if runErr != nil {
			s.t.Logf("skip optional screenshot OCR: %v", runErr)
			return
		}
		output := string(outputBytes)
		if containsAny(output, s.secrets) {
			s.t.Fatal("screenshot OCR contains a seeded secret canary")
		}
	}
}

func (s *uiStack) close() {
	if s.t.Failed() {
		calls, completedStages, failures := s.modelGateway.snapshot()
		s.t.Logf("model Gateway failure diagnostics: calls=%d completed_stages=%d failures=%v",
			calls, completedStages, failures)
		diagnosticContext, cancelDiagnostics := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancelDiagnostics()
		rows, err := s.pool.Query(diagnosticContext, `
SELECT r.run_id, r.state, r.state_reason_code, r.state_reason_message,
       COALESCE(e.state, ''), COALESCE(e.state_reason_code, ''), COALESCE(e.state_reason_message, '')
FROM workflow_runs r
LEFT JOIN stage_executions e ON e.run_id = r.run_id
ORDER BY r.created_at, e.created_at`)
		if err == nil {
			defer rows.Close()
			for rows.Next() {
				var runID, runState, runCode, runMessage, stageState, stageCode, stageMessage string
				if scanErr := rows.Scan(
					&runID, &runState, &runCode, &runMessage, &stageState, &stageCode, &stageMessage,
				); scanErr == nil {
					s.t.Logf("Run failure diagnostics: run=%s state=%s code=%s message=%s stage=%s stage_code=%s stage_message=%s",
						runID, runState, runCode, runMessage, stageState, stageCode, stageMessage)
				}
			}
		}
		s.processMu.Lock()
		processes := append([]*childProcess(nil), s.processes...)
		s.processMu.Unlock()
		for _, process := range processes {
			exited, processErr := process.exited()
			s.t.Logf(
				"%s failure diagnostics (exited=%t err=%v):\n%s",
				process.name,
				exited,
				processErr,
				process.logs.redacted(s.secrets...),
			)
		}
	}
	s.modelGateway.release()
	_ = s.interruptEvents()
	if s.controlServer != nil {
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		if err := s.controlServer.Shutdown(ctx); err != nil && s.mcp != nil {
			s.t.Error("MCP fixture control server cleanup unconfirmed")
		}
		cancel()
	}
	for _, proxy := range []*http.Server{s.uiProxy, s.apiProxy} {
		if proxy == nil {
			continue
		}
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		if err := proxy.Shutdown(ctx); err != nil && s.mcp != nil {
			s.t.Error("MCP fixture browser proxy cleanup unconfirmed")
		}
		cancel()
	}
	s.processMu.Lock()
	processes := append([]*childProcess(nil), s.processes...)
	s.processMu.Unlock()
	for index := len(processes) - 1; index >= 0; index-- {
		processes[index].stop(s.t)
		if exited, _ := processes[index].exited(); s.mcp != nil && !exited {
			s.t.Errorf("MCP fixture %s process exit unconfirmed", processes[index].name)
		}
	}
}

func stageUIStackConfiguration(
	t *testing.T, repositoryRoot, target, gatewayURL, managementURL string,
) string {
	t.Helper()
	source := filepath.Join(repositoryRoot, "configs")
	catalog, _, err := configload.LoadUnionReadOnly(source, filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatalf("UI-stack source configuration: %v", err)
	}
	encodedGatewayURL, _ := json.Marshal(gatewayURL)
	encodedManagementURL, _ := json.Marshal(managementURL)
	gatewayUpdated, managerUpdated := false, false
	err = filepath.WalkDir(source, func(path string, entry fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		relative, err := filepath.Rel(source, path)
		if err != nil {
			return err
		}
		if relative == "examples" || strings.HasPrefix(relative, "examples"+string(filepath.Separator)) {
			if entry.IsDir() {
				return filepath.SkipDir
			}
			return nil
		}
		destination := filepath.Join(target, relative)
		if entry.Type()&os.ModeSymlink != 0 {
			return errors.New("configuration contains a symbolic link")
		}
		if entry.IsDir() {
			return os.MkdirAll(destination, 0o700)
		}
		if !entry.Type().IsRegular() {
			return errors.New("configuration contains a non-regular entry")
		}
		// The validated source stays locked. This private fixture substitutes
		// local routes and adds scenario manifests before Server starts.
		if relative == "catalog.lock.json" {
			return nil
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		text := string(data)
		if relative == filepath.Join("llm-gateways", "local_litellm.yaml") {
			lines := strings.Split(text, "\n")
			for index, line := range lines {
				switch {
				case strings.HasPrefix(line, "  url: "):
					lines[index] = "  url: " + string(encodedGatewayURL)
					gatewayUpdated = true
				case strings.HasPrefix(line, "    managementUrl: "):
					lines[index] = "    managementUrl: " + string(encodedManagementURL)
					managerUpdated = true
				}
			}
			text = strings.Join(lines, "\n")
		}
		return os.WriteFile(destination, []byte(text), 0o600)
	})
	if err != nil {
		t.Fatalf("stage UI-stack configuration: %v", err)
	}
	// Browser journeys exercise version selection and exact historical repeats.
	catalogtest.AddHistory(t, target)
	catalogtest.AddProjectOpenAPI(t, target)
	// Keep the fixture budgets and use a deployed route on the scripted Gateway.
	worker, err := catalog.ModelPolicy("worker@1")
	if err != nil {
		t.Fatal(err)
	}
	workerBytes, err := os.ReadFile(filepath.Join(source, "e2e", "model-policies", "worker.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	workerBytes = bytes.Replace(workerBytes, []byte("  model: worker-model\n"), []byte("  model: "+worker.Model+"\n"), 1)
	workerBytes = bytes.Replace(workerBytes, []byte("  name: worker\n"), []byte("  name: ui-worker\n"), 1)
	if err := os.WriteFile(filepath.Join(target, "model-policies", "worker_ui_fixture.yaml"), workerBytes, 0o600); err != nil {
		t.Fatal(err)
	}
	streamlineSource := filepath.Join(repositoryRoot, "configs", "e2e", "workflows", "streamline_copy.yaml")
	streamlineBytes, err := os.ReadFile(streamlineSource)
	if err != nil {
		t.Fatal(err)
	}
	streamlineBytes = adaptUIStackCopyWorkflow(t, streamlineBytes)
	if err := os.WriteFile(filepath.Join(target, "workflows", "streamline_copy.yaml"), streamlineBytes, 0o600); err != nil {
		t.Fatal(err)
	}
	if !gatewayUpdated || !managerUpdated {
		t.Fatalf("staged config updates = Gateway:%t manager:%t", gatewayUpdated, managerUpdated)
	}
	return target
}

func adaptUIStackCopyWorkflow(t *testing.T, source []byte) []byte {
	t.Helper()
	workerPolicy := []byte("      modelPolicy: worker@1\n")
	if bytes.Count(source, workerPolicy) != 1 {
		t.Fatal("UI copy fixture must select exactly one worker@1 policy")
	}
	// The template has a terminal summarizer. Keep its summarizer@1
	// selection explicit now that Workflows own all model selections.
	return bytes.Replace(source, workerPolicy,
		[]byte("      modelPolicy: ui-worker@1\n      summarizerModelPolicy: summarizer@1\n"), 1)
}

func projectSourceArchive(t *testing.T, source string) []byte {
	t.Helper()
	files := map[string]string{
		"app.py": source,
		"pyproject.toml": `[project]
name = "widget-service"
version = "1.0.0"
dependencies = ["fastapi>=0.116", "httpx>=0.28"]
`,
		"README.md": "# Widget Service\n\nRun the FastAPI application with an ASGI server.\n",
	}
	names := make([]string, 0, len(files))
	for name := range files {
		names = append(names, name)
	}
	sort.Strings(names)
	var output bytes.Buffer
	writer := zip.NewWriter(&output)
	for _, name := range names {
		header := &zip.FileHeader{Name: name, Method: zip.Store}
		header.SetMode(0o600)
		header.SetModTime(time.Date(2026, 8, 31, 0, 0, 0, 0, time.UTC))
		entry, err := writer.CreateHeader(header)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := entry.Write([]byte(files[name])); err != nil {
			t.Fatal(err)
		}
	}
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	return output.Bytes()
}

func installValidators(t *testing.T, root string) (string, string) {
	t.Helper()
	bin := filepath.Join(root, "validator-bin")
	if err := os.MkdirAll(bin, 0o700); err != nil {
		t.Fatal(err)
	}
	logPath := filepath.Join(root, "validator-invocations.log")
	quotedLog := shellSingleQuote(logPath)
	vacuum := `#!/bin/sh
if [ "$#" -eq 1 ] && [ "$1" = "version" ]; then
  printf 'vacuum fixture 1\n'
  exit 0
fi
if [ "$1" != "spectral-report" ] || [ "$2" != "-i" ] || [ "$3" != "-o" ]; then exit 2; fi
payload=$(cat)
case "$payload" in *'/widgets/{widget_id}'*) ;; *) exit 2 ;; esac
printf 'vacuum\n' >> ` + quotedLog + `
printf '[]\n'
`
	likeC4 := `#!/bin/sh
if [ "$#" -eq 1 ] && [ "$1" = "version" ]; then
  printf 'likec4 fixture 1\n'
  exit 0
fi
if [ "$1" != "validate" ] || [ "$2" != "--json" ] || [ "$3" != "--no-layout" ] || [ "$4" != "--file" ]; then exit 2; fi
grep -Fq 'specification {' "$5" || exit 2
printf 'likec4\n' >> ` + quotedLog + `
printf '{"valid":true,"errors":[],"stats":{"fixture":true}}\n'
`
	for name, content := range map[string]string{"vacuum": vacuum, "likec4": likeC4} {
		if err := os.WriteFile(filepath.Join(bin, name), []byte(content), 0o700); err != nil {
			t.Fatal(err)
		}
	}
	return bin, logPath
}

func shellSingleQuote(value string) string {
	return "'" + strings.ReplaceAll(value, "'", "'\\''") + "'"
}

func writeCredentialMasterKey(t *testing.T, root string) string {
	t.Helper()
	key := make([]byte, 32)
	if _, err := cryptorand.Read(key); err != nil {
		t.Fatal(err)
	}
	return writeSecureFile(t, root, "credential-master-key", []byte(base64.StdEncoding.EncodeToString(key)))
}

func writeSecureFile(t *testing.T, root, name string, data []byte) string {
	t.Helper()
	path := filepath.Join(root, name)
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func writeLocalAuth(t *testing.T, root, userID string) string {
	t.Helper()
	hash, err := auth.HashPassword([]byte(uiStackPassword))
	if err != nil {
		t.Fatal(err)
	}
	document, err := auth.BootstrapYAML(userID, "admin", hash)
	if err != nil {
		t.Fatal(err)
	}
	return writeSecureFile(t, root, "local-auth.yaml", document)
}

func freeAddress(t *testing.T, host string) string {
	t.Helper()
	return freeAddresses(t, host, 1)[0]
}

// Keep all listeners open while allocating, so the OS cannot hand two stack
// processes the same ephemeral port before either process has started.
func freeAddresses(t *testing.T, host string, count int) []string {
	t.Helper()
	addresses := make([]string, 0, count)
	for range count {
		listener, err := net.Listen("tcp", net.JoinHostPort(host, "0"))
		if err != nil {
			t.Fatal(err)
		}
		defer listener.Close()
		addresses = append(addresses, listener.Addr().String())
	}
	return addresses
}

func waitForHTTP(
	t *testing.T, ctx context.Context, process *childProcess, client *http.Client,
	target string, expected int, secrets []string,
) {
	t.Helper()
	if err := waitForHTTPError(ctx, process, client, target, expected); err != nil {
		t.Fatalf("%v\n%s", err, process.logs.redacted(secrets...))
	}
}

func waitForHTTPError(
	ctx context.Context, process *childProcess, client *http.Client, target string, expected int,
) error {
	for {
		request, _ := http.NewRequestWithContext(ctx, http.MethodGet, target, nil)
		response, err := client.Do(request)
		if err == nil {
			response.Body.Close()
			if response.StatusCode == expected {
				return nil
			}
		}
		if exited, processErr := process.exited(); exited {
			return fmt.Errorf("%s exited during readiness: %v", process.name, processErr)
		}
		select {
		case <-ctx.Done():
			return fmt.Errorf("wait for %s readiness: %w", process.name, ctx.Err())
		case <-time.After(50 * time.Millisecond):
		}
	}
}

func waitForProcessLog(
	t *testing.T, ctx context.Context, process *childProcess, expected string, secrets []string,
) {
	t.Helper()
	for {
		logs := process.logs.redacted(secrets...)
		if strings.Contains(logs, expected) {
			return
		}
		if exited, processErr := process.exited(); exited {
			t.Fatalf("%s exited while waiting for log %q: %v\n%s", process.name, expected, processErr, logs)
		}
		select {
		case <-ctx.Done():
			t.Fatalf("wait for %s log %q: %v\n%s", process.name, expected, ctx.Err(), logs)
		case <-time.After(50 * time.Millisecond):
		}
	}
}

func newMTLSClient(t *testing.T, caFile string, identity localpki.Paths) *http.Client {
	t.Helper()
	certificate, err := tls.LoadX509KeyPair(identity.Certificate, identity.PrivateKey)
	if err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(caFile)
	if err != nil {
		t.Fatal(err)
	}
	roots := x509.NewCertPool()
	if !roots.AppendCertsFromPEM(data) {
		t.Fatal("test CA contains no certificate")
	}
	return &http.Client{Transport: &http.Transport{TLSClientConfig: &tls.Config{
		MinVersion: tls.VersionTLS13, RootCAs: roots, Certificates: []tls.Certificate{certificate},
	}}, Timeout: 5 * time.Second}
}

func isolatedDatabase(t *testing.T, ctx context.Context, databaseURL string) string {
	t.Helper()
	return postgrestest.NewDatabase(t, ctx, databaseURL)
}

func randomHex(t *testing.T, size int) string {
	t.Helper()
	data := make([]byte, size)
	if _, err := cryptorand.Read(data); err != nil {
		t.Fatal(err)
	}
	return hex.EncodeToString(data)
}

func repoRoot(t *testing.T) string {
	t.Helper()
	_, source, _, ok := runtime.Caller(0)
	if !ok {
		t.Fatal("locate UI-stack source")
	}
	root, err := filepath.Abs(filepath.Join(filepath.Dir(source), "..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	return root
}

func assertEnvironmentHasNoSecrets(t *testing.T, environment, secrets []string) {
	t.Helper()
	if containsAny(strings.Join(environment, "\n"), secrets) {
		t.Fatal("secret-free child process environment contains a seeded secret canary")
	}
}

func containsAny(value string, candidates []string) bool {
	for _, candidate := range candidates {
		if candidate != "" && strings.Contains(value, candidate) {
			return true
		}
	}
	return false
}

func assertEvidenceHasNoSecrets(t *testing.T, path string, secrets []string) {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if containsAny(string(data), secrets) {
		t.Fatal("browser evidence contains a seeded secret canary")
	}
	var value any
	if err := json.Unmarshal(data, &value); err != nil {
		t.Fatal(err)
	}
	walkEvidence(value, func(candidate []byte) {
		if containsAny(string(candidate), secrets) {
			t.Fatal("decoded browser HTTP evidence contains a seeded secret canary")
		}
	})
}

func walkEvidence(value any, inspect func([]byte)) {
	switch current := value.(type) {
	case map[string]any:
		for key, child := range current {
			if key == "bodyBase64" {
				if encoded, ok := child.(string); ok {
					if decoded, err := base64.StdEncoding.DecodeString(encoded); err == nil {
						inspect(decoded)
					}
				}
			}
			walkEvidence(child, inspect)
		}
	case []any:
		for _, child := range current {
			walkEvidence(child, inspect)
		}
	}
}

func assertZipHasNoSecrets(t *testing.T, path string, secrets []string) {
	t.Helper()
	archive, err := zip.OpenReader(path)
	if err != nil {
		t.Fatal(err)
	}
	defer archive.Close()
	var totalSize uint64
	for _, file := range archive.File {
		if file.UncompressedSize64 > 64<<20 {
			t.Fatalf("trace entry %q exceeds inspection bound", file.Name)
		}
		totalSize += file.UncompressedSize64
		if totalSize > 256<<20 {
			t.Fatal("browser trace exceeds aggregate inspection bound")
		}
		reader, err := file.Open()
		if err != nil {
			t.Fatal(err)
		}
		data, readErr := io.ReadAll(io.LimitReader(reader, 64<<20+1))
		reader.Close()
		if readErr != nil {
			t.Fatal(readErr)
		}
		if containsAny(string(data), secrets) {
			t.Fatalf("browser trace entry %q contains a seeded secret canary", file.Name)
		}
	}
}
