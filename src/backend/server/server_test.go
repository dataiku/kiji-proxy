package server

import (
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/dataiku/kiji-proxy/src/backend/config"
	"github.com/dataiku/kiji-proxy/src/backend/proxy"
	"golang.org/x/time/rate"
)

// --- test harness ---
//
// server.go's admin/API handlers hang off *Server, whose `handler` field is a
// concrete *proxy.Handler (not an interface) with only unexported fields, so a
// hand-rolled fake isn't possible from this package (same constraint documented
// in processor/response_test.go for providers.Provider). Instead these tests
// build a REAL Server via NewServer, pointed at a model directory that doesn't
// exist. ModelManager.NewModelManager treats a missing/invalid model directory
// as "unhealthy", not a construction error (see model_manager.go), so this
// succeeds fast with no ONNX runtime, no GPU, and no model weights on disk —
// it exercises every handler exactly as a real deployment would while its
// model is down or reloading. The regex detector (enabled by default) backs
// PII detection so the "happy path" tests exercise genuine masking, not just
// routing.

// redirectDataDir points paths.AppDataDir() at a fresh temp dir on both Linux
// (KIJI_DATA_PATH) and macOS (HOME-derived) so handlePIIEntities/
// handlePIIRegexes's SavePIISettings calls never touch the real user's
// application data directory. Mirrors config/pii_settings_test.go's helper of
// the same name/purpose.
func redirectDataDir(t *testing.T) {
	t.Helper()
	tmp := t.TempDir()
	t.Setenv("KIJI_DATA_PATH", tmp)
	t.Setenv("HOME", tmp)
}

// testServerOpt customizes the config used by newTestServer.
type testServerOpt func(*config.Config)

func withCustomRegexes(patterns ...config.RegexPatternConfig) testServerOpt {
	return func(cfg *config.Config) { cfg.CustomRegexes = patterns }
}

// withoutRegexDetector disables the regex detector too, so with the ONNX
// model unavailable, GetDetector() has nothing to fall back to and genuinely
// errors — used for the small number of tests that need the model-truly-
// unavailable error path (as opposed to "degraded to regex-only").
func withoutRegexDetector() testServerOpt {
	return func(cfg *config.Config) { cfg.Detectors = []string{config.DetectorTypeONNX} }
}

func newTestServer(t *testing.T, opts ...testServerOpt) *Server {
	t.Helper()
	redirectDataDir(t)
	tmp := t.TempDir()

	cfg := config.DefaultConfig()
	cfg.Database.Path = filepath.Join(tmp, "test.db")
	cfg.ONNXModelDirectory = filepath.Join(tmp, "no-such-model")
	cfg.Proxy.TransparentEnabled = false
	cfg.ServeUI = false
	cfg.BasicAuth = config.BasicAuthConfig{}
	for _, opt := range opts {
		opt(cfg)
	}

	s, err := NewServer(cfg, "test-version")
	if err != nil {
		t.Fatalf("NewServer failed: %v", err)
	}
	t.Cleanup(func() { _ = s.Close() })
	return s
}

func decodeJSON(t *testing.T, rec *httptest.ResponseRecorder, v interface{}) {
	t.Helper()
	if err := json.Unmarshal(rec.Body.Bytes(), v); err != nil {
		t.Fatalf("failed to decode JSON response %q: %v", rec.Body.String(), err)
	}
}

// --- RateLimiter ---

func TestClientIP(t *testing.T) {
	cases := []struct {
		remote string
		want   string
	}{
		{remote: "1.2.3.4:1000", want: "1.2.3.4"},
		{remote: "1.2.3.4:2000", want: "1.2.3.4"},
		{remote: "[2001:db8::1]:443", want: "2001:db8::1"},
		{remote: "[fe80::1%en0]:443", want: "fe80::1%en0"},
		{remote: "1.2.3.4", want: "1.2.3.4"},
		{remote: "", want: ""},
	}
	s := &Server{} // no trusted proxies: X-Forwarded-For must be ignored
	for _, tc := range cases {
		req := httptest.NewRequest(http.MethodGet, "/", nil)
		req.RemoteAddr = tc.remote
		req.Header.Set("X-Forwarded-For", "9.9.9.9")
		if got := s.clientIP(req); got != tc.want {
			t.Errorf("clientIP(%q) = %q, want %q", tc.remote, got, tc.want)
		}
	}
}

func TestRateLimiter_BurstThenBlocked(t *testing.T) {
	rl := NewRateLimiter(1, 3) // ~1 token/sec refill, burst of 3
	limiter := rl.GetLimiter("198.51.100.1")
	for i := 0; i < 3; i++ {
		if !limiter.Allow() {
			t.Fatalf("request %d within burst should be allowed", i)
		}
	}
	if limiter.Allow() {
		t.Error("expected the request beyond the burst to be denied")
	}
}

// TestRateLimiter_GetLimiterReusesSameIPState is the regression guard for the
// map cache in GetLimiter: a second call for the same IP must return the SAME
// limiter instance (with its already-consumed tokens), not a fresh one — a
// fresh one every call would make the rate limit unenforceable.
func TestRateLimiter_GetLimiterReusesSameIPState(t *testing.T) {
	rl := NewRateLimiter(1, 1)
	first := rl.GetLimiter("203.0.113.5")
	if !first.Allow() {
		t.Fatal("setup: expected the first token to be available")
	}
	second := rl.GetLimiter("203.0.113.5")
	if second.Allow() {
		t.Error("expected the second GetLimiter call for the same IP to reuse exhausted state, not hand back a fresh limiter")
	}
}

func TestRateLimiter_DifferentIPsAreIndependent(t *testing.T) {
	rl := NewRateLimiter(1, 1)
	rl.GetLimiter("192.0.2.1").Allow() // exhaust this IP's single token
	if !rl.GetLimiter("192.0.2.2").Allow() {
		t.Error("expected a different IP to have its own, unexhausted limiter")
	}
}

// TestRateLimiter_ConcurrentAccessIsSafe hammers GetLimiter for a small set of
// IPs from many goroutines at once. Run with -race: RateLimiter's map is
// guarded by a plain (non-sharded) mutex, so this is the test that would catch
// a regression if that locking were ever weakened.
func TestRateLimiter_ConcurrentAccessIsSafe(t *testing.T) {
	rl := NewRateLimiter(1000, 1000)
	ips := []string{"10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.4"}
	var wg sync.WaitGroup
	for i := 0; i < 100; i++ {
		wg.Add(1)
		ip := ips[i%len(ips)]
		go func(ip string) {
			defer wg.Done()
			rl.GetLimiter(ip).Allow()
		}(ip)
	}
	wg.Wait()
}

// --- uptime / version / health ---

func TestUptimeSeconds(t *testing.T) {
	s := &Server{startedAt: time.Now().Add(-42 * time.Second)}
	if got := s.uptimeSeconds(); got < 41 || got > 43 {
		t.Errorf("uptimeSeconds() = %d, want ~42", got)
	}
}

func TestVersionHandler(t *testing.T) {
	s := &Server{version: "9.9.9-test"}
	req := httptest.NewRequest(http.MethodGet, "/api/version", nil)
	rec := httptest.NewRecorder()
	s.versionHandler(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rec.Code)
	}
	var body map[string]string
	decodeJSON(t, rec, &body)
	if body["version"] != "9.9.9-test" {
		t.Errorf("version = %q, want %q", body["version"], "9.9.9-test")
	}
}

// TestHealthCheck_UnhealthyModelReports503 exercises the health endpoint
// against a real handler whose model failed to load (the standard state of
// newTestServer): it must report unhealthy, use 503, and surface the
// underlying model error rather than swallowing it.
func TestHealthCheck_UnhealthyModelReports503(t *testing.T) {
	s := newTestServer(t)
	req := httptest.NewRequest(http.MethodGet, "/api/health", nil)
	rec := httptest.NewRecorder()
	s.healthCheck(rec, req)

	if rec.Code != http.StatusServiceUnavailable {
		t.Fatalf("status = %d, want 503", rec.Code)
	}
	var body map[string]interface{}
	decodeJSON(t, rec, &body)
	if body["status"] != "unhealthy" {
		t.Errorf(`status field = %v, want "unhealthy"`, body["status"])
	}
	if healthy, _ := body["model_healthy"].(bool); healthy {
		t.Error("expected model_healthy = false")
	}
	if _, ok := body["model_error"]; !ok {
		t.Error("expected model_error to be present when the model is unhealthy")
	}
	if _, ok := body["uptime_seconds"]; !ok {
		t.Error("expected uptime_seconds to be present")
	}
}

// --- handlePIICheck ---

func TestHandlePIICheck_MalformedJSONReturns400(t *testing.T) {
	s := newTestServer(t)
	req := httptest.NewRequest(http.MethodPost, "/api/pii/check", strings.NewReader(`{"message": not valid`))
	req.RemoteAddr = "1.0.0.1:1"
	rec := httptest.NewRecorder()
	s.handlePIICheck(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Errorf("status = %d, want 400 for malformed JSON", rec.Code)
	}
}

func TestHandlePIICheck_EmptyBodyReturns400(t *testing.T) {
	s := newTestServer(t)
	req := httptest.NewRequest(http.MethodPost, "/api/pii/check", strings.NewReader(""))
	req.RemoteAddr = "1.0.0.2:1"
	rec := httptest.NewRecorder()
	s.handlePIICheck(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Errorf("status = %d, want 400 for an empty body", rec.Code)
	}
}

// TestHandlePIICheck_MissingMessageFieldReturns400 is distinct from the empty-
// body case above: the JSON is well-formed but lacks the required field, which
// takes a different branch in the handler (decode succeeds, then the explicit
// req.Message == "" check fires).
func TestHandlePIICheck_MissingMessageFieldReturns400(t *testing.T) {
	s := newTestServer(t)
	req := httptest.NewRequest(http.MethodPost, "/api/pii/check", strings.NewReader(`{}`))
	req.RemoteAddr = "1.0.0.3:1"
	rec := httptest.NewRecorder()
	s.handlePIICheck(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Errorf("status = %d, want 400 for a missing message field", rec.Code)
	}
}

func TestHandlePIICheck_MethodNotAllowed(t *testing.T) {
	s := newTestServer(t)
	req := httptest.NewRequest(http.MethodGet, "/api/pii/check", nil)
	req.RemoteAddr = "1.0.0.4:1"
	rec := httptest.NewRecorder()
	s.handlePIICheck(rec, req)
	if rec.Code != http.StatusMethodNotAllowed {
		t.Errorf("status = %d, want 405 for GET", rec.Code)
	}
}

func TestHandlePIICheck_OptionsPreflight(t *testing.T) {
	s := newTestServer(t)
	req := httptest.NewRequest(http.MethodOptions, "/api/pii/check", nil)
	req.Header.Set("Origin", "https://chatgpt.com")
	req.RemoteAddr = "1.0.0.5:1"
	rec := httptest.NewRecorder()
	s.handlePIICheck(rec, req)
	if rec.Code != http.StatusOK {
		t.Errorf("status = %d, want 200 for OPTIONS preflight", rec.Code)
	}
	if rec.Header().Get("Access-Control-Allow-Origin") == "" {
		t.Error("expected CORS headers on the preflight response")
	}
}

// TestHandlePIICheck_NoPII_PassesThroughUnmasked is the "clean input" happy
// path: no custom regex configured, so nothing matches, and the response must
// report pii_found=false with the message unchanged.
func TestHandlePIICheck_NoPII_PassesThroughUnmasked(t *testing.T) {
	s := newTestServer(t)
	req := httptest.NewRequest(http.MethodPost, "/api/pii/check", strings.NewReader(`{"message":"just a normal question"}`))
	req.RemoteAddr = "1.0.0.6:1"
	rec := httptest.NewRecorder()
	s.handlePIICheck(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rec.Code)
	}
	var body struct {
		MaskedMessage string `json:"masked_message"`
		PIIFound      bool   `json:"pii_found"`
	}
	decodeJSON(t, rec, &body)
	if body.PIIFound {
		t.Error("expected pii_found=false for a message with no PII")
	}
	if body.MaskedMessage != "just a normal question" {
		t.Errorf("masked_message = %q, want unchanged", body.MaskedMessage)
	}
}

// TestHandlePIICheck_DetectsAndMasksRealPII drives the full HTTP handler with
// a real (regex-based) detector — configuring a custom regex at server
// construction lets this test exercise genuine end-to-end detection through
// the handler, not just its plumbing, without needing the ONNX model.
func TestHandlePIICheck_DetectsAndMasksRealPII(t *testing.T) {
	s := newTestServer(t, withCustomRegexes(config.RegexPatternConfig{
		Name:    "EMPLOYEEID",
		Pattern: `EMP-\d{4}`,
	}))

	req := httptest.NewRequest(http.MethodPost, "/api/pii/check", strings.NewReader(`{"message":"my badge is EMP-1234, please help"}`))
	req.RemoteAddr = "1.0.0.7:1"
	rec := httptest.NewRecorder()
	s.handlePIICheck(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rec.Code)
	}
	var body struct {
		MaskedMessage    string            `json:"masked_message"`
		Entities         map[string]string `json:"entities"`
		DetectedEntities []struct {
			Label string `json:"label"`
		} `json:"detected_entities"`
		PIIFound bool `json:"pii_found"`
	}
	decodeJSON(t, rec, &body)

	if !body.PIIFound {
		t.Fatal("expected pii_found=true")
	}
	if strings.Contains(body.MaskedMessage, "EMP-1234") {
		t.Errorf("expected the employee ID to be masked, got %q", body.MaskedMessage)
	}
	if len(body.Entities) != 1 {
		t.Fatalf("expected exactly 1 masked->original mapping, got %v", body.Entities)
	}
	if len(body.DetectedEntities) != 1 || body.DetectedEntities[0].Label != "EMPLOYEEID" {
		t.Errorf("expected 1 EMPLOYEEID detected entity, got %v", body.DetectedEntities)
	}
}

func TestHandlePIICheck_RateLimitExceeded(t *testing.T) {
	s := newTestServer(t)
	// Swap in a limiter that effectively never refills, so the outcome doesn't
	// depend on how fast the loop runs or on NewServer's production limits.
	const burst = 3
	s.rateLimiter = NewRateLimiter(rate.Every(time.Hour), burst)
	const sameIP = "8.8.8.8:1234"

	send := func() int {
		req := httptest.NewRequest(http.MethodPost, "/api/pii/check", strings.NewReader(`{"message":"hi"}`))
		req.RemoteAddr = sameIP
		rec := httptest.NewRecorder()
		s.handlePIICheck(rec, req)
		return rec.Code
	}

	for i := 0; i < burst; i++ {
		if code := send(); code != http.StatusOK {
			t.Fatalf("request %d within the burst: status = %d, want 200", i, code)
		}
	}
	if code := send(); code != http.StatusTooManyRequests {
		t.Errorf("status after exceeding the burst = %d, want 429", code)
	}
}

// TestHandlePIICheck_RateLimitIsPerClientIPNotConnection is the regression for
// keying the limiter on RemoteAddr. That value is host:port, and the port is
// the client's ephemeral source port, so a new connection used to get a fresh
// burst. Exhausting 1.2.3.4:1000 must also block 1.2.3.4:2000. A different
// address still has its own budget.
func TestHandlePIICheck_RateLimitIsPerClientIPNotConnection(t *testing.T) {
	s := newTestServer(t)
	const burst = 3
	s.rateLimiter = NewRateLimiter(rate.Every(time.Hour), burst)

	send := func(addr string) int {
		req := httptest.NewRequest(http.MethodPost, "/api/pii/check", strings.NewReader(`{"message":"hi"}`))
		req.RemoteAddr = addr
		rec := httptest.NewRecorder()
		s.handlePIICheck(rec, req)
		return rec.Code
	}

	for i := 0; i < burst; i++ {
		if code := send("1.2.3.4:1000"); code != http.StatusOK {
			t.Fatalf("request %d within the burst from :1000: status = %d, want 200", i, code)
		}
	}
	if code := send("1.2.3.4:2000"); code != http.StatusTooManyRequests {
		t.Errorf("status from a new source port of the same client = %d, want 429", code)
	}
	if code := send("5.6.7.8:1000"); code != http.StatusOK {
		t.Errorf("status from a different client = %d, want 200", code)
	}
}

// TestDashboardPreamble_RateLimitIsPerClientIPNotConnection covers the
// dashboard call site, which keys the limiter in one expression rather than
// the ip := r.RemoteAddr form used by the other handlers.
func TestDashboardPreamble_RateLimitIsPerClientIPNotConnection(t *testing.T) {
	s := &Server{rateLimiter: NewRateLimiter(rate.Every(time.Hour), 1)}

	send := func(addr string) (int, bool) {
		req := httptest.NewRequest(http.MethodGet, "/api/dashboard/summary", nil)
		req.RemoteAddr = addr
		rec := httptest.NewRecorder()
		ok := s.dashboardPreamble(rec, req)
		return rec.Code, ok
	}

	if code, ok := send("1.2.3.4:1000"); !ok || code != http.StatusOK {
		t.Fatalf("first request: ok=%v code=%d, want allowed", ok, code)
	}
	if code, ok := send("1.2.3.4:2000"); ok || code != http.StatusTooManyRequests {
		t.Errorf("new source port: ok=%v code=%d, want 429", ok, code)
	}
}

// TestHandlePIICheck_ConcurrentRequestsFromDistinctIPs sends many requests at
// once from goroutines using distinct source IPs (so rate limiting doesn't
// interfere) — the table-driven-with-concurrency case the issue asks for. Run
// with -race: it exercises RateLimiter's map, MaskingService's mutex, and
// PIIMapping's cache/DB path all under real concurrent HTTP traffic.
func TestHandlePIICheck_ConcurrentRequestsFromDistinctIPs(t *testing.T) {
	s := newTestServer(t, withCustomRegexes(config.RegexPatternConfig{
		Name:    "EMPLOYEEID",
		Pattern: `EMP-\d{4}`,
	}))

	const n = 20
	statuses := make([]int, n)
	var wg sync.WaitGroup
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			body := fmt.Sprintf(`{"message":"badge EMP-%04d for request %d"}`, i, i)
			req := httptest.NewRequest(http.MethodPost, "/api/pii/check", strings.NewReader(body))
			req.RemoteAddr = fmt.Sprintf("10.10.0.%d:1", i+1)
			rec := httptest.NewRecorder()
			s.handlePIICheck(rec, req)
			statuses[i] = rec.Code
		}(i)
	}
	wg.Wait()

	for i, code := range statuses {
		if code != http.StatusOK {
			t.Errorf("request %d: status = %d, want 200", i, code)
		}
	}
}

// Profile endpoints supersede the legacy confidence/entities/regex mutation APIs.
func TestHandleProfiles_SettingsRoundTrip(t *testing.T) {
	s := newTestServer(t, withCustomRegexes(config.RegexPatternConfig{Name: "EMPLOYEEID", Pattern: `EMP-\d{4}`}))
	path := piiProfilesPath + "/" + s.handler.Profiles().DefaultID()
	get := httptest.NewRecorder()
	s.handlePIIProfiles(get, httptest.NewRequest(http.MethodGet, path, nil))
	var initial config.PIIProfile
	decodeJSON(t, get, &initial)
	if initial.Confidence != config.DefaultPIIConfidence || len(initial.CustomRegexes) != 1 {
		t.Fatalf("initial profile: %+v", initial)
	}
	for _, confidence := range []float64{0.05, 0.5, 0.95} {
		initial.Confidence = confidence
		initial.DisabledEntities = []string{"EMPLOYEEID"}
		body, _ := json.Marshal(initial)
		rec := httptest.NewRecorder()
		s.handlePIIProfiles(rec, httptest.NewRequest(http.MethodPut, path, strings.NewReader(string(body))))
		if rec.Code != http.StatusOK {
			t.Fatalf("update: %d %s", rec.Code, rec.Body.String())
		}
		got, err := s.handler.Profiles().Get(initial.ID)
		if err != nil || got.Confidence != confidence || len(got.DisabledEntities) != 1 {
			t.Fatalf("saved profile: %+v %v", got, err)
		}
	}
}

func TestHandleProfiles_RejectInvalidSettings(t *testing.T) {
	for _, body := range []string{
		`{"name":"Default","confidence":0.049}`,
		`{"name":"Default","confidence":0.951}`,
		`not json`,
		`{"name":"Default","custom_regexes":[{"name":"BAD","pattern":"(unclosed"}]}`,
	} {
		t.Run(body, func(t *testing.T) {
			s := newTestServer(t)
			rec := httptest.NewRecorder()
			s.handlePIIProfiles(rec, httptest.NewRequest(http.MethodPut, piiProfilesPath+"/"+s.handler.Profiles().DefaultID(), strings.NewReader(body)))
			if rec.Code != http.StatusBadRequest {
				t.Fatalf("status: %d %s", rec.Code, rec.Body.String())
			}
		})
	}
}

func TestHandleProfiles_RejectRegexWhenDetectorDisabled(t *testing.T) {
	s := newTestServer(t, withoutRegexDetector())
	rec := httptest.NewRecorder()
	s.handlePIIProfiles(rec, httptest.NewRequest(http.MethodPut, piiProfilesPath+"/"+s.handler.Profiles().DefaultID(), strings.NewReader(`{"name":"Default","custom_regexes":[{"name":"X","pattern":"x"}]}`)))
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("status: %d", rec.Code)
	}
}

func TestHandlePIIEntities_GetListsAvailable(t *testing.T) {
	s := newTestServer(t, withCustomRegexes(config.RegexPatternConfig{Name: "EMPLOYEEID", Pattern: `EMP-\d{4}`}))
	rec := httptest.NewRecorder()
	s.handlePIIEntities(rec, httptest.NewRequest(http.MethodGet, "/api/pii/entities", nil))
	var body struct {
		Available []string `json:"available"`
	}
	decodeJSON(t, rec, &body)
	if len(body.Available) != 1 || body.Available[0] != "EMPLOYEEID" {
		t.Fatalf("available: %v", body.Available)
	}
}

func TestHandlePIIEntities_UnavailableModelReturnsEmptyLabels(t *testing.T) {
	s := newTestServer(t, withoutRegexDetector())
	rec := httptest.NewRecorder()
	s.handlePIIEntities(rec, httptest.NewRequest(http.MethodGet, "/api/pii/entities", nil))
	var body struct {
		Available []string `json:"available"`
	}
	decodeJSON(t, rec, &body)
	if len(body.Available) != 0 {
		t.Fatalf("available: %v", body.Available)
	}
}

// With the structured detector running, an unavailable model must behave as it
// does without it: model labels can still be disabled, and the incomplete label
// list is not offered (the UI's "Deselect all" would replace the saved
// selection with just those labels).
func TestPIIProfiles_UnavailableModelWithStructuredDetector(t *testing.T) {
	s := newTestServer(t, func(cfg *config.Config) {
		cfg.Detectors = []string{config.DetectorTypeONNX, config.DetectorTypeRegex, config.DetectorTypeStructured}
	})
	rec := httptest.NewRecorder()
	s.handlePIIProfiles(rec, httptest.NewRequest(http.MethodPut, piiProfilesPath+"/"+s.handler.Profiles().DefaultID(), strings.NewReader(`{"name":"Default","confidence":0.25,"disabled_entities":["SURNAME"]}`)))
	if rec.Code != http.StatusOK {
		t.Fatalf("status: %d body: %s", rec.Code, rec.Body.String())
	}

	rec = httptest.NewRecorder()
	s.handlePIIEntities(rec, httptest.NewRequest(http.MethodGet, "/api/pii/entities", nil))
	var body struct {
		Available []string `json:"available"`
		Model     []string `json:"model"`
	}
	decodeJSON(t, rec, &body)
	if len(body.Available) != 0 || body.Model != nil {
		t.Fatalf("available: %v model: %v", body.Available, body.Model)
	}
}

func TestHandlePIIEntities_PostNotAllowed(t *testing.T) {
	s := newTestServer(t)
	rec := httptest.NewRecorder()
	s.handlePIIEntities(rec, httptest.NewRequest(http.MethodPost, "/api/pii/entities", strings.NewReader(`{"disabled":[]}`)))
	if rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("status: %d", rec.Code)
	}
}

// --- handleTransparentProxyToggle ---

func TestHandleTransparentProxyToggle_TogglesState(t *testing.T) {
	s := newTestServer(t)
	if s.IsTransparentProxyEnabled() {
		t.Fatal("setup: expected transparent proxy to start disabled")
	}

	req := httptest.NewRequest(http.MethodPost, "/api/proxy/transparent/toggle", strings.NewReader(`{"enabled":true}`))
	rec := httptest.NewRecorder()
	s.handleTransparentProxyToggle(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rec.Code)
	}
	if !s.IsTransparentProxyEnabled() {
		t.Error("expected IsTransparentProxyEnabled() to reflect the toggle")
	}
}

func TestHandleTransparentProxyToggle_MalformedJSON(t *testing.T) {
	s := newTestServer(t)
	req := httptest.NewRequest(http.MethodPost, "/api/proxy/transparent/toggle", strings.NewReader(`not json`))
	rec := httptest.NewRecorder()
	s.handleTransparentProxyToggle(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Errorf("status = %d, want 400", rec.Code)
	}
}

func TestHandleTransparentProxyToggle_MethodNotAllowed(t *testing.T) {
	s := newTestServer(t)
	req := httptest.NewRequest(http.MethodGet, "/api/proxy/transparent/toggle", nil)
	rec := httptest.NewRecorder()
	s.handleTransparentProxyToggle(rec, req)
	if rec.Code != http.StatusMethodNotAllowed {
		t.Errorf("status = %d, want 405", rec.Code)
	}
}

type recordingSystemProxy struct {
	enables  int
	disables int
	enabled  bool
}

func (r *recordingSystemProxy) Enable() error {
	r.enables++
	r.enabled = true
	return nil
}

func (r *recordingSystemProxy) Disable() error {
	r.disables++
	r.enabled = false
	return nil
}

func (r *recordingSystemProxy) Enabled() bool { return r.enabled }

func listeningPAC(t *testing.T) *proxy.PACServer {
	t.Helper()
	pac := proxy.NewPACServer(nil, ":8081", "127.0.0.1", func(string, string) (net.Listener, error) {
		return net.Listen("tcp", "127.0.0.1:0")
	})
	ln, err := pac.Listen()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ln.Close() })
	return pac
}

func TestInitialTransparentProxyEnabled(t *testing.T) {
	on := true
	off := false
	cases := []struct {
		name string
		cfg  config.ProxyConfig
		want bool
	}{
		{name: "cli default on", cfg: config.ProxyConfig{TransparentEnabled: true}, want: true},
		{name: "cli off", cfg: config.ProxyConfig{TransparentEnabled: false}, want: false},
		{name: "desktop off beats cli default", cfg: config.ProxyConfig{TransparentEnabled: true, DesktopActive: &off}, want: false},
		{name: "desktop on", cfg: config.ProxyConfig{TransparentEnabled: true, DesktopActive: &on}, want: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := config.DefaultConfig()
			cfg.Proxy = tc.cfg
			if got := initialTransparentProxyEnabled(cfg); got != tc.want {
				t.Fatalf("initialTransparentProxyEnabled() = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestNewServer_DesktopOffKeepsProxyButDoesNotIntercept(t *testing.T) {
	redirectDataDir(t)
	tmp := t.TempDir()
	cfg := config.DefaultConfig()
	cfg.Database.Path = filepath.Join(tmp, "test.db")
	cfg.ONNXModelDirectory = filepath.Join(tmp, "no-such-model")
	cfg.ServeUI = false
	cfg.BasicAuth = config.BasicAuthConfig{}
	cfg.Proxy.TransparentEnabled = true
	cfg.Proxy.EnablePAC = true
	off := false
	cfg.Proxy.DesktopActive = &off

	s, err := NewServer(cfg, "test-version")
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	t.Cleanup(func() { _ = s.Close() })

	if s.transparentProxy == nil {
		t.Fatal("desktop off must still create the transparent proxy so the toggle can turn it on")
	}
	if s.IsTransparentProxyEnabled() {
		t.Fatal("desktop off must start with interception disabled")
	}
	if s.pacServer == nil || s.systemProxyManager == nil {
		t.Fatal("desktop off must keep the PAC server so the toggle can enable the system proxy")
	}
}

// The callers guard with systemProxyManager != nil, so an unset manager has to
// be a nil interface and not an interface holding a nil pointer.
func TestNewServer_SystemProxyManagerIsNilWithoutPAC(t *testing.T) {
	constructors := map[string]func(*config.Config) (*Server, error){
		"NewServer": func(cfg *config.Config) (*Server, error) {
			return NewServer(cfg, "test-version")
		},
		"NewServerWithEmbedded": func(cfg *config.Config) (*Server, error) {
			return NewServerWithEmbedded(cfg, nil, nil, "test-version")
		},
	}
	cases := []struct {
		name        string
		transparent bool
		pac         bool
	}{
		{name: "transparent proxy off", transparent: false, pac: true},
		{name: "PAC off", transparent: true, pac: false},
	}
	for constructor, newServer := range constructors {
		for _, tc := range cases {
			t.Run(constructor+"/"+tc.name, func(t *testing.T) {
				redirectDataDir(t)
				tmp := t.TempDir()
				cfg := config.DefaultConfig()
				cfg.Database.Path = filepath.Join(tmp, "test.db")
				cfg.ONNXModelDirectory = filepath.Join(tmp, "no-such-model")
				cfg.ServeUI = false
				cfg.Proxy.TransparentEnabled = tc.transparent
				cfg.Proxy.EnablePAC = tc.pac

				s, err := newServer(cfg)
				if err != nil {
					t.Fatalf("%s: %v", constructor, err)
				}
				t.Cleanup(func() { _ = s.handler.Close() })

				if s.systemProxyManager != nil {
					t.Fatalf("systemProxyManager = %#v, want nil", s.systemProxyManager)
				}
			})
		}
	}
}

func TestToggleOnEnablesSystemProxyAndOffDisablesIt(t *testing.T) {
	s := newTestServer(t)
	fake := &recordingSystemProxy{}
	s.systemProxyManager = fake
	s.pacServer = listeningPAC(t)

	rec := httptest.NewRecorder()
	s.handleTransparentProxyToggle(rec, httptest.NewRequest(http.MethodPost, "/api/proxy/transparent/toggle", strings.NewReader(`{"enabled":true}`)))
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rec.Code)
	}
	if fake.enables != 1 || fake.disables != 0 {
		t.Fatalf("after on: enables=%d disables=%d, want 1 and 0", fake.enables, fake.disables)
	}
	if !s.IsTransparentProxyEnabled() {
		t.Fatal("expected interception on")
	}

	rec = httptest.NewRecorder()
	s.handleTransparentProxyToggle(rec, httptest.NewRequest(http.MethodPost, "/api/proxy/transparent/toggle", strings.NewReader(`{"enabled":false}`)))
	if fake.disables != 1 {
		t.Fatalf("after off: disables=%d, want 1", fake.disables)
	}
	if s.IsTransparentProxyEnabled() {
		t.Fatal("expected interception off")
	}
	if fake.Enabled() {
		t.Fatal("system proxy still enabled after the toggle was turned off")
	}
}

func TestToggleOnSkipsSystemProxyWhenPACIsDown(t *testing.T) {
	s := newTestServer(t)
	fake := &recordingSystemProxy{}
	s.systemProxyManager = fake
	s.pacServer = proxy.NewPACServer(nil, ":8081", "127.0.0.1", nil)

	rec := httptest.NewRecorder()
	s.handleTransparentProxyToggle(rec, httptest.NewRequest(http.MethodPost, "/api/proxy/transparent/toggle", strings.NewReader(`{"enabled":true}`)))
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rec.Code)
	}
	if fake.enables != 0 {
		t.Fatalf("Enable called while PAC is not listening: %d", fake.enables)
	}
	if !s.IsTransparentProxyEnabled() {
		t.Fatal("intercept flag should still flip when the system proxy cannot be set")
	}
}

// --- handleModelReload / handleModelInfo / handleModelSecurity ---

func TestHandleModelReload_MissingDirectoryField(t *testing.T) {
	s := newTestServer(t)
	req := httptest.NewRequest(http.MethodPost, "/api/model/reload", strings.NewReader(`{}`))
	rec := httptest.NewRecorder()
	s.handleModelReload(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Errorf("status = %d, want 400", rec.Code)
	}
}

func TestHandleModelReload_NonexistentDirectoryFailsGracefully(t *testing.T) {
	s := newTestServer(t)
	req := httptest.NewRequest(http.MethodPost, "/api/model/reload", strings.NewReader(`{"directory":"/no/such/directory"}`))
	rec := httptest.NewRecorder()
	s.handleModelReload(rec, req)

	if rec.Code != http.StatusBadRequest {
		t.Errorf("status = %d, want 400 for a directory that fails validation", rec.Code)
	}
	var body struct {
		Success bool   `json:"success"`
		Error   string `json:"error"`
	}
	decodeJSON(t, rec, &body)
	if body.Success {
		t.Error("expected success=false")
	}
	if body.Error == "" {
		t.Error("expected a non-empty error message")
	}
}

func TestHandleModelInfo_MethodNotAllowed(t *testing.T) {
	s := newTestServer(t)
	req := httptest.NewRequest(http.MethodPost, "/api/model/info", nil)
	rec := httptest.NewRecorder()
	s.handleModelInfo(rec, req)
	if rec.Code != http.StatusMethodNotAllowed {
		t.Errorf("status = %d, want 405", rec.Code)
	}
}

func TestHandleModelInfo_ReportsUnhealthyModel(t *testing.T) {
	s := newTestServer(t)
	req := httptest.NewRequest(http.MethodGet, "/api/model/info", nil)
	rec := httptest.NewRecorder()
	s.handleModelInfo(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rec.Code)
	}
	var body map[string]interface{}
	decodeJSON(t, rec, &body)
	if healthy, _ := body["healthy"].(bool); healthy {
		t.Error("expected healthy=false for a model directory that doesn't exist")
	}
}

func TestHandleModelSecurity_ManifestNotFound(t *testing.T) {
	s := newTestServer(t) // ONNXModelDirectory has no manifest file
	req := httptest.NewRequest(http.MethodGet, "/api/model/security", nil)
	rec := httptest.NewRecorder()
	s.handleModelSecurity(rec, req)
	if rec.Code != http.StatusNotFound {
		t.Errorf("status = %d, want 404", rec.Code)
	}
}

func TestHandleModelSecurity_MalformedManifestReturns500(t *testing.T) {
	s := newTestServer(t)
	modelDir, _ := s.handler.GetModelInfo()["directory"].(string)
	if modelDir == "" {
		t.Fatal("setup: expected GetModelInfo to report a directory")
	}
	if err := os.MkdirAll(modelDir, 0o750); err != nil {
		t.Fatalf("setup: mkdir: %v", err)
	}
	if err := os.WriteFile(filepath.Join(modelDir, "model_manifest.json"), []byte("{ not json"), 0o600); err != nil {
		t.Fatalf("setup: write manifest: %v", err)
	}

	req := httptest.NewRequest(http.MethodGet, "/api/model/security", nil)
	rec := httptest.NewRecorder()
	s.handleModelSecurity(rec, req)
	if rec.Code != http.StatusInternalServerError {
		t.Errorf("status = %d, want 500 for a malformed manifest", rec.Code)
	}
}

func TestHandleModelSecurity_ValidManifestReturnsHash(t *testing.T) {
	s := newTestServer(t)
	modelDir, _ := s.handler.GetModelInfo()["directory"].(string)
	if err := os.MkdirAll(modelDir, 0o750); err != nil {
		t.Fatalf("setup: mkdir: %v", err)
	}
	manifest := `{"model":"test-model","hashes":{"sha256":"abc123def456"}}`
	if err := os.WriteFile(filepath.Join(modelDir, "model_manifest.json"), []byte(manifest), 0o600); err != nil {
		t.Fatalf("setup: write manifest: %v", err)
	}

	req := httptest.NewRequest(http.MethodGet, "/api/model/security", nil)
	rec := httptest.NewRecorder()
	s.handleModelSecurity(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200 (body: %s)", rec.Code, rec.Body.String())
	}
	var body struct {
		Hash string `json:"hash"`
	}
	decodeJSON(t, rec, &body)
	if body.Hash != "abc123def456" {
		t.Errorf("hash = %q, want %q", body.Hash, "abc123def456")
	}
}

// --- handleCACert ---

func TestHandleCACert_NoTransparentProxyReturns503(t *testing.T) {
	s := newTestServer(t) // TransparentEnabled: false, so s.transparentProxy is nil
	req := httptest.NewRequest(http.MethodGet, "/api/proxy/ca-cert", nil)
	rec := httptest.NewRecorder()
	s.handleCACert(rec, req)
	if rec.Code != http.StatusServiceUnavailable {
		t.Errorf("status = %d, want 503 when the transparent proxy isn't enabled", rec.Code)
	}
}

func TestHandleCACert_MissingFileReturns404(t *testing.T) {
	s := newTestServer(t)
	s.transparentProxy = &proxy.TransparentProxy{} // present, but the configured cert file doesn't exist
	s.config.Proxy.CAPath = filepath.Join(t.TempDir(), "does-not-exist.crt")

	req := httptest.NewRequest(http.MethodGet, "/api/proxy/ca-cert", nil)
	rec := httptest.NewRecorder()
	s.handleCACert(rec, req)
	if rec.Code != http.StatusNotFound {
		t.Errorf("status = %d, want 404", rec.Code)
	}
}

func TestHandleCACert_ServesCertBytes(t *testing.T) {
	s := newTestServer(t)
	s.transparentProxy = &proxy.TransparentProxy{}
	certPath := filepath.Join(t.TempDir(), "ca.crt")
	certBytes := []byte("-----BEGIN CERTIFICATE-----\ntest\n-----END CERTIFICATE-----\n")
	if err := os.WriteFile(certPath, certBytes, 0o600); err != nil {
		t.Fatalf("setup: %v", err)
	}
	s.config.Proxy.CAPath = certPath

	req := httptest.NewRequest(http.MethodGet, "/api/proxy/ca-cert", nil)
	rec := httptest.NewRecorder()
	s.handleCACert(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rec.Code)
	}
	if rec.Body.String() != string(certBytes) {
		t.Errorf("body = %q, want the raw cert bytes %q", rec.Body.String(), certBytes)
	}
	if ct := rec.Header().Get("Content-Type"); ct != "application/x-pem-file" {
		t.Errorf("Content-Type = %q, want application/x-pem-file", ct)
	}
}

// --- logs / mappings / stats admin handlers: method routing + rate limiting ---

func TestLogsHandler_MethodRouting(t *testing.T) {
	s := newTestServer(t)

	getReq := httptest.NewRequest(http.MethodGet, "/api/logs", nil)
	getReq.RemoteAddr = "2.0.0.1:1"
	getRec := httptest.NewRecorder()
	s.logsHandler(getRec, getReq)
	if getRec.Code != http.StatusOK {
		t.Errorf("GET status = %d, want 200", getRec.Code)
	}

	badReq := httptest.NewRequest(http.MethodPatch, "/api/logs", nil)
	badReq.RemoteAddr = "2.0.0.2:1"
	badRec := httptest.NewRecorder()
	s.logsHandler(badRec, badReq)
	if badRec.Code != http.StatusMethodNotAllowed {
		t.Errorf("PATCH status = %d, want 405", badRec.Code)
	}
}

func TestMappingsHandler_DeleteRoutesOnIDParam(t *testing.T) {
	s := newTestServer(t)

	// No ?id= -> HandleClearMappings (clearing an already-empty set is a no-op
	// success, not an error).
	clearReq := httptest.NewRequest(http.MethodDelete, "/api/mappings", nil)
	clearReq.RemoteAddr = "2.0.0.3:1"
	clearRec := httptest.NewRecorder()
	s.mappingsHandler(clearRec, clearReq)
	if clearRec.Code != http.StatusOK {
		t.Errorf("DELETE without id: status = %d, want 200", clearRec.Code)
	}

	// With ?id= for a mapping that doesn't exist -> HandleDeleteMapping, a
	// distinct code path that must not be confused with the clear-all one.
	deleteReq := httptest.NewRequest(http.MethodDelete, "/api/mappings?id=999999", nil)
	deleteReq.RemoteAddr = "2.0.0.4:1"
	deleteRec := httptest.NewRecorder()
	s.mappingsHandler(deleteRec, deleteReq)
	if deleteRec.Code != http.StatusNotFound {
		t.Errorf("DELETE with unknown id: status = %d, want 404", deleteRec.Code)
	}

	// A non-numeric id is a client error, not a not-found.
	badReq := httptest.NewRequest(http.MethodDelete, "/api/mappings?id=abc", nil)
	badReq.RemoteAddr = "2.0.0.6:1"
	badRec := httptest.NewRecorder()
	s.mappingsHandler(badRec, badReq)
	if badRec.Code != http.StatusBadRequest {
		t.Errorf("DELETE with invalid id: status = %d, want 400", badRec.Code)
	}
}

func TestStatsHandler_MethodNotAllowed(t *testing.T) {
	s := newTestServer(t)
	req := httptest.NewRequest(http.MethodPost, "/api/stats", nil)
	req.RemoteAddr = "2.0.0.5:1"
	rec := httptest.NewRecorder()
	s.statsHandler(rec, req)
	if rec.Code != http.StatusMethodNotAllowed {
		t.Errorf("status = %d, want 405", rec.Code)
	}
}

// --- middleware / small helpers ---

func TestCorsHandler_EchoesOriginWithCredentials(t *testing.T) {
	s := &Server{}
	req := httptest.NewRequest(http.MethodGet, "/", nil)
	req.Header.Set("Origin", "https://chatgpt.com")
	rec := httptest.NewRecorder()
	s.corsHandler(rec, req)

	if got := rec.Header().Get("Access-Control-Allow-Origin"); got != "https://chatgpt.com" {
		t.Errorf("Allow-Origin = %q, want the echoed origin", got)
	}
	if got := rec.Header().Get("Access-Control-Allow-Credentials"); got != "true" {
		t.Errorf("Allow-Credentials = %q, want true when an Origin is present", got)
	}
}

func TestCorsHandler_NoOriginAllowsAllWithoutCredentials(t *testing.T) {
	s := &Server{}
	req := httptest.NewRequest(http.MethodGet, "/", nil)
	rec := httptest.NewRecorder()
	s.corsHandler(rec, req)

	if got := rec.Header().Get("Access-Control-Allow-Origin"); got != "*" {
		t.Errorf("Allow-Origin = %q, want * for requests without an Origin header", got)
	}
	if got := rec.Header().Get("Access-Control-Allow-Credentials"); got != "false" {
		t.Errorf("Allow-Credentials = %q, want false without an Origin (credentialed wildcard CORS is invalid)", got)
	}
}

func TestNoCacheMiddleware_SetsNoCacheAndContentType(t *testing.T) {
	s := &Server{}
	next := http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusOK) })
	handler := s.noCacheMiddleware(next)

	req := httptest.NewRequest(http.MethodGet, "/", nil)
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)

	if got := rec.Header().Get("Cache-Control"); !strings.Contains(got, "no-cache") {
		t.Errorf("Cache-Control = %q, want it to include no-cache", got)
	}
	if got := rec.Header().Get("Content-Type"); got != "text/html; charset=utf-8" {
		t.Errorf("Content-Type for \"/\" = %q, want text/html", got)
	}
}

func TestNoCacheMiddleware_ContentTypeByExtension(t *testing.T) {
	s := &Server{}
	next := http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusOK) })
	handler := s.noCacheMiddleware(next)

	tests := map[string]string{
		"/app.js":    "application/javascript; charset=utf-8",
		"/style.css": "text/css; charset=utf-8",
	}
	for path, want := range tests {
		req := httptest.NewRequest(http.MethodGet, path, nil)
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, req)
		if got := rec.Header().Get("Content-Type"); got != want {
			t.Errorf("Content-Type for %s = %q, want %q", path, got, want)
		}
	}
}

// TestClose_WithNoSubResourcesDoesNotPanic covers the "started but degraded"
// shutdown path: a Server with every optional sub-resource nil (never
// started, or construction failed partway) must still close cleanly.
func TestClose_WithNoSubResourcesDoesNotPanic(t *testing.T) {
	s := &Server{}
	if err := s.Close(); err != nil {
		t.Errorf("Close() = %v, want nil", err)
	}
}

func TestClose_ClosesRealHandler(t *testing.T) {
	s := newTestServer(t)
	if err := s.Close(); err != nil {
		t.Errorf("Close() = %v, want nil", err)
	}
}
